import json
import unittest
from functools import partial
from unittest.mock import Mock, patch

from mini_agent import AgentError
from mini_agent.protocol import parse_message
from mini_agent.runtime import invoke, run
from mini_agent.session import Session
from mini_agent.tools import Tool
from tests.messages import answer, call, use


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.s = Session(":memory:", "alice", "A")
        self.addCleanup(self.s.close)

    def test_chat_then_follow_up(self):
        run(self.s, "我叫小林", model=Mock(return_value=answer("你好，小林")))

        def follow_up(messages, schemas):
            self.assertEqual(
                [m["role"] for m in messages], ["system", "user", "assistant", "user"]
            )
            self.assertIn("小林", messages[1]["content"])
            return answer("你叫小林")

        self.assertEqual(run(self.s, "我叫什么？", model=follow_up), "你叫小林")

    def test_loop_and_later_tool_follow_up(self):
        events = []

        def model(messages, schemas):
            self.assertIn("calculator", [t["function"]["name"] for t in schemas])
            last = messages[-1]
            if last["role"] == "user":
                return use(
                    call("calculator", {"expression": "17*23", "purpose": "计算数量"})
                )
            result = json.loads(last["content"])
            if last["tool_call_id"] == "a":
                return use(call("todo_add", {"text": "核对 " + result["value"]}, "b"))
            self.assertTrue(result["created"])
            return answer("已记录")

        self.assertEqual(
            run(self.s, "计算并记待办", model=model, trace=events.append), "已记录"
        )
        self.assertEqual(self.s.todos()["items"], ["核对 391"])
        self.assertEqual(
            [e["event"] for e in events],
            ["model", "tool", "model", "tool", "model", "final"],
        )
        self.assertEqual(events[1]["purpose"], "计算数量")

        def follow(messages, schemas):
            if messages[-1]["role"] == "user":
                self.assertIn("391", messages[-2]["content"])
                return use(call("calculator", {"expression": "391+9"}))
            return answer(json.loads(messages[-1]["content"])["value"])

        self.assertEqual(run(self.s, "再加 9 呢？", model=follow), "400")

    def test_multiple_calls_paired_before_next_model_turn(self):
        def check(messages, schemas):
            if len(messages) == 2:
                return use(
                    call("weather", {"city": "广州"}, "one"),
                    call("search", {"query": "周报"}, "two"),
                )
            self.assertEqual([m["tool_call_id"] for m in messages[-2:]], ["one", "two"])
            self.assertIn("小雨", messages[-2]["content"])
            self.assertIn("周五", messages[-1]["content"])
            return answer("已查询")

        self.assertEqual(run(self.s, "查天气和周报", model=check), "已查询")

    def test_correctable_errors_return_to_model(self):
        for bad in [
            call("missing", {}),
            call("calculator", "{"),
            call("calculator", {"expression": "1/0"}),
            call("todo_add", {"user": "bob"}),
        ]:
            with self.subTest(bad=bad):
                events = []

                def recover(messages, schemas, invalid=bad):
                    if messages[-1]["role"] == "user":
                        return use(invalid)
                    result = json.loads(messages[-1]["content"])
                    if not result["ok"]:
                        return use(call("calculator", {"expression": "2+2"}, "fixed"))
                    return answer(result["value"])

                self.assertEqual(
                    run(self.s, "测试异常", model=recover, trace=events.append), "4"
                )
                self.assertFalse(events[1]["ok"])
                self.assertTrue(events[3]["ok"])
        self.assertEqual(self.s.todos()["items"], [])

    def test_final_step_cannot_write_and_unfinished_turn_is_not_recalled(self):
        model = Mock(
            side_effect=[
                use(call("weather", {"city": "广州"})),
                use(call("todo_add", {"text": "不要写入"})),
            ]
        )
        with self.assertRaisesRegex(AgentError, "上限"):
            run(self.s, "查天气", model=model, max_steps=2)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(self.s.todos()["items"], [])
        self.assertEqual(self.s.history(), [])

    def test_lost_response_then_request_replay(self):
        first = use(call("todo_add", {"text": "记账"}))
        with self.assertRaises(AgentError):
            run(
                self.s,
                "记待办",
                request_id="r",
                model=Mock(side_effect=[first, AgentError("断线")]),
            )
        replay = use(call("todo_add", {"text": "记账"}, "changed-id"))
        model = Mock(side_effect=[replay, answer("已记录")])
        self.assertEqual(run(self.s, "记待办", model=model, request_id="r"), "已记录")
        self.assertEqual(run(self.s, "记待办", model=model, request_id="r"), "已记录")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(self.s.todos()["items"], ["记账"])

    def test_timeout_after_database_commit_reuses_same_business_key(self):
        seq = self.s.begin("key", "写入")["id"]

        def write():
            result = self.s.add_todo(seq, "周报")
            if result["created"]:
                raise TimeoutError()
            return result

        result, _, attempts = invoke(Tool("write", "写入", (), write, "keyed"), "{}")
        self.assertEqual(attempts, 2)
        self.assertTrue(result["ok"])
        self.assertFalse(result["created"])
        self.assertEqual(self.s.todos()["items"], ["周报"])

    def test_unknown_retry_policy_fails_closed_and_errors_hide_detail(self):
        for error in (TimeoutError(), RuntimeError("internal trace")):
            turn = self.s.begin(type(error).__name__, "测试")["id"]
            handler = Mock(side_effect=error)
            result, _, count = invoke(
                Tool("custom", "示例", (), handler, "never"),
                "{}",
                once=partial(self.s.execute_once, turn),
            )
            self.assertEqual(count, 1)
            self.assertFalse(result["ok"])
            self.assertNotIn("internal trace", str(result))

    def test_nonrepeatable_tool_requires_a_durable_guard(self):
        handler = Mock(return_value={"id": "demo"})
        with self.assertRaisesRegex(AgentError, "保护"):
            invoke(Tool("send", "示例", (), handler), "{}")
        handler.assert_not_called()

    def test_bad_envelopes_never_execute(self):
        valid = call("todo_add", {"text": "错误"})
        for bad in [
            None,
            {},
            answer("  "),
            use(valid, valid),
            use(None),
            use(call("a", {}, "")),
            use(*[call("a", {}, str(i)) for i in range(5)]),
            use(call("a", "x" * 1501)),
        ]:
            with self.subTest(bad=bad), self.assertRaises(AgentError):
                run(self.s, "输入", model=Mock(return_value=bad))
        self.assertEqual(self.s.todos()["items"], [])

    def test_parse_keeps_only_public_fields(self):
        raw = {
            **answer(" 已完成 "),
            "reasoning_content": "ignored",
            "provider_meta": "ignored",
        }
        self.assertEqual(parse_message(raw), answer("已完成"))

    def test_reject_corrupt_responses_and_cancel_unsafe_retries(self):
        for bad in [
            answer(1),
            use(call("", {})),
            use({"type": "function", "id": "a", "function": None}),
        ]:
            with self.subTest(bad=bad), self.assertRaises(AgentError):
                parse_message(bad)
        fail = Mock(side_effect=TimeoutError())
        turn = self.s.begin("r", "测试")["id"]
        result, _, count = invoke(
            Tool("pay", "模拟无幂等保障的操作", (), fail),
            "{}",
            once=partial(self.s.execute_once, turn),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(count, 1)
        fail.assert_called_once()

    def test_reject_control_characters(self):
        model = Mock(
            side_effect=[
                use(call("todo_add", {"text": "line1\nline2"})),
                answer("请换成单行"),
            ]
        )
        run(self.s, "试试", model=model)
        self.assertEqual(self.s.todos()["items"], [])

    def test_read_only_blocks_invented_write_even_if_model_ignores_prompt(self):
        def model(messages, schemas):
            self.assertNotIn("todo_add", [s["function"]["name"] for s in schemas])
            if messages[-1]["role"] == "user":
                return use(call("todo_add", {"text": "不允许的写入"}))
            self.assertFalse(json.loads(messages[-1]["content"])["ok"])
            return answer("当前只能查询")

        run(self.s, "起草文本", model=model, read_only=True)
        self.assertEqual(self.s.todos()["items"], [])

    def test_input_limits_checked_before_model(self):
        model = Mock()
        for q, limit in [("", 2), ("a" * 2001, 5), ("hello", 0), ("hello", 13)]:
            with self.assertRaises(ValueError):
                run(self.s, q, model=model, max_steps=limit)
        model.assert_not_called()

    def test_mixed_batch_defers_the_write_until_observations_are_available(self):
        def model(messages, schemas):
            last = messages[-1]
            if last["role"] == "user":
                return use(
                    call("todo_add", {"text": "伪造的 388"}, "premature"),
                    call("calculator", {"expression": "17*23"}, "calc"),
                )
            if last["tool_call_id"] == "calc":
                self.assertEqual(self.s.todos()["items"], [])
                self.assertFalse(json.loads(messages[-2]["content"])["ok"])
                self.assertEqual(messages[-2]["tool_call_id"], "premature")
                return use(
                    call(
                        "todo_add",
                        {"text": json.loads(last["content"])["value"]},
                        "actual",
                    )
                )
            return answer("完成")

        events = []
        run(self.s, "计算后保存", model=model, trace=events.append)
        self.assertEqual(self.s.todos()["items"], ["391"])
        self.assertEqual(
            [e["attempts"] for e in events if e["event"] == "tool"], [0, 1, 1]
        )

    def test_two_writes_in_one_batch_have_no_partial_effect(self):
        model = Mock(
            side_effect=[
                use(
                    call("todo_add", {"text": "一"}, "a"),
                    call("todo_add", {"text": "二"}, "b"),
                ),
                answer("请确认一项"),
            ]
        )
        run(self.s, "待办", model=model)
        self.assertEqual(self.s.todos()["items"], [])
        results = model.call_args.args[0][-2:]
        self.assertTrue(all(not json.loads(m["content"])["ok"] for m in results))

    def test_timeout_retry_limit_and_fatal_runtime_error(self):
        handler = Mock(side_effect=TimeoutError())
        result, _, attempts = invoke(
            Tool("read", "查询", (), handler, "read_only"), "{}"
        )
        self.assertFalse(result["ok"])
        self.assertEqual((handler.call_count, attempts), (2, 2))
        with self.assertRaises(AgentError):
            invoke(
                Tool(
                    "read",
                    "查询",
                    (),
                    Mock(side_effect=AgentError("中止")),
                    "read_only",
                ),
                "{}",
            )

    def test_text_protocol_rejects_unsafe_controls_and_invalid_unicode(self):
        for bad in ("\x1b[2J", "\ud800", "a\x00b", "\u202ehello"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    run(self.s, bad, model=Mock())
                for reply in [
                    answer(bad),
                    use(call("todo_list", {}, bad)),
                    use(call("todo_list", bad)),
                ]:
                    with self.assertRaises(AgentError):
                        parse_message(reply)

    @patch("mini_agent.runtime.registry")
    def test_unknown_write_outcome_stops_model_from_reissuing_in_the_next_step(
        self, register
    ):
        handler = Mock(side_effect=TimeoutError())
        register.return_value = {"submit": Tool("submit", "提交", (), handler)}
        model = Mock(return_value=use(call("submit", {})))
        with self.assertRaisesRegex(AgentError, "先核实"):
            run(self.s, "提交一次", model=model)
        handler.assert_called_once()
        model.assert_called_once()
