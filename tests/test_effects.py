"""只用计数器模拟不可重复的外部写入。所有实例共享同一份临时库。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mini_agent import AgentError, ToolRejected
from mini_agent.runtime import run
from mini_agent.session import Session
from mini_agent.tools import Parameter, Tool
from tests.messages import answer, call, use


class NonRepeatableTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "db.sqlite3")
        self.handler = Mock()
        self.tool = Tool(
            "submit", "模拟提交", (Parameter("item", "物品", 24),), self.handler
        )
        registry = patch(
            "mini_agent.runtime.registry", return_value={"submit": self.tool}
        )
        registry.start()
        self.addCleanup(registry.stop)

    def open_session(self, window="A"):
        s = Session(self.path, "user", window)
        self.addCleanup(s.close)
        return s

    def submit(self, *replies, window="A"):
        model = Mock(side_effect=replies)
        return run(self.open_session(window), "确认一次", request_id="r1", model=model)

    def test_timeout_survives_reconnect_and_changed_call_id(self):
        self.handler.side_effect = TimeoutError("private response")
        with self.assertRaisesRegex(AgentError, "核实"):
            self.submit(use(call("submit", {"item": "A"}, "one")))
        pending = self.open_session().pending()
        self.assertTrue(pending[0]["needs_review"])
        self.assertNotIn("private", str(pending))
        model = Mock(return_value=use(call("submit", {"item": "A"}, "two")))
        with self.assertRaisesRegex(AgentError, "核实"):
            run(self.open_session(), "确认一次", request_id="r1", model=model)
        model.assert_not_called()
        self.handler.assert_called_once_with(item="A")

    def test_receipt_can_resume_without_another_write(self):
        self.handler.return_value = {"reference": "order-391"}
        with self.assertRaisesRegex(AgentError, "断线"):
            self.submit(use(call("submit", {"item": "A"})), AgentError("断线"))
        session = self.open_session()
        self.assertFalse(session.pending()[0]["needs_review"])
        model = Mock(return_value=answer("已收到回执"))
        run(session, "确认一次", request_id="r1", model=model)
        messages, schemas = model.call_args.args
        self.assertIn("order-391", messages[-1]["content"])
        self.assertEqual(schemas, [])
        self.assertEqual(self.submit(), "已收到回执")
        self.handler.assert_called_once()

    def test_crash_even_before_remote_reply_leaves_durable_marker(self):
        def crash(item):
            # 另一个连接能读到占位，证明等待远端时写事务已提交。
            self.assertTrue(self.open_session().pending()[0]["needs_review"])
            raise KeyboardInterrupt

        self.handler.side_effect = crash
        with self.assertRaises(KeyboardInterrupt):
            self.submit(use(call("submit", {"item": "A"})))
        with self.assertRaisesRegex(AgentError, "核实"):
            self.submit(use(call("submit", {"item": "A"})))
        self.handler.assert_called_once()
        self.assertEqual(self.open_session("B").pending(), [])

    def test_invalid_parameters_and_explicit_rejection_can_be_corrected(self):
        self.handler.side_effect = [ToolRejected("未受理"), {"reference": "ok"}]
        result = self.submit(
            use(call("submit", {})),
            use(call("submit", {"item": "A"})),
            use(call("submit", {"item": "B"})),
            answer("已提交"),
        )
        self.assertEqual(result, "已提交")
        self.assertEqual(self.handler.call_count, 2)

    def test_successful_write_is_removed_from_the_same_loop(self):
        self.handler.return_value = {"reference": "saved"}

        def model(messages, schemas):
            if messages[-1]["role"] == "user":
                return use(call("submit", {"item": "A"}, "one"))
            self.assertEqual(schemas, [])
            if messages[-1]["tool_call_id"] == "one":
                return use(call("submit", {"item": "B"}, "two"))
            self.assertFalse(json.loads(messages[-1]["content"])["ok"])
            return answer("仅提交一次")

        run(self.open_session(), "确认一次", model=model)
        self.handler.assert_called_once_with(item="A")

    def test_damaged_receipt_never_reopens_a_write(self):
        self.handler.return_value = {"ok": True}
        with self.assertRaisesRegex(AgentError, "核实"):
            self.submit(use(call("submit", {"item": "A"})))
        with self.assertRaisesRegex(AgentError, "核实"):
            self.submit(use(call("submit", {"item": "A"})))
        self.handler.assert_called_once()

    def test_ambiguous_json_cannot_be_saved_as_a_valid_receipt(self):
        # JSON 会把整数键 1 也编码为字符串 "1"，写入后将无法解码。
        self.handler.return_value = {"data": {1: "A", "1": "B"}}
        with self.assertRaisesRegex(AgentError, "核实"):
            self.submit(use(call("submit", {"item": "A"})), answer("错误的成功"))
        self.assertTrue(self.open_session().pending()[0]["needs_review"])
        self.handler.assert_called_once()

    def test_session_rejects_bypassing_unresolved_action(self):
        s = self.open_session()
        turn = s.begin("r", "模拟操作")["id"]
        with self.assertRaises(TimeoutError):
            s.execute_once(turn, "submit", Mock(side_effect=TimeoutError()))
        another = Mock()
        with self.assertRaises(ToolRejected):
            s.execute_once(turn, "submit", another)
        with self.assertRaises(ToolRejected):
            s.add_todo(turn, "另一项")
        with self.assertRaisesRegex(AgentError, "核实"):
            s.finish(turn, "谎称已成功", "")
        another.assert_not_called()
        self.assertTrue(s.pending()[0]["needs_review"])

    def test_read_only_or_existing_todo_block_external_side_effects(self):
        s = self.open_session()
        only = s.begin("only", "草稿", read_only=True)["id"]
        saved = s.begin("saved", "本地操作")["id"]
        s.add_todo(saved, "已落库")
        for turn in (only, saved):
            with self.assertRaises(ToolRejected):
                s.execute_once(turn, "submit", self.handler)
        self.handler.assert_not_called()
