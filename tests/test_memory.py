"""短期历史、按需检索以及上下文预算。"""

import json
import unittest
from unittest.mock import Mock, patch

from mini_agent import AgentError
from mini_agent.context import Context
from mini_agent.protocol import encode
from mini_agent.runtime import run
from mini_agent.session import Session
from mini_agent.tools import Tool, registry
from tests.messages import answer, call, use


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.s = Session(":memory:", "demo", "A")
        self.addCleanup(self.s.close)

    def save(self, rid, question, answer):
        row = self.s.begin(str(rid), question)
        self.s.finish(row["id"], answer, "")

    def test_recall_after_eviction_preserves_query_and_limits_result(self):
        self.save("old", "项目代号是什么", "旧" * 900 + "蓝帆计划编号 705" + "尾" * 800)
        for i in range(10):
            self.save(i, f"其它问题 {i}", f"内容 {i}")
        self.s.begin("pending", "蓝帆草稿不可用")
        self.assertNotIn("蓝帆", str(self.s.history()))

        def chat(messages, schemas):
            if messages[-1]["role"] == "user":
                self.assertNotIn("705", str(messages))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "lookup",
                            "function": {
                                "name": "recall",
                                "arguments": '{"query":"蓝帆","limit":1}',
                            },
                        }
                    ],
                }
            matches = json.loads(messages[-1]["content"])["matches"]
            self.assertEqual(len(matches), 1)
            self.assertLessEqual(len(matches[0]), 240)
            self.assertIn("705", matches[0])
            return {"role": "assistant", "content": "705"}

        self.assertEqual(run(self.s, "蓝帆的编号？", model=chat), "705")

    def test_recall_uses_literal_keyword_and_most_recent_match(self):
        for i in range(5):
            self.save(i, f"A_B% {i}", "done")
        self.save(6, "AZB 6", "unrelated")
        self.assertEqual(
            self.s.recall("a_b%")["matches"], ["A_B% 4\ndone", "A_B% 3\ndone"]
        )
        self.assertEqual(self.s.recall("' OR 1=1")["matches"], [])
        for limit in (True, 0, 4):
            with self.assertRaises(ValueError):
                self.s.recall("A", limit)

    def test_schema_rejects_bool_float_and_extra_scope(self):
        recall = registry(self.s, 1)["recall"]
        schema = recall.schema()["function"]["parameters"]
        self.assertEqual(schema["required"], ["query"])
        self.assertEqual(schema["properties"]["limit"]["maximum"], 3)
        for bad in (True, False, 1.0, -1, 0, 4, "1", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                recall.parse(json.dumps({"query": "x", "limit": bad}))
        with self.assertRaises(ValueError):
            recall.parse('{"query":"x","window":"B"}')

    def test_evicted_todo_and_tool_facts_are_searchable_with_turn_boundary(self):
        turn = self.s.begin("old", "查完记一条")["id"]
        self.s.add_todo(turn, "核对编号 BX-417")
        self.s.finish(turn, "记好了", 'calculator {"value":"391"}')
        for index in range(9):
            self.save(index, "继续", "好")
        self.assertNotIn("BX-417", str(self.s.history()))
        earlier = self.s.begin("retry", "查昨天的编号")["id"]
        later = self.s.begin("later", "稍后")["id"]
        self.s.add_todo(later, "后来出现的 BX-417")
        self.s.finish(later, "已存", "后续 391")
        read = registry(self.s, earlier)["recall"].handler
        for term in ("BX-417", "391"):
            [hit] = read(term)["matches"]
            self.assertIn(term, hit)
            self.assertLessEqual(len(hit), 240)
        self.assertEqual(self.s.recall("后续")["matches"][0].count("后续"), 1)

    def test_new_tool_has_explicit_memory_policy(self):
        tools = {
            "status": Tool(
                "status",
                "通用状态",
                (),
                lambda: {"value": "status-402"},
                "read_only",
                remember_result=True,
            ),
            "probe": Tool(
                "probe", "临时结果", (), lambda: {"value": "probe-903"}, "read_only"
            ),
        }
        model = Mock(
            side_effect=[
                use(call("status", {}, "s"), call("probe", {}, "p")),
                answer("已查询"),
            ]
        )
        with patch("mini_agent.runtime.registry", return_value=tools):
            run(self.s, "查两项", model=model)
        self.assertIn("probe-903", str(model.call_args.args[0]))
        self.assertEqual(self.s.recall("probe-903")["matches"], [])
        self.assertIn("status-402", self.s.recall("status-402")["matches"][0])

    def test_byte_budget_removes_whole_pairs_and_keeps_current_tool_group(self):
        old = [
            {"role": "user", "content": "旧" * 50},
            {"role": "assistant", "content": "值"},
        ]
        recent = [
            {"role": "user", "content": "后续"},
            {"role": "assistant", "content": "备注"},
        ]
        current = [{"role": "user", "content": "新问题"}]
        exchange = [
            {"role": "assistant", "tool_calls": [{"id": "q"}]},
            {"role": "tool", "tool_call_id": "q", "content": "结果"},
        ]
        schemas = [{"type": "function"}]
        expected = [{"role": "system", "content": "规则"}, *recent, *current, *exchange]
        budget = len(encode({"messages": expected, "tools": schemas}))
        ctx = Context("规则", old + recent, current, schemas, budget)
        current.extend(exchange)
        self.assertEqual(ctx.prepare(), (expected, budget))
        self.assertEqual(ctx.dropped_pairs, 1)
        ctx.budget -= 1
        self.assertEqual(ctx.prepare()[0], [expected[0], *current])
        self.assertEqual(ctx.dropped_pairs, 2)
        ctx.budget = 1
        with self.assertRaisesRegex(AgentError, "预算"):
            ctx.prepare()

    def test_budget_enforced_before_network_and_logged(self):
        model = Mock(return_value={"role": "assistant", "content": "ok"})
        with self.assertRaises(ValueError):
            run(self.s, "试试", model=model, max_context_bytes=0)
        with self.assertRaises(AgentError):
            run(self.s, "试试", model=model, max_context_bytes=1)
        model.assert_not_called()
        for i in range(8):
            self.save(i, "旧" * 800, "旧" * 800)
        events = []
        run(self.s, "试试", model=model, max_context_bytes=7500, trace=events.append)
        self.assertGreater(events[0]["dropped_pairs"], 0)
        self.assertLessEqual(events[0]["context_bytes"], 7500)
        messages, tools = model.call_args.args
        self.assertEqual(messages[-1]["content"], "试试")
        self.assertEqual(
            len(encode({"messages": messages, "tools": tools})),
            events[0]["context_bytes"],
        )
