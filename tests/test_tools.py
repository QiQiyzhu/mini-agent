import json
import unittest

from mini_agent.session import Session
from mini_agent.tools import Parameter, Tool, index_tools, registry


class ToolTests(unittest.TestCase):
    def setUp(self):
        session = Session(":memory:", "A", "1")
        self.addCleanup(session.close)
        self.tools = registry(session, session.begin("r", "记待办")["id"])

    def test_schema_and_parse(self):
        tool = self.tools["calculator"]
        self.assertEqual(
            tool.schema()["function"]["parameters"]["required"], ["expression"]
        )
        purpose, args = tool.parse('{"expression":" 17*23 ", "purpose":"计算总数"}')
        self.assertEqual(purpose, "计算总数")
        self.assertEqual(tool.handler(**args), {"value": "391"})

    def test_no_scope_override_or_incorrect_arguments(self):
        tool = self.tools["todo_add"]
        for bad in [
            {"text": "A", "user": "bob"},
            {"text": "x", "turn": 8},
            {},
            {"text": ""},
            {"text": 1},
            {"text": "x" * 161},
            [],
            None,
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tool.parse(json.dumps(bad))
        with self.assertRaises(ValueError):
            tool.parse("{")
        self.assertEqual(self.tools["todo_list"].handler()["items"], [])

    def test_fixtures_have_explicit_sources_and_misses(self):
        search = self.tools["search"].handler
        self.assertIn("15 天", search("差旅报销")["hits"][0])
        self.assertEqual(search("地铁")["hits"], [])
        weather = self.tools["weather"].handler
        self.assertIn("模拟", weather("广州")["source"])
        self.assertIsNone(weather("火星")["forecast"])

    def test_reject_ambiguous_json_and_reserved_fields(self):
        for raw in ('{"text":NaN}', '{"text":Infinity}', '{"text":"a","text":"b"}'):
            with self.assertRaises(ValueError):
                self.tools["todo_add"].parse(raw)
        with self.assertRaises(ValueError):
            Tool("demo", "一个工具", (Parameter("purpose", "冲突", 10),), dict)
        with self.assertRaises(ValueError):
            Tool(" ", "空工具名", (), dict)

    def test_duplicate_tool_names_are_rejected_before_dispatch(self):
        with self.assertRaisesRegex(ValueError, "工具名重复"):
            index_tools([self.tools["search"], self.tools["search"]])

    def test_model_cannot_grant_retry_or_memory_permissions(self):
        query = self.tools["calculator"]
        self.assertTrue(query.remember_result)
        self.assertFalse(self.tools["recall"].remember_result)
        for field in ("policy", "remember_result"):
            with self.assertRaises(ValueError):
                query.parse(json.dumps({"expression": "17*23", field: True}))
        with self.assertRaisesRegex(ValueError, "查询"):
            Tool("submit", "演示", (), lambda: {}, remember_result=True)

    def test_registration_catches_signature_drift_before_any_call(self):
        for param, handler in [
            (Parameter("city", "城市", 20), lambda place: {}),
            (Parameter("city", "城市", 20, required=False), lambda city: {}),
            (Parameter("city", "城市", 20), lambda city, /: {}),
        ]:
            with (
                self.subTest(handler=handler),
                self.assertRaisesRegex(ValueError, "city_lookup"),
            ):
                index_tools([Tool("city_lookup", "按城市查询", (param,), handler)])
        tool = Tool(
            "city_lookup",
            "示例",
            (Parameter("city", "城市", 20, required=False),),
            lambda city="广州": {},
        )
        self.assertIn("city_lookup", index_tools([tool]))

    def test_developer_parameter_errors_fail_at_registration(self):
        for params in [
            {"name": "bad name"},
            {"kind": "int"},
            {"maximum": 0},
            {"maximum": True},
            {"required": 1},
            {"description": " "},
        ]:
            args = {"name": "q", "description": "关键词", "maximum": 10}
            with self.subTest(params=params), self.assertRaises(ValueError):
                Parameter(**(args | params))
