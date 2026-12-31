import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from mini_agent.runtime import run
from mini_agent.session import Session
from tests.messages import answer, call, use


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "test.db")
        self.s = self.connect()

    def connect(self, user="alice", window="1"):
        s = Session(self.path, user, window)
        self.addCleanup(s.close)
        return s

    def test_scopes_and_reopen(self):
        seq = self.s.begin("r", "查天气")["id"]
        self.s.add_todo(seq, "带伞")
        self.s.finish(seq, "广州有雨", "模拟天气")
        for other in (self.connect(window="2"), self.connect(user="bob")):
            self.assertEqual(other.history(), [])
            self.assertEqual(other.recall("广州")["matches"], [])
            self.assertEqual(other.todos()["items"], [])
            with self.assertRaises(ValueError):
                other.add_todo(seq, "跨窗口写入")
        restored = self.connect()
        self.assertEqual(restored.todos()["items"], ["带伞"])
        self.assertIn("广州有雨", restored.history()[1]["content"])
        self.assertIn("广州有雨", restored.recall("天气")["matches"][0])

    def test_two_populated_windows_and_tool_follow_up(self):
        # 同一用户、同一数据库，两个窗口故意使用相同的客户端请求编号。
        rain, report = "模拟小雨，出门带伞", "周五 17 点前交周报"
        draft = "周报草稿：本周完成搜索联调，下周做压测。"
        tasks = [
            (
                "1",
                "查广州天气，把是否带伞记成待办",
                call("weather", {"city": "广州"}),
                "小雨",
                rain,
            ),
            (
                "2",
                "本周完成搜索联调，下周做压测。帮我写周报，查截止时间并记一条提交待办。",
                call("search", {"query": "周报"}),
                "17 点",
                report,
            ),
        ]
        for window, question, query, fact, note in tasks:
            model = Mock(
                side_effect=[
                    use(query),
                    use(call("todo_add", {"text": note}, "save")),
                    answer("已记录" if window == "1" else draft + "已记录"),
                ]
            )
            run(self.connect(window=window), question, request_id="r1", model=model)
            self.assertEqual(len(model.call_args_list[0].args[0]), 2)
            observation = model.call_args_list[1].args[0][-1]["content"]
            self.assertIn(fact, observation)

        for window, own, other in [("1", rain, report), ("2", report, rain)]:
            # 在调用工具前先问一次普通问题，直接观察本轮传给模型的历史。
            chat = Mock(return_value=answer("有小雨" if window == "1" else "下周压测"))
            run(
                self.connect(window=window),
                "刚才天气如何？" if window == "1" else "下周计划做什么？",
                request_id="r2",
                model=chat,
            )
            history = chat.call_args.args[0]
            self.assertEqual(
                [m["role"] for m in history], ["system", "user", "assistant", "user"]
            )
            prior = history[2]["content"]
            self.assertIn(own, prior)
            self.assertNotIn(other, str(history))
            if window == "1":
                self.assertIn("小雨", prior)
                self.assertNotIn("压测", str(history))
            else:
                self.assertIn("压测", prior)
                self.assertIn(draft, prior)
                self.assertNotIn("小雨", str(history))

            model = Mock(side_effect=[use(call("todo_list", {})), answer("已核对")])
            run(
                self.connect(window=window),
                "刚才记了什么？",
                request_id="r3",
                model=model,
            )
            messages = model.call_args.args[0]
            self.assertEqual(messages[:3], history[:3])
            self.assertIn(own, messages[2]["content"])
            self.assertNotIn(other, str(messages))
            self.assertEqual(draft in messages[2]["content"], window == "2")
            self.assertEqual("压测" in str(messages), window == "2")
            self.assertEqual("小雨" in str(messages), window == "1")
            self.assertEqual(json.loads(messages[-1]["content"])["items"], [own])

    def test_retry_and_conflict(self):
        seq = self.s.begin("r", "记账")["id"]
        self.assertTrue(self.s.add_todo(seq, "账单")["created"])
        self.assertFalse(self.connect().add_todo(seq, "账单")["created"])
        with self.assertRaises(ValueError):
            self.s.add_todo(seq, "不同的账单")
        with self.assertRaises(ValueError):
            self.s.begin("r", "新问题")
        seq2 = self.s.begin("r2", "记账")["id"]
        self.assertTrue(self.s.add_todo(seq2, "账单")["created"])

    def test_concurrent_delivery(self):
        def write(_):
            s = Session(self.path, "alice", "1")
            try:
                row = s.begin("r", "记账")
                return s.add_todo(row["id"], "账单")["created"]
            finally:
                s.close()

        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertEqual(sum(workers.map(write, range(8))), 1)
        self.assertEqual(self.s.todos()["items"], ["账单"])

    def test_invalid_identifiers_and_closed_request(self):
        with self.assertRaises(ValueError):
            Session(self.path, "alice", " ")
        with self.assertRaises(ValueError):
            self.s.begin("", "hi")
        row = self.s.begin("r", "原问题")
        self.s.finish(row["id"], "已完成", "")
        with self.assertRaises(ValueError):
            self.s.add_todo(row["id"], "迟到的写入")
        with self.assertRaises(ValueError):
            self.connect(user="bob").finish(row["id"], "越界回复", "")

    def test_history_is_bounded_keeps_complete_pairs_and_tool_facts(self):
        for i in range(11):
            row = self.s.begin(str(i), f"Q{i}-" + "a" * 950)
            self.s.add_todo(row["id"], str(i))
            self.s.finish(row["id"], "b" * 1100, "391")
        history = self.s.history()
        self.assertEqual([m["role"] for m in history], ["user", "assistant"] * 8)
        self.assertTrue(history[0]["content"].startswith("Q3-"))
        self.assertLessEqual(len(history[0]["content"]), 100)
        self.assertIn("391", history[-1]["content"])
        self.assertEqual(len(self.s.todos()["items"]), 10)
        self.assertTrue(self.s.todos()["has_more"])
