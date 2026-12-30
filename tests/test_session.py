import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_agent.session import Session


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
