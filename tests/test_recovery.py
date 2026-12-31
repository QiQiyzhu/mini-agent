"""重试既要复用业务键，也要限制原请求的权限与可见历史。"""

import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mini_agent import AgentError, ToolRejected
from mini_agent.runtime import run
from mini_agent.session import Session
from mini_agent.tools import Tool
from tests.messages import answer, call, use


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "retry.db")
        self.s = self.connect()

    def connect(self):
        session = Session(self.db, "u", "A")
        self.addCleanup(session.close)
        return session

    def test_read_only_retry_cannot_gain_write_permission(self):
        model = Mock(side_effect=AgentError("断线"))
        with self.assertRaises(AgentError):
            run(self.s, "起草", request_id="a", read_only=True, model=model)
        restored = self.connect()
        with self.assertRaisesRegex(ValueError, "只读"):
            run(restored, "起草", request_id="a", model=model)
        model.assert_called_once()
        with self.assertRaises(ToolRejected):
            restored.add_todo(restored.lookup("a")["id"], "越权")
        self.assertEqual(restored.todos()["items"], [])
        with self.assertRaises(ValueError):
            restored.begin("b", "x", read_only=1)

    def test_recovery_excludes_later_turns_from_all_three_memory_paths(self):
        old = self.s.begin("first", "订单编号")["id"]
        self.s.add_todo(old, "核对 17")
        self.s.finish(old, "编号 17", "")
        self.s.begin("retry", "刚才的编号是什么")
        later = self.s.begin("late", "订单编号更新")["id"]
        self.s.add_todo(later, "核对 999")
        self.s.finish(later, "编号 999", "")
        model = Mock(
            side_effect=[
                use(call("recall", {"query": "编号"}, "r"), call("todo_list", {}, "t")),
                answer("17"),
            ]
        )
        run(self.connect(), "刚才的编号是什么", request_id="retry", model=model)
        messages = model.call_args.args[0]
        self.assertNotIn("999", str(messages))
        self.assertIn("编号 17", messages[2]["content"])
        self.assertIn("编号 17", str(json.loads(messages[-2]["content"])["matches"]))
        self.assertEqual(json.loads(messages[-1]["content"])["items"], ["核对 17"])
        self.assertEqual(self.s.todos()["items"], ["核对 999", "核对 17"])

    def test_committed_todo_recovery_removes_write_and_keeps_original(self):
        turn = self.s.begin("r", "记待办")["id"]
        self.s.add_todo(turn, "核对 391")
        events = []
        model = Mock(
            side_effect=[
                use(call("todo_add", {"text": "不同内容"})),
                answer("已写入 391"),
            ]
        )
        run(self.connect(), "记待办", request_id="r", model=model, trace=events.append)
        messages, schemas = model.call_args_list[0].args
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("核对 391", messages[-1]["content"])
        self.assertNotIn("todo_add", [s["function"]["name"] for s in schemas])
        self.assertEqual(events[0], {"event": "resume"})
        self.assertEqual(events[2]["attempts"], 0)
        self.assertEqual(self.s.todos()["items"], ["核对 391"])

    def test_open_legacy_database_and_preserve_old_answer(self):
        db = str(Path(self.db).with_name("old.db"))
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY, user TEXT, window TEXT, request TEXT,
                question TEXT, answer TEXT, facts TEXT DEFAULT '', todo TEXT,
                UNIQUE(user, window, request)
            );
            INSERT INTO turns VALUES(1,'u','A','1','旧问题','旧答案','','旧待办');
            INSERT INTO turns VALUES(2,'u','A','2','未完成',NULL,'',NULL);
        """)
        conn.close()
        session = Session(db, "u", "A")
        self.addCleanup(session.close)
        self.assertEqual(run(session, "旧问题", request_id="1", model=Mock()), "旧答案")
        self.assertTrue(session.lookup("2")["read_only"])
        with self.assertRaisesRegex(ValueError, "只读"):
            session.begin("2", "未完成")
        self.assertEqual(session.todos()["items"], ["旧待办"])

    def test_process_exits_after_commit_before_answer(self):
        # os._exit 跳过 finally。只在测试子进程里模拟真正的进程中断。
        script = """
import os, sys
from mini_agent.demo import replay_model
from mini_agent.runtime import run
from mini_agent.session import Session

def crash(event):
    if event.get("tool") == "todo_add" and event["ok"]:
        os._exit(23)

run(Session(sys.argv[1], "u", "A"), "calculate", request_id="r",
    model=replay_model, trace=crash)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c", script, self.db],
            cwd=Path(__file__).resolve().parents[1],
            timeout=15,
        )
        self.assertEqual(result.returncode, 23)
        self.assertIsNone(self.s.lookup("r")["answer"])
        self.assertEqual(
            self.s.pending(),
            [
                {
                    "request_id": "r",
                    "read_only": False,
                    "todo_saved": True,
                    "needs_review": False,
                }
            ],
        )
        model = Mock(return_value=answer("391"))
        with self.assertRaisesRegex(AgentError, "正在处理"):
            run(self.s, "calculate", request_id="r", model=model)
        expiry = self.s.db.execute("SELECT expires FROM leases").fetchone()[0]
        with patch("mini_agent.session.time", return_value=expiry + 1):
            for _ in range(2):
                self.assertEqual(
                    run(self.s, "calculate", request_id="r", model=model), "391"
                )
        model.assert_called_once()
        self.assertEqual(self.s.todos()["items"], ["核对数量 391"])
        self.assertEqual(self.s.pending(), [])

    @patch("mini_agent.runtime.registry")
    def test_unknown_outcomes_do_not_leak_or_allow_second_write(self, registry):
        for index, value in enumerate(
            [ValueError("private"), {"ok": False}, {"x": float("nan")}, None]
        ):
            handler = Mock(side_effect=[value])
            registry.return_value = {"pay": Tool("pay", "模拟", (), handler)}
            model = Mock(return_value=use(call("pay", {})))
            events = []
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(AgentError, "先核实"),
            ):
                run(
                    self.s,
                    "模拟",
                    request_id=str(index),
                    model=model,
                    trace=events.append,
                )
            model.assert_called_once()
            handler.assert_called_once()
            self.assertNotIn("private", str(events))

    def test_retry_policy_typo_fails_at_registration(self):
        with self.assertRaisesRegex(ValueError, "策略"):
            Tool("new", "示例", (), dict, "read-only")
