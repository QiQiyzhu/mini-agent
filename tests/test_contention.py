"""用事件和可控时钟重现竞争，不依赖固定 sleep 等待。"""

import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from mini_agent.runtime import run
from mini_agent.session import LEASE_SECONDS, Session, SessionBusy
from mini_agent.tools import registry


def answer(value):
    return {"role": "assistant", "content": value}


class ContentionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "turns.sqlite3")

    def test_one_model_call_per_inflight_request_and_no_global_lock(self):

        entered, release = Event(), Event()

        def slow(messages, tools):
            entered.set()
            if not release.wait(timeout=10):
                raise AssertionError("故障注入未正常退出")
            return answer("唯一答复")

        def first():
            with closing(Session(self.path, "alice", "A")) as s:
                return run(s, "查询", model=slow, request_id="r1")

        stop = Mock(side_effect=AssertionError("不应该调用模型"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(first)
            try:
                self.assertTrue(entered.wait(timeout=5))
                with closing(Session(self.path, "alice", "A")) as other:
                    for rid in ("r1", "r2"):
                        with self.assertRaises(SessionBusy):
                            run(other, "查询", model=stop, request_id=rid)
                for user, window in [("alice", "B"), ("bob", "A")]:
                    with closing(Session(self.path, user, window)) as other:
                        self.assertEqual(
                            run(other, "独立", model=lambda *_: answer("ok")), "ok"
                        )
            finally:
                release.set()
            self.assertEqual(task.result(timeout=5), "唯一答复")
        with closing(Session(self.path, "alice", "A")) as other:
            self.assertEqual(
                run(other, "查询", model=stop, request_id="r1"), "唯一答复"
            )
        stop.assert_not_called()

    def test_conflicting_json_is_never_used_for_a_write(self):
        with closing(Session(self.path, "alice", "A")) as s:
            tool = registry(s, s.begin("r", "记账")["id"])["todo_add"]
            with self.assertRaises(ValueError):
                tool.parse('{"text":"300","text":"3900"}')
            self.assertEqual(s.todos()["items"], [])

    @patch("mini_agent.session.time")
    def test_expired_owner_cannot_write_or_unlock_the_successor(self, clock):
        clock.return_value = 1000
        with (
            closing(Session(self.path, "a", "A")) as old,
            closing(Session(self.path, "a", "A")) as new,
            closing(Session(self.path, "a", "A")) as outsider,
            ExitStack() as stack,
        ):
            with old.exclusive():
                seq = old.begin("r", "写入")["id"]
                self.assertFalse(old.db.in_transaction)
                with self.assertRaises(SessionBusy), old.exclusive():
                    self.fail("不可重入")
                with self.assertRaises(SessionBusy):
                    outsider.add_todo(seq, "旁路写入")
                clock.return_value += LEASE_SECONDS
                with self.assertRaises(SessionBusy):
                    old.renew()
                stack.enter_context(new.exclusive())
                with self.assertRaises(SessionBusy):
                    old.add_todo(seq, "已过期")
                with self.assertRaises(SessionBusy):
                    old.finish(seq, "过期回复", "")
            with self.assertRaises(SessionBusy), outsider.exclusive():
                self.fail("不能释放新持有者的租约")
            new.add_todo(seq, "正确")
            new.finish(seq, "已写入", "")
            self.assertEqual(outsider.todos()["items"], ["正确"])

    @patch("mini_agent.session.time")
    def test_renewal_and_exception_cleanup(self, clock):
        clock.return_value = 1
        with closing(Session(self.path, "a", "A")) as s:

            def slow(messages, tools):
                self.assertFalse(s.db.in_transaction)
                clock.return_value += LEASE_SECONDS - 1
                if messages[-1]["role"] == "user":
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "one",
                                "type": "function",
                                "function": {"name": "todo_list", "arguments": "{}"},
                            }
                        ],
                    }
                return answer("完成")

            self.assertEqual(run(s, "查待办", model=slow), "完成")
            with self.assertRaises(RuntimeError):
                run(s, "错误", model=Mock(side_effect=RuntimeError()))
            self.assertEqual(run(s, "重试", model=lambda *_: answer("恢复")), "恢复")
