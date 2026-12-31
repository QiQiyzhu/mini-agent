import io
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mini_agent.__main__ import entry_point, main
from mini_agent.demo import replay_model
from mini_agent.session import Session
from tests.messages import answer, call, use


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "chat.sqlite3"
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        network = patch("http.client.HTTPSConnection")
        self.conn = network.start()
        self.addCleanup(network.stop)
        self.response = self.conn.return_value.getresponse.return_value
        self.response.status = 200

    def cli(self, *args, dialog=()):
        out, err = io.StringIO(), io.StringIO()
        argv = ["mini_agent", "--db", str(self.db), *args]
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("sys.argv", argv),
            patch("builtins.input", side_effect=dialog),
        ):
            try:
                status = main()
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def test_demo_no_network_no_disk(self):
        status, output, _ = self.cli("--demo")
        self.assertEqual(status, 0)
        self.assertIn("391", output)
        self.assertIn("todo_add", output)
        self.assertFalse(self.db.exists())
        self.conn.assert_not_called()

    def test_chinese_survives_legacy_windows_pipe_encoding(self):
        root = Path(__file__).resolve().parents[1]
        for option, expected in [("--help", "工具调用"), ("--demo", "核对数量 391")]:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "mini_agent", option],
                cwd=root,
                env={**os.environ, "PYTHONIOENCODING": "cp932"},
                encoding="utf-8",
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(expected, result.stdout)

    def test_recovery_demo_traces_real_transitions_without_network_or_disk(self):
        code, out, err = self.cli("--demo", "recovery", "--trace")
        self.assertEqual(code, 0)
        self.assertIn("模拟断线", out)
        self.assertIn("['核对数量 391']", out)
        events = [json.loads(line) for line in err.splitlines()]
        self.assertEqual(
            [e["event"] for e in events],
            ["model", "tool", "model", "tool", "resume", "model", "final", "replay"],
        )
        self.assertEqual(
            [e["tool"] for e in events if e["event"] == "tool"],
            ["calculator", "todo_add"],
        )
        self.assertNotIn("核对数量", err)
        self.assertEqual(self.cli("--demo", "-m", "不要忽略输入")[0], 2)
        self.assertFalse(self.db.exists())
        self.conn.assert_not_called()

    def test_windows_demo_is_offline_and_comes_back_to_each_window(self):
        from examples.windows import demonstrate

        with redirect_stdout(io.StringIO()) as out:
            demonstrate(str(self.db))
        self.conn.assert_not_called()
        transcript = out.getvalue()
        self.assertIn("压测", transcript)
        self.assertIn("出门带伞", transcript)
        for win, note, excluded in [("1", "带伞", "压测"), ("2", "周报", "带伞")]:
            with closing(Session(str(self.db), "A", win)) as session:
                self.assertEqual(len(session.todos()["items"]), 1)
                self.assertIn(note, session.todos()["items"][0])
                self.assertNotIn(excluded, str(session.history()))
                self.assertEqual(len(session.history()), 6)

    def test_empty_window_is_rejected(self):
        self.assertEqual(self.cli("--session", "  ")[0], 2)
        self.conn.assert_not_called()

    def test_demo_propagates_tool_error(self):
        self.assertEqual(
            replay_model(
                [{"role": "tool", "content": '{"ok":false,"error":"失败"}'}], []
            )["content"],
            "失败",
        )

    def test_no_key_no_network(self):
        status, _, err = self.cli("-m", "你好")
        self.assertEqual(status, 2)
        self.assertIn("DEEPSEEK_API_KEY", err)
        self.conn.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_require_message_for_explicit_id(self):
        self.assertEqual(self.cli("--request-id", "r")[0], 2)
        self.conn.assert_not_called()

    def test_same_message_id_is_replayed_without_network(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.read.return_value = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"OK"}}]}'
        args = ("--request-id", "r1", "--trace", "-m", "hi")
        self.assertIn("OK", self.cli(*args)[1])
        self.assertIn("replay", self.cli(*args)[2])
        self.conn.assert_called_once()

    def test_real_adapter_pairs_calls_and_withdraws_writes_after_success(self):
        # 仅替换 HTTPS 连接，实际走参数解析、消息序列化、分发和落库。
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        replies = [
            use(
                call(
                    "calculator", {"expression": "17*23", "purpose": "计算数量"}, "math"
                )
            ),
            use(call("todo_add", {"text": "核对数量 391"}, "save")),
            answer("已记录"),
        ]
        self.response.read.side_effect = [
            json.dumps(
                {
                    "choices": [
                        {
                            "message": msg,
                            "finish_reason": "tool_calls"
                            if "tool_calls" in msg
                            else "stop",
                        }
                    ]
                }
            ).encode()
            for msg in replies
        ]
        status, out, err = self.cli(
            "--trace", "--request-id", "a", "-m", "计算 17×23 并记下结果"
        )
        self.assertEqual((status, out.strip()), (0, "已记录"))
        first, second, last = [
            json.loads(request.kwargs["body"])
            for request in self.conn.return_value.request.call_args_list
        ]
        for payload in (first, second):
            self.assertIn("todo_add", [t["function"]["name"] for t in payload["tools"]])
            self.assertEqual(payload["tool_choice"], "auto")
        self.assertNotIn("todo_add", [t["function"]["name"] for t in last["tools"]])
        self.assertEqual(last["messages"][:-2], second["messages"])
        self.assertEqual(second["messages"][:-2], first["messages"])
        for payload, ident, result in (
            (second, "math", {"ok": True, "value": "391"}),
            (last, "save", {"ok": True, "created": True, "text": "核对数量 391"}),
        ):
            request, response = payload["messages"][-2:]
            self.assertEqual(request["tool_calls"][0]["id"], ident)
            self.assertEqual(response["tool_call_id"], ident)
            self.assertEqual(json.loads(response["content"]), result)
        for token in ("17*23", "计算数量", "391", "unit-test-only"):
            self.assertNotIn(token, err)
        with closing(Session(str(self.db), "local", "A")) as session:
            self.assertEqual(session.todos()["items"], ["核对数量 391"])
        del os.environ["DEEPSEEK_API_KEY"]
        self.assertEqual(self.cli("--retry", "a")[:2], (0, out))
        self.assertEqual(self.conn.call_count, 3)

    def test_retry_completed_is_offline_and_scoped(self):
        with closing(Session(str(self.db), "local", "A")) as session:
            turn = session.begin("a", "问题", read_only=True)["id"]
            session.finish(turn, "原答案", "")
        code, out, err = self.cli("--trace", "--retry", "a")
        self.assertEqual(code, 0)
        self.assertIn("原答案", out)
        self.assertIn("replay", err)
        for extra in [
            ("--user", "other"),
            ("--session", "B"),
            ("-m", "替换"),
            ("--demo",),
            ("--read-only",),
        ]:
            code, out, _ = self.cli("--retry", "a", *extra)
            self.assertEqual(code, 2)
            self.assertNotIn("原答案", out)
        self.conn.assert_not_called()

    def test_retry_pending_uses_saved_question_and_permissions(self):
        with closing(Session(str(self.db), "local", "A")) as session:
            session.begin("p", "只起草", read_only=True)
        self.assertEqual(self.cli("--retry", "p")[0], 1)
        self.conn.assert_not_called()
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.read.return_value = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"OK"}}]}'
        self.assertEqual(self.cli("--retry", "p")[0], 0)
        sent = json.loads(self.conn.return_value.request.call_args.kwargs["body"])
        self.assertEqual(sent["messages"][-1]["content"], "只起草")
        self.assertNotIn("todo_add", [t["function"]["name"] for t in sent["tools"]])

    def test_pending_is_offline_scoped_and_omits_content(self):
        with closing(Session(str(self.db), "local", "A")) as session:
            old = session.begin("old", "已完成")["id"]
            session.finish(old, "旧答案", "")
            session.begin("只读", "问题正文", read_only=True)
            saved = session.begin("new", "新问题")["id"]
            session.add_todo(saved, "待办正文")
        for user, window in [("local", "B"), ("another", "A")]:
            with closing(Session(str(self.db), user, window)) as other:
                other.begin("elsewhere", "别处的问题")
        code, out, err = self.cli("--pending", "--trace", "--explain")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out),
            [
                {
                    "request_id": "new",
                    "read_only": False,
                    "todo_saved": True,
                    "needs_review": False,
                },
                {
                    "request_id": "只读",
                    "read_only": True,
                    "todo_saved": False,
                    "needs_review": False,
                },
            ],
        )
        self.assertEqual(json.loads(self.cli("--session", "empty", "--pending")[1]), [])
        self.conn.assert_not_called()

    def test_pending_refuses_conflicting_modes_and_missing_file(self):
        for extra in [
            ("--retry", "r"),
            ("--demo",),
            ("--request-id", "r"),
            ("-m", "篡改"),
            ("--read-only",),
        ]:
            with self.subTest(extra=extra):
                code, _, err = self.cli("--pending", *extra)
                self.assertEqual(code, 2)
                self.assertIn("--pending", err)
        self.assertIn("--db", self.cli("--pending")[2])
        self.assertIn("--db", self.cli("--retry", "r")[2])
        self.assertFalse(self.db.exists())
        self.conn.assert_not_called()

    def test_recover_generated_id_after_failure_and_then_replay(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.status = 503
        self.assertEqual(self.cli("-m", "帮我计算")[0], 1)
        del os.environ["DEEPSEEK_API_KEY"]
        [item] = json.loads(self.cli("--pending")[1])
        rid = item["request_id"]
        self.assertRegex(rid, r"^[0-9a-f]{32}$")
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.status = 200
        self.response.read.return_value = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"391"}}]}'
        self.assertEqual(self.cli("--retry", rid)[:2], (0, "391\n"))
        del os.environ["DEEPSEEK_API_KEY"]
        self.assertEqual(json.loads(self.cli("--pending")[1]), [])
        self.assertEqual(self.cli("--retry", rid)[:2], (0, "391\n"))
        self.assertEqual(self.conn.call_count, 2)

    def test_short_interactive_session_reopened(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.read.return_value = b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"Hello."}}]}'
        self.assertEqual(self.cli(dialog=("  ", "Hi", "/todos", "/quit"))[0], 0)
        self.assertEqual(self.cli(dialog=("Again", "/quit"))[0], 0)
        messages = json.loads(self.conn.return_value.request.call_args.kwargs["body"])[
            "messages"
        ]
        self.assertEqual(
            [m["content"] for m in messages[1:]], ["Hi", "Hello.", "Again"]
        )

    def test_provider_failure_shows_retry_id_only(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        self.response.status = 429
        code, _, err = self.cli("--request-id", "abc", "-m", "hi")
        self.assertEqual(code, 1)
        self.assertIn("abc", err)
        self.assertIn("429", err)
        self.assertNotIn("unit-test-only", err)

    def test_trace_omits_untrusted_text_by_default(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        call = {
            "id": "private-id",
            "type": "function",
            "function": {
                "name": "search",
                "arguments": json.dumps(
                    {"query": "private-query", "purpose": "private-purpose"}
                ),
            },
        }
        for explain in (False, True):
            self.response.read.side_effect = [
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {"role": "assistant", "tool_calls": [call]},
                            }
                        ]
                    }
                ).encode(),
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "private-answer",
                                },
                            }
                        ]
                    }
                ).encode(),
            ]
            extra = ("--explain",) if explain else ()
            status, out, err = self.cli("--trace", "-m", "private-input", *extra)
            self.assertEqual(status, 0, err)
            self.assertIn("private-answer", out)
            self.assertEqual("private-purpose" in err, explain)
            for token in (
                "private-input",
                "private-query",
                "private-answer",
                "private-id",
                "unit-test-only",
            ):
                self.assertNotIn(token, err)
            if not explain:
                events = [json.loads(line) for line in err.splitlines()]
                self.assertEqual(
                    [e["event"] for e in events], ["model", "tool", "model", "final"]
                )

    def test_malformed_request_id_never_reaches_stderr_or_network(self):
        code, _, err = self.cli("--request-id", "bad\x1bid", "-m", "q")
        self.assertEqual(code, 2)
        self.assertNotIn("\x1b", err)
        self.conn.assert_not_called()

    def test_entry_point_handles_interruption_and_masks_database_errors(self):
        for failure, status in (
            (EOFError(), 0),
            (KeyboardInterrupt(), 130),
            (ValueError("参数不合法"), 2),
            (sqlite3.Error("private-path"), 1),
        ):
            with (
                self.subTest(failure=failure),
                patch("mini_agent.__main__.main", side_effect=failure),
                patch("sys.stdin", io.StringIO()),
                redirect_stderr(io.StringIO()) as err,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(entry_point(), status)
                self.assertNotIn("private-path", err.getvalue())

    def test_invalid_steps_or_budget_stop_before_network(self):
        os.environ["DEEPSEEK_API_KEY"] = "unit-test-only"
        for flag in ("--max-steps", "--max-context-bytes"):
            code, _, err = self.cli(flag, "0", "-m", "hello")
            self.assertEqual(code, 1)
            self.assertIn("出错", err)
        self.conn.assert_not_called()
