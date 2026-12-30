import io
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mini_agent.__main__ import entry_point, main
from mini_agent.demo import replay_model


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
