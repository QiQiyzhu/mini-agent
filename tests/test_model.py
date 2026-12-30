import json
import os
import unittest
from unittest.mock import Mock, patch

from mini_agent import AgentError
from mini_agent.model import deepseek


class AdapterTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    @patch("http.client.HTTPSConnection")
    def test_missing_key_does_not_connect(self, connection):
        with self.assertRaisesRegex(AgentError, "DEEPSEEK_API_KEY"):
            deepseek([], [])
        connection.assert_not_called()

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-only"})
    @patch("http.client.HTTPSConnection")
    def test_request_and_response(self, connection):
        message = {"role": "assistant", "content": "你好"}
        reply = {"choices": [{"finish_reason": "stop", "message": message}]}
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(reply).encode()
        tools = [{"type": "function"}]
        self.assertEqual(deepseek([], tools), message)
        conn = connection.return_value
        connection.assert_called_once_with("api.deepseek.com", timeout=35)
        args, kwargs = conn.request.call_args
        self.assertEqual(args, ("POST", "/chat/completions"))
        data = json.loads(kwargs["body"])
        self.assertEqual(data["tools"], tools)
        self.assertNotIn("unit-test-only", str(data))
        self.assertEqual(data["tool_choice"], "auto")
        self.assertEqual(data["thinking"], {"type": "disabled"})
        conn.close.assert_called_once()

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-only"})
    @patch("http.client.HTTPSConnection")
    def test_http_errors_and_truncated_output(self, connection):
        for status, body in [
            (401, b"private text"),
            (429, b"private text"),
            (302, b"private text"),
            (200, b"not JSON"),
            (200, b'{"choices":[]}'),
            (200, b'{"choices":[],"choices":[]}'),
            (200, b" " * 1_000_001),
            (
                200,
                b'{"choices":[{"finish_reason":"stop","message":{"tool_calls":[{}]}}]}',
            ),
            (
                200,
                b'{"choices":[{"finish_reason":"tool_calls","message":{"content":"ok"}}]}',
            ),
            (200, b'{"choices":[{"finish_reason":"length"}]}'),
        ]:
            with self.subTest(status=status, body=body):
                resp = Mock(status=status)
                resp.read.return_value = body
                connection.return_value.getresponse.return_value = resp
                with self.assertRaises(AgentError) as cm:
                    deepseek([], [])
                self.assertNotIn("private text", str(cm.exception))
                self.assertNotIn("unit-test-only", str(cm.exception))

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-only"})
    @patch("http.client.HTTPSConnection")
    def test_connection_timeout(self, connection):
        connection.return_value.request.side_effect = TimeoutError("not public")
        with self.assertRaisesRegex(AgentError, "超时"):
            deepseek([], [])
        connection.return_value.close.assert_called_once()
