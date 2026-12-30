"""模型接口。只发送本轮所需的消息和工具定义，不读取会话数据库。"""

import http.client
import os

from . import AgentError
from .protocol import decode, encode


def deepseek(messages: list[dict], tools: list[dict]) -> dict:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise AgentError(
            "尚未配置 DEEPSEEK_API_KEY。可先运行 python -m mini_agent --demo"
        )
    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "thinking": {"type": "disabled"},
        "max_tokens": 800,
        "stream": False,
    }
    # 固定 HTTPS 目标，不跟随重定向，不把认证头带到第三方地址。
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=35)
    try:
        conn.request(
            "POST",
            "/chat/completions",
            body=encode(payload),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise AgentError(
                f"模型接口返回 HTTP {response.status}，请检查凭据、额度或服务状态"
            )
        raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise AgentError("模型接口返回过大")
        choice = decode(raw)["choices"][0]
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise AgentError("模型输出被截断或中止，未执行不完整的工具调用")
        message = choice["message"]
        if (choice["finish_reason"] == "tool_calls") != bool(message.get("tool_calls")):
            raise AgentError("模型停止原因和工具调用不一致")
        return message
    except (OSError, http.client.HTTPException):
        raise AgentError("模型连接失败或超时，请稍后使用相同请求编号重试") from None
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
    ):
        raise AgentError("模型接口返回格式异常") from None
    finally:
        conn.close()
