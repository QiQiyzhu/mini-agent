"""模型和工具的边界校验。只接受能配对、可安全编码的协议字段。"""

import json
import re
from typing import Any, NoReturn, TypeGuard

from . import AgentError


def encode(data: object) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj: dict = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError("JSON 字段名重复")
        obj[name] = value
    return obj


def _reject_constant(value: str) -> NoReturn:
    raise ValueError("JSON 不支持此数值")


def decode(raw: str | bytes) -> Any:
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject_constant)


def valid_text(value: object) -> TypeGuard[str]:
    if not isinstance(value, str):
        return False
    # 允许换行和缩进，拒绝终端转义符、孤立代理项和双向文本控制字符。
    return not re.search(
        r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069]", value
    )


def parse_message(raw: dict) -> dict:
    """只保留公开回答和工具协议字段。每个调用都要有可关联的唯一 ID。"""
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise AgentError("期望模型返回 assistant 消息")
    text = raw.get("content")
    if text is not None and (not valid_text(text) or len(text) > 6000):
        raise AgentError("模型正文格式或长度异常")
    calls = raw.get("tool_calls")
    if calls is None or calls == []:
        if not text or not text.strip():
            raise AgentError("模型没有给出回答或工具调用")
        return {"role": "assistant", "content": text.strip()}

    if not isinstance(calls, list) or len(calls) > 4:
        raise AgentError("每轮模型输出最多包含四次工具调用")
    seen = set()
    normalized = []
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise AgentError("不支持的工具调用类型")
        cid, function = call.get("id"), call.get("function")
        if (
            not isinstance(cid, str)
            or not cid.strip()
            or not cid.isprintable()
            or len(cid) > 128
            or cid in seen
        ):
            raise AgentError("工具调用 ID 为空、重复或过长")
        seen.add(cid)
        if not isinstance(function, dict):
            raise AgentError("工具调用缺少 function")
        name, args = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise AgentError("工具名无效")
        if not valid_text(args) or len(args) > 1500:
            raise AgentError("工具参数应是长度受限的 JSON 字符串")
        normalized.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return {"role": "assistant", "content": text, "tool_calls": normalized}
