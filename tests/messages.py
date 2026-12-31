"""用公开协议构造模型回复。不依赖运行时，避免测试与实现一起出错。"""

import json


def call(name, args, cid="a"):
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args) if isinstance(args, dict) else args,
        },
    }


def use(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def answer(text):
    return {"role": "assistant", "content": text}
