"""离线回放一次固定的模型决策序列。计算、写入和结果回传全部走真实代码。"""

import json
from contextlib import closing

from .runtime import run
from .session import Session


def replay_model(messages: list[dict], tools: list[dict]) -> dict:
    last = messages[-1]
    if last["role"] == "user":
        name, args = "calculator", {"expression": "17*23", "purpose": "计算数量"}
    else:
        result = json.loads(last["content"])
        if not result["ok"]:
            return {"role": "assistant", "content": result["error"]}
        if "value" in result:
            name, args = (
                "todo_add",
                {"text": "核对数量 " + result["value"], "purpose": "记录结果"},
            )
        else:
            return {"role": "assistant", "content": "已写入待办：" + result["text"]}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "demo_" + name,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        ],
    }


def demo() -> None:
    print("离线回放 · 模拟模型选择，真实执行工具和 SQLite 写入")
    question = "请计算 17×23，把结果记成待办。"
    print("用户 >", question)

    def show(event: dict) -> None:
        if event["event"] == "tool":
            print(f"第 {event['step']} 步 > {event['tool']} · {event['purpose']}")
        elif event["event"] == "final":
            print(f"第 {event['step']} 步 > 返回答案")

    with closing(Session(":memory:", "demo", "A")) as session:
        print(
            "助手 >",
            run(session, question, model=replay_model, request_id="r1", trace=show),
        )
        run(session, question, model=replay_model, request_id="r1")
        print("同一请求再次提交，待办列表 >", session.todos()["items"])
