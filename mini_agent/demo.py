"""固定的模型决策序列。只模拟模型和断线，工具、事务和重放都走实际运行时。"""

import json
from contextlib import closing

from . import AgentError
from .runtime import Trace, run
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


class DemoDisconnect(AgentError):
    """只在演示中模拟写入成功后，下一次模型请求失败。"""


def interrupted_model(messages: list[dict], tools: list[dict]) -> dict:
    if messages[-1].get("tool_call_id") == "demo_todo_add":
        raise DemoDisconnect("写入已提交，下一次模型请求中断")
    return replay_model(messages, tools)


def confirm_model(messages: list[dict], tools: list[dict]) -> dict:
    if any(t["function"]["name"] == "todo_add" for t in tools):
        raise RuntimeError("恢复时仍可写入")
    if "核对数量 391" not in messages[-1]["content"]:
        raise RuntimeError("恢复时未传回已保存的内容")
    return {"role": "assistant", "content": "已确认上次保存的待办，核对数量 391"}


def demo(*, recovery: bool = False, trace: Trace = lambda event: None) -> None:
    print("离线回放 · 模拟模型选择，真实执行工具和 SQLite 写入")
    question = "请计算 17×23，把结果记成待办。"
    print("用户 >", question)

    def show(event: dict) -> None:
        trace(event)
        if event["event"] == "tool":
            print(f"第 {event['step']} 步 > {event['tool']} · {event['purpose']}")
        elif event["event"] == "final":
            print(f"第 {event['step']} 步 > 返回答案")
        elif event["event"] == "resume":
            print("resume > 用已保存的待办补答，写工具已收回")
        elif event["event"] == "replay" and recovery:
            print("replay > 读回已有答案，模型调用 0 次")

    with closing(Session(":memory:", "demo", "A")) as session:
        model = replay_model
        if recovery:
            try:
                run(
                    session,
                    question,
                    model=interrupted_model,
                    request_id="r1",
                    trace=show,
                )
            except DemoDisconnect as exc:
                print("模拟断线 >", exc)
                print("未完成请求 >", json.dumps(session.pending(), ensure_ascii=False))
                model = confirm_model
        answer = run(session, question, model=model, request_id="r1", trace=show)
        print("助手 >", answer)
        run(session, question, model=model, request_id="r1", trace=show)
        print("同一请求再次提交，待办列表 >", session.todos()["items"])
