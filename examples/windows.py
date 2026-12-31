"""用两段交错对话复现窗口隔离。模型决策固定，工具、存储和上下文走实际运行时。"""

import json
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_agent.runtime import run
from mini_agent.session import Session


def action(name: str, **args: str) -> dict:
    """构造一条模型提议，不直接调用工具。"""
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "type": "function",
                "id": "call_" + name,
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        ],
    }


def demonstrate(db: str) -> None:
    def ask(window: str, rid: str, question: str, *replies: dict | str) -> None:
        script = iter(replies)
        events: list[dict] = []

        def model(messages: list[dict], tools: list[dict]) -> dict:
            # 观察真实回填，任何一次工具失败都不能继续输出预设的成功回答。
            last = messages[-1]
            if last["role"] == "tool":
                result = json.loads(last["content"])
                if not result["ok"]:
                    raise RuntimeError(result["error"])
                if "items" in result:
                    return {
                        "role": "assistant",
                        "content": "当前待办：" + "、".join(result["items"]),
                    }
            reply = next(script)
            return (
                {"role": "assistant", "content": reply}
                if isinstance(reply, str)
                else reply
            )

        # 每次提问都重开连接，排除在进程里的共享变量帮忙记住对话。
        with closing(Session(db, "A", window)) as session:
            answer = run(
                session, question, request_id=rid, model=model, trace=events.append
            )
        path = " → ".join(e["tool"] for e in events if e["event"] == "tool")
        print(f"窗口 {window} · {rid} > {question}")
        print(f"  {path or '直接答复'} > {answer}")

    print("离线演示 · 同一用户 A，两个窗口复用相同请求编号")
    ask(
        "1",
        "r1",
        "查广州天气，帮我记一条出门提醒。",
        action("weather", city="广州"),
        action("todo_add", text="出门带伞"),
        "广州模拟天气为小雨，已记下带伞提醒。",
    )
    ask(
        "2",
        "r1",
        "本周完成搜索联调，下周做压测。帮我写周报，查截止时间并记一条提交待办。",
        action("search", query="周报"),
        action("todo_add", text="周五 17 点前提交周报"),
        "周报草稿：本周完成搜索联调，下周计划做压测。已按示例制度登记周五 17 点前提交。",
    )
    ask("1", "r2", "刚才的模拟天气怎样？", "广州有小雨。")
    ask("2", "r2", "下周计划做什么？", "下周做压测。")
    for window in ("1", "2"):
        ask(window, "r3", "再查一下这个窗口的待办。", action("todo_list"))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with TemporaryDirectory() as temp:
        demonstrate(str(Path(temp) / "demo.db"))
