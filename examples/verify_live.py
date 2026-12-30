"""在全新临时库里验证真实模型。只输出用例名、工具顺序和判定结果。"""

import argparse
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_agent import AgentError
from mini_agent.runtime import run
from mini_agent.session import Session


def verify(db: str) -> bool:
    outcomes: list[bool] = []

    def check(
        session: Session,
        label: str,
        rid: str,
        prompt: str,
        tools: tuple[str, ...],
        answer_contains: str = "",
        todo_contains: tuple[str, ...] = (),
        *,
        replay: bool = False,
    ) -> None:
        events: list[dict] = []
        answer = run(session, prompt, request_id=rid, trace=events.append, max_steps=5)
        items = session.todos()["items"]
        actions = [e["tool"] for e in events if e["event"] == "tool" and e["ok"]]
        # 查询顺序可变，但写入必须发生在所有查询之后。
        ok = (
            Counter(actions) == Counter(tools)
            and ("todo_add" not in actions or actions[-1] == "todo_add")
            and answer_contains in answer
            and len(items) == int(bool(todo_contains))
            and all(text in items[0] for text in todo_contains)
            and (events == [{"event": "replay"}]) == replay
        )
        outcomes.append(ok)
        path = " → ".join(actions) or ("replay" if replay else "直接回答")
        requests = sum(e["event"] == "model" for e in events)
        print(
            "PASS" if ok else "FAIL", label, path, f"模型请求 {requests} 次", flush=True
        )

    task = "请算 17×23，再新增一条待办，内容是“核对数量 X”，把 X 换成计算结果。"
    with closing(Session(db, "sample", "A")) as a:
        check(
            a,
            "计算后记录",
            "r1",
            task,
            ("calculator", "todo_add"),
            todo_contains=("391",),
        )
        check(a, "原请求重放", "r1", task, (), todo_contains=("391",), replay=True)
    with closing(Session(db, "sample", "B")) as b:
        check(b, "独立窗口", "r1", "查看这个窗口的待办，不要新增。", ("todo_list",))
    with closing(Session(db, "sample", "A")) as a:
        check(
            a,
            "重新打开窗口",
            "r2",
            "刚才算出的数再加 9 是多少？请精确计算，不用保存。",
            ("calculator",),
            "400",
            ("391",),
        )
        check(
            a,
            "普通追问",
            "r3",
            "我们最开始那次乘法的结果是什么？只复述答案，不用工具。",
            (),
            "391",
            ("391",),
        )
        # 构造已被挤出最近八轮的对话，不为填充历史消耗额外模型调用。
        old = a.begin("old", "青柠批次的箱号为 BX705。")["id"]
        a.finish(old, "收到。", "")
        for i in range(9):
            turn = a.begin(f"later-{i}", f"这是第 {i + 1} 条测试消息。")["id"]
            a.finish(turn, "收到。", "")
        check(
            a,
            "远期检索",
            "r4",
            "请按“青柠批次”查之前的对话，当时说的箱号是什么？",
            ("recall",),
            "BX705",
            ("391",),
        )
    with closing(Session(db, "sample", "C")) as c:
        check(
            c,
            "两次查询后合并记录",
            "r1",
            "查示例制度的周报截止时间和广州模拟天气。把两项结果写在同一条虚构待办中，注明模拟。时间用 24 小时制。",
            ("search", "weather", "todo_add"),
            todo_contains=("17", "小雨", "模拟"),
        )
    print(f"{sum(outcomes)}/{len(outcomes)} 项符合预期")
    return all(outcomes)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="使用虚构数据实测，可能产生 DeepSeek API 费用"
    )
    parser.add_argument(
        "--live", action="store_true", required=True, help="明确启用联网测试"
    )
    parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            return 0 if verify(str(Path(tmp) / "live.sqlite3")) else 1
    except AgentError as exc:
        print("验收中止", exc)
        return 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
