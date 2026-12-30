"""运行 python -m mini_agent --help 查看参数。"""

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from uuid import uuid4

from . import AgentError
from .demo import demo
from .runtime import run
from .session import Session

TRACE_FIELDS = {
    "event",
    "step",
    "ms",
    "calls",
    "context_bytes",
    "dropped_pairs",
    "tool",
    "ok",
    "attempts",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mini_agent", description="手写工具调用循环，默认连接 DeepSeek"
    )
    parser.add_argument(
        "--demo", action="store_true", help="固定回放，不联网、不写磁盘"
    )
    parser.add_argument("--user", default="local", help="本地用户标识")
    parser.add_argument("--session", default="A", help="独立窗口标识")
    parser.add_argument("--db", default="mini-agent.sqlite3", help="本地 SQLite 路径")
    parser.add_argument("-m", "--message", help="单次提问，省略时进入对话")
    parser.add_argument("--request-id", help="重试同一条消息时复用，须配合 -m")
    parser.add_argument(
        "--max-steps", type=int, default=6, help="每条问题的模型调用上限"
    )
    parser.add_argument(
        "--trace", action="store_true", help="向标准错误输出不含模型正文的执行轨迹"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="展示模型给出的简短动作说明，可能含用户输入",
    )
    parser.add_argument(
        "--max-context-bytes",
        type=int,
        default=32_768,
        help="消息与工具定义的 UTF-8 字节预算",
    )
    parser.add_argument(
        "--read-only", action="store_true", help="只允许查询类工具，仍保存对话"
    )
    args = parser.parse_args()
    if args.demo:
        demo()
        return 0
    if args.request_id is not None and args.message is None:
        parser.error("--request-id 需要配合 -m 使用")
    if not args.user.strip() or not args.session.strip():
        parser.error("用户和窗口标识不能为空")
    if args.request_id is not None and (
        not args.request_id.strip()
        or not args.request_id.isprintable()
        or len(args.request_id) > 128
    ):
        parser.error("请求编号需为 1 到 128 个可打印字符")
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        parser.error("未配置 DEEPSEEK_API_KEY。先试试 python -m mini_agent --demo")

    def log(event: dict) -> None:
        if args.trace:
            safe = {key: value for key, value in event.items() if key in TRACE_FIELDS}
            print(json.dumps(safe, ensure_ascii=False), file=sys.stderr)
        if args.explain and event.get("purpose"):
            print(f"动作说明 · {event['purpose']}", file=sys.stderr)

    with closing(Session(args.db, args.user, args.session)) as session:
        if args.message is None:
            print(f"当前窗口 {args.session}，输入 /quit 退出，/todos 查看本地待办。")
        while True:
            question = args.message if args.message is not None else input("你 > ")
            if args.message is None:
                if question.strip() == "/quit":
                    return 0
                if question.strip() == "/todos":
                    print(session.todos())
                    continue
                if not question.strip():
                    continue
            rid = args.request_id if args.request_id is not None else uuid4().hex
            try:
                print(
                    run(
                        session,
                        question,
                        request_id=rid,
                        max_steps=args.max_steps,
                        read_only=args.read_only,
                        max_context_bytes=args.max_context_bytes,
                        trace=log,
                    )
                )
            except (AgentError, ValueError, sqlite3.Error) as exc:
                reason = (
                    "数据库读写失败" if isinstance(exc, sqlite3.Error) else str(exc)
                )
                print(f"出错：{reason}（本次请求编号 {rid}）", file=sys.stderr)
                return 1
            if args.message is not None:
                return 0


def entry_point() -> int:
    # Windows 的重定向输出可能沿用旧代码页。只调整本进程的标准流。
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        return main()
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except sqlite3.Error:
        print("无法打开数据库，请检查路径和读写权限", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(entry_point())
