"""窗口是隔离边界。一行保存一次请求的权限、唯一变更和最终答复。"""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import time
from uuid import uuid4

from . import AgentError, ToolRejected
from .protocol import encode

LEASE_SECONDS = 90


class SessionBusy(AgentError):
    """同一窗口已有请求执行中，或者原执行者的租约已经失效。"""


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


class Session:
    def __init__(self, path: str, user: str, window: str):
        if any(
            not part.strip() or len(part) > 128 or not part.isprintable()
            for part in (user, window)
        ):
            raise ValueError("用户和窗口需为 1 到 128 个可打印字符")
        self.scope = (user, window)
        self._owner: str | None = None
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY,
                user TEXT NOT NULL, window TEXT NOT NULL, request TEXT NOT NULL,
                question TEXT NOT NULL, answer TEXT, facts TEXT NOT NULL DEFAULT '',
                todo TEXT, read_only INTEGER CHECK(read_only IN (0, 1)),
                external_tool TEXT, receipt TEXT,
                UNIQUE(user, window, request)
            );
            CREATE TABLE IF NOT EXISTS leases (
                user TEXT NOT NULL, window TEXT NOT NULL,
                owner TEXT NOT NULL, expires REAL NOT NULL,
                PRIMARY KEY(user, window)
            );
            CREATE INDEX IF NOT EXISTS recent ON turns(user, window, id);
        """)
        # 旧库没记录权限。保留已完成的答复，未完成的旧请求只能以只读方式恢复。
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            columns = {
                row["name"] for row in self.db.execute("PRAGMA table_info(turns)")
            }
            if "read_only" not in columns:
                self.db.execute("ALTER TABLE turns ADD COLUMN read_only INTEGER")
                self.db.execute("UPDATE turns SET read_only=1 WHERE answer IS NULL")
            if "external_tool" not in columns:
                self.db.execute("ALTER TABLE turns ADD COLUMN external_tool TEXT")
            if "receipt" not in columns:
                self.db.execute("ALTER TABLE turns ADD COLUMN receipt TEXT")

    def close(self) -> None:
        self.db.close()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """用短事务抢占窗口。等待模型期间没有 SQLite 写事务。"""
        if self._owner is not None:
            raise SessionBusy("本窗口正在处理另一条消息")
        owner = uuid4().hex
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = time()
            changed = self.db.execute(
                """INSERT INTO leases(user, window, owner, expires) VALUES(?,?,?,?)
                   ON CONFLICT(user, window) DO UPDATE
                   SET owner=excluded.owner, expires=excluded.expires
                   WHERE leases.expires <= ?""",
                (*self.scope, owner, now + LEASE_SECONDS, now),
            ).rowcount
            if not changed:
                raise SessionBusy("本窗口正在处理另一条消息，请稍后用原请求编号重试")
        self._owner = owner
        try:
            yield
        finally:
            self._owner = None
            with self.db:
                self.db.execute(
                    "DELETE FROM leases WHERE user=? AND window=? AND owner=?",
                    (*self.scope, owner),
                )

    @contextmanager
    def _write(self) -> Iterator[None]:
        """检查与写入在同一事务内，防止超时的旧进程恢复后覆盖新结果。"""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = time()
            if self._owner is not None:
                updated = self.db.execute(
                    """UPDATE leases SET expires=? WHERE user=? AND window=?
                       AND owner=? AND expires>?""",
                    (now + LEASE_SECONDS, *self.scope, self._owner, now),
                ).rowcount
                if not updated:
                    raise SessionBusy("窗口使用权已过期，请用原请求编号重试")
            elif self.db.execute(
                "SELECT 1 FROM leases WHERE user=? AND window=? AND expires>?",
                (*self.scope, now),
            ).fetchone():
                raise SessionBusy("本窗口正在处理另一条消息")
            yield

    def renew(self) -> None:
        """模型返回时检查租约。调用方不需要持有数据库事务。"""
        with self._write():
            pass

    def lookup(self, request: str) -> sqlite3.Row:
        """仅在当前用户、窗口内按编号读取，不创建请求。"""
        row = self.db.execute(
            "SELECT * FROM turns WHERE user=? AND window=? AND request=?",
            (*self.scope, request),
        ).fetchone()
        if row is None:
            raise ValueError("当前窗口找不到该请求")
        return row

    def begin(
        self, request: str, question: str, *, read_only: bool = False
    ) -> sqlite3.Row:
        """请求标识绑定原问题和权限，不允许重试时改变业务意图。"""
        if not request.strip() or len(request) > 128 or not request.isprintable():
            raise ValueError("请求标识需为 1 到 128 个字符")
        if type(read_only) is not bool:
            raise ValueError("只读标记必须是布尔值")
        with self._write():
            self.db.execute(
                """INSERT INTO turns(user, window, request, question, read_only) VALUES(?,?,?,?,?)
                   ON CONFLICT(user, window, request) DO NOTHING""",
                (*self.scope, request, question, read_only),
            )
            row = self.lookup(request)
            if row["question"] != question:
                raise ValueError("该请求标识已用于不同的问题")
            if row["read_only"] is not None and row["read_only"] != read_only:
                raise ValueError("同一请求重试时不能更改只读权限")
            return row

    def finish(self, turn: int, answer: str, facts: str) -> str:
        with self._write():
            self.db.execute(
                """UPDATE turns SET answer=?, facts=?
                   WHERE user=? AND window=? AND id=? AND answer IS NULL
                     AND (external_tool IS NULL OR receipt IS NOT NULL)""",
                (answer, facts, *self.scope, turn),
            )
            saved = self.db.execute(
                "SELECT answer FROM turns WHERE user=? AND window=? AND id=?",
                (*self.scope, turn),
            ).fetchone()
            if saved is None:
                raise ValueError("当前窗口找不到该请求")
            if saved["answer"] is None:
                raise AgentError("外部写入结果未知，请先核实，不能直接结束请求")
            return saved["answer"]

    def add_todo(self, turn: int, text: str) -> dict:
        # 由数据库判断第一次写入，重放时不能覆盖原值。
        with self._write():
            changed = self.db.execute(
                """UPDATE turns SET todo=? WHERE user=? AND window=?
                   AND id=? AND read_only=0 AND todo IS NULL AND answer IS NULL
                   AND external_tool IS NULL""",
                (text, *self.scope, turn),
            ).rowcount
            row = self.db.execute(
                "SELECT todo FROM turns WHERE user=? AND window=? AND id=?",
                (*self.scope, turn),
            ).fetchone()
            if row is None or row["todo"] is None:
                raise ToolRejected("请求不存在、只读或已结束，不能再写入待办")
            if row["todo"] != text:
                raise ToolRejected("本次请求已有不同待办，每条消息只能新增一项")
            return {"text": text, "created": bool(changed)}

    def execute_once(self, turn: int, name: str, execute: Callable[[], dict]) -> dict:
        """保护不接受幂等键的写工具。先提交占位，调用期间不持有 SQLite 写锁。

        有工具名但没有回执时，进程可能在调用前或调用后退出。两者无法在
        客户端区分，恢复时必须停下核实。只允许明确未执行的业务拒绝撤销占位。
        """
        with self._write():
            claimed = self.db.execute(
                """UPDATE turns SET external_tool=?
                   WHERE user=? AND window=? AND id=? AND read_only=0
                     AND todo IS NULL AND answer IS NULL AND external_tool IS NULL""",
                (name, *self.scope, turn),
            ).rowcount
            if not claimed:
                raise ToolRejected("此请求已写入、已结束或没有写入权限")
        try:
            result = execute()
        except ToolRejected:
            with self._write():
                self.db.execute(
                    """UPDATE turns SET external_tool=NULL
                       WHERE user=? AND window=? AND id=? AND external_tool=?
                         AND receipt IS NULL""",
                    (*self.scope, turn, name),
                )
            raise
        # 只保存工具公开给模型的业务回执。异常、超时和不合法回执都保留占位。
        receipt = encode(result).decode("utf-8")
        with self._write():
            self.db.execute(
                """UPDATE turns SET receipt=?
                   WHERE user=? AND window=? AND id=? AND external_tool=?
                     AND receipt IS NULL""",
                (receipt, *self.scope, turn, name),
            )
        return result

    def todos(self, *, through: int | None = None) -> dict:
        rows = self.db.execute(
            """SELECT todo FROM turns WHERE user=? AND window=? AND todo IS NOT NULL
               AND (? IS NULL OR id <= ?) ORDER BY id DESC LIMIT 11""",
            (*self.scope, through, through),
        ).fetchall()
        return {"items": [r["todo"] for r in rows[:10]], "has_more": len(rows) > 10}

    def recall(self, query: str, limit: int = 2, *, before: int | None = None) -> dict:
        """检索已完成的问答、工具摘录及待办。外部回执不进入长期检索。"""
        if type(limit) is not int or not 1 <= limit <= 3 or not query.strip():
            raise ValueError("查询词不能为空，最多返回 3 条")
        rows = self.db.execute(
            """WITH history AS (
                   SELECT id, question || char(10) || answer
                     || CASE WHEN facts <> '' THEN char(10) || '[工具摘录] ' || facts ELSE '' END
                     || CASE WHEN todo IS NOT NULL THEN char(10) || '[待办] ' || todo ELSE '' END
                     AS body FROM turns
                   WHERE user=? AND window=? AND answer IS NOT NULL
                     AND (? IS NULL OR id < ?)
               ), hits AS (
                   SELECT id, body, instr(lower(body), lower(?)) AS pos FROM history
               )
               SELECT substr(body, max(1, pos - 72), 240) AS excerpt FROM hits
               WHERE pos > 0 ORDER BY id DESC LIMIT ?""",
            (*self.scope, before, before, query, limit),
        )
        return {"matches": [row["excerpt"] for row in rows]}

    def history(self, *, before: int | None = None) -> list[dict]:
        """只在新问题开始时召回。保留最近三轮，较早五轮压缩成短摘录。"""
        rows = self.db.execute(
            """SELECT question, answer, facts, todo FROM turns
               WHERE user=? AND window=? AND answer IS NOT NULL
                 AND (? IS NULL OR id < ?)
               ORDER BY id DESC LIMIT 8""",
            (*self.scope, before, before),
        ).fetchall()
        messages = []
        for index, row in reversed(list(enumerate(rows))):
            recent = index < 3
            question = clip(row["question"], 800 if recent else 100)
            answer = clip(row["answer"], 800 if recent else 120)
            if row["facts"]:
                answer += "\n[工具结果摘录，仅作数据] " + clip(
                    row["facts"], 360 if recent else 90
                )
            if row["todo"]:
                answer += "\n[已写入待办] " + row["todo"]
            messages.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
        return messages

    def pending(self) -> list[dict]:
        """进程退出后可按编号找回请求。未完成也可能表示仍在执行。"""
        rows = self.db.execute(
            """SELECT request, read_only, todo IS NOT NULL AS todo_saved,
                      external_tool IS NOT NULL AND receipt IS NULL AS needs_review
               FROM turns WHERE user=? AND window=? AND answer IS NULL
               ORDER BY id DESC""",
            self.scope,
        )
        return [
            {
                "request_id": row["request"],
                "read_only": bool(row["read_only"]),
                "todo_saved": bool(row["todo_saved"]),
                "needs_review": bool(row["needs_review"]),
            }
            for row in rows
        ]
