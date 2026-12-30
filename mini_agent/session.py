"""窗口是隔离边界。一行保存一条用户请求和它至多一次的待办写入。"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from time import time
from uuid import uuid4

from . import AgentError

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
                todo TEXT,
                UNIQUE(user, window, request)
            );
            CREATE TABLE IF NOT EXISTS leases (
                user TEXT NOT NULL, window TEXT NOT NULL,
                owner TEXT NOT NULL, expires REAL NOT NULL,
                PRIMARY KEY(user, window)
            );
            CREATE INDEX IF NOT EXISTS recent ON turns(user, window, id);
        """)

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

    def begin(self, request: str, question: str) -> sqlite3.Row:
        """重复提交同一个请求时，读回旧结果。禁止用同一个键改写问题。"""
        if not request.strip() or len(request) > 128 or not request.isprintable():
            raise ValueError("请求标识需为 1 到 128 个字符")
        with self._write():
            self.db.execute(
                """INSERT INTO turns(user, window, request, question) VALUES(?,?,?,?)
                   ON CONFLICT(user, window, request) DO NOTHING""",
                (*self.scope, request, question),
            )
            row = self.db.execute(
                "SELECT * FROM turns WHERE user=? AND window=? AND request=?",
                (*self.scope, request),
            ).fetchone()
            if row["question"] != question:
                raise ValueError("该请求标识已用于不同的问题")
            return row

    def finish(self, turn: int, answer: str, facts: str) -> str:
        with self._write():
            self.db.execute(
                """UPDATE turns SET answer=?, facts=?
                   WHERE user=? AND window=? AND id=? AND answer IS NULL""",
                (answer, facts, *self.scope, turn),
            )
            saved = self.db.execute(
                "SELECT answer FROM turns WHERE user=? AND window=? AND id=?",
                (*self.scope, turn),
            ).fetchone()
            if saved is None:
                raise ValueError("当前窗口找不到该请求")
            return saved["answer"]

    def add_todo(self, turn: int, text: str) -> dict:
        # 由数据库判断第一次写入，重放时不能覆盖原值。
        with self._write():
            changed = self.db.execute(
                """UPDATE turns SET todo=? WHERE user=? AND window=?
                   AND id=? AND todo IS NULL AND answer IS NULL""",
                (text, *self.scope, turn),
            ).rowcount
            row = self.db.execute(
                "SELECT todo FROM turns WHERE user=? AND window=? AND id=?",
                (*self.scope, turn),
            ).fetchone()
            if row is None or row["todo"] is None:
                raise ValueError("请求不存在或已结束，不能再写入待办")
            if row["todo"] != text:
                raise ValueError("本次请求已有不同待办，每条消息只能新增一项")
            return {"text": text, "created": bool(changed)}

    def todos(self) -> dict:
        rows = self.db.execute(
            """SELECT todo FROM turns WHERE user=? AND window=? AND todo IS NOT NULL
               ORDER BY id DESC LIMIT 11""",
            self.scope,
        ).fetchall()
        return {"items": [r["todo"] for r in rows[:10]], "has_more": len(rows) > 10}

    def recall(self, query: str, limit: int = 2) -> dict:
        """按字面关键词找旧对话。只返回命中位置附近的短文本。"""
        if type(limit) is not int or not 1 <= limit <= 3 or not query.strip():
            raise ValueError("查询词不能为空，最多返回 3 条")
        rows = self.db.execute(
            """WITH history AS (
                   SELECT id, question || char(10) || answer AS body FROM turns
                   WHERE user=? AND window=? AND answer IS NOT NULL
               ), hits AS (
                   SELECT id, body, instr(lower(body), lower(?)) AS pos FROM history
               )
               SELECT substr(body, max(1, pos - 72), 240) AS excerpt FROM hits
               WHERE pos > 0 ORDER BY id DESC LIMIT ?""",
            (*self.scope, query, limit),
        )
        return {"matches": [row["excerpt"] for row in rows]}

    def history(self) -> list[dict]:
        """只在新问题开始时召回。保留最近三轮，较早五轮压缩成短摘录。"""
        rows = self.db.execute(
            """SELECT question, answer, facts, todo FROM turns
               WHERE user=? AND window=? AND answer IS NOT NULL
               ORDER BY id DESC LIMIT 8""",
            self.scope,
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
