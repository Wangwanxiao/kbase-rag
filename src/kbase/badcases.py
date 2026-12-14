"""Badcase 库：用户明确点「仍不满意」的问答落一条记录，供后续修语料/改提示词/补评测。

为什么不自动记录每一次反馈：反馈只是改写指令，多数时候用户看完新版就满意了；
真正值得进库的是"改完仍不行"的样本，这个判断只有用户能做出，所以记录动作必须显式。

存 SQLite 而不是 JSONL：列表页要按场景/状态过滤、要能改状态，追加式文件做这些
都得整文件重写；现成的 registry.db 已经验证过这套用法（参数化 SQL、WAL、卷持久化）。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS badcases (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    scenario   TEXT NOT NULL,
    dept       TEXT NOT NULL DEFAULT '',
    task       TEXT NOT NULL DEFAULT 'kb_qa',
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL DEFAULT '',
    feedback   TEXT NOT NULL DEFAULT '',
    hits       TEXT NOT NULL DEFAULT '[]',
    status     TEXT NOT NULL DEFAULT 'open'
);

CREATE INDEX IF NOT EXISTS idx_badcases_scenario ON badcases(scenario, status, id DESC);
"""

STATUSES = ("open", "fixed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BadcaseStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else settings.state_dir / "badcases.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def add(self, *, scenario: str, dept: str, task: str, question: str,
            answer: str, feedback: str, hits: list[dict]) -> dict:
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO badcases (created_at, scenario, dept, task, question, answer, feedback, hits)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (_now(), scenario, dept, task, question, answer, feedback,
                 json.dumps(hits, ensure_ascii=False)),
            )
            row = conn.execute("SELECT * FROM badcases WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._row(row)

    def list(self, *, scenario: str | None = None, status: str | None = None,
             limit: int = 100) -> list[dict]:
        clauses: list[str] = []
        params: list[object] = []
        if scenario:
            clauses.append("scenario = ?")
            params.append(scenario)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM badcases {where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return [self._row(row) for row in rows]

    def set_status(self, case_id: int, status: str) -> bool:
        with self._conn() as conn:
            cursor = conn.execute("UPDATE badcases SET status = ? WHERE id = ?", (status, case_id))
        return cursor.rowcount > 0

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        data = dict(row)
        try:
            data["hits"] = json.loads(data.get("hits") or "[]")
        except json.JSONDecodeError:
            data["hits"] = []
        return data
