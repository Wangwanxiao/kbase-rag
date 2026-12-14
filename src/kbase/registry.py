"""文档注册表：文档与版本的元数据落在 SQLite 里。

为什么必须有这一层：Milvus 只能回答"我有哪些向量"，回答不了"这份文档是第几版、
谁什么时候传的、解析成功没有、是不是已删除"。文档全流程的状态放在关系库，
向量库只负责检索 —— 两边职责分开，删除/回滚/审计才有据可查。

表结构刻意保持小而稳：
  documents         一份文档一行，指向当前版本
  document_versions 每次上传/更新一行，保留历史文件名与哈希

上传目录和 registry.db 都在 state_dir 下，容器里用卷挂出来（见 docker-compose.yml）。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import settings
from .loaders import BINARY_SUFFIXES, iter_doc_files, load_meta_index, parse_front_matter

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    doc_type        TEXT NOT NULL DEFAULT 'manual',
    scenario        TEXT NOT NULL DEFAULT 'ecom',
    dept_scope      TEXT NOT NULL DEFAULT '[]',
    status          TEXT NOT NULL DEFAULT 'active',
    current_version INTEGER,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    deleted_at      TEXT
);

CREATE TABLE IF NOT EXISTS document_versions (
    doc_id      TEXT NOT NULL,
    version     INTEGER NOT NULL,
    filename    TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    sha256      TEXT NOT NULL DEFAULT '',
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (doc_id, version)
);

CREATE INDEX IF NOT EXISTS idx_documents_scenario ON documents(scenario, status);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


class Registry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else settings.state_dir / "registry.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ── 读 ────────────────────────────────────────────────────
    def get(self, doc_id: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return self._doc_row(row) if row else None

    def has_sha(self, doc_id: str, sha256: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM document_versions WHERE doc_id = ? AND sha256 = ? LIMIT 1",
                (doc_id, sha256),
            ).fetchone()
        return row is not None

    def next_version(self, doc_id: str) -> int:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM document_versions WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return int(row["v"])

    def list_documents(self, scenario: str, *, include_deleted: bool = False) -> list[dict]:
        where = "d.scenario = ?" + ("" if include_deleted else " AND d.status = 'active'")
        with self._conn() as conn:
            rows = conn.execute(
                f"""SELECT d.*, v.filename, v.size_bytes, v.chunk_count,
                           v.status AS version_status, v.created_at AS version_created_at
                    FROM documents d
                    LEFT JOIN document_versions v
                      ON d.doc_id = v.doc_id AND d.current_version = v.version
                    WHERE {where}
                    ORDER BY d.updated_at DESC, d.doc_id""",
                (scenario,),
            ).fetchall()
        return [self._doc_row(r) for r in rows]

    def versions(self, doc_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT version, filename, size_bytes, status, chunk_count, error, created_at
                   FROM document_versions WHERE doc_id = ? ORDER BY version DESC""",
                (doc_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── 写 ────────────────────────────────────────────────────
    def create_document(self, *, doc_id: str, title: str, doc_type: str, scenario: str,
                        dept_scope: list[str], current_version: int) -> None:
        now = _now()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO documents
                   (doc_id, title, doc_type, scenario, dept_scope, status, current_version, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)""",
                (doc_id, title, doc_type, scenario, json.dumps(dept_scope, ensure_ascii=False),
                 current_version, now, now),
            )

    def update_document(self, doc_id: str, *, title: str, doc_type: str,
                        dept_scope: list[str], current_version: int) -> None:
        with self._conn() as conn:
            conn.execute(
                """UPDATE documents
                   SET title = ?, doc_type = ?, dept_scope = ?, current_version = ?, updated_at = ?
                   WHERE doc_id = ?""",
                (title, doc_type, json.dumps(dept_scope, ensure_ascii=False), current_version, _now(), doc_id),
            )

    def add_version(self, *, doc_id: str, version: int, filename: str, stored_path: str,
                    sha256: str, size_bytes: int) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO document_versions
                   (doc_id, version, filename, stored_path, sha256, size_bytes, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)""",
                (doc_id, version, filename, stored_path, sha256, size_bytes, _now()),
            )

    def finish_version(self, doc_id: str, version: int, *, chunk_count: int = 0,
                       error: str | None = None) -> None:
        status = "failed" if error else "ready"
        with self._conn() as conn:
            conn.execute(
                """UPDATE document_versions SET status = ?, chunk_count = ?, error = ?
                   WHERE doc_id = ? AND version = ?""",
                (status, chunk_count, error, doc_id, version),
            )

    def mark_deleted(self, doc_id: str) -> None:
        now = _now()
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET status = 'deleted', deleted_at = ?, updated_at = ? WHERE doc_id = ?",
                (now, now, doc_id),
            )

    def restore_document(self, doc_id: str) -> None:
        """软删后重新上传同一份文件时复活文档。"""
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET status = 'active', deleted_at = NULL, updated_at = ? WHERE doc_id = ?",
                (_now(), doc_id),
            )

    # ── 语料播种 ──────────────────────────────────────────────
    def seed_from_corpus(self, scenario: str, data_dir: Path, chunk_counts: dict[str, int]) -> int:
        """把随镜像发布的语料登记成 v1 文档，让全新环境的知识库列表不为空。

        只读 frontmatter / _meta.json，不解析 PDF/DOCX 正文 —— 启动时解析 13 篇文档
        要几十秒，健康检查会直接超时。正文是否入库由 ingest 命令负责，这里只补元数据。
        已存在的 doc_id（包括软删的）一律跳过：软删的文档不能被重启复活。
        """
        if not data_dir.exists():
            return 0
        meta_index = load_meta_index(data_dir)
        inserted = 0
        for path in iter_doc_files(data_dir):
            if path.suffix.lower() in BINARY_SUFFIXES:
                meta = dict(meta_index.get(path.name, {}))
            else:
                front, _ = parse_front_matter(path.read_text(encoding="utf-8"))
                meta = front
            doc_id = str(meta.get("doc_id") or path.stem)
            if self.get(doc_id) is not None:
                continue
            depts = list(meta.get("dept_scope") or ["all"])
            version = int(meta.get("version") or 1)
            stat = path.stat()
            self.create_document(
                doc_id=doc_id, title=str(meta.get("title") or doc_id),
                doc_type=str(meta.get("doc_type") or "manual"), scenario=scenario,
                dept_scope=depts, current_version=version,
            )
            self.add_version(doc_id=doc_id, version=version, filename=path.name,
                             stored_path=str(path), sha256="", size_bytes=stat.st_size)
            self.finish_version(doc_id, version, chunk_count=chunk_counts.get(doc_id, 0))
            with self._conn() as conn:
                conn.execute("UPDATE documents SET created_at = ?, updated_at = ? WHERE doc_id = ?",
                             (_iso(stat.st_mtime), _iso(stat.st_mtime), doc_id))
            inserted += 1
        return inserted

    @staticmethod
    def _doc_row(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["dept_scope"] = json.loads(data.get("dept_scope") or "[]")
        return data
