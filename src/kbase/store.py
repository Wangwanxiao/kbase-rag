"""和 Milvus 打交道的一层：建表、写入、删除、统计。

写入策略用的是"先按 doc_id 删旧、再插新"（delete + insert）。
为什么不直接 upsert？因为一份手册改版后分块数量会变：
旧版有 40 块、新版切成 35 块，upsert 只能覆盖同 id 的 35 块，
多出来的 5 块会变成幽灵数据继续被检索到。
先删后插才能保证"一个文档的块，永远只有当前版本"。

同时支持两种后端，靠 MILVUS_URI 区分：
  http://127.0.0.1:19530   → docker compose 起的 Milvus Standalone（本地开发、生产）
  ./tmp/test.db            → milvus-lite，单文件、免容器（单元测试和 CI 用，秒起）
"""

from __future__ import annotations

import time
from pathlib import Path

from pymilvus import DataType, MilvusClient

from .config import settings
from .schema import FIELDS_DOC, INDEX_PARAMS, MAX_TEXT_BYTES

# 需要检索回来后展示的字段（不把 embedding 传回来，省带宽）
OUTPUT_FIELDS = [
    "chunk_id", "doc_id", "title", "text", "source",
    "doc_type", "equipment", "line", "dept_scope", "doc_version",
]


class VectorStore:
    def __init__(self, uri: str | None = None, collection: str | None = None) -> None:
        self.uri = uri or settings.milvus_uri
        self.collection = collection or settings.collection
        self.is_lite = self.uri.endswith(".db")
        # milvus-lite 需要一个已存在的父目录
        if self.is_lite:
            parent = Path(self.uri).resolve().parent
            parent.mkdir(parents=True, exist_ok=True)

        token = settings.milvus_token if not self.is_lite else ""
        self.client = MilvusClient(uri=self.uri, token=token) if token else MilvusClient(uri=self.uri)

    # ── 建表 ────────────────────────────────────────────────
    def ensure_collection(self) -> bool:
        """存在就跳过，不存在就创建。返回本次是否新建了表。"""
        if self.client.has_collection(self.collection):
            return False

        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        for name, dtype, extra, _desc in FIELDS_DOC:
            if name == "id":
                schema.add_field(name, DataType.INT64, is_primary=True)
            elif name == "embedding":
                schema.add_field(name, DataType.FLOAT_VECTOR, dim=settings.embedding_dim)
            elif name == "text":
                schema.add_field(name, DataType.VARCHAR, max_length=MAX_TEXT_BYTES)
            elif dtype == DataType.ARRAY:
                schema.add_field(name, DataType.ARRAY, **extra)
            elif dtype == DataType.VARCHAR:
                schema.add_field(name, DataType.VARCHAR, **extra)
            else:
                schema.add_field(name, dtype)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            metric_type=INDEX_PARAMS["metric_type"],
            index_type=INDEX_PARAMS["index_type"],
            params=INDEX_PARAMS["params"],
        )
        # 标量字段建索引，过滤才快。不建的话过滤是逐行扫描（"全表扫"）。
        # Milvus 的硬约束：
        #   VARCHAR / ARRAY 字段 → 只能用 INVERTED（倒排索引）
        #   INT64 / 数值字段     → 才能用 STL_SORT
        # 给 VARCHAR 配 STL_SORT 会直接报 code=1100 "STL_SORT are only supported on numeric field"。
        for scalar in ("doc_id", "doc_type", "equipment"):
            index_params.add_index(field_name=scalar, index_type="INVERTED")
        index_params.add_index(field_name="doc_version", index_type="STL_SORT")

        self.client.create_collection(self.collection, schema=schema, index_params=index_params)
        return True

    def drop_collection(self) -> None:
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)

    # ── 写入 ────────────────────────────────────────────────
    def replace_doc(self, doc_id: str, rows: list[dict]) -> int:
        """把一个文档的所有分块写进去（先删后插）。返回写入条数。"""
        self.delete_doc(doc_id)
        if not rows:
            return 0
        for row in rows:
            row["updated_at"] = int(time.time())
        self.client.insert(collection_name=self.collection, data=rows)
        return len(rows)

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(collection_name=self.collection, filter=f'doc_id == "{_esc(doc_id)}"')

    # ── 查询 ────────────────────────────────────────────────
    def doc_versions(self) -> dict[str, int]:
        """取库里每个文档当前版本，用来跳过没改过的文件（增量更新）。"""
        if self.count() == 0:
            return {}
        rows = self.client.query(
            collection_name=self.collection,
            filter="doc_id != \"\"",
            output_fields=["doc_id", "doc_version"],
            limit=16384,
        )
        latest: dict[str, int] = {}
        for r in rows:
            latest[r["doc_id"]] = max(latest.get(r["doc_id"], 0), int(r.get("doc_version", 0)))
        return latest

    def count(self) -> int:
        try:
            stats = self.client.get_collection_stats(self.collection)
            return int(stats.get("row_count", 0))
        except Exception:
            return 0

    def browse_documents(self) -> list[dict]:
        """知识库浏览：拉全量块在内存里按 doc_id 聚合。

        几百块规模下这比给 Milvus 加 group-by 索引简单可靠；文档上万块时
        再改成 query_iterator 分批（接口不变，只换内部实现）。
        """
        if self.count() == 0:
            return []
        rows = self.client.query(
            collection_name=self.collection,
            filter='doc_id != ""',
            output_fields=OUTPUT_FIELDS,
            limit=16384,
        )
        docs: dict[str, dict] = {}
        for row in rows:
            doc = docs.setdefault(
                row["doc_id"],
                {
                    "doc_id": row["doc_id"],
                    "title": row.get("title", ""),
                    "source": row.get("source", ""),
                    "doc_type": row.get("doc_type", ""),
                    "dept_scope": list(row.get("dept_scope") or []),
                    "chunk_count": 0,
                },
            )
            doc["chunk_count"] += 1
        return [docs[key] for key in sorted(docs)]

    def chunks_of(self, doc_id: str) -> list[dict]:
        """一个文档的全部分块，按 chunk_id 的自然顺序（块序号是补零的）。"""
        rows = self.client.query(
            collection_name=self.collection,
            filter=f'doc_id == "{_esc(doc_id)}"',
            output_fields=["chunk_id", "title", "text", "source"],
            limit=16384,
        )
        return sorted(rows, key=lambda row: row.get("chunk_id", ""))

    def describe(self) -> dict:
        """返回表结构摘要，CLI 用它打印"库里到底有什么"。"""
        info = self.client.describe_collection(self.collection)
        return {
            "collection": self.collection,
            "uri": self.uri,
            "rows": self.count(),
            "fields": [f["name"] for f in info.get("fields", [])],
            "dim": settings.embedding_dim,
            "index": INDEX_PARAMS,
        }


def _esc(value: str) -> str:
    """过滤表达式里的引号要转义，否则 doc_id 带引号会拼出非法表达式（注入风险）。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')
