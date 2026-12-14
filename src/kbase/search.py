"""检索层：问题 → 向量 → 从 Milvus 捞回最相关的 K 个分块。

当前是单路稠密向量检索（"语义像不像"）。BM25 稀疏检索、RRF 融合与 reranker
精排都可以在同一接口下替换实现，上层 pipeline 不感知。

过滤条件（filter expression）是 RAG 落地的关键一环：
文档按部门隔离时，**必须在向量检索时就带上过滤条件**，
而不是先捞 100 条再在 Python 里筛。后者会因为"前 100 条恰好都不属于你"
而返回空结果，用户看到的就是"知识库没答案"，其实是权限过滤做错了位置。
"""

from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder
from .schema import SEARCH_PARAMS
from .store import OUTPUT_FIELDS, VectorStore, _esc


@dataclass
class Hit:
    """一条召回结果。score 越大越相似（COSINE 值域 -1~1，正常命中在 0.3~0.9）。"""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    doc_type: str
    equipment: str
    line: str
    score: float

    @property
    def label(self) -> str:
        return f"{self.title}（{self.source}）"


@dataclass
class Filters:
    """可选的过滤维度。dept 是权限，其余是业务维度。"""

    doc_type: str | None = None
    equipment: str | None = None
    line: str | None = None
    dept: str | None = None

    def to_expr(self) -> str:
        parts: list[str] = []
        if self.doc_type:
            parts.append(f'doc_type == "{_esc(self.doc_type)}"')
        if self.equipment:
            parts.append(f'equipment == "{_esc(self.equipment)}"')
        if self.line:
            parts.append(f'line == "{_esc(self.line)}"')
        if self.dept:
            # ARRAY 字段用 array_contains：这一块的可见部门列表里包含当前用户部门
            parts.append(f'array_contains(dept_scope, "{_esc(self.dept)}")')
        return " and ".join(parts)


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, top_k: int = 5) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k

    def search(self, query: str, top_k: int | None = None, filters: Filters | None = None) -> list[Hit]:
        k = top_k or self.top_k
        vec = self.embedder.embed_query(query)

        res = self.store.client.search(
            collection_name=self.store.collection,
            data=[vec],
            limit=k,
            output_fields=OUTPUT_FIELDS,
            search_params=SEARCH_PARAMS,
            filter=(filters or Filters()).to_expr(),
        )
        # res 是 [[ {...}, {...} ]]：批量查询的第一（也是唯一）条查询的结果列表
        return [self._to_hit(item) for item in (res[0] if res else [])]

    @staticmethod
    def _to_hit(item: dict) -> Hit:
        entity = item.get("entity", item)
        return Hit(
            chunk_id=str(entity.get("chunk_id", "")),
            doc_id=str(entity.get("doc_id", "")),
            title=str(entity.get("title", "")),
            text=str(entity.get("text", "")),
            source=str(entity.get("source", "")),
            doc_type=str(entity.get("doc_type", "")),
            equipment=str(entity.get("equipment", "")),
            line=str(entity.get("line", "")),
            score=float(item.get("distance", 0.0)),
        )
