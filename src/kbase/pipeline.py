"""把各层串起来：建库 → 读文档 → 切分 → 向量化 → 入库；以及提问 → 检索 → 生成。

装配层本身没有算法，但它决定了换检索策略、换模型时要动几个文件：
只动 config/store/search，这里一行不改。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from .chunking import Chunk, chunk_doc
from .config import settings
from .embeddings import Embedder, build_embedder
from .llm import Answer, LLMClient
from .loaders import RawDoc, iter_doc_files, load_doc, load_meta_index
from .search import Filters, Hit, Retriever
from .store import VectorStore

console = Console()


@dataclass
class IngestReport:
    files: int
    docs: int
    chunks: int
    skipped: list[str]
    seconds: float
    by_type: dict[str, int]


def build_stack(collection: str | None = None, uri: str | None = None) -> tuple[VectorStore, Embedder, Retriever]:
    """一次性组装好这条链上的三个对象。"""
    embedder = build_embedder()
    store = VectorStore(uri=uri, collection=collection)
    store.ensure_collection()
    return store, embedder, Retriever(store, embedder, top_k=settings.top_k)


def to_rows(doc: RawDoc, chunks: list[Chunk]) -> list[dict]:
    """切分结果 → Milvus 一行一条的字典。字段要和 schema.py 对齐。"""
    return [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "source": Path(c.source).name,
            "title": c.title,
            "text": c.text,
            "doc_type": c.meta["doc_type"],
            "equipment": c.meta["equipment"],
            "line": c.meta["line"],
            "dept_scope": list(c.meta["dept_scope"]),
            "doc_version": int(c.meta["version"]),
            "char_count": int(c.meta["char_count"]),
        }
        for c in chunks
    ]


def ingest(data_dir: Path | None = None, *, force: bool = False,
           collection: str | None = None, uri: str | None = None) -> tuple[IngestReport, VectorStore, Embedder]:
    """把语料目录灌进向量库。

    force=False 时按 version 跳过未变更文档（增量更新雏形）；
    force=True 全量重灌，切分参数改了必须用它，否则新旧切法混在一起检索会乱。
    """
    started = time.perf_counter()
    store, embedder, _ = build_stack(collection=collection, uri=uri)
    data_dir = data_dir or settings.data_dir

    files = iter_doc_files(data_dir)
    if not files:
        raise SystemExit(f"语料目录没有文档：{data_dir}")
    # PDF/DOCX 的元数据在 _meta.json，读一次给所有文件用，别每篇重读
    meta_index = load_meta_index(data_dir)

    existing = {} if force else store.doc_versions()
    report = IngestReport(files=0, docs=0, chunks=0, skipped=[], seconds=0.0, by_type={})

    for path in files:
        report.files += 1
        doc = load_doc(path, meta_index)
        version = int(doc.meta["version"])
        if not force and existing.get(doc.doc_id) == version:
            report.skipped.append(f"{doc.doc_id} v{version}")
            continue

        chunks = chunk_doc(doc)
        if not chunks:
            console.print(f"[yellow]空文档，跳过：{path.name}[/yellow]")
            continue

        vectors = embedder.embed_documents([c.text for c in chunks])
        rows = to_rows(doc, chunks)
        # strict=True：文本块与向量必须一一对应。数量一旦错位（模型侧分批丢包、
        # 或将来加了 rerank 少了几块），会静默把 A 块的向量配到 B 块正文上，
        # 检索结果看起来正常但完全错配 —— 这类 bug 靠肉眼永远查不出来。
        for row, vec in zip(rows, vectors, strict=True):
            row["embedding"] = vec

        written = store.replace_doc(doc.doc_id, rows)
        report.docs += 1
        report.chunks += written
        report.by_type[doc.meta["doc_type"]] = report.by_type.get(doc.meta["doc_type"], 0) + written
        console.print(f"[green]✓[/green] {path.name}  → {doc.doc_id} v{version}  {written} 块")

    # 索引建好后要 flush + 加载进内存，否则milvus-lite/新库可能查不到
    try:
        store.client.flush(store.collection)
        store.client.load_collection(store.collection)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[dim]load_collection 提示：{exc}[/dim]")

    report.seconds = round(time.perf_counter() - started, 2)
    return report, store, embedder


def ask(question: str, *, top_k: int | None = None, filters: Filters | None = None,
        stack: tuple[VectorStore, Embedder, Retriever] | None = None) -> tuple[list[Hit], Answer | None]:
    """一次完整问答。返回 (召回片段, 生成结果)；没配 LLM key 时第二项是 None（只验检索）。"""
    store, embedder, retriever = stack or build_stack()
    hits = retriever.search(question, top_k=top_k, filters=filters)
    llm = LLMClient()
    if not hits:
        return hits, None
    if not llm.configured:
        return hits, None
    return hits, llm.answer(question, hits)
