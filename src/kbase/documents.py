"""上传文档 → 解析 → 切分 → 向量化 → 入库 的服务层。

上传和命令行 ingest 走的是同一套下游（chunk_doc / embedder / replace_doc），
区别只在文档来源：这里正文来自用户刚传的文件，元数据来自表单，而不是 frontmatter。

文件本身落 state_dir/uploads，registry.db 只记路径与哈希 —— 原文件进数据库会让
备份、迁移和审计都变难。容器里 state_dir 挂卷，重建镜像不丢已传文档。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .chunking import chunk_doc
from .config import settings
from .embeddings import Embedder
from .formats import docx_to_markdown, pdf_to_markdown
from .loaders import BINARY_SUFFIXES, SUPPORTED_SUFFIXES, RawDoc, parse_front_matter
from .pipeline import to_rows
from .store import VectorStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def safe_filename(name: str) -> str:
    """只取文件名本体，替换路径分隔符与控制字符 —— 防 `../../etc/passwd` 这类路径穿越。"""
    base = Path(str(name).replace("\\", "/")).name
    cleaned = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base, flags=re.UNICODE).strip("._")
    return cleaned[:120] or "upload"


def check_suffix(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"不支持的文件类型 {suffix or '(无扩展名)'}，支持：{allowed}")
    return suffix


def make_doc_id(filename: str, sha256: str) -> str:
    """从文件名生成可读、稳定、纯 ASCII 的 doc_id。

    中文文件名经正则后可能为空，此时退回 doc-<hash>；doc_id 要进 Milvus 过滤表达式，
    保持 ASCII 能避开引号/编码类的一堆边界问题。
    """
    stem = Path(filename).stem
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()[:32]
    return f"{slug or 'doc'}-{sha256[:6]}"


def save_upload(data: bytes, *, scenario: str, doc_id: str, version: int, filename: str) -> Path:
    target_dir = settings.uploads_dir / scenario / doc_id / f"v{version}"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / safe_filename(filename)
    path.write_bytes(data)
    return path


def parse_upload(path: Path, *, doc_id: str, title: str, doc_type: str,
                 dept_scope: list[str], version: int,
                 equipment: str = "通用", line: str = "未标注") -> tuple[RawDoc, dict]:
    """上传文件 → RawDoc。返回 (文档, frontmatter 元数据)，后者只用于补默认标题。"""
    front: dict = {}
    if path.suffix.lower() in BINARY_SUFFIXES:
        title = title or path.stem
        if path.suffix.lower() == ".pdf":
            body = pdf_to_markdown(path, title=title)
        else:
            body = docx_to_markdown(path)
    else:
        front, body = parse_front_matter(path.read_text(encoding="utf-8"))
        title = title or str(front.get("title") or path.stem)

    doc = RawDoc(
        doc_id=doc_id,
        title=title,
        body=body,
        path=str(path),
        meta={
            "doc_type": doc_type,
            "equipment": equipment,
            "line": line,
            "dept_scope": dept_scope or ["all"],
            "version": version,
        },
    )
    return doc, front


def ingest_upload(doc: RawDoc, store: VectorStore, embedder: Embedder) -> int:
    """切分 + 向量化 + 先删后插。返回写入的分块数。"""
    chunks = chunk_doc(doc)
    if not chunks:
        raise ValueError("解析后没有可入库的文本（内容过短，或扫描版 PDF 需要 OCR，当前不支持）")
    vectors = embedder.embed_documents([c.text for c in chunks])
    rows = to_rows(doc, chunks)
    for row, vec in zip(rows, vectors, strict=True):
        row["embedding"] = vec
    written = store.replace_doc(doc.doc_id, rows)
    # 单文档上传后立刻刷新并加载，否则前端马上打开分块会看不到刚写入的数据
    try:
        store.client.flush(store.collection)
        store.client.load_collection(store.collection)
    except Exception:  # noqa: BLE001  flush/load 失败不影响写入结果，检索会由后台加载
        pass
    return written


def digest_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
