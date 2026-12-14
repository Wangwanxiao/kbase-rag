"""读取语料目录，把文件变成"文档对象"。

Markdown 的元数据写在文件头的 front-matter 里：

    ---
    doc_id: ecom-account-01       # 必填，文档唯一编号
    title: 账户与登录问题处理手册  # 必填，展示用
    doc_type: manual              # manual / case / expert_qa
    equipment: 账户与平台          # 业务域
    line: 商城                    # 组织范围
    dept_scope: [cs, risk]        # 可见部门，检索时下推成 Milvus 过滤条件
    version: 3                    # 整数，改文档就 +1，用于增量更新判断
    ---
    正文……

PDF/DOCX 塞不进 front-matter，用同目录的 `_meta.json` 做 sidecar，键是文件名。
两种格式最后都变成同一个 RawDoc，后面的切分/入库代码完全不用知道来源格式。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .formats import docx_to_markdown, pdf_to_markdown

BINARY_SUFFIXES = {".pdf", ".docx"}
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", *BINARY_SUFFIXES}
META_FILE = "_meta.json"

DOC_TYPE_DEFAULTS = {
    "doc_type": "manual",
    "equipment": "通用",
    "line": "未标注",
    "dept_scope": ["all"],
    "version": 1,
}


@dataclass
class RawDoc:
    """一份文档 = 元数据 + 正文（切分前）。"""

    doc_id: str
    title: str
    body: str
    path: str
    meta: dict = field(default_factory=dict)


def _strip_scalar(value: str) -> str:
    """去掉 YAML 里常见的引号包裹。"""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _parse_list(value: str) -> list[str]:
    """把 `[a, b]` 或 `a, b` 解析成字符串列表。"""
    value = value.strip().strip("[]")
    if not value:
        return []
    return [item.strip().strip("'\"") for item in value.split(",") if item.strip()]


def parse_front_matter(content: str) -> tuple[dict, str]:
    """返回 (元数据字典, 正文)。没有 front-matter 时元数据为空、正文是全文。"""
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, content

    meta: dict[str, object] = {}
    body_start = len(lines)
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":     # 找到闭合的 ---
            body_start = i + 1
            break
        if ":" not in line or line.lstrip().startswith("#"):
            continue                 # 不是 key: value，跳过
        key, _, raw = line.partition(":")
        key = key.strip()
        raw = raw.strip()
        if raw.startswith("[") or ("," in raw and " " in raw):
            meta[key] = _parse_list(raw)
        elif raw.lstrip("-").isdigit():
            meta[key] = int(raw)
        else:
            meta[key] = _strip_scalar(raw)

    body = "\n".join(lines[body_start:]).lstrip("\n")
    return meta, body


def load_meta_index(data_dir: Path) -> dict[str, dict]:
    """读目录下的 _meta.json（PDF/DOCX 的 sidecar）。没有就返回空表。"""
    path = data_dir / META_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 应该是 {{文件名: 元数据}} 的对象")
    return data


def _load_binary(path: Path, sidecar: dict) -> tuple[str, dict]:
    """PDF/DOCX 没有 front-matter，元数据全部来自 sidecar。"""
    title = str(sidecar.get("title") or path.stem)
    if path.suffix.lower() == ".pdf":
        return pdf_to_markdown(path, title=title), dict(sidecar)
    return docx_to_markdown(path), dict(sidecar)


def load_doc(path: Path, meta_index: dict[str, dict] | None = None) -> RawDoc:
    """读一个文档成 RawDoc。Markdown 走 front-matter，PDF/DOCX 走 _meta.json。"""
    sidecar = (meta_index or {}).get(path.name, {})
    if path.suffix.lower() in BINARY_SUFFIXES:
        body, raw_meta = _load_binary(path, sidecar)
    else:
        content = path.read_text(encoding="utf-8")
        front, body = parse_front_matter(content)
        # front-matter 是 Markdown 自己的声明，优先级高于 sidecar；
        # 这样改 md 的元数据不用同步改两处。
        raw_meta = {**sidecar, **front}

    doc_id = str(raw_meta.get("doc_id") or path.stem)      # 没写就用文件名兜底
    title = str(raw_meta.get("title") or doc_id)
    merged = {**DOC_TYPE_DEFAULTS, **raw_meta}             # 缺省字段用默认值补齐

    return RawDoc(
        doc_id=doc_id,
        title=title,
        body=body,
        path=str(path),
        meta={
            "doc_type": str(merged["doc_type"]),
            "equipment": str(merged["equipment"]),
            "line": str(merged["line"]),
            "dept_scope": list(merged["dept_scope"]) or ["all"],
            "version": int(merged["version"]),
        },
    )


def iter_doc_files(data_dir: Path) -> list[Path]:
    """列出语料目录下所有支持的文档，排序保证每次跑的顺序一致（可复现）。

    跳过 `~$` 开头的文件：那是 Word 打开文档时留下的锁文件，不是语料。
    """
    if not data_dir.exists():
        return []
    files = [
        p for p in sorted(data_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith("~$")
    ]
    return files
