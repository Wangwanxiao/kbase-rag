"""切分（chunking）：把长文档切成适合检索的小块。

为什么必须切？两个硬约束：
1. Embedding 模型一次只能吃有限 token（bge-small-zh 是 512 token）。整本手册喂进去，
   语义会被"平均"成一团糊 —— 就像把一整本书压成一句摘要，什么也搜不到。
2. 检索回来的内容要塞进 LLM 的上下文窗口，太大既慢又贵，还容易"middle 遗忘"。

切分策略：
  第一刀：MarkdownHeaderTextSplitter 按标题树切，保留 h1/h2/h3 路径作为元数据；
  第二刀：单节仍超预算时，RecursiveCharacterTextSplitter 按段落 → 中文标点 → token 逐级细切；
  全局：表格整块保护（不跨行切）、相邻块按 token 比例 overlap、块首拼面包屑路径。

关键口径：**chunk_size 的单位是 token，不是字符**。中文一个汉字常占 1~2 token，
用 len() 切会在 embedding 时被静默截断 —— 尾部进了索引却不在向量里。
tokenizer 取 embedding 模型自带的那个，保证"切分的尺"和"检索的尺"是同一把。

Chunk 数据类就是最终要进 Milvus 的每一行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import settings
from .loaders import RawDoc

# 默认参数：bge-small-zh 上限 512 token，留出 query 与特殊 token 的余量。
# 当前取值由 6 组切分网格的对照实验选定（见 reports/chunk_grid.json）。
CHUNK_SIZE = 256          # token 数（不是字符数）
CHUNK_OVERLAP_RATIO = 0.0  # 网格实测 overlap 收益为负，默认关闭
MIN_CHUNK_CHARS = 24      # 太短的碎块（只有标题/图片链接）直接丢，噪音

# 中文必须显式声明分隔符。LangChain 默认值是英文的（"。"不在其中），
# 直接拿来切中文长文档基本不会在句子边界断开。
CN_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " "]

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]

# Markdown 表格：连续以 | 开头的行。整表视为原子单元，切分期间用占位符保护。
# python-docx 转出的表格行之间有空行，所以允许行间有空白行；
# 否则整表保护只覆盖 Markdown 源文件，DOCX 表格会漏网并撑爆 embedding 上限。
_TABLE_RE = re.compile(r"(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n[ \t]*)+)+", re.M)
_TABLE_TOKEN = "@@ECOM_TABLE_{}@@"


@dataclass
class Chunk:
    text: str               # 实际向量化并喂给 LLM 的文本（含面包屑）
    doc_id: str
    chunk_id: str           # doc_id#序号，人读的幂等标识
    title: str              # 章节标题，引用溯源时展示
    source: str             # 文件路径
    meta: dict


@lru_cache(maxsize=1)
def _load_tokenizer():
    """加载 embedding 模型自带的 tokenizer。

    走 sentence_transformers 而不是 AutoTokenizer：模型目录是 sentence-transformers
    格式，且项目已经依赖它；离线缓存命中没有网络请求。

    拿不到模型时降级为字符计数 —— 只在环境缺模型的极端情况下发生，
    但仍保证切分可用（宁可粗一点，也不能让整个 ingest 挂掉）。
    """
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(settings.embedding_model).tokenizer
    except Exception:  # noqa: BLE001  降级路径，不能让缺模型阻断切分
        return None


def _token_len(text: str, tokenizer) -> int:
    if tokenizer is None:
        return len(text)
    return len(tokenizer.encode(text, add_special_tokens=False))


def _protect_tables(body: str) -> tuple[str, list[str]]:
    """把 Markdown 表格替换为占位符，返回 (保护后的正文, 原表格列表)。

    表格被拦腰切开会丢行列关系，且表头留在上一块、数据行在下一块时
    检索回来的半张表毫无意义。这里整表抽出，切完再原样放回。
    """
    tables: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        tables.append(match.group(0).rstrip("\n"))
        return f"\n\n{_TABLE_TOKEN.format(len(tables) - 1)}\n\n"

    return _TABLE_RE.sub(_replace, body), tables


def _restore_tables(text: str, tables: list[str]) -> str:
    for idx, table in enumerate(tables):
        text = text.replace(_TABLE_TOKEN.format(idx), table)
    return text


def _split_oversized_table(text: str, tokenizer, budget: int) -> list[str] | None:
    """表格整块超过预算时，按数据行分组切分，每组补回表头。

    整表不切是原则，但超过 embedding 模型上限就必须让路：
    超长文本在编码时会被截断，尾部内容进了索引却不在向量里，比切开更糟。
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 3 or not lines[0].lstrip().startswith("|"):
        return None
    header = lines[:2]           # 表头 + 分隔行
    groups: list[list[str]] = [list(header)]
    for line in lines[2:]:
        candidate = groups[-1] + [line]
        if len(groups[-1]) > 2 and _token_len("\n".join(candidate), tokenizer) > budget:
            groups.append([*header, line])
        else:
            groups[-1] = candidate
    pieces = ["\n".join(group).strip() for group in groups]
    return pieces if len(pieces) > 1 else None


def chunk_doc(
    doc: RawDoc,
    *,
    chunk_tokens: int = CHUNK_SIZE,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
    tokenizer=None,
) -> list[Chunk]:
    """一份文档 → 若干可检索分块。

    chunk_tokens / overlap_ratio 可覆盖，供切分网格实验调用；
    默认走 CHUNK_SIZE / CHUNK_OVERLAP_RATIO，pipeline 不需改动。
    """
    if chunk_tokens <= 0 or not 0 <= overlap_ratio < 0.5:
        raise ValueError(f"非法切分参数：chunk_tokens={chunk_tokens}, overlap_ratio={overlap_ratio}")

    tok = tokenizer if tokenizer is not None else _load_tokenizer()

    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS, strip_headers=True)

    body, tables = _protect_tables(doc.body)
    chunks: list[Chunk] = []

    for section in header_splitter.split_text(body):
        path_parts = [doc.title] + [str(section.metadata[key]) for _, key in _HEADERS if section.metadata.get(key)]
        path_parts = list(dict.fromkeys(path_parts))  # 去重，保留顺序
        if len(path_parts) == 1:
            # PDF 的首行 "# 文档标题" 会被识别成 h1，与 doc.title 完全相同；
            # 去重后只剩一级，补一个"正文"保证面包屑始终能指回层级。
            path_parts.append("正文")
        section_path = " › ".join(path_parts)
        crumb = f"【{section_path}】\n" if section_path else ""

        # 面包屑也要占 token。先扣掉它和 overlap，再切正文，
        # 否则"320 token 的块 + 40 token 的面包屑"会超出 embedding 模型预算。
        available = chunk_tokens - _token_len(crumb, tok)
        section_overlap = int(available * overlap_ratio)
        budget = max(64, available - section_overlap)
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget,
            chunk_overlap=section_overlap,
            separators=CN_SEPARATORS,
            length_function=lambda text: _token_len(text, tok),
            is_separator_regex=False,
        )
        pieces = recursive_splitter.split_text(section.page_content)

        for piece in pieces:
            piece = _restore_tables(piece.strip(), tables)
            sub_pieces = [piece]
            if _token_len(piece, tok) > chunk_tokens:
                # 占位符只有几个 token，切分器会把"正文 + 占位符"合并成一块；
                # 还原后整表才撑爆预算。这里把正文与表格拆开，表格再按行分组。
                lines = piece.splitlines()
                first_table = next(
                    (i for i, line in enumerate(lines) if line.lstrip().startswith("|")), None
                )
                if first_table is not None:
                    prefix = "\n".join(lines[:first_table]).strip()
                    table_text = "\n".join(lines[first_table:]).strip()
                    sub_pieces = ([prefix] if prefix else []) + (
                        _split_oversized_table(table_text, tok, budget) or [table_text]
                    )
            for sub in sub_pieces:
                sub = sub.strip()
                if not sub or len(sub) < MIN_CHUNK_CHARS:
                    continue
                text = crumb + sub
                chunks.append(
                    Chunk(
                        text=text,
                        doc_id=doc.doc_id,
                        chunk_id=f"{doc.doc_id}#{len(chunks):03d}",
                        title=section_path,
                        source=doc.path,
                        meta={
                            **doc.meta,
                            "char_count": len(text),
                            "token_count": _token_len(text, tok),
                            "section_path": section_path,
                            "chunk_tokens": chunk_tokens,
                            "overlap_ratio": overlap_ratio,
                        },
                    )
                )
    return chunks
