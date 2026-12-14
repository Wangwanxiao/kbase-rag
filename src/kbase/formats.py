"""把 PDF/DOCX 变成和 Markdown 语料同构的正文。

为什么不能直接把 PDF 文本丢给切分层：PDF 只有"画在纸上的字"，没有标题层级。
不还原标题，chunking._split_by_heading 一刀也切不下去，一份一万字的报告会被
按 480 字硬砍，检索出来的块不知道自己属于哪一章，面包屑也退化成文档名。

这里做三件事：
1. PDF 逐页取文字，按"跨页重复频次"整行删水印、页眉、页码。
   水印在文字层，每页都出现；同一行在 8 页里出现 8 次，就不是正文。
2. 按「第X部分 / 一、 / 2.1」这类编号把标题还原成 ## / ###。
3. DOCX 直接读 Heading 样式与表格，保留层级。

不做的事：不 OCR（这批 PDF 有文字层），不重排表格（PDF 表格取出来是
"一行行文本"，数字仍在、顺序基本对，但不还原单元格结构）。
"""

from __future__ import annotations

import math
import re
from pathlib import Path

# 页码行：单独出现时一定是页眉页脚，不管重复几次都删
_PAGE_NO_RE = re.compile(r"^(第\s*\d+\s*页|page\s*\d+(\s*/\s*\d+)?)$", re.IGNORECASE)

# 标题规则。顺序有意义：先匹配"第X部分"，再匹配"一、"，最后才是 2.1 这种三级号。
_HEADING_RULES: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"^第[一二三四五六七八九十百]+[部分章节篇]\s*"), 2),
    (re.compile(r"^[一二三四五六七八九十]+、"), 2),
    (re.compile(r"^（[一二三四五六七八九十]+）"), 2),
    (re.compile(r"^附录[一二三四五六七八九十]?\s*"), 2),
    (re.compile(r"^摘要$"), 2),
    (re.compile(r"^\d+\.\d+(?:\.\d+)?\s+"), 3),
]


def heading_level(line: str) -> int:
    """这一行是标题吗？返回 0（不是）/ 2（章）/ 3（节）。

    带数字的规则要排除正文句子：PDF 里「449.10 元，较上年 431.80 元提升 4.0%。」
    也以「数字.数字 空格」开头，但它有逗号、句号，是正文而不是标题。

    冒号不算句内标点：「十、附录一：财务报表摘要」「附录一：数据口径说明」
    「第五部分 岗位说明书：高级算法工程师（P-001）」都是真标题。早期版本
    把冒号也当正文特征，结果财务报告的三个附录整段挂错章节。
    """
    for pattern, level in _HEADING_RULES:
        if pattern.match(line):
            if re.search(r"[。，；]", line):
                return 0
            return level
    return 0


def _repeat_key(line: str) -> str:
    """把数字抹平再比较：'第 1 页' 和 '第 2 页' 是同一类页脚。"""
    return re.sub(r"\d+", "#", re.sub(r"\s+", "", line))


def clean_repeated_lines(pages: list[list[str]], ratio: float = 0.8) -> list[list[str]]:
    """删掉在大部分页面重复出现的行：水印、页眉、页码。

    阈值取 80% 的页数。为什么不是"出现两次就删"：表格表头在跨页时也会重复，
    那是正文的一部分；水印和页眉则是接近 100% 的页都出现。0.8 把两者分开。
    """
    if not pages:
        return []
    threshold = max(2, math.ceil(len(pages) * ratio))
    counts: dict[str, int] = {}
    for page in pages:
        for key in {_repeat_key(line) for line in page}:
            counts[key] = counts.get(key, 0) + 1

    cleaned: list[list[str]] = []
    for page in pages:
        kept = []
        for line in page:
            if _PAGE_NO_RE.match(line):
                continue
            if counts.get(_repeat_key(line), 0) >= threshold:
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def _looks_like_table_row(line: str) -> bool:
    """PDF 表格被拆成一行行文本，靠"数字多、空格多、没有句末标点"识别。

    第一版只看空格数，结果把「2025 年是……全年 GMV 达到 2,184,620.50 万元，
    同比增长」这种正文也当成表格，一段话被切得七零八落。表格行的特征是
    一行里至少三个数字（或短行里四个空格），正文很少同时满足。
    """
    if line.endswith(("。", "！", "？", "；")):
        return False
    if "，" in line and len(line) > 30:
        return False
    numbers = len(re.findall(r"\d[\d,.]*", line))
    spaces = len(re.findall(r"\s+", line))
    return numbers >= 3 or (spaces >= 4 and len(line) <= 80)


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _join_lines(lines: list[str]) -> str:
    """把 PDF 的硬换行接回去。

    PDF 的换行只是排版：中文句子被切成 40 字一行，直接拼即可；但数字和中文
    交界处（"同比增长" / "20.4%"）原本有空格，拼回去时补上，否则会得到
    "同比增长20.4%"，和源 Markdown 对不上，关键词匹配也会变脆。
    """
    text = lines[0]
    for nxt in lines[1:]:
        if text and nxt:
            left, right = text[-1], nxt[0]
            left_word = left.isascii() and left.isalnum()
            right_word = right.isascii() and right.isalnum()
            if (left_word and right_word) or (left_word and _is_cjk(right)) or (_is_cjk(left) and right_word):
                text += " "
        text += nxt
    return text


def _render_pdf_lines(lines: list[str], title: str = "") -> str:
    out: list[str] = []
    buf: list[str] = []
    title_seen = False

    def flush() -> None:
        if buf:
            out.append(_join_lines(buf))
            buf.clear()

    for line in lines:
        if _PAGE_NO_RE.match(line):
            continue
        if not title_seen and title and line == title:
            flush()
            out.append(f"# {title}")
            title_seen = True
            continue
        level = heading_level(line)
        if level:
            flush()
            out.append(f"{'#' * level} {line}")
            continue
        buf.append(line)
        if line.endswith(("。", "！", "？", "；", "：")) or _looks_like_table_row(line) or len(line) <= 16:
            flush()
    flush()

    if title and not title_seen:
        out.insert(0, f"# {title}")
    return "\n\n".join(out).strip() + "\n"


def pdf_to_markdown(path: Path, title: str = "") -> str:
    """PDF → 带标题层级的文本。title 来自 sidecar，用于识别封面标题。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[list[str]] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append([line.strip() for line in text.splitlines() if line.strip()])

    cleaned = clean_repeated_lines(pages)
    return _render_pdf_lines([line for page in cleaned for line in page], title=title)


def docx_to_markdown(path: Path) -> str:
    """DOCX → 带标题层级与 Markdown 表格的文本。

    按 body 的原始顺序遍历段落与表格。只读段落会丢表格（本批语料里
    部门表、考勤表、预算表都在表格里），只读表格又会丢正文。
    """
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    out: list[str] = []

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style is not None else ""
            match = re.match(r"Heading\s+(\d+)", style, re.IGNORECASE)
            if match:
                level = min(int(match.group(1)), 6)
                out.append(f"{'#' * level} {text}")
            else:
                out.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            rows = [
                [cell.text.strip().replace("\n", " ").replace("|", "\\|") for cell in row.cells]
                for row in table.rows
            ]
            if not rows:
                continue
            width = max(len(row) for row in rows)
            rows = [row + [""] * (width - len(row)) for row in rows]
            out.append("| " + " | ".join(rows[0]) + " |")
            out.append("|" + "---|" * width)
            out.extend("| " + " | ".join(row) + " |" for row in rows[1:])

    return "\n\n".join(out).strip() + "\n"
