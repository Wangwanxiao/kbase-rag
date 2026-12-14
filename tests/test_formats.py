"""PDF/DOCX 解析的规则测试与真实文件断言。

真实文件断言是刻意的：水印清洗、标题还原这类规则，合成样例只能证明"按写的跑"，
证明不了"对真文档有效"。5 篇长文档随仓库提交，测试直接读它们。
"""

from __future__ import annotations

from pathlib import Path

from kbase.formats import (
    clean_repeated_lines,
    docx_to_markdown,
    heading_level,
    pdf_to_markdown,
)

DOCS = Path("data/ecom/docs")
FIN_PDF = DOCS / "01_2025年度财务分析报告_水印版.pdf"
RECRUIT_PDF = DOCS / "03_招聘管理制度与岗位说明书_水印版.pdf"
ORG_DOCX = DOCS / "02_组织架构与部门职责手册.docx"


def test_heading_level_recognizes_numbered_headings():
    assert heading_level("一、报告摘要") == 2
    assert heading_level("（三）岗位职责") == 2
    assert heading_level("附录二 指标定义") == 2
    assert heading_level("摘要") == 2
    assert heading_level("2.1 营业收入总体情况") == 3
    assert heading_level("2.1.3 分品类明细") == 3


def test_heading_level_allows_colon_but_rejects_sentences():
    # 冒号是标题的一部分：附录、岗位说明书标题都带冒号
    assert heading_level("十、附录一：财务报表摘要") == 2
    assert heading_level("附录一：数据口径说明") == 2
    assert heading_level("第五部分 岗位说明书：高级算法工程师（P-001）") == 2
    # 以「数字.数字」开头的正文句子仍然不是标题
    assert heading_level("449.10 元，较上年 431.80 元提升 4.0%。") == 0
    assert heading_level("2.1 发布会因雨延期，改到下周举行。") == 0


def test_clean_repeated_lines_removes_watermark_and_page_numbers():
    pages = [
        ["星辰商城 内部资料", "第 1 页", "正文甲。"],
        ["星辰商城 内部资料", "第 2 页", "正文乙。"],
        ["星辰商城 内部资料", "第 3 页", "正文丙。"],
    ]
    assert clean_repeated_lines(pages) == [["正文甲。"], ["正文乙。"], ["正文丙。"]]


def test_clean_repeated_lines_keeps_minority_table_header():
    # 表头只在 2/5 页出现，低于 80% 阈值，是正文不是水印
    pages = [["表头", "甲"], ["表头", "乙"], ["丙"], ["丁"], ["戊"]]
    cleaned = clean_repeated_lines(pages)
    assert cleaned[0] == ["表头", "甲"]
    assert cleaned[1] == ["表头", "乙"]


def test_real_pdf_contains_watermark_before_cleaning():
    """先证明原始文字层里确实有水印，否则下面"水印已删"的断言没有意义。"""
    from pypdf import PdfReader

    raw = "\n".join((page.extract_text() or "") for page in PdfReader(str(FIN_PDF)).pages[:2])
    assert "内部资料" in raw
    assert "第 1 页" in raw


def test_real_finance_pdf_cleaned_and_headings_restored():
    md = pdf_to_markdown(FIN_PDF, title="星辰商城 2025 年度财务分析报告")
    assert md.startswith("# 星辰商城 2025 年度财务分析报告")
    assert "内部资料" not in md           # 每页重复的水印被整行删掉
    assert "第 1 页" not in md
    assert "## 一、报告摘要" in md
    assert "## 十、附录一：财务报表摘要" in md   # 带冒号的标题也要还原
    assert "1,286,540.32" in md


def test_real_recruit_pdf_numbered_headings_restored():
    md = pdf_to_markdown(RECRUIT_PDF, title="星辰商城招聘管理制度与岗位说明书")
    assert "## 第二部分 招聘流程" in md
    assert "### 2.3 面试轮次" in md
    assert "## 第五部分 岗位说明书：高级算法工程师（P-001）" in md
    assert "试用期为 3 个月" in md


def test_real_docx_keeps_heading_styles_and_tables():
    md = docx_to_markdown(ORG_DOCX)
    assert md.startswith("# 星辰商城组织架构与部门职责手册")
    assert "## 第一章 总则" in md
    assert "双线汇报" in md
    # 表格要保留成 Markdown 行，不能只剩段落文字
    assert "| 一级单位 | 核心职责概述 | 负责人职级 | 汇报对象 | 关键 KPI |" in md
