"""纯逻辑单元测试：不连 Milvus、不下模型，CI 里 3 秒跑完。

为什么这么切：能把"不需要外部依赖的部分"独立测出来，CI 才跑得动、跑得便宜。
连 Milvus 的集成测试放在 smoke 脚本里单独触发，两者不要混。
"""

from __future__ import annotations

import re
from pathlib import Path

from kbase.chunking import CHUNK_SIZE, chunk_doc
from kbase.config import _hf_cache_has_model
from kbase.llm import LLMClient, _extract_citations, build_context
from kbase.loaders import load_doc, parse_front_matter
from kbase.search import Filters, Hit

# 从过滤表达式里把 array_contains(dept_scope, "<字面量>") 的值抓出来，转义也算在内
_ARRAY_LITERAL = re.compile(r'array_contains\(dept_scope,\s*"((?:\\.|[^"\\])*)"\)')


def _unescape(raw: str) -> str:
    return raw.replace('\\"', '"').replace("\\\\", "\\")

RAW = """---
doc_id: t-01
title: 测试手册
doc_type: manual
dept_scope: [cs, finance]
version: 7
---

## 第一节

内容甲。

## 第二节

内容乙，比甲长一点，用来验证切分单元。
"""


def test_front_matter_parses_types_and_list():
    meta, body = parse_front_matter(RAW)
    assert meta["doc_id"] == "t-01"
    assert meta["version"] == 7                      # 数字要变成 int，不是字符串
    assert meta["dept_scope"] == ["cs", "finance"]   # 方括号列表要变成 list
    assert body.startswith("## 第一节")
    assert "---" not in body.split("\n")[0]


def test_load_doc_fills_defaults():
    doc = load_doc(Path("tests/fixtures/minimal.md"))
    assert doc.meta["doc_type"] == "manual"          # 缺省补齐
    assert doc.meta["dept_scope"] == ["all"]
    assert doc.meta["version"] == 1


def test_chunk_respects_headings_and_adds_breadcrumb():
    doc = load_doc(Path("tests/fixtures/manual_sample.md"))
    chunks = chunk_doc(doc)
    assert chunks, "有正文却切出 0 块，说明切分器或 fixture 有问题"
    # 每块都应带上"文档标题 › 章节标题"，这是检索命中率的关键设计
    assert all("›" in c.text for c in chunks)
    assert all(c.chunk_id.startswith(doc.doc_id) for c in chunks)
    # 预算按 token 计；面包屑额外占少量 token
    assert all(c.meta["token_count"] <= CHUNK_SIZE + 32 for c in chunks)


def test_filter_expression_building_and_escaping():
    f = Filters(doc_type="case", dept='cs"idi')
    expr = f.to_expr()
    assert 'doc_type == "case"' in expr
    assert "array_contains(dept_scope," in expr
    assert '\\"' in expr          # 值内部的引号被转义，不会提前闭合字面量


def test_dept_value_is_literal_not_code():
    """向量库版的注入测试：恶意 dept 参数必须整体沦为"一个查不到的部门名"，
    而不是被解析成额外条件从而绕过权限过滤。"""
    evil = 'cs" or doc_id != "'
    expr = Filters(dept=evil).to_expr()
    match = _ARRAY_LITERAL.search(expr)
    assert match, f"没解析出字面量：{expr}"
    # 反转义后逐字等于原始输入 → 证明整段攻击串都待在引号里，只是值
    assert _unescape(match.group(1)) == evil
    assert " or " not in expr.replace(match.group(1), "")   # 没有游离出来的第二个条件


def test_empty_filters_produce_empty_expr():
    assert Filters().to_expr() == ""


def test_build_context_numbers_blocks_and_respects_budget():
    hits = [Hit(f"c{i}", f"d{i}", f"标题{i}", "内" * 900, f"s{i}.md", "manual", "", "", 0.8 - i * 0.1)
            for i in range(8)]
    ctx = build_context(hits, max_chars=2000)
    assert "[1]" in ctx and "[2]" in ctx
    # 超预算时必须截断，不能把 8 块全塞进去
    assert "[8]" not in ctx


def test_feedback_becomes_extra_turn_not_new_context():
    """重新生成时，修改意见单独成条；资料与问题那两条保持原样，引用编号才对得上。"""
    hits = [Hit("c1", "d1", "退货政策", "正文", "refund.md", "policy", "", "", 0.8)]
    client = LLMClient()
    base = client.build_messages("怎么退货", hits)
    with_feedback = client.build_messages("怎么退货", hits, feedback="只保留步骤")
    assert len(base) == 2
    assert with_feedback[:2] == base
    assert len(with_feedback) == 3
    assert "只保留步骤" in with_feedback[2]["content"]
    assert "编号引用" in with_feedback[2]["content"]


def test_extract_citations_only_keeps_valid_range():
    assert _extract_citations("按手册 [1] 与 [3] 处理，注意 [9] 是编的", n_hits=4) == [1, 3]


def test_hf_cache_detection_requires_snapshot(tmp_path, monkeypatch):
    # 目录名对但快照目录为空 = 没下完的半成品缓存，不能算"有模型"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert not _hf_cache_has_model("BAAI/bge-small-zh-v1.5")
    snapshot = tmp_path / "models--BAAI--bge-small-zh-v1.5" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    assert _hf_cache_has_model("BAAI/bge-small-zh-v1.5")
