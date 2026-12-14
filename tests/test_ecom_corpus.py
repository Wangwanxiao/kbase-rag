"""电商语料与黄金集的一致性检查。

防的是"改了语料忘了改 golden"这类静默漂移：doc_id 对不上、部门拼错、
reject 题被误标成有答案，都会在跑评测之前就红。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from kbase.chunking import CHUNK_OVERLAP_RATIO, CHUNK_SIZE, chunk_doc
from kbase.loaders import RawDoc, iter_doc_files, load_doc, load_meta_index

DOCS = Path("data/ecom/docs")
GOLDEN = Path("eval/ecom_golden_v2.json")
DEPTS = {"cs", "aftersales", "logistics", "member", "risk", "finance", "hr", "ops"}
CASE_TYPES = {"fact": 13, "multi_hop": 11, "adversarial": 8, "aggregate": 3, "reject": 2}


@lru_cache(maxsize=1)
def _docs():
    index = load_meta_index(DOCS)
    return tuple(load_doc(path, index) for path in iter_doc_files(DOCS))


def test_corpus_has_13_unique_docs_with_valid_depts():
    docs = _docs()
    assert len(docs) == 13
    ids = [doc.doc_id for doc in docs]
    assert len(ids) == len(set(ids))
    for doc in docs:
        assert doc.body.strip(), doc.doc_id
        assert doc.meta["dept_scope"], doc.doc_id
        assert set(doc.meta["dept_scope"]) <= DEPTS, doc.doc_id


def test_binary_docs_take_metadata_from_sidecar():
    by_id = {doc.doc_id: doc for doc in _docs()}
    assert set(by_id["ecom-fin-2025"].meta["dept_scope"]) == {"finance"}
    assert set(by_id["ecom-hr-recruit"].meta["dept_scope"]) == {"hr"}
    assert set(by_id["ecom-org"].meta["dept_scope"]) == DEPTS
    for doc_id in ("ecom-fin-2025", "ecom-org", "ecom-hr-recruit", "ecom-hr-attendance", "ecom-ops-2025"):
        assert by_id[doc_id].body.startswith("# "), doc_id


def test_golden_set_matches_corpus():
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert len(cases) == 37
    assert len({case["id"] for case in cases}) == 37
    assert {kind: sum(case["case_type"] == kind for case in cases) for kind in CASE_TYPES} == CASE_TYPES

    doc_ids = {doc.doc_id for doc in _docs()}
    for case in cases:
        assert set(case["expect_doc_ids"]) <= doc_ids, case["id"]
        assert case["dept"] is None or case["dept"] in DEPTS, case["id"]

    rejects = [case for case in cases if not case["answerable"]]
    assert [case["id"] for case in rejects] == ["gs-017", "gs-018"]
    assert all(case["expect_doc_ids"] == [] and case["expect_keywords"] == [] for case in rejects)

    answerable = [case for case in cases if case["answerable"]]
    assert all(case["expect_doc_ids"] and case["expect_keywords"] for case in answerable)


def test_long_pdf_chunks_respect_budget_and_keep_overlap():
    recruit = next(doc for doc in _docs() if doc.doc_id == "ecom-hr-recruit")
    # overlap 机制本身仍要可用：默认参数由网格选为 0%，这里显式打开验证它确实生效
    chunks = chunk_doc(recruit, overlap_ratio=0.1)
    assert len(chunks) > 10
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.chunk_id.startswith("ecom-hr-recruit#")
        assert "›" in chunk.text
        # 预算单位是 token；面包屑会额外占几个 token，留一点余量
        assert chunk.meta["token_count"] <= CHUNK_SIZE + 32

    overlapped = 0
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        if prev.title != cur.title:
            continue
        prev_body = prev.text.split("\n", 1)[-1]
        cur_body = cur.text.split("\n", 1)[-1]
        # overlap 按 token 计算，字符数不固定：用是否存在公共连续片段判定
        tail = prev_body[-24:]
        if tail and tail[:12] in cur_body:
            overlapped += 1
    assert overlapped > 0, "长章节之间必须有 overlap，否则答案容易被切刀劈开"


def test_all_chunks_fit_embedding_window():
    """超过 512 token 的块在编码时会被静默截断：尾部进了索引却不在向量里。

    这是压力语料要抓的核心 badcase —— DOCX 表格行间带空行，
    早期整表保护漏掉它们，两张表分别撑出 786 / 1332 token 的块。
    """
    for doc in _docs():
        for chunk in chunk_doc(doc):
            assert chunk.meta["token_count"] <= 512, f"{doc.doc_id} {chunk.chunk_id} 超出 embedding 上限"


def test_recursive_split_never_splits_amounts():
    """金额被劈成两半时两块都像噪声。按中文句号切，金额应完整留在同一块。"""
    sentence = "2025 年营业收入 1,286,540.32 万元，同比增长 18.7%。"
    doc = RawDoc(
        doc_id="t-amount", title="金额测试", body=sentence * 40,
        path="tests/fixtures/amount.md", meta={"doc_type": "manual", "equipment": "通用",
                                              "line": "未标注", "dept_scope": ["cs"], "version": 1},
    )
    chunks = chunk_doc(doc, chunk_tokens=100)
    assert len(chunks) > 1
    for chunk in chunks:
        if "1,286" in chunk.text:
            assert "1,286,540.32" in chunk.text, "金额被从中间劈开了"


def test_token_overlap_between_pieces():
    doc = RawDoc(
        doc_id="t-overlap", title="重叠测试", body="句子。" * 1200,
        path="tests/fixtures/overlap.md", meta={"doc_type": "manual", "equipment": "通用",
                                              "line": "未标注", "dept_scope": ["cs"], "version": 1},
    )
    chunks = chunk_doc(doc, chunk_tokens=100, overlap_ratio=CHUNK_OVERLAP_RATIO)
    assert len(chunks) >= 3
    assert all(chunk.meta["token_count"] <= 132 for chunk in chunks)
    assert chunks[1].meta["overlap_ratio"] == CHUNK_OVERLAP_RATIO
