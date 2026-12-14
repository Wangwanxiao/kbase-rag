"""评测指标计算的单元测试。

锁定两条口径：
  1. hit_rate 的分母只算"知识库里确实有答案"的题；
  2. 无答案题的正确行为是"得分低"，算进拒答正确率而不是算成未命中。
"""

from __future__ import annotations

import pytest

from kbase.evaluator import ABSTAIN_SCORE_MAX, evaluate, validate_cases
from kbase.search import Hit


def hit(doc_id: str, score: float, text: str = "内容") -> Hit:
    return Hit(f"{doc_id}#000", doc_id, "标题", text, f"{doc_id}.md", "manual", "", "", score)


class FakeRetriever:
    """按 query 返回预设结果，用来做确定性的指标测试（不受模型随机性影响）。"""

    def __init__(self, table: dict[str, list[Hit]]) -> None:
        self.table = table

    def search(self, query: str, top_k: int | None = None, filters=None) -> list[Hit]:
        return self.table.get(query, [])[: (top_k or 5)]


CASES = [
    {"id": "a", "question": "有答案且命中排第2", "expect_doc_ids": ["target"], "expect_keywords": ["内容"]},
    {"id": "b", "question": "有答案但完全没命中", "expect_doc_ids": ["target"], "expect_keywords": []},
    {"id": "c", "question": "无答案题，正确低分", "expect_doc_ids": [], "answerable": False},
    {"id": "d", "question": "无答案题，误召回高分", "expect_doc_ids": [], "answerable": False},
]

TABLE = {
    "有答案且命中排第2": [hit("noise", 0.81), hit("target", 0.75)],
    "有答案但完全没命中": [hit("other1", 0.6), hit("other2", 0.55)],
    "无答案题，正确低分": [hit("irrelevant", 0.21)],
    "无答案题，误召回高分": [hit("irrelevant", 0.70)],
}


def test_hit_rate_denominator_excludes_unanswerable():
    report = evaluate(FakeRetriever(TABLE), CASES, k=5)
    assert report.answerable == 2
    # 2 道有答案题里只有 1 道命中 → 50%，而不是按 4 题算出的 25%
    assert report.hit_rate == 0.5
    assert report.n == 4


def test_mrr_uses_rank_of_first_expected_hit():
    report = evaluate(FakeRetriever(TABLE), CASES[:2], k=5)
    # 命中在第 2 位 → RR = 1/2；另一题未命中 → 0；平均 0.25
    assert report.mrr == 0.25


def test_abstention_is_scored_separately():
    report = evaluate(FakeRetriever(TABLE), CASES, k=5)
    assert report.abstain_total == 2
    # 一道低分（正确拒识）、一道高分（误召回）→ 50%
    assert report.abstain_ok_rate == 0.5
    abstain_flags = [c.abstain_ok for c in report.cases if c.abstain_ok is not None]
    assert abstain_flags == [True, False]


def test_unanswerable_cases_do_not_count_as_misses():
    report = evaluate(FakeRetriever(TABLE), CASES, k=5)
    for case in report.cases:
        if case.abstain_ok is not None:
            assert case.hit is False
            assert case.rank is None


def test_threshold_is_a_single_shared_constant():
    assert ABSTAIN_SCORE_MAX == 0.45
    assert 0 < ABSTAIN_SCORE_MAX < 1


def test_keyword_check_reads_top1_only():
    cases = [{"id": "k", "question": "有答案且命中排第2", "expect_doc_ids": ["target"], "expect_keywords": ["内容"]}]
    table = {"有答案且命中排第2": [hit("target", 0.9, "这里包含内容关键词")]}
    report = evaluate(FakeRetriever(table), cases, k=5)
    assert report.top1_keyword == 1.0


def test_keyword_hit_looks_at_all_top_k_hits():
    cases = [{"id": "k", "question": "q", "expect_doc_ids": ["target"], "expect_keywords": ["退款"]}]
    table = {"q": [hit("noise", 0.8, "无关"), hit("target", 0.7, "七天无理由退款")]}
    report = evaluate(FakeRetriever(table), cases, k=5)
    # 关键词只在第 2 条里：top1 算未命中，keyword_hit 算命中
    assert report.top1_keyword == 0.0
    assert report.keyword_hit == 1.0


def test_keyword_match_ignores_whitespace_in_corpus_layout():
    # golden 写「99元」，语料排版是「99 元」，子串匹配不应被空格坑掉
    cases = [{"id": "k", "question": "q", "expect_doc_ids": ["d"], "expect_keywords": ["满99元包邮"]}]
    table = {"q": [hit("d", 0.9, "订单实付金额满 99 元包邮")]}
    report = evaluate(FakeRetriever(table), cases, k=5)
    assert report.top1_keyword == 1.0
    assert report.keyword_hit == 1.0


def test_evidence_recall_measures_3gram_coverage():
    cases = [{"id": "e", "question": "q", "expect_doc_ids": ["d"], "evidence": ["退款七个工作日内到账"]}]
    half = "退款七个工作日内完成处理"
    table = {"q": [hit("d", 0.9, half)]}
    report = evaluate(FakeRetriever(table), cases, k=5)
    # 去空白后 10 字 → 8 个 3-gram，前 6 个（到"内"为止）被覆盖
    assert report.evidence_recall == 0.75
    assert report.n_evidence == 1
    assert report.cases[0].evidence_recall == 0.75


def test_evidence_recall_denominator_excludes_cases_without_evidence():
    cases = [
        {"id": "e", "question": "有答案且命中排第2", "expect_doc_ids": ["target"], "evidence": ["内容"]},
        {"id": "n", "question": "有答案但完全没命中", "expect_doc_ids": ["target"]},
    ]
    report = evaluate(FakeRetriever(TABLE), cases, k=5)
    # 证据不足 3 个字符的题不参与，而不是按 0 分拉低均值
    assert report.n_evidence == 0
    assert report.evidence_recall is None
    assert report.to_dict()["metrics"]["evidence_recall_at_k"] is None


# ── 标注数据校验（/cases/save 的守门员） ─────────────────────────────────
def test_validate_cases_accepts_real_golden_shape():
    validate_cases([{"id": "gs-1", "question": "q", "expect_doc_ids": ["d"],
                     "expect_keywords": ["k"], "evidence": ["e"], "answerable": True}])


@pytest.mark.parametrize(
    "cases",
    [
        [],                                                     # 空集
        [{"question": "缺 id"}],
        [{"id": "a"}],                                          # 缺 question
        [{"id": "a", "question": "q"}, {"id": "a", "question": "q2"}],   # id 重复
        [{"id": "a", "question": "   "}],                       # 问题全空白
        [{"id": "a", "question": "q", "expect_doc_ids": 42}],   # 数组字段类型错
        ["不是对象"],
    ],
)
def test_validate_cases_rejects_broken_payloads(cases):
    """保存前必须挡住这些 —— 写坏的文件会让下一次评测直接崩。"""
    with pytest.raises(ValueError):
        validate_cases(cases)
