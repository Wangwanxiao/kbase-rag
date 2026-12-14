"""离线评测：给检索质量打分，让"优化"有依据而不是凭感觉。

所有指标由人工标注的 golden set 算出，口径固定、结果可复现：
  hit_rate@k  前 k 条召回里，有没有一条来自"标准答案所在文档"。最直观。
  mrr         第一条命中的排名的倒数取平均。衡量"命中得靠不靠前"。
  top1_keyword 第 1 条里是否出现期望关键词。近似"上下文精度"，
              context_precision 的正式口径由 RAGAS 在生成层评测里算。
  keyword_hit@k 前 k 条里任意一条出现期望关键词。multi_hop 题的证据分散在多个块里，
              只看 top1 会低估，所以补这一项。
  evidence_recall@k 标注证据句的字符 3-gram 在前 k 条上下文里的覆盖率，衡量"答案句有没有
              被完整召回"。golden 没标 evidence 的题不参与，分母单独报出来。

注意：golden set 里故意放了 expect_doc_ids 为空的题目（文档里确实没答案）。
这类题用来测"该拒答时有没有拒答"，是幻觉控制的关键指标。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings
from .search import Filters, Hit, Retriever

# 拒答阈值：召回里最高相似度低于这个值，就认为"知识库里没有相关材料"，
# 下游应走拒答/转人工，而不是硬让模型编一个答案。
# 0.45 是 bge-small + COSINE 下的经验起点，M3 会画 PR 曲线正式标定它。
ABSTAIN_SCORE_MAX = 0.45


@dataclass
class CaseResult:
    case_id: str
    question: str
    hit: bool
    rank: int | None
    top1_keyword_ok: bool
    top_scores: list[float] = field(default_factory=list)
    top_docs: list[str] = field(default_factory=list)
    # None 表示这道题本来就有答案，不参与"拒答是否正确"统计
    abstain_ok: bool | None = None
    keyword_hit: bool = False
    evidence_recall: float | None = None


@dataclass
class EvalReport:
    k: int
    n: int
    hit_rate: float
    mrr: float
    top1_keyword: float
    empty_rate: float
    cases: list[CaseResult]
    answerable: int = 0
    abstain_total: int = 0
    abstain_ok_rate: float = 0.0
    keyword_hit: float = 0.0
    evidence_recall: float | None = None
    n_evidence: int = 0

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "n_cases": self.n,
            "n_answerable": self.answerable,
            "metrics": {
                # 命中率的分母只算"知识库里确实有答案"的题，否则数字无法解释
                "hit_rate_at_k": round(self.hit_rate, 4),
                "mrr": round(self.mrr, 4),
                "top1_keyword_match": round(self.top1_keyword, 4),
                "keyword_hit_at_k": round(self.keyword_hit, 4),
                "evidence_recall_at_k": None if self.evidence_recall is None else round(self.evidence_recall, 4),
                "n_evidence_cases": self.n_evidence,
                "empty_recall_rate": round(self.empty_rate, 4),
                "abstention_correct": round(self.abstain_ok_rate, 4),
                "n_abstention_cases": self.abstain_total,
            },
            "cases": [vars(c) for c in self.cases],
        }


def validate_cases(cases: list[dict]) -> None:
    """校验标注数据。保存 golden 前必须先过这一关，否则写坏的文件会让下次评测直接崩。"""
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases 必须是非空数组")
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or "id" not in case or "question" not in case:
            raise ValueError(f"golden case 缺少 id/question：{case!r}")
        case_id = str(case["id"])
        if case_id in seen:
            raise ValueError(f"id 重复：{case_id}")
        seen.add(case_id)
        if not str(case["question"]).strip():
            raise ValueError(f"{case_id} 的 question 是空的")
        for key in ("expect_doc_ids", "expect_keywords", "evidence"):
            value = case.get(key)
            if value is not None and not isinstance(value, (list, tuple, str)):
                raise ValueError(f"{case_id} 的 {key} 应为数组")


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    validate_cases(cases)
    return cases


def _normalize(text: str) -> str:
    return re.sub(r"[\s*`#|]", "", text)


def _flatten(value) -> list[str]:
    """golden 的 evidence 既可能是 [str] 也可能是 [[str], [str]]，统一摊平。"""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_flatten(item))
        return out
    return [str(value)]


def evidence_recall_of(case: dict, hits: list[Hit]) -> float | None:
    evidence = _normalize("".join(_flatten(case.get("evidence") or [])))
    if len(evidence) < 3:
        return None
    grams = {evidence[i : i + 3] for i in range(len(evidence) - 2)}
    context = _normalize(" ".join(hit.text for hit in hits))
    return sum(1 for gram in grams if gram in context) / len(grams)


def _compact(text: str) -> str:
    # golden 关键词写「99元」，语料排版是「99 元」——按原文子串匹配会把排版差异误判成检索失败
    return re.sub(r"\s+", "", text)


def evaluate(retriever: Retriever, cases: list[dict], k: int) -> EvalReport:
    results: list[CaseResult] = []
    hits_total = 0
    rr_total = 0.0
    kw_total = 0
    kw_hit_total = 0
    ev_total = 0.0
    ev_n = 0
    empty_total = 0
    answerable_n = 0
    abstain_total = 0
    abstain_ok_total = 0

    for case in cases:
        filters = Filters(
            doc_type=case.get("doc_type"),
            equipment=case.get("equipment"),
            line=case.get("line"),
            dept=case.get("dept"),
        )
        expect_docs = set(case.get("expect_doc_ids") or [])
        keywords = [_compact(w).lower() for w in (case.get("expect_keywords") or [])]
        # answerable=False 的题：知识库里确实没有答案，期望行为是"召回得分很低"
        answerable = case.get("answerable", True)

        hits: list[Hit] = retriever.search(case["question"], top_k=k, filters=filters)
        if not hits:
            empty_total += 1

        rank: int | None = None
        for idx, hit in enumerate(hits, start=1):
            if hit.doc_id in expect_docs:
                rank = idx
                break

        top1_kw_ok = bool(hits) and (not keywords or any(w in _compact(hits[0].text).lower() for w in keywords))
        kw_hit = bool(hits) and (not keywords or any(w in _compact(h.text).lower() for h in hits for w in keywords))
        best_score = hits[0].score if hits else 0.0

        if answerable:
            answerable_n += 1
            hit_ok = rank is not None
            hits_total += int(hit_ok)
            rr_total += (1.0 / rank) if rank else 0.0
            kw_total += int(top1_kw_ok)
            kw_hit_total += int(kw_hit)
            ev = evidence_recall_of(case, hits)
            if ev is not None:
                ev_n += 1
                ev_total += ev
            abstain_ok: bool | None = None
        else:
            abstain_total += 1
            # 判据：最高相似度低于阈值 = 检索层认出了"我没有相关资料"，下游据此走拒答
            abstain_ok = best_score < ABSTAIN_SCORE_MAX
            abstain_ok_total += int(abstain_ok)
            hit_ok = False

        results.append(
            CaseResult(
                case_id=case["id"],
                question=case["question"],
                hit=hit_ok,
                rank=rank,
                top1_keyword_ok=top1_kw_ok,
                top_scores=[round(h.score, 4) for h in hits],
                top_docs=[h.doc_id for h in hits],
                abstain_ok=abstain_ok,
                keyword_hit=answerable and kw_hit,
                evidence_recall=ev if answerable else None,
            )
        )

    n_answerable = max(answerable_n, 1)
    n_all = max(len(cases), 1)
    return EvalReport(
        k=k,
        n=len(cases),
        hit_rate=hits_total / n_answerable,
        mrr=rr_total / n_answerable,
        top1_keyword=kw_total / n_answerable,
        empty_rate=empty_total / n_all,
        answerable=answerable_n,
        abstain_total=abstain_total,
        abstain_ok_rate=(abstain_ok_total / abstain_total) if abstain_total else 1.0,
        keyword_hit=kw_hit_total / n_answerable,
        evidence_recall=(ev_total / ev_n) if ev_n else None,
        n_evidence=ev_n,
        cases=results,
    )


def run_eval(retriever: Retriever, golden: str = "ecom_golden_v2.json", k: int | None = None) -> EvalReport:
    path = settings.eval_dir / golden
    if not path.exists():
        raise SystemExit(f"找不到评测集：{path}")
    return evaluate(retriever, load_cases(path), k or settings.top_k)
