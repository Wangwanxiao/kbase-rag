"""生成层评测（RAGAS）：检索照旧、生成照旧，多请一位「阅卷老师」给答案打分。

和 evaluator.py 的分工：
- evaluator：检索层（hit@k / MRR / evidence_recall），不进 LLM，秒级，CI 门禁用它；
- 本脚本：生成层（faithfulness / answer_relevancy / context precision / context recall），
  要 LLM 当裁判，分钟级、有费用、有波动，**发版前手动跑**，不进 CI 主门禁。

用法：
  python scripts/ragas_eval.py --golden ecom_golden_v2.json --limit 3   # 小样本试跑
  python scripts/ragas_eval.py --golden ecom_golden_v2.json             # 全量

前置：.env 里 LLM_API_KEY 可用（judge 用同一个智谱 GLM，免费档即可）；
      .env 里有 LANGFUSE_* 时，本脚本的每次生成也会顺带上报 trace（可选）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kbase.api import ABSTAIN_THRESHOLD  # noqa: E402 与线上同一道拒答闸门
from kbase.config import settings  # noqa: E402
from kbase.evaluator import load_cases  # noqa: E402
from kbase.llm import LLMClient  # noqa: E402
from kbase.pipeline import build_stack  # noqa: E402
from kbase.search import Filters  # noqa: E402


def build_judge():
    """RAGAS 的裁判模型：直接复用智谱的 OpenAI 兼容接口。"""
    from openai import OpenAI
    from ragas.llms import llm_factory

    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    return llm_factory(settings.llm_model, client=client)


def build_ragas_embeddings(embedder):
    """把项目里的本地 bge 包成 RAGAS 认识的 embeddings。

    注意这里查询向量**不加**检索指令前缀：RAGAS 算的是泛语义相似度，
    不是「拿这个句子去检索文章」，加检索前缀反而偏了。
    """
    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    class _LocalEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embedder.embed_documents(texts)

        def embed_query(self, text: str) -> list[float]:
            return embedder.embed_documents([text])[0]

    return LangchainEmbeddingsWrapper(_LocalEmbeddings())


def collect_samples(cases: list[dict], *, retriever, llm: LLMClient,
                    k: int, limit: int | None) -> tuple[list, list[dict], dict]:
    """跑现成 pipeline 收集 (问题, 答案, 上下文)；拒答与不可回答的题不进打分。"""
    from ragas.dataset_schema import SingleTurnSample

    samples, skipped, stats = [], [], {"total": 0, "evaluated": 0, "unanswerable": 0, "abstained": 0}
    selected = cases if limit is None else cases[:limit]
    for case in selected:
        stats["total"] += 1
        if not case.get("answerable", True):
            stats["unanswerable"] += 1
            skipped.append({"id": case.get("id"), "reason": "unanswerable"})
            continue
        hits = retriever.search(case["question"], top_k=k,
                                filters=Filters(dept=case.get("dept") or None))
        best = hits[0].score if hits else 0.0
        if not hits or best < ABSTAIN_THRESHOLD:
            stats["abstained"] += 1
            skipped.append({"id": case.get("id"), "reason": "abstained", "top1": round(best, 4)})
            continue
        answer = llm.answer_messages(
            llm.build_messages(case["question"], hits),
            n_hits=len(hits),
            meta={"eval": "ragas", "case_id": case.get("id"),
                  "top1": round(best, 4), "n_hits": len(hits), "dept": case.get("dept")},
        )
        samples.append(SingleTurnSample(
            user_input=case["question"],
            response=answer.text,
            retrieved_contexts=[hit.text for hit in hits],
            reference=case.get("expected_answer") or None,
        ))
        stats["evaluated"] += 1
        print(f"[{stats['total']}/{len(selected)}] {case.get('id')} top1={best:.3f} "
              f"chars={len(answer.text)}", file=sys.stderr, flush=True)
    return samples, skipped, stats


def run_ragas(samples, embedder, workers: int):
    """四科打分。引用类指标需要 golden 的 expected_answer 当参考。

    这里刻意用 ragas 0.4 的兼容层 API（ragas.metrics / LangchainEmbeddingsWrapper，
    有 DeprecationWarning 但行为稳定）。1.0 移除后按 ragas.metrics.collections 迁移，
    新指标要求把 llm/embeddings 显式注入构造器，届时 build_judge 的返回值可直接传入。
    """
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    dataset = EvaluationDataset(samples=samples)
    return evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=build_judge(),
        embeddings=build_ragas_embeddings(embedder),
        # 免费档接口并发一高就 429，重试等待会把总时长拖到不可控；限 4 路、最多重试 3 次
        run_config=RunConfig(max_workers=workers, timeout=180, max_retries=3),
        raise_exceptions=False,
        show_progress=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS 生成层离线评测")
    parser.add_argument("--golden", default="ecom_golden_v2.json", help="eval/ 下的 golden 文件名")
    parser.add_argument("--collection", default=None, help="默认取配置的 collection")
    parser.add_argument("--k", type=int, default=None, help="检索条数，默认 settings.top_k")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条，试跑用")
    parser.add_argument("--workers", type=int, default=4, help="RAGAS 打分并发数（免费档别调高）")
    parser.add_argument("--out", default=None, help="结果 JSON 路径，默认 reports/ragas_<golden>_<时间>.json")
    args = parser.parse_args()

    collection = args.collection or settings.collection
    k = args.k or settings.top_k
    golden_path = settings.eval_dir / args.golden
    if not golden_path.exists():
        raise SystemExit(f"找不到评测集：{golden_path}")
    cases = load_cases(golden_path)

    llm = LLMClient()
    if not llm.configured:
        raise SystemExit("LLM 未配置（.env 的 LLM_API_KEY），RAGAS 需要裁判模型，先配好再跑")

    from kbase import tracing
    try:
        _store, embedder, retriever = build_stack(collection=collection)  # 全程只装一次模型
        samples, skipped, stats = collect_samples(
            cases, retriever=retriever, llm=llm, k=k, limit=args.limit)
        if not samples:
            raise SystemExit("没有可打分的样本（全部拒答或不可回答）")
        result = run_ragas(samples, embedder, args.workers)
    finally:
        tracing.flush()

    frame = result.to_pandas()
    summary = frame.select_dtypes("number").mean(numeric_only=True).round(4).to_dict()
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "golden": args.golden,
        "collection": collection,
        "k": k,
        "judge_model": settings.llm_model,
        "stats": stats,
        "summary": summary,
        "skipped": skipped,
        "samples": json.loads(frame.to_json(orient="records", force_ascii=False)),
    }
    out_path = Path(args.out) if args.out else (
        ROOT / "reports" / f"ragas_{Path(args.golden).stem}_{datetime.now():%Y%m%d-%H%M%S}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== RAGAS 生成层评测 ==")
    print(f"样本：评估 {stats['evaluated']} / 跳过 {stats['abstained']} 拒答 + {stats['unanswerable']} 不可回答")
    for metric, value in summary.items():
        print(f"  {metric}: {value}")
    print(f"明细已写入：{out_path}")


if __name__ == "__main__":
    main()
