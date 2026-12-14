"""把 eval 产出的指标 JSON 渲染成 GitHub Step Summary 的 Markdown。

放在仓库里而不是写在 workflow 的 heredoc 里，是因为 YAML 块标量会保留相对缩进，
`<<'PY'` 的结束符 PY 前面带空格时 bash 认不出来，整个 step 会挂在语法错误上。
这个脚本纯标准库、不依赖 torch 和 Milvus，可以在 quality job 里秒级自测。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def render(d: dict) -> str:
    m = d["metrics"]
    k = d["k"]
    lines = [
        f"## 检索评测（ecom_golden_v2，样本 {d['n_cases']} 题）",
        "",
        f"- hit_rate@{k}：**{m['hit_rate_at_k']:.1%}**（分母 = 有答案的 {d['n_answerable']} 题）",
        f"- MRR：**{m['mrr']:.3f}**",
        f"- top1 关键词匹配：{m['top1_keyword_match']:.1%}",
        f"- 应拒答题 {m['n_abstention_cases']} 道，正确拒识 {m['abstention_correct']:.1%}",
        f"- 空召回率：{m['empty_recall_rate']:.1%}",
        "",
    ]

    missed = [c for c in d["cases"] if c["abstain_ok"] is None and not c["hit"]]
    if missed:
        lines.append("未命中明细：")
        lines += [f"- ✗ {c['question']}（期望 {', '.join(c['top_docs'])}）" for c in missed]
    else:
        lines.append("未命中明细：无")

    leaked = [c for c in d["cases"] if c["abstain_ok"] is False]
    if leaked:
        lines.append("")
        lines.append("语料里没有答案、但仍被放行（拒答判据要盯的就是这一项）：")
        for c in leaked:
            top1 = c["top_scores"][0] if c["top_scores"] else 0.0
            lines.append(f"- ⚠ {c['question']}（top1 相似度 {top1:.3f}）")

    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("用法：python scripts/ci_step_summary.py <metrics.json>", file=sys.stderr)
        return 2
    # 输出里有 ✗ ⚠ 和中文，Windows 控制台默认 GBK 会直接抛 UnicodeEncodeError。
    # CI 上本来就是 UTF-8，这一行只是为了本地也能照着 CONTRIBUTING 自测。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    d = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    sys.stdout.write(render(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
