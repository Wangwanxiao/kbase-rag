"""对比 single-shot 与 agent 循环在同一批多跳题上的表现。

只看三件事：拒没拒、引没引、花了多少（步数/延迟/token）。答案本身要人眼判，
脚本只负责把证据摆齐、落一份 JSON，方便复跑对比。

用法（服务已起，电商场景已灌库）：
    python scripts/agent_compare.py --base http://127.0.0.1:8090
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # GBK 控制台遇 '›' 之类的字符不该整个脚本崩掉

QUESTIONS = [
    {"id": "mh-1", "dept": "aftersales",
     "question": "商品退货后，下单时使用的优惠券会退回吗？会员积分会扣回吗？"},
    {"id": "mh-2", "dept": "aftersales",
     "question": "生鲜商品收到时已经变质，运费由谁承担？怎么申请退款？"},
    {"id": "mh-3", "dept": "member",
     "question": "会员积分兑换的优惠券，可以和满减活动叠加使用吗？"},
    {"id": "mh-4", "dept": "cs",
     "question": "订单超时未支付被自动取消后，使用的优惠券会返还吗？"},
    {"id": "mh-5", "dept": "aftersales",
     "question": "保修期内换货的运费谁出？和七天无理由退货的运费规则一样吗？"},
]


def _post(client: httpx.Client, path: str, body: dict) -> dict:
    started = time.perf_counter()
    resp = client.post(path, json=body)
    elapsed = int((time.perf_counter() - started) * 1000)
    out = {"http": resp.status_code, "wall_ms": elapsed}
    if resp.status_code == 200:
        data = resp.json()
        out.update({
            "abstained": data.get("abstained"),
            "answer": (data.get("answer") or "")[:300],
            "citations": data.get("citations"),
            "n_hits": len(data.get("hits") or []),
            "steps": [f"{s['action']}({s.get('query') or ''})" for s in data.get("steps") or []],
            "reported_ms": data.get("latency_ms"),
            "tokens": data.get("tokens"),
        })
    else:
        out["detail"] = resp.text[:200]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8090")
    parser.add_argument("--scenario", default="ecom")
    parser.add_argument("--out", default="reports/agent_compare.json")
    args = parser.parse_args()

    rows = []
    with httpx.Client(base_url=args.base, timeout=180) as client:
        for q in QUESTIONS:
            body = {"question": q["question"], "scenario": args.scenario, "dept": q["dept"]}
            single = _post(client, "/query", body)
            loop = _post(client, "/agent/query", body)
            rows.append({"id": q["id"], "question": q["question"], "dept": q["dept"],
                         "single": single, "agent": loop})
            print(f"\n=== {q['id']} {q['question']}")
            for label in ("single", "agent"):
                r = rows[-1][label]
                print(f"  {label:<6} http={r['http']} abstain={r.get('abstained')} "
                      f"hits={r.get('n_hits')} citations={r.get('citations')} "
                      f"wall={r['wall_ms']}ms tokens={r.get('tokens')}")
                if r.get("steps"):
                    print(f"         steps: {' -> '.join(r['steps'])}")
                print(f"         answer: {(r.get('answer') or r.get('detail') or '')[:150]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n落盘：{out}")


if __name__ == "__main__":
    main()
