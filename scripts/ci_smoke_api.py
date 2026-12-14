"""容器全栈起来后的接口冒烟：检索必须真出结果，且权限下推必须生效。

同样从 workflow 的 heredoc 里挪出来（YAML 缩进会让 `<<'PY'` 的结束符失效）。
纯标准库，本地 `docker compose --profile app up` 之后可以直接复用这一条命令。

场景是电商（compose 里 MILVUS_COLLECTION=ecom_docs_v1）：
- 用 cs 能看到的退货政策题证明检索链路通；
- 用只对 finance 可见的年度财务报告做权限对照 —— 同一道题以 cs 身份
  问不出这篇文档、以 finance 身份能问出来，才说明 filter 真的下推了。
只验"问不出"是不够的：文档根本检索不到时也会"问不出"。
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

FINANCE_ONLY_DOC = "ecom-fin-2025"          # dept_scope 只有 finance
RETURNS_QUESTION = "七天无理由退货的时限是多久？"
FINANCE_QUESTION = "2025年度财务分析报告的营业收入是多少？"


def get_json(base_url: str, path: str) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=60) as resp:
        return json.load(resp)


def query(base_url: str, question: str, dept: str) -> dict:
    body = {"question": question, "top_k": 5, "dept": dept, "scenario": "ecom"}
    req = urllib.request.Request(
        f"{base_url}/query",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def main() -> int:
    base_url = os.environ.get("KB_BASE_URL", "http://127.0.0.1:8081")

    health = get_json(base_url, "/health")
    if health.get("primary_scenario") != "ecom":
        print(f"FAIL 主场景是 {health.get('primary_scenario')!r}，冒烟脚本按电商语料编写", file=sys.stderr)
        return 1

    hits = query(base_url, RETURNS_QUESTION, "cs")["hits"]
    print(f"[cs] 退货题 hits={len(hits)} top1={hits[0]['doc_id'] if hits else '-'}")
    if not hits:
        print("FAIL 容器内检索返回空，多半是向量库连接或模型缓存卷的问题", file=sys.stderr)
        return 1

    cs_docs = [h["doc_id"] for h in query(base_url, FINANCE_QUESTION, "cs")["hits"]]
    print(f"[cs] 财务题 hits={len(cs_docs)} docs={cs_docs}")
    if FINANCE_ONLY_DOC in cs_docs:
        print(f"FAIL dept=cs 召回了 {FINANCE_ONLY_DOC}，权限下推失效", file=sys.stderr)
        return 1

    fin_docs = [h["doc_id"] for h in query(base_url, FINANCE_QUESTION, "finance")["hits"]]
    print(f"[finance] 财务题 hits={len(fin_docs)} docs={fin_docs}")
    if FINANCE_ONLY_DOC not in fin_docs:
        print(f"FAIL dept=finance 也没召回 {FINANCE_ONLY_DOC}，权限下推的对照不成立", file=sys.stderr)
        return 1

    print("OK 检索有结果，且 finance 专属文档只对 finance 可见")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
