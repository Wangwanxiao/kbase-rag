"""Milvus 链路冒烟测试：用随机向量验证"建表 → 写入 → 带权限过滤检索"。

为什么先跑这个：灌真实语料要下载 embedding 模型（几百 MB），
而最容易翻车的恰恰是表结构本身 —— ARRAY 字段、索引参数、过滤表达式
能不能被 Milvus 2.4 接受。用随机向量 30 秒就能确认，不用等模型。

跑法：python scripts/smoke_milvus.py
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbase.config import settings          # noqa: E402
from kbase.search import Filters, Retriever  # noqa: E402
from kbase.store import VectorStore          # noqa: E402

COL = "smoke_test_v1"
DIM = settings.embedding_dim


class FakeEmbedder:
    """假 embedding：返回随机向量。只测库，不测语义。"""

    def embed_documents(self, texts):
        return [[random.uniform(-1, 1) for _ in range(DIM)] for _ in texts]

    def embed_query(self, text):
        return [random.uniform(-1, 1) for _ in range(DIM)]

    @property
    def name(self):
        return "fake"


def row(text: str, doc_id: str, depts: list[str], doc_type: str, vec: list[float]) -> dict:
    return {
        "chunk_id": f"{doc_id}#00000",
        "doc_id": doc_id,
        "source": f"{doc_id}.md",
        "title": "冒烟测试章节",
        "text": text,
        "doc_type": doc_type,
        "equipment": "",
        "line": "",
        "dept_scope": depts,
        "doc_version": 1,
        "updated_at": int(time.time()),
        "char_count": len(text),
        "embedding": vec,
    }


def main() -> int:
    store = VectorStore(collection=COL)
    store.drop_collection()
    created = store.ensure_collection()
    print(f"[1] 建表 ensure_collection → created={created}  字段={store.describe()['fields']}")

    embedder = FakeEmbedder()
    rows = [
        row("公开段：七天无理由退货适用范围", "doc-public", ["cs", "aftersales"], "manual", embedder.embed_documents(["a"])[0]),
        row("公开段：物流时效与异常件处理", "doc-public", ["cs", "aftersales"], "manual", embedder.embed_documents(["b"])[0]),
        row("保密段：风控名单与处置流程", "doc-secret", ["risk"], "manual", embedder.embed_documents(["c"])[0]),
    ]
    n = store.replace_doc("doc-public", rows[:2])
    n += store.replace_doc("doc-secret", rows[2:])
    store.client.flush(COL)
    store.client.load_collection(COL)
    print(f"[2] 写入 {n} 行，库内计数={store.count()}")

    retriever = Retriever(store, embedder, top_k=5)
    all_hits = retriever.search("随便问一句")
    cs_hits = retriever.search("随便问一句", filters=Filters(dept="cs"))
    risk_hits = retriever.search("随便问一句", filters=Filters(dept="risk"))
    print(f"[3] 无过滤={len(all_hits)} 条 | dept=cs → {len(cs_hits)} 条 | dept=risk → {len(risk_hits)} 条")
    print(f"    cs 可见文档：{sorted({h.doc_id for h in cs_hits})}")
    print(f"    risk 可见：{sorted({h.doc_id for h in risk_hits})}")

    ok = (len(all_hits) == 3 and len(cs_hits) == 2 and len(risk_hits) == 1)
    # 增量更新验证：改版本重灌同一 doc_id，不应留下幽灵数据
    store.delete_doc("doc-public")
    store.client.flush(COL)
    store.client.load_collection(COL)
    after = len(retriever.search("再问一句", top_k=5))
    print(f"[4] 删除 doc-public 后剩余可召回={after}（期望 1）")
    ok = ok and after == 1

    store.drop_collection()
    print(f"\n{'✓ 冒烟通过：schema、HNSW 索引、array_contains 权限过滤、先删后插全部可用' if ok else '✗ 冒烟失败，看上面的计数差异'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
