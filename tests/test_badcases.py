"""Badcase 库的纯逻辑测试：只碰临时目录里的 SQLite，不连 Milvus、不调模型。"""

from __future__ import annotations

from kbase.badcases import BadcaseStore


def _store(tmp_path):
    return BadcaseStore(tmp_path / "badcases.db")


def _add(store, **overrides):
    payload = {
        "scenario": "ecom",
        "dept": "cs",
        "task": "kb_qa",
        "question": "退货流程是什么",
        "answer": "提交申请 → 寄回 → 验收 → 退款",
        "feedback": "",
        "hits": [],
    }
    payload.update(overrides)
    return store.add(**payload)


def test_add_and_list_newest_first(tmp_path):
    store = _store(tmp_path)
    first = _add(store)
    second = _add(store, question="写一段中年妈妈口播", task="koubo", feedback="太说教",
                  hits=[{"chunk_id": "c1", "title": "退货政策", "source": "refund.md", "score": 0.71}])
    cases = store.list()
    assert [case["id"] for case in cases] == [second["id"], first["id"]]
    assert cases[0]["hits"][0]["chunk_id"] == "c1"
    assert cases[0]["task"] == "koubo"


def test_filter_by_scenario_and_status(tmp_path):
    store = _store(tmp_path)
    ecom = _add(store)
    _add(store, scenario="legacy", dept="ops")
    assert [case["id"] for case in store.list(scenario="ecom")] == [ecom["id"]]
    assert store.list(status="fixed") == []

    assert store.set_status(ecom["id"], "fixed") is True
    assert [case["id"] for case in store.list(scenario="ecom", status="fixed")] == [ecom["id"]]
    assert store.set_status(9999, "fixed") is False


def test_limit_and_bad_hits_fallback(tmp_path):
    store = _store(tmp_path)
    for index in range(3):
        _add(store, question=f"问题 {index}")
    assert len(store.list(limit=2)) == 2

    # 手工写坏 hits 也不能把列表页带崩：读取时回退成空列表
    with store._conn() as conn:
        conn.execute("UPDATE badcases SET hits = 'not-json' WHERE id = 1")
    rows = store.list()
    assert all(isinstance(row["hits"], list) for row in rows)
