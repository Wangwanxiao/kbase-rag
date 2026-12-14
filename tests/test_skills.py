"""任务路由与口播 skill 的纯逻辑测试：不连库、不调模型、不依赖 MCP SDK。

badcase 的根因是任务类型判断错误，不是检索失败，所以这一层必须单独锁住：
口播需求不能掉回知识问答链，无关需求也不能被硬塞骨架。
"""

from __future__ import annotations

import pytest

from kbase.skills import (
    build_koubo_messages,
    format_koubo_request,
    load_skeletons,
    route_task,
    select_skeletons,
)


def test_route_koubo_by_intent() -> None:
    assert route_task("中年妈妈 口播 励志 生成一段文字") == "koubo"
    assert route_task("帮我写一段新品文案") == "koubo"


@pytest.mark.parametrize("question", ["退换货政策是什么", "活动满减怎么算", "发票怎么开"])
def test_route_kb_qa_by_default(question: str) -> None:
    assert route_task(question) == "kb_qa"


def test_explicit_task_wins() -> None:
    assert route_task("退换货政策是什么", "koubo") == "koubo"
    assert route_task("中年妈妈 口播 励志", "kb_qa") == "kb_qa"
    # auto 等同不指定，仍按意图判断
    assert route_task("任意问题", "auto") == "kb_qa"


def test_unknown_task_raises() -> None:
    with pytest.raises(ValueError):
        route_task("随便问点什么", "chat")


def test_skeleton_library_schema() -> None:
    rows = load_skeletons()
    assert len(rows) >= 5
    assert len({row["id"] for row in rows}) == len(rows)
    required = {"id", "type", "theme", "audience", "tone", "duration_seconds", "outline",
                "hook", "body", "turn", "cta", "ad_slots", "tags"}
    for row in rows:
        assert required <= row.keys()
        assert row["ad_slots"]
        assert {"position", "type", "hint"} <= row["ad_slots"][0].keys()


def test_select_prefers_matching_skeleton() -> None:
    picked = select_skeletons("中年妈妈 口播 励志 生成一段文字")
    assert picked[0]["id"] == "ks-001"
    # 一次口播只沿一条叙事线走，默认只选一条
    assert len(picked) == 1


def test_ad_slot_only_when_requested() -> None:
    no_ad = build_koubo_messages(question="中年妈妈 口播 励志", references="x")
    assert "需求未要求广告" in no_ad[1]["content"]
    with_ad = build_koubo_messages(question="中年女性 服饰带货口播", references="x")
    assert "需求未要求广告" not in with_ad[1]["content"]


def test_select_returns_empty_when_nothing_matches() -> None:
    # 宁可不给参考，也不要把不相关骨架塞进提示词
    assert select_skeletons("发票抬头怎么修改") == []


def test_koubo_messages_contract() -> None:
    messages = build_koubo_messages(
        question="中年妈妈 口播 励志 生成一段文字",
        references="[1] 某文档\n……",
        feedback="直接给口播稿，不要解释",
    )
    system = messages[0]["content"]
    assert messages[0]["role"] == "system"
    assert "直接输出口播稿正文" in system
    assert "根据资料" in system  # 规则里明确列为禁止的元话语

    user = messages[1]["content"]
    assert "【素材骨架】" in user
    assert "ks-001" in user
    assert "叙事线" in user
    assert "人到中年才明白" not in user  # 骨架原句不入提示词，否则模型会照抄
    assert "直接给口播稿" in user
    assert "250–320 字" in user
    assert "【参考资料】" in user


def test_format_koubo_request() -> None:
    text = format_koubo_request("励志", "中年妈妈", "沉稳", 60, "服饰")
    assert "主题：励志" in text
    assert "受众：中年妈妈" in text
    assert "时长：60 秒" in text
    assert "广告植入：服饰" in text
