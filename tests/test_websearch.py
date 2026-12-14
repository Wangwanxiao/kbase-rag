"""全网搜索兜底的纯逻辑测试：解析、错误、配置缺失、提示词契约。

不联网：httpx.post 用假响应替换；设置用 SimpleNamespace 顶替，
因为 config.settings 是 frozen dataclass，直接改属性会被拒绝。
"""

from types import SimpleNamespace

import pytest

from kbase import websearch
from kbase.llm import WEB_SYSTEM_PROMPT, build_web_messages
from kbase.websearch import MAX_SNIPPET_CHARS, WebHit, WebSearchError


def _fake_settings(**overrides):
    base = dict(
        llm_ready=True,
        llm_base_url="https://open.bigmodel.cn/api/paas/v4",
        llm_api_key="test-key",
        web_search_engine="search-prime",
        web_search_count=5,
        web_search_timeout=10,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class _Resp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_search_parses_dedupes_and_truncates(monkeypatch):
    monkeypatch.setattr(websearch, "settings", _fake_settings())
    calls = {}

    def fake_post(url, headers, json, timeout):
        calls.update(url=url, body=json, timeout=timeout)
        assert headers["Authorization"] == "Bearer test-key"
        return _Resp(200, {"search_result": [
            {"title": "来源一", "link": "https://a.example/1", "content": "正" * 900,
             "media": "示例网", "publish_date": "2026-12-01"},
            {"title": "重复链接", "link": "https://a.example/1", "content": "重复"},
            {"title": "", "link": "", "content": "没有链接的直接丢弃"},
        ]})

    monkeypatch.setattr(websearch.httpx, "post", fake_post)
    hits = websearch.search("测试问题")
    assert len(hits) == 1
    assert hits[0].title == "来源一"
    assert hits[0].link == "https://a.example/1"
    assert hits[0].media == "示例网"
    assert len(hits[0].snippet) == MAX_SNIPPET_CHARS
    assert calls["url"].endswith("/web_search")
    assert calls["body"]["search_engine"] == "search-prime"
    assert calls["body"]["count"] == 5


def test_search_raises_on_http_error_and_missing_key(monkeypatch):
    monkeypatch.setattr(websearch, "settings", _fake_settings())
    monkeypatch.setattr(
        websearch.httpx, "post",
        lambda *args, **kwargs: _Resp(429, {"error": {"message": "quota exceeded"}}),
    )
    with pytest.raises(WebSearchError) as err:
        websearch.search("测试问题")
    assert "429" in str(err.value)
    assert "quota" in str(err.value)

    monkeypatch.setattr(websearch, "settings", _fake_settings(llm_ready=False))
    with pytest.raises(WebSearchError):
        websearch.search("测试问题")


def test_build_web_messages_marks_external_sources():
    hits = [WebHit(title="标题A", link="https://a.example", snippet="摘要A",
                   media="媒体A", publish_date="2026-12-01")]
    messages = build_web_messages("问题A", hits)
    assert len(messages) == 2
    assert messages[0]["content"] == WEB_SYSTEM_PROMPT
    assert "非企业内部资料" in messages[0]["content"]
    assert "https://a.example" in messages[1]["content"]
    assert "[1]" in messages[1]["content"]

    with_feedback = build_web_messages("问题A", hits, feedback="只保留结论")
    assert len(with_feedback) == 3
    assert "只保留结论" in with_feedback[2]["content"]
