"""全网搜索兜底：知识库拒答后，用户二次确认才走到这里。

为什么用智谱的独立 Web Search API（/web_search）而不是 chat 的 web_search 内置工具：
实测内置工具只回答案、不回来源清单，没法把标题和链接摆给用户核对。
这个项目的底线是"每条结论可溯源"，所以宁可自己搜、自己拼提示词。

三个边界（都是刻意的）：
1. 只有 `scope=web` 才会调用；普通问答永远不触发，成本可控。
2. 演示档在 API 层直接 403 —— 这是按次计费的外部调用，公网入口放开
   会被人刷成本。
3. 搜索结果进提示词前截断摘要；外网内容不可信（时效、错误、提示注入），
   提示词里明确要求只据此作答、标注来源，并在答案开头声明"非内部资料"。

换搜索供应商时只改这一个文件：`search()` 的入参出参契约不变。
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from .config import settings

# 单条摘要进提示词的长度上限：5 条 × 400 字 ≈ 2000 字，可控且够模型判断相关性
MAX_SNIPPET_CHARS = 400


class WebSearchError(RuntimeError):
    """外部搜索失败（网络不通、鉴权失败、平台限流），统一归到这里。"""


@dataclass
class WebHit:
    title: str
    link: str
    snippet: str
    media: str = ""
    publish_date: str = ""


def search(query: str, count: int | None = None) -> list[WebHit]:
    """调 Web Search API，返回去重后的来源列表；失败抛 WebSearchError。"""
    if not settings.llm_ready:
        raise WebSearchError("LLM 未配置，无法调用全网搜索")
    top = count or settings.web_search_count
    resp = httpx.post(
        f"{settings.llm_base_url.rstrip('/')}/web_search",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "search_engine": settings.web_search_engine,
            "search_query": query,
            "count": top,
        },
        timeout=settings.web_search_timeout,
    )
    if resp.status_code != 200:
        try:
            message = resp.json().get("error", {}).get("message") or ""
        except ValueError:
            message = ""
        raise WebSearchError(
            f"全网搜索失败（HTTP {resp.status_code}）{('：' + message) if message else ''}"
        )

    rows = resp.json().get("search_result") or []
    hits: list[WebHit] = []
    seen: set[str] = set()
    for row in rows:
        link = str(row.get("link") or "").strip()
        if not link or link in seen:
            continue
        seen.add(link)
        hits.append(
            WebHit(
                title=str(row.get("title") or "未命名来源").strip(),
                link=link,
                snippet=" ".join(str(row.get("content") or "").split())[:MAX_SNIPPET_CHARS],
                media=str(row.get("media") or "").strip(),
                publish_date=str(row.get("publish_date") or "").strip(),
            )
        )
        if len(hits) >= top:
            break
    return hits
