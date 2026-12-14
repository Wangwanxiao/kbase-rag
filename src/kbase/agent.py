"""ReAct-lite：把检索从「固定查一次」改成「想 → 调工具 → 看结果」的多步循环。

模型不再被动接收一批召回的片段，而是自己决定
  1. 这个问题需要查什么（query 可以换个说法再查一次）
  2. 查库够不够（不够可以查全网，前提是没开演示档）
  3. 什么时候停（资料够了就作答，不够就明确说依据不足）

三条上限，防止"为了像 Agent 而像 Agent"：
1. **最多 3 步**。每多一步就是一次完整的 LLM 调用，延迟和 token 都翻倍；
   实测单跳问题一步就够，多步只在"两篇文档的规则叠在一起"的题上有收益。
2. **同样的查询不跑第二遍**。模型偶尔会复读，第二次直接回它"查过了，换词"。
3. **最终答案仍然走引用校验和拒答口径**。步数用完还没收敛 = 拒答，不让它自由发挥。

观测：每一轮决策是 `agent-decide` generation（metadata 带 step 与工具名），
每次工具执行复用 `retrieve-context` / `search-web` 子观察，
所以 Langfuse 里那棵树天然就是"思考→调工具→观察"的流水账。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from . import tracing
from .config import settings
from .llm import LLMClient, _extract_citations
from .search import Filters, Hit, Retriever
from .websearch import WebHit

MAX_STEPS = 3
OBSERVATION_CHARS = 400  # 单条片段进 Observation 的正文上限，和 websearch 的摘要口径一致

SYSTEM_PROMPT = """你是企业知识库的检索调度员，负责先查资料再回答。

规则：
1. 需要资料时调用 kb_search，query 用简短关键词（不是整句），可以换不同说法多查几次。
2. 工具返回的 Observation 里每条资料开头有全局编号；作答时每个结论后面用 [1] [2] 标注依据的资料编号，
   多个依据写成 [1][3]，不得使用 Observation 里没有出现过的编号。
3. 资料已经足够就立即作答，不要再多调工具；最多调用 {max_steps} 次工具。
   如果检索结果和问题不相关，换一组关键词再查一次，两轮都不相关才回答"依据不足"。
4. 只能依据 Observation 里的资料回答，禁止使用你自己的知识补充。
5. 资料不足时回答"依据不足"，并具体说明缺哪一类资料；不得估算政策、时限、费率、金额。
6. 用简体中文，短句分点，不要客套话。"""

KB_TOOL = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": "在企业内部知识库中检索与问题相关的文档片段，返回带全局编号（如 [1]、[2]）的片段列表。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词，简短、可换不同说法"},
            },
            "required": ["query"],
        },
    },
}

WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "库内检索不到时搜索公开网页（非企业内部资料，未经审核）。返回带 W 编号的来源列表。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
            },
            "required": ["query"],
        },
    },
}


@dataclass
class AgentResult:
    answer: str | None
    citations: list[int]
    hits: list[Hit]
    web_hits: list[WebHit]
    steps: list[dict]
    tokens: dict
    latency_ms: int
    model: str | None
    abstained: bool


@dataclass
class _Library:
    """全局编号的资料库：编号一旦分配不再变化，答案里的 [n] 才能对上。"""

    hits: list[Hit] = field(default_factory=list)
    web_hits: list[WebHit] = field(default_factory=list)
    _seen_chunks: set[str] = field(default_factory=set)
    _seen_links: set[str] = field(default_factory=set)

    def add_hits(self, hits: list[Hit]) -> list[tuple[int, Hit]]:
        fresh = []
        for hit in hits:
            if hit.chunk_id in self._seen_chunks:
                continue
            self._seen_chunks.add(hit.chunk_id)
            self.hits.append(hit)
            fresh.append((len(self.hits), hit))
        return fresh

    def add_web(self, hits: list[WebHit]) -> list[tuple[str, WebHit]]:
        fresh = []
        for hit in hits:
            if hit.link in self._seen_links:
                continue
            self._seen_links.add(hit.link)
            self.web_hits.append(hit)
            fresh.append((f"W{len(self.web_hits)}", hit))
        return fresh


def _format_kb_observation(fresh: list[tuple[int, Hit]]) -> str:
    if not fresh:
        return "（没有新的召回结果，可以换一组关键词再查，或直接说明依据不足）"
    lines = []
    for number, hit in fresh:
        lines.append(
            f"[{number}] {hit.title}｜来源={hit.source}｜类型={hit.doc_type}｜相似度={hit.score:.2f}\n"
            f"{hit.text.strip()[:OBSERVATION_CHARS]}"
        )
    return "\n---\n".join(lines)


def _format_web_observation(fresh: list[tuple[str, WebHit]]) -> str:
    if not fresh:
        return "（没有新的搜索结果）"
    lines = []
    for number, hit in fresh:
        meta = "｜".join(part for part in (hit.media, hit.publish_date) if part)
        lines.append(
            f"[{number}] {hit.title}{('｜' + meta) if meta else ''}\n"
            f"链接：{hit.link}\n{hit.snippet[:OBSERVATION_CHARS]}"
        )
    return "\n---\n".join(lines)


def _assistant_message(msg) -> dict:
    """把带 tool_calls 的模型消息转回 OpenAI 格式，下一轮原样喂回去。"""
    calls = [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in (msg.tool_calls or [])
    ]
    return {"role": "assistant", "content": msg.content or "", "tool_calls": calls}


def _refusal(reason: str) -> str:
    return f"依据不足：{reason}"


def run(
    *,
    question: str,
    scenario: str,
    collection: str,
    retriever: Retriever,
    filters: Filters,
    llm: LLMClient,
    trace: tracing.Request | None = None,
    top_k: int | None = None,
    max_steps: int = MAX_STEPS,
    allow_web: bool = True,
) -> AgentResult:
    """跑一次「想→调→看」循环。纯逻辑，不依赖 FastAPI，单测直接喂假模型和假检索器。"""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps)},
        {"role": "user", "content": question},
    ]
    tools = [KB_TOOL] + ([WEB_TOOL] if allow_web else [])
    library = _Library()
    steps: list[dict] = []
    seen_calls: set[tuple[str, str]] = set()
    tokens = {"prompt": 0, "completion": 0, "total": 0}
    started = time.perf_counter()

    def finish(answer: str, *, abstained: bool) -> AgentResult:
        return AgentResult(
            answer=answer,
            citations=_extract_citations(answer, len(library.hits)) if not abstained else [],
            hits=library.hits,
            web_hits=library.web_hits,
            steps=steps,
            tokens={**tokens, "total": tokens["prompt"] + tokens["completion"]},
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=settings.llm_model,
            abstained=abstained,
        )

    for step in range(1, max_steps + 1):
        msg, usage = llm.chat_with_tools(
            messages, tools,
            meta={"step": step, "scenario": scenario, "max_steps": max_steps},
            trace_parent=trace,
        )
        tokens["prompt"] += usage["prompt"]
        tokens["completion"] += usage["completion"]

        calls = list(msg.tool_calls or [])
        if not calls:
            text = (msg.content or "").strip()
            if not text:
                steps.append({"step": step, "action": "empty"})
                return finish(_refusal("模型没有给出答案"), abstained=True)
            if (step == 1 and not library.hits and not library.web_hits
                    and not text.startswith("依据不足")):
                # 一步没查就作答 = 无依据，实测模型会自己编 [n] 引用；推它先检索再答
                steps.append({"step": step, "action": "nudge"})
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": "你还没有查过资料。请先调用 kb_search 检索，再根据 Observation 里的编号作答。",
                })
                continue
            steps.append({"step": step, "action": "final"})
            return finish(text, abstained=text.startswith("依据不足"))

        messages.append(_assistant_message(msg))
        for call in calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            query = str(args.get("query") or "").strip() or question
            key = (name, query)
            if key in seen_calls:
                observation = "（这个查询已经执行过，结果见前面的 Observation；请换一组关键词，或直接作答）"
                steps.append({"step": step, "action": f"{name}:repeat", "query": query})
            elif name == "kb_search":
                try:
                    hit, info = _run_kb_search(
                        query, retriever, filters, top_k, trace, collection,
                    )
                except Exception as exc:  # noqa: BLE001 单次检索失败不该终止整条链路
                    observation = f"（检索失败：{exc}。可以换一组关键词重试，或说明依据不足）"
                    steps.append({"step": step, "action": "kb_search:error", "query": query})
                else:
                    fresh = library.add_hits(hit)
                    observation = _format_kb_observation(fresh)
                    steps.append({"step": step, "action": "kb_search", "query": query, **info})
            elif name == "web_search" and allow_web:
                try:
                    hits, info = _run_web_search(query, trace)
                except Exception as exc:  # noqa: BLE001
                    observation = f"（全网搜索失败：{exc}）"
                    steps.append({"step": step, "action": "web_search:error", "query": query})
                else:
                    fresh_web = library.add_web(hits)
                    observation = _format_web_observation(fresh_web)
                    steps.append({"step": step, "action": "web_search", "query": query, **info})
            else:
                observation = "（未知工具，只能用 kb_search）"
                steps.append({"step": step, "action": f"unknown:{name}", "query": query})
            seen_calls.add(key)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})

    steps.append({"step": max_steps, "action": "budget_exhausted"})
    return finish(_refusal(f"已完成 {max_steps} 轮检索仍未找到足够资料，建议转人工或补充相关文档。"),
                  abstained=True)


def _run_kb_search(
    query: str,
    retriever: Retriever,
    filters: Filters,
    top_k: int | None,
    trace: tracing.Request | None,
    collection: str,
) -> tuple[list[Hit], dict]:
    span = (trace.retrieval(query=query, dept=filters.dept, collection=collection)
            if trace is not None else None)
    begun = time.perf_counter()
    try:
        hits = retriever.search(query, top_k=top_k, filters=filters)
    except Exception as exc:
        if span is not None:
            span.end(hits=[], latency_ms=round((time.perf_counter() - begun) * 1000, 1), error=str(exc))
        raise
    latency = round((time.perf_counter() - begun) * 1000, 1)
    if span is not None:
        span.end(hits=hits, latency_ms=latency)
    return hits, {"n_hits": len(hits), "top1": round(hits[0].score, 4) if hits else None,
                  "latency_ms": latency}


def _run_web_search(query: str, trace: tracing.Request | None) -> tuple[list[WebHit], dict]:
    from . import websearch

    span = trace.web_search(query=query) if trace is not None else None
    begun = time.perf_counter()
    try:
        hits = websearch.search(query)
    except Exception as exc:
        if span is not None:
            span.end(hits=[], latency_ms=round((time.perf_counter() - begun) * 1000, 1), error=str(exc))
        raise
    latency = round((time.perf_counter() - begun) * 1000, 1)
    if span is not None:
        span.end(hits=hits, latency_ms=latency)
    return hits, {"n_hits": len(hits), "latency_ms": latency}
