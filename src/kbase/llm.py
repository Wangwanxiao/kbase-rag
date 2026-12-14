"""LLM 调用层：把资料和问题组装成提示词，调用 OpenAI 兼容接口。

这一层刻意做得很薄：换模型供应方只改 .env（base_url / model / key），
pipeline 与检索逻辑完全不动，云端模型与内网 vLLM 共用同一套代码。

提示词的三条硬约束：
  1. 只能依据给的资料，不许用通用知识补
  2. 每个结论后标 [编号]，指向资料块
  3. 资料不够就说"依据不足"，并说明缺什么 —— 拒答是正确行为，不是失败
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import tracing
from .config import settings
from .search import Hit
from .websearch import WebHit

SYSTEM_PROMPT = """你是星辰商城的内部知识库助手，服务对象是公司员工。只能依据【资料】回答，
禁止使用资料之外的知识。

规则：
1. 每个结论后面用 [1] [2] 标注依据的资料编号；多个依据写成 [1][3]。
2. 资料里没有明确写的政策、时限、费率、金额，一律不得给出，也不得"估算"。
3. 资料不足以回答时，回答"依据不足"，并具体说明缺哪类资料（如：需要该活动的细则）。
4. 股票、医疗、法律等非电商业务问题，直接说明超出服务范围，不给建议。
5. 用简体中文，短句分点，不要客套话。"""

USER_TEMPLATE = """【资料】
{context}

【问题】
{question}

请按"结论 / 依据与说明"两段回答，并标注编号引用；资料不足时直接说明缺少什么。"""

# 知识库拒答后的全网搜索兜底。口径和库内问答刻意分开：
# 库内要求"只依据资料"，这里要求"只依据搜索结果 + 明确声明非内部资料"，
# 因为外网内容未经审核，答案必须让用户一眼看出性质不同。
WEB_SYSTEM_PROMPT = """你是企业知识库助手。本次知识库检索没有找到足够依据，下面的【搜索结果】来自公开网页，
不是企业内部资料，未经审核。

规则：
1. 只能依据【搜索结果】回答，禁止用搜索结果之外的知识补全。
2. 每个结论后面用 [1] [2] 标注来源编号；多个来源写成 [1][3]。
3. 搜索结果不足以回答时，直接说"全网搜索也没有找到明确答案"并说明还缺什么，不得推测。
4. 价格、政策、日期这类时效敏感信息，注明来源日期。
5. 用简体中文，短句分点；开头先用一句话说明"以下是全网搜索结果，非企业内部资料"。"""

WEB_USER_TEMPLATE = """【搜索结果】
{context}

【问题】
{question}

请按"结论 / 依据与说明"两段回答，标注编号来源；末尾提醒用户点开原始链接核对。"""


@dataclass
class Answer:
    text: str
    citations: list[int]
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    model: str
    meta: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def build_context(hits: list[Hit], max_chars: int = 6000) -> str:
    """把召回的分块拼成带编号的资料块；超预算就按分数从高到低截断。

    这里体现"上下文长度控制"：不是塞得越多越好，超出模型窗口会报错，
    塞太满还会让模型抓不住重点（lost in the middle）。
    """
    blocks: list[str] = []
    used = 0
    for idx, hit in enumerate(hits, start=1):
        # 电商语料没有 equip_scope 字段，equipment 为空 —— 不把"设备="空标签塞进上下文，
        # 既省 token，也避免模型把工业场景的字段名带进电商回答
        tag = f"｜设备={hit.equipment}" if hit.equipment else ""
        block = f"[{idx}] {hit.title}｜类型={hit.doc_type}{tag}\n{hit.text.strip()}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n---\n".join(blocks) if blocks else "（无召回资料）"


def build_web_context(hits: list[WebHit], max_chars: int = 5000) -> str:
    """搜索结果拼成带编号的来源块，每条都带原始链接，答案里的 [n] 才能对上。"""
    blocks: list[str] = []
    used = 0
    for idx, hit in enumerate(hits, start=1):
        meta = "｜".join(part for part in (hit.media, hit.publish_date) if part)
        block = f"[{idx}] {hit.title}{('｜' + meta) if meta else ''}\n链接：{hit.link}\n{hit.snippet}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n---\n".join(blocks) if blocks else "（无搜索结果）"


def build_web_messages(question: str, hits: list[WebHit], feedback: str | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": WEB_SYSTEM_PROMPT},
        {"role": "user", "content": WEB_USER_TEMPLATE.format(
            context=build_web_context(hits), question=question)},
    ]
    if feedback:
        messages.append({
            "role": "user",
            "content": f"对上一版回答不满意，修改意见：{feedback}\n请基于同一批搜索结果重新作答，仍按原有格式标注编号引用。",
        })
    return messages


class LLMClient:
    def __init__(self) -> None:
        self._client = None
        if settings.llm_ready:
            from openai import OpenAI

            self._client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)

    @property
    def configured(self) -> bool:
        return self._client is not None

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        return self.answer_messages(
            self.build_messages(question, hits),
            n_hits=len(hits),
            meta={"n_hits": len(hits), "context_chars": len(build_context(hits))},
        )

    def answer_messages(
        self,
        messages: list[dict],
        *,
        n_hits: int = 0,
        meta: dict | None = None,
        temperature: float | None = None,
        trace_parent=None,
    ) -> Answer:
        """提示词由技能层组装、返回契约不变；n_hits=0 表示不解析引用（口播稿不标引用）。"""
        if not self.configured:
            raise RuntimeError("LLM 未配置，调用方应先判断 configured")

        start = time.perf_counter()
        gen = tracing.generation(
            "generate-answer",
            model=settings.llm_model,
            input=messages,
            metadata={**(meta or {}), "stream": False},
            parent=trace_parent,
        )
        try:
            resp = self._client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.llm_temperature if temperature is None else temperature,
                max_tokens=settings.llm_max_tokens,
            )
        except Exception as exc:
            gen.end(error=str(exc))
            raise
        latency_ms = int((time.perf_counter() - start) * 1000)

        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        gen.end(output=text, usage=self._usage_details(usage) if usage else None)
        return Answer(
            text=text,
            citations=_extract_citations(text, n_hits) if n_hits > 0 else [],
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=settings.llm_model,
            meta=meta or {},
        )

    def build_messages(self, question: str, hits: list[Hit],
                       feedback: str | None = None) -> list[dict]:
        context = build_context(hits)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
        ]
        if feedback:
            # 修改意见单独成条：资料固定在第一条用户消息里，模型才不会把意见当新资料引用
            messages.append({
                "role": "user",
                "content": f"对上一版回答不满意，修改意见：{feedback}\n请基于同一批资料重新作答，仍按原有格式标注编号引用。",
            })
        return messages

    def _call(self, question: str, hits: list[Hit]):
        return self._client.chat.completions.create(
            model=settings.llm_model,
            messages=self.build_messages(question, hits),
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    def stream(self, question: str, hits: list[Hit]):
        """流式生成，逐段 yield 文本。

        流式的意义是首字延迟（TTFT）：手册类回答动辄三四百字，非流式要等全文
        生成完才出第一个字，交互上会明显"卡住"。
        """
        yield from self.stream_messages(self.build_messages(question, hits))

    def stream_messages(self, messages: list[dict], *, temperature: float | None = None,
                        meta: dict | None = None, trace_parent=None):
        if not self.configured:
            raise RuntimeError("LLM 未配置")
        gen = tracing.generation(
            "generate-answer-stream",
            model=settings.llm_model,
            input=messages,
            metadata={**(meta or {}), "stream": True},
            parent=trace_parent,
        )
        pieces: list[str] = []
        first_token_at = None
        usage = None
        try:
            stream = self._client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.llm_temperature if temperature is None else temperature,
                max_tokens=settings.llm_max_tokens,
                stream=True,
                # 流式默认不回传 token 用量，观测层就拿不到成本；显式要求后最后一个 chunk 带 usage
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if first_token_at is None:
                        first_token_at = datetime.now(timezone.utc)
                    pieces.append(delta)
                    yield delta
        except Exception as exc:
            gen.end(error=str(exc))
            raise
        gen.end(
            output="".join(pieces),
            usage=(self._usage_details(usage) if usage else None),
            completion_start_time=first_token_at,
        )

    def chat_with_tools(self, messages: list[dict], tools: list[dict], *,
                        meta: dict | None = None, trace_parent=None):
        """Agent 循环里的一轮决策：带工具列表，模型要么调工具、要么给最终答案。

        返回 (message, usage)。message 里的 tool_calls 由调用方执行，
        执行结果以 role=tool 的消息喂回下一轮。
        """
        if not self.configured:
            raise RuntimeError("LLM 未配置")
        gen = tracing.generation(
            "agent-decide",
            model=settings.llm_model,
            input=messages,
            metadata={**(meta or {}), "tools": [t["function"]["name"] for t in tools]},
            parent=trace_parent,
        )
        try:
            resp = self._client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                tools=tools,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        except Exception as exc:
            gen.end(error=str(exc))
            raise
        msg = resp.choices[0].message
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        gen.end(
            output=msg.content or "",
            usage=self._usage_details(usage) if usage else None,
            metadata={"tool_calls": [c.function.name for c in (msg.tool_calls or [])]},
        )
        return msg, {"prompt": prompt_tokens, "completion": completion_tokens}

    @staticmethod
    def _usage_details(usage) -> dict:
        """把 OpenAI 的 usage 对象归一成 Langfuse 的 usage_details（键名固定，看板才能聚合）。"""
        details = {
            "input": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
        if cached:
            details["cached_read"] = int(cached)
        return details


def _extract_citations(text: str, n_hits: int) -> list[int]:
    """从答案里抓出实际引用的资料编号，用来算"引用准确率"（M3 评测指标之一）。"""
    import re

    found = {int(n) for n in re.findall(r"\[(\d{1,2})\]", text)}
    return sorted(n for n in found if 1 <= n <= n_hits)
