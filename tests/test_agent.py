"""agent 循环的契约测试：不连库、不调模型。

用脚本化的假模型 + 假检索器，把「想→调→看」的每个边界钉住：
步数上限、重复查询跳过、检索失败不中断、工具开关、引用编号不被幻觉放大。
"""

from __future__ import annotations

from types import SimpleNamespace

from kbase import agent
from kbase.search import Filters


class _Fn:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, call_id: str, name: str, arguments: str) -> None:
        self.id = call_id
        self.function = _Fn(name, arguments)


class _Msg:
    def __init__(self, content: str | None = None, tool_calls: list | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


def _call(query: str, *, name: str = "kb_search", call_id: str = "c1") -> _Msg:
    return _Msg(tool_calls=[_Call(call_id, name, f'{{"query": "{query}"}}')])


class _FakeLLM:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []

    def chat_with_tools(self, messages, tools, *, meta=None, trace_parent=None):
        # 存快照：循环会继续往 messages 里追加，存引用会让"当时看到了什么"失真
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "meta": meta})
        return self.script.pop(0), {"prompt": 10, "completion": 5}


class _FakeRetriever:
    def __init__(self, hits_by_query: dict | None = None, error: Exception | None = None) -> None:
        self.hits_by_query = hits_by_query or {}
        self.error = error
        self.calls: list[str] = []

    def search(self, query, top_k=None, filters=None):
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        return self.hits_by_query.get(query, [])


class _Span:
    def __init__(self) -> None:
        self.ends: list[dict] = []

    def end(self, **kwargs) -> None:
        self.ends.append(kwargs)


class _Trace:
    def __init__(self) -> None:
        self.retrievals: list[tuple[dict, _Span]] = []
        self.searches: list[tuple[dict, _Span]] = []

    def retrieval(self, **kwargs):
        span = _Span()
        self.retrievals.append((kwargs, span))
        return span

    def web_search(self, **kwargs):
        span = _Span()
        self.searches.append((kwargs, span))
        return span


def _hit(chunk_id: str, score: float = 0.7) -> SimpleNamespace:
    return SimpleNamespace(chunk_id=chunk_id, doc_id="d1", title=f"文档{chunk_id}", text=f"正文{chunk_id}",
                           source="a.md", doc_type="policy", equipment="", line="", score=score)


def _run(llm, retriever, **kwargs):
    return agent.run(
        question="退货后优惠券会退回吗？", scenario="ecom", collection="ecom_docs_v1",
        retriever=retriever, filters=Filters(dept="aftersales"), llm=llm, **kwargs,
    )


def test_two_step_then_final_answer() -> None:
    llm = _FakeLLM([_call("退货 优惠券"), _Msg(content="结论：会退回。[1]")])
    retriever = _FakeRetriever({"退货 优惠券": [_hit("c1")]})
    result = _run(llm, retriever)
    assert result.abstained is False
    assert result.citations == [1]
    assert [s["action"] for s in result.steps] == ["kb_search", "final"]
    assert len(result.hits) == 1
    assert result.tokens == {"prompt": 20, "completion": 10, "total": 30}
    # 第二轮模型消息里能看到带全局编号的 Observation
    observation = llm.calls[1]["messages"][-1]
    assert observation["role"] == "tool" and "[1]" in observation["content"]


def test_budget_exhausted_refuses() -> None:
    llm = _FakeLLM([_call("a"), _call("b", call_id="c2"), _call("c", call_id="c3")])
    retriever = _FakeRetriever({"a": [_hit("c1")], "b": [], "c": []})
    result = _run(llm, retriever)
    assert result.abstained is True
    assert result.answer.startswith("依据不足")
    assert result.steps[-1]["action"] == "budget_exhausted"
    assert result.citations == []
    assert len(llm.calls) == agent.MAX_STEPS


def test_duplicate_query_is_skipped() -> None:
    llm = _FakeLLM([_call("退货 优惠券", call_id="c1"), _call("退货 优惠券", call_id="c2"),
                    _Msg(content="结论：会。[1]")])
    retriever = _FakeRetriever({"退货 优惠券": [_hit("c1")]})
    result = _run(llm, retriever)
    assert retriever.calls == ["退货 优惠券"]  # 第二次没有真的再检索
    assert result.steps[1]["action"] == "kb_search:repeat"
    observation = llm.calls[2]["messages"][-1]
    assert "已经执行过" in observation["content"]


def test_web_tool_hidden_when_not_allowed() -> None:
    llm = _FakeLLM([_Msg(content="依据不足：缺资料。")])
    _run(llm, _FakeRetriever(), allow_web=False)
    names = [tool["function"]["name"] for tool in llm.calls[0]["tools"]]
    assert names == ["kb_search"]


def test_web_tool_offered_when_allowed() -> None:
    llm = _FakeLLM([_Msg(content="依据不足：缺资料。")])
    _run(llm, _FakeRetriever(), allow_web=True)
    names = [tool["function"]["name"] for tool in llm.calls[0]["tools"]]
    assert names == ["kb_search", "web_search"]


def test_hits_dedup_across_searches_and_citations_stay_in_range() -> None:
    llm = _FakeLLM([_call("退货", call_id="c1"), _call("优惠券", call_id="c2"),
                    _Msg(content="结论：会退回。[1][2][9]")])
    retriever = _FakeRetriever({"退货": [_hit("c1")], "优惠券": [_hit("c1"), _hit("c2")]})
    result = _run(llm, retriever)
    assert [h.chunk_id for h in result.hits] == ["c1", "c2"]
    assert result.citations == [1, 2]  # [9] 超出资料条数，不许算引用


def test_failed_search_keeps_loop_alive() -> None:
    llm = _FakeLLM([_call("退货", call_id="c1"), _Msg(content="依据不足：检索失败，缺退货细则。")])
    retriever = _FakeRetriever(error=RuntimeError("milvus down"))
    result = _run(llm, retriever)
    assert result.steps[0]["action"] == "kb_search:error"
    assert result.abstained is True
    observation = llm.calls[1]["messages"][-1]
    assert "检索失败" in observation["content"]


def test_retrieval_spans_carry_query_and_end_with_hits() -> None:
    trace = _Trace()
    llm = _FakeLLM([_call("退货 优惠券"), _Msg(content="结论：会。[1]")])
    retriever = _FakeRetriever({"退货 优惠券": [_hit("c1", 0.81234)]})
    _run(llm, retriever, trace=trace)
    kwargs, span = trace.retrievals[0]
    assert kwargs == {"query": "退货 优惠券", "dept": "aftersales", "collection": "ecom_docs_v1"}
    assert span.ends[0]["latency_ms"] >= 0
    assert [h.chunk_id for h in span.ends[0]["hits"]] == ["c1"]


def test_empty_final_message_becomes_refusal() -> None:
    llm = _FakeLLM([_Msg(content="  ")])
    result = _run(llm, _FakeRetriever())
    assert result.abstained is True
    assert result.steps[-1]["action"] == "empty"


def test_first_step_answer_without_search_is_nudged() -> None:
    # 实测故障：模型跳过检索直接作答，还自造 [n1] 引用。必须推回去先查
    llm = _FakeLLM([_Msg(content="优惠券会自动退回。[n1]"), _call("退货 优惠券"),
                    _Msg(content="结论：会退回。[1]")])
    retriever = _FakeRetriever({"退货 优惠券": [_hit("c1")]})
    result = _run(llm, retriever)
    assert [s["action"] for s in result.steps] == ["nudge", "kb_search", "final"]
    assert retriever.calls == ["退货 优惠券"]
    assert result.citations == [1]
    assert "你还没有查过资料" in llm.calls[1]["messages"][-1]["content"]
