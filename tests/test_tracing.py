"""tracing 的契约测试：没配客户端时必须是纯空操作，配了之后按适配器语义上报。

不依赖真实 Langfuse：用 fake client 验证「输入/输出/用量/错误」四个字段的去向，
以及请求树结构（根 span → retriever 子观察 → generation 挂在父 span 上）。
真实连通性由本地配 .env 后手动验证。
"""

from __future__ import annotations

from types import SimpleNamespace

from kbase import tracing


class _FakeGen:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.children: list[dict] = []
        self.child_spans: list[_FakeGen] = []

    def update(self, **kwargs) -> None:
        self.calls.append(("update", kwargs))

    def end(self) -> None:
        self.calls.append(("end", {}))

    def start_observation(self, **kwargs):
        self.children.append(kwargs)
        child = _FakeGen()
        self.child_spans.append(child)
        return child


class _FakeGenV2:
    """v2 的 generation 没有 update，所有字段在 end 里一次收口。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def end(self, **kwargs) -> None:
        self.calls.append(("end", kwargs))


class _FakeClientV5:
    """对应 langfuse 5.x：统一入口 start_observation(as_type=...)。

    trace_id 挂在 span 上（真 SDK 的 LangfuseSpan 就是这样），不是挂在客户端上。
    """

    def __init__(self) -> None:
        self.root = _FakeGen()
        self.root.trace_id = "0" * 31 + "1"
        self.started: list[dict] = []

    def start_observation(self, **kwargs):
        self.started.append(kwargs)
        return self.root

    def create_trace_id(self, *, seed: str | None = None) -> str:
        return "a" * 32


class _FakeClientV3Legacy:
    def __init__(self) -> None:
        self.gen = _FakeGen()
        self.started: list[dict] = []

    def start_generation(self, **kwargs):
        self.started.append(kwargs)
        return self.gen


class _FakeClientV2:
    def __init__(self) -> None:
        self.gen = _FakeGenV2()
        self.started: list[dict] = []

    def trace(self, **kwargs):
        client = self

        class _Trace:
            def generation(self, **gen_kwargs):
                client.started.append(gen_kwargs)
                return client.gen

        return _Trace()


def _hit(score: float) -> SimpleNamespace:
    return SimpleNamespace(chunk_id="c1", doc_id="d1", title="退货政策", source="a.md", score=score)


def _use(monkeypatch, client) -> None:
    monkeypatch.setattr(tracing, "_client", client)
    monkeypatch.setattr(tracing, "_client_ready", True)


def test_all_noop_without_client(monkeypatch) -> None:
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_ready", True)
    req = tracing.request("process-query", input="hi")
    span = req.retrieval(query="hi", dept="售后", collection="c")
    span.end(hits=[_hit(0.9)], latency_ms=1.0)
    gen = tracing.generation("generate-answer", model="m", input="p", parent=req)
    gen.end(output="ok", usage={"input": 1, "output": 2})  # 不抛异常即通过
    req.end(output="ok")


def test_request_reports_the_sdk_trace_id(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    req = tracing.request("process-query", input="q")
    # id 从 SDK 建好的 span 上读回：实测传进 trace_context 的 id 会被 SDK 丢掉另造一个，
    # 只有读回来的这个才是看板上那棵树的 id —— 审计日志要记的是它
    assert req.trace_id == fake.root.trace_id
    # 全 0 的 parent_span_id 是「当根节点」的开关：不给的话服务线程池里会挂出野父节点
    assert fake.started[0]["trace_context"]["parent_span_id"] == "0" * 16


def test_generation_end_records_first_token_time(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer-stream", model="glm", input="prompt")
    gen.end(output="answer", usage={"input": 3, "output": 4}, completion_start_time="T0")
    assert ("update", {"output": "answer", "usage_details": {"input": 3, "output": 4},
                       "completion_start_time": "T0"}) in fake.root.calls


def test_request_creates_root_span(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    req = tracing.request("process-query", input="七天无理由退货时限？", metadata={"route": "/query"})
    assert fake.started[0]["name"] == "process-query"
    assert fake.started[0]["as_type"] == "span"
    assert fake.started[0]["input"] == "七天无理由退货时限？"
    assert fake.started[0]["metadata"] == {"route": "/query"}
    req.end(output="7 天。[1]")
    assert ("update", {"output": "7 天。[1]"}) in fake.root.calls
    assert ("end", {}) in fake.root.calls


def test_retrieval_child_opens_before_and_closes_after(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    req = tracing.request("process-query", input="q")
    span = req.retrieval(query="退货", dept="售后", collection="ecom_docs_v1")
    # 句柄拿到手时子 span 已打开、但还没收口 —— 这是「真实耗时」的前提
    child = fake.root.child_spans[0]
    assert fake.root.children[0]["name"] == "retrieve-context"
    assert fake.root.children[0]["as_type"] == "retriever"
    assert fake.root.children[0]["input"] == {"query": "退货", "dept": "售后"}
    assert child.calls == []

    span.end(hits=[_hit(0.91234), _hit(0.5)], latency_ms=12.5)
    update = child.calls[0]
    assert update[0] == "update"
    assert update[1]["metadata"] == {
        "collection": "ecom_docs_v1", "n_hits": 2, "top1": 0.9123, "latency_ms": 12.5,
    }
    assert update[1]["output"][0] == {
        "chunk_id": "c1", "doc_id": "d1", "title": "退货政策", "source": "a.md", "score": 0.9123,
    }
    assert ("end", {}) in child.calls
    assert fake.root.calls == []


def test_retrieval_error_marks_child_error(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    req = tracing.request("process-query", input="q")
    span = req.retrieval(query="退货", dept=None, collection="c")
    span.end(hits=[], latency_ms=3.0, error="milvus down")
    child = fake.root.child_spans[0]
    assert ("update", {"level": "ERROR", "status_message": "milvus down"}) in child.calls
    assert ("end", {}) in child.calls


def test_generation_attaches_to_parent_span(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    req = tracing.request("process-query", input="q")
    gen = tracing.generation("generate-answer", model="glm", input="prompt", parent=req)
    # 挂在根的 span 对象上（跨线程安全），而不是客户端上
    assert fake.root.children[0]["name"] == "generate-answer"
    assert fake.root.children[0]["as_type"] == "generation"
    assert fake.root.children[0]["model"] == "glm"
    assert len(fake.started) == 1  # 客户端只为根 span 调用过一次
    gen.end(output="answer")
    assert ("update", {"output": "answer"}) in fake.root.child_spans[0].calls


def test_generation_reports_input_output_and_usage(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer", model="glm", input="prompt", metadata={"task": "kb_qa"})
    gen.end(output="answer", usage={"input": 10, "output": 20})
    assert fake.started[0]["name"] == "generate-answer"
    assert fake.started[0]["as_type"] == "generation"
    assert fake.started[0]["metadata"] == {"task": "kb_qa"}
    assert ("update", {"output": "answer", "usage_details": {"input": 10, "output": 20}}) in fake.root.calls
    assert ("end", {}) in fake.root.calls


def test_generation_records_error(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer-stream", model="glm", input="prompt")
    gen.end(error="boom")
    assert ("update", {"level": "ERROR", "status_message": "boom"}) in fake.root.calls
    assert ("end", {}) in fake.root.calls


def test_end_is_idempotent(monkeypatch) -> None:
    fake = _FakeClientV5()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer", model="glm", input="prompt")
    gen.end(output="answer")
    gen.end(output="answer-again")
    ends = [call for call in fake.root.calls if call[0] == "end"]
    assert len(ends) == 1


def test_v3_legacy_start_generation_still_works(monkeypatch) -> None:
    fake = _FakeClientV3Legacy()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer", model="glm", input="prompt")
    gen.end(output="answer")
    assert fake.started[0]["name"] == "generate-answer"
    assert ("update", {"output": "answer"}) in fake.gen.calls


def test_v2_sdk_falls_back_to_trace_generation(monkeypatch) -> None:
    fake = _FakeClientV2()
    _use(monkeypatch, fake)
    gen = tracing.generation("generate-answer", model="glm", input="prompt")
    gen.end(output="answer", usage={"input": 1, "output": 2})
    assert fake.started[0]["name"] == "generate-answer"
    # v2 没有 update，走 end(output=..., usage=...) 一次收口
    assert ("end", {"output": "answer", "usage": {"input": 1, "output": 2}}) in fake.gen.calls
