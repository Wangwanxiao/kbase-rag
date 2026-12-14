"""LLMOps 观测层：把一次请求的检索与 LLM 调用上报给 Langfuse。

三层原则，和 llm.py 一样薄：
1. 可选。没装 langfuse 包、或 .env 里没配 LANGFUSE_PUBLIC_KEY/SECRET_KEY，这里全部是空操作，
   调用方不用写任何 if。
2. 失败不拖垮业务。初始化失败、上报失败都只往 stderr 说一次，问答照常返回。
3. 只记录不判断。一次请求一棵树（trace）：根 span 记问题与最终答案，
   retrieve-context / search-web（retriever）记召回摘要，generate-answer（generation）记
   提示词、输出与 token 用量。

为什么不用 OTEL 的「当前上下文」自动嵌套：SSE 的同步生成器在 Starlette 里会跨线程执行，
as_current 的上下文传播不可靠；这里所有子观察都通过父 span 对象显式创建，父子关系稳定。
这也是 Langfuse 文档里「用父对象的 start_observation 方法嵌套」的写法。

检索/搜索的子 span 是「先开后关」：调用方在真正开跑前拿句柄、跑完再 end，
这样瀑布图上检索耗时是真实值，而不是事后补记的 0ms。

SDK 兼容：Langfuse 新版（v3 起的 OTEL 架构，含当前 5.x）用
start_observation(as_type=...) 开 span，update(...) + end() 收口；
更老的 v2 是 client.trace() 再挂 generation，end(output=..., usage=...) 一次收口。
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any

from .config import settings

_client: Any = None
_client_ready = False


def _app_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("kbase-rag")
    except Exception:  # noqa: BLE001
        return None


def _environment() -> str:
    # Langfuse 约定 production/staging/development，别让 dev 的 trace 混进生产看板
    return {"dev": "development", "prod": "production"}.get(settings.env, settings.env or "development")


def _get_client() -> Any:
    """懒初始化：第一次真正要上报时才建客户端。"""
    global _client, _client_ready
    if _client_ready:
        return _client
    _client_ready = True
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse  # 可选依赖 [observability]
    except ImportError:
        print("[tracing] 未安装 langfuse，观测已跳过（pip install -e '.[observability]'）", file=sys.stderr)
        return None
    try:
        # OTEL 默认把服务名写成 unknown_service:python.exe，多来源混在一起就分不清是谁的 trace
        os.environ.setdefault("OTEL_SERVICE_NAME", "kbase-rag")
        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host or None,
            environment=_environment(),
            release=_app_version(),
        )
        atexit.register(flush)  # 短生命周期进程（CLI/脚本）退出前把缓冲发完
    except Exception as exc:  # noqa: BLE001 观测失败不能影响主流程
        print(f"[tracing] Langfuse 初始化失败，观测已停用：{exc}", file=sys.stderr)
        _client = None
    return _client


def _start_generation(client: Any, name: str, model: str, input: Any, metadata: dict,
                      parent: Any = None) -> Any:
    # v3+（OTEL 架构，含 5.x）：统一入口 start_observation；有父 span 就挂在它下面
    opener = parent if parent is not None else client
    if hasattr(opener, "start_observation"):
        return opener.start_observation(
            name=name, as_type="generation", model=model, input=input, metadata=metadata,
        )
    # 部分 v3 早期版本：start_generation 直接挂在客户端上
    if hasattr(opener, "start_generation"):
        return opener.start_generation(name=name, model=model, input=input, metadata=metadata)
    # v2：先建 trace 再挂 generation
    trace = client.trace(name=name, input=input, metadata=metadata)
    return trace.generation(name=name, model=model, input=input, metadata=metadata)


def _finish(span: Any, *, output: Any, usage: dict | None, error: str | None,
            metadata: dict | None = None, completion_start_time: Any = None) -> None:
    try:
        can_update = hasattr(span, "update")
        if error is not None:
            if can_update:
                span.update(level="ERROR", status_message=error)
            span.end()
            return
        if can_update:
            payload: dict[str, Any] = {"output": output}
            if usage:
                payload["usage_details"] = usage
            if metadata:
                payload["metadata"] = metadata
            if completion_start_time is not None:
                # 首字时间决定 Langfuse 的 TTFT 指标：流式场景下这是最直观的性能数
                payload["completion_start_time"] = completion_start_time
            span.update(**payload)
            span.end()
            return
        span.end(output=output, usage=usage)  # v2 的 end 一次性收口
    except Exception:  # noqa: BLE001 这是一条观测支路，任何异常都不该冒泡
        pass


class Observation:
    """一个观察句柄（根 span / generation 通用）。空操作时 _span 为 None。"""

    def __init__(self, span: Any = None) -> None:
        self._span = span
        self._ended = False

    @property
    def span(self) -> Any:
        return self._span

    def end(self, *, output: Any = None, usage: dict | None = None,
            metadata: dict | None = None, error: str | None = None,
            completion_start_time: Any = None) -> None:
        # 幂等：流式生成器里 except 先 end(error)、finally 再兜底 end(output) 时不会重复收口
        if self._span is None or self._ended:
            return
        self._ended = True
        _finish(self._span, output=output, usage=usage, error=error, metadata=metadata,
                completion_start_time=completion_start_time)


class RetrievalSpan:
    """retrieve-context 的句柄：开在检索之前，end 在检索之后，耗时才是真实值。"""

    def __init__(self, span: Any = None, collection: str | None = None) -> None:
        self._span = span
        self._collection = collection

    def end(self, *, hits: list, latency_ms: float, error: str | None = None) -> None:
        if self._span is None:
            return
        if error is not None:
            _finish(self._span, output=None, usage=None, error=error)
            return
        _finish(
            self._span,
            output=_hit_summary(hits),
            usage=None,
            error=None,
            metadata={
                "collection": self._collection,
                "n_hits": len(hits),
                "top1": round(hits[0].score, 4) if hits else None,
                "latency_ms": latency_ms,
            },
        )


class WebSearchSpan:
    """search-web 的句柄，语义同 RetrievalSpan。"""

    def __init__(self, span: Any = None) -> None:
        self._span = span

    def end(self, *, hits: list, latency_ms: float, error: str | None = None) -> None:
        if self._span is None:
            return
        if error is not None:
            _finish(self._span, output=None, usage=None, error=error)
            return
        _finish(
            self._span,
            output=[{"title": h.title, "link": h.link, "snippet": h.snippet[:120]} for h in hits],
            usage=None,
            error=None,
            metadata={"n_web_hits": len(hits), "latency_ms": latency_ms},
        )


def _hit_summary(hits: list) -> list[dict]:
    # 只上报召回摘要，不重复存正文：正文已在检索库里，观测层不该成为第二个数据副本
    return [
        {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.title,
         "source": h.source, "score": round(h.score, 4)}
        for h in hits
    ]


class Request(Observation):
    """一次请求的根 span（trace 根）。子观察通过它的 span 对象显式创建。"""

    def __init__(self, span: Any = None, trace_id: str | None = None) -> None:
        super().__init__(span)
        self._trace_id = trace_id or (getattr(span, "trace_id", None) if span is not None else None)

    @property
    def trace_id(self) -> str | None:
        """本次请求的 Langfuse trace id，用于和应用自己的审计日志对上。"""
        return self._trace_id

    def _open(self, name: str, as_type: str, input: Any) -> Any:
        if self._span is None:
            return None
        try:
            return self._span.start_observation(name=name, as_type=as_type, input=input)
        except Exception:  # noqa: BLE001
            return None

    def retrieval(self, *, query: str, dept: str | None,
                  collection: str | None) -> RetrievalSpan:
        """检索一步单独成 retriever 观察：慢的是检索还是生成，一眼能分开。"""
        span = self._open("retrieve-context", "retriever", {"query": query, "dept": dept})
        return RetrievalSpan(span, collection)

    def web_search(self, *, query: str) -> WebSearchSpan:
        return WebSearchSpan(self._open("search-web", "retriever", query))


def request(name: str = "process-query", *, input: Any = None,
            metadata: dict | None = None) -> Request:
    """开一棵请求级的 trace。name 用动词式（process-query），动态值放 metadata。

    两个写法都是实测出来的，不是照抄文档：

    1. `parent_span_id` 给全 0 —— 这是"我就是要当根节点"的开关。不显式给的话，SDK 会拿
       当前线程的 OTEL 上下文当父节点，uvicorn 线程池复用线程时就留下一个指向不存在观察的
       parentObservationId，看板上是条断链（实测：独立脚本里根是干净的，同一个调用放进
       服务里就多了个野爸爸）。只传 trace_id 也不行，SDK 会凭空造一个远程父 span。
       全 0 是 OTEL 眼里的"无效 span id"，SDK 认它为无父。
    2. trace_id 从建好的 span 上读回来，不用我们自己传进去的那个 —— 实测 SDK 会丢掉
       传入的 id、自己生成一个。读回来的才是看板上那棵树的 id，写进应用自己的审计日志
       才真能逐条对回去。
    """
    client = _get_client()
    if client is None:
        return Request()
    try:
        span = client.start_observation(
            trace_context={"trace_id": client.create_trace_id(), "parent_span_id": "0" * 16},
            name=name, as_type="span", input=input, metadata=metadata or {},
        )
        return Request(span)
    except Exception as exc:  # noqa: BLE001
        print(f"[tracing] 创建 trace 失败，本次不上报：{exc}", file=sys.stderr)
        return Request()


def generation(name: str, *, model: str, input: Any, metadata: dict | None = None,
               parent: Request | Any = None) -> Observation:
    client = _get_client()
    if client is None:
        return Observation()
    parent_span = parent.span if isinstance(parent, Request) else parent
    try:
        return Observation(_start_generation(client, name, model, input, metadata or {}, parent_span))
    except Exception as exc:  # noqa: BLE001
        print(f"[tracing] 创建 trace 失败，本次不上报：{exc}", file=sys.stderr)
        return Observation()


def flush() -> None:
    client = _client
    if client is None:
        return
    try:
        client.flush()
    except Exception:  # noqa: BLE001
        pass
