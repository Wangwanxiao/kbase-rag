"""HTTP 服务层（FastAPI）：把 RAG 能力暴露成可集成的接口。

接口设计的三个约束：

1. 权限靠请求参数传入（dept），而不是前端拼过滤字符串 —— 服务端是唯一可信边界。
2. 每次响应都带回 retrieved 的出处与相似度分数，不做"黑箱答案"。
3. 检索和生成分开两个阶段，检索失败/得分过低时直接走拒答，不进 LLM —— 省钱又防幻觉。

启动：uvicorn kbase.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agent, demo, tracing, websearch
from .badcases import STATUSES, BadcaseStore
from .config import settings
from .documents import (
    MAX_UPLOAD_BYTES,
    check_suffix,
    digest_of,
    ingest_upload,
    make_doc_id,
    parse_upload,
    safe_filename,
    save_upload,
)
from .evaluator import run_eval, validate_cases
from .llm import LLMClient, _extract_citations, build_context, build_web_messages
from .pipeline import build_stack, ingest
from .registry import Registry
from .schema import DOC_TYPES
from .search import Filters
from .skills import (
    KOUBO_TEMPERATURE,
    SKILLS,
    build_koubo_messages,
    format_koubo_request,
    route_task,
    select_skeletons,
)
from .store import VectorStore

# 全局只装一次：embedding 模型加载要好几秒，每个请求重新加载是新手最常见的性能事故
_state: dict = {}

# 演示页面。放在包目录内是为了让它跟着 wheel 走（需要在 pyproject 里声明 package-data）
_WEB_DIR = Path(__file__).parent / "web"

# React 单页应用（Vite 构建产物）。目录不存在时回落到旧的静态页，
# 这样"还没构建前端"的开发中间态也能起服务。
_APP_DIR = _WEB_DIR / "app"

# 单场景：电商内部知识库。collection 与部门白名单是唯一的场景相关配置，
# 检索/生成链路与多场景版本完全共用。
SCENARIOS = {
    "ecom": {"label": "电商内部知识库", "collection": settings.collection, "depts": demo.ECOM_DEPTS},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    store, embedder, retriever = build_stack()
    _state["store"] = store
    _state["retriever"] = retriever
    _state["embedder"] = embedder
    _state["scenarios"] = {"ecom": {"store": store, "retriever": retriever,
                                    "collection": store.collection, "ready": True}}
    _state["primary"] = "ecom"
    _state["llm"] = LLMClient()

    # 注册表负责"文档有哪些版本、删除没有"，向量库只负责"有哪些块"。
    # 启动时把随镜像发布的语料登记进去（只读元数据，不解析正文），
    # 保证全新环境的知识库列表不是空的；已上传的文档靠挂卷持久化。
    registry = Registry()
    _state["registry"] = registry
    _state["badcases"] = BadcaseStore()
    counts = {d["doc_id"]: d["chunk_count"] for d in store.browse_documents()}
    try:
        registry.seed_from_corpus("ecom", settings.ecom_data_dir, counts)
    except Exception as exc:  # noqa: BLE001 播种失败不能拖垮整个服务
        print(f"[registry] 语料播种失败：{exc}", file=sys.stderr)
    yield
    _state.clear()


app = FastAPI(
    title="kbase-rag · 电商知识库检索服务",
    description="电商内部知识库 RAG：Milvus 向量检索 + 编号引用问答 + 低分拒答 + 文档管理",
    version="0.2.0",
    lifespan=lifespan,
)

if (_APP_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_APP_DIR / "assets"), name="assets")

# 演示闸门的限流状态。demo_mode=0 时这个对象只是躺着，不会被访问。
_limiter = demo.RateLimiter(limit=settings.demo_rate_limit, window=60)

# 访问留痕只在演示档开：本地开发时每个请求都往磁盘追加一行纯属噪音，
# 而且 CI 与本地跑出来的日志路径会互相踩。
_access_log = demo.AccessLog(path=Path(settings.demo_log), salt=settings.demo_ip_salt)


def _log_access(request: Request, ip: str, status: int, started: float) -> None:
    """把这一趟请求记成一行 JSONL。只在演示档被调用。

    记志本身不能让演示挂掉：AccessLog 写失败会自己关掉，这里只在关掉的瞬间
    往 stderr 喊一句（`docker logs kbase-app` 看得到），之后静默。
    """
    was_enabled = _access_log.enabled
    _access_log.write(
        ip=ip,
        method=request.method,
        path=request.url.path,
        status=status,
        ms=round((time.perf_counter() - started) * 1000, 1),
        note=getattr(request.state, demo.NOTE_KEY, None),
    )
    if was_enabled and not _access_log.enabled:
        print(f"[demo] 访问日志写入失败，已停用：{_access_log.error}", file=sys.stderr)


@app.middleware("http")
async def demo_guard(request: Request, call_next):
    """KB_DEMO_MODE=1 时，公网只允许"提问 + 看页面"，并且每笔都留痕。

    放在应用层而不是只写在反代配置里，是因为换反代/换云主机时最容易出现的事故就是
    "反代规则忘了同步，后端端口直接裸奔"。这里挡一次，配置漏了也不会破。
    """
    if not settings.demo_mode:
        return await call_next(request)

    started = time.perf_counter()
    ip = demo.client_ip(dict(request.headers))

    blocked = demo.check_path(request.url.path)
    if not blocked.allow:
        _log_access(request, ip, blocked.status, started)
        return JSONResponse(status_code=blocked.status, content={"detail": blocked.reason})

    if not _limiter.allow(ip):
        # 识别不出来源时全体共用一个配额，这种降级必须是自解释的，
        # 否则现场只会看到"演示用着用着就打不开了"，查不到原因。
        hint = "（来源识别失败，全体共用配额：检查反代有没有透传 CF-Connecting-IP）" if ip == "unknown" else ""
        _log_access(request, ip, 429, started)
        return JSONResponse(
            status_code=429,
            content={"detail": f"演示环境限流：每个来源每分钟 {settings.demo_rate_limit} 次{hint}"},
            headers={"Retry-After": "60"},
        )
    response = await call_next(request)
    # 放到 call_next 之后，是因为端点在dept 校验上抛的 403 也走到这里，
    # 一行里就能同时看到"谁问了什么"和"这一下有没有被权限层拦下"。
    _log_access(request, ip, response.status_code, started)
    return response


class QueryIn(BaseModel):
    question: str = Field(min_length=2, max_length=500, description="用户问题")
    top_k: int | None = Field(default=None, ge=1, le=20)
    dept: str | None = Field(default=None, description="调用方所在部门，用于权限下推")
    scenario: str | None = Field(default=None, description="场景名；当前只有 ecom，不传则用主场景")
    doc_type: str | None = None
    equipment: str | None = None
    line: str | None = None
    task: str | None = Field(default=None, description="任务：auto / kb_qa / koubo；不传按问题意图自动判断")
    feedback: str | None = Field(default=None, max_length=300, description="对上一版答案的修改意见，重生成时带进提示词")
    scope: str = Field(default="kb", pattern="^(kb|web)$",
                       description="kb=库内检索（默认）；web=知识库拒答后的全网搜索兜底")


class KouboIn(BaseModel):
    theme: str = Field(default="励志", min_length=1, max_length=50)
    audience: str = Field(default="中年妈妈", min_length=1, max_length=50)
    tone: str = Field(default="沉稳", min_length=1, max_length=20)
    duration_seconds: int = Field(default=60, ge=15, le=300)
    ad_slot: str | None = Field(default=None, max_length=100, description="广告植入要求；不传按骨架默认")
    feedback: str | None = Field(default=None, max_length=300)
    scenario: str | None = None
    dept: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class BadcaseHitIn(BaseModel):
    chunk_id: str = Field(default="", max_length=200)
    title: str = Field(default="", max_length=300)
    source: str = Field(default="", max_length=200)
    score: float = 0.0


class BadcaseIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    answer: str = Field(default="", max_length=8000)
    feedback: str = Field(default="", max_length=300)
    task: str = Field(default="kb_qa", pattern="^(kb_qa|koubo)$")
    scenario: str | None = None
    dept: str | None = Field(default=None, max_length=50)
    hits: list[BadcaseHitIn] = Field(default_factory=list, max_length=20)


class BadcaseStatusIn(BaseModel):
    status: str = Field(pattern="^(open|fixed)$")


class HitOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    doc_type: str
    source: str
    score: float
    text: str


class WebHitOut(BaseModel):
    title: str
    link: str
    snippet: str = ""
    media: str = ""
    publish_date: str = ""


class QueryOut(BaseModel):
    question: str
    scenario: str
    task: str = "kb_qa"
    answer: str | None
    citations: list[int]
    hits: list[HitOut]
    abstained: bool
    low_confidence: bool
    latency_ms: int
    tokens: dict
    model: str | None
    source_scope: str = "kb"                      # kb=库内检索；web=全网搜索兜底
    web_hits: list[WebHitOut] = Field(default_factory=list)


class AgentStepOut(BaseModel):
    """agent 循环的一步：调了什么工具、用了什么 query、看到了什么。给前端和评测看决策过程。"""

    step: int
    action: str
    query: str | None = None
    n_hits: int | None = None
    top1: float | None = None
    latency_ms: float | None = None


class AgentOut(QueryOut):
    steps: list[AgentStepOut] = Field(default_factory=list)


def _scenario_entry(name: str | None) -> tuple[str, dict]:
    """场景名 → (名字, 场景状态)。未知场景 400，未灌库 503，消息里直接给出下一步。"""
    key = name or _state.get("primary", "ecom")
    entry = _state.get("scenarios", {}).get(key)
    if entry is None:
        raise HTTPException(status_code=400, detail=f"未知场景 {key!r}，可选：{', '.join(SCENARIOS)}")
    if entry["retriever"] is None:
        raise HTTPException(
            status_code=503,
            detail=(f"场景 {key!r} 尚未就绪：collection {entry['collection']} 不存在或为空。"
                    f"先灌库：python -m kbase ingest --data-dir <语料目录> --collection {entry['collection']}"),
        )
    return key, entry


def _filters(payload: QueryIn, scenario: str) -> Filters:
    # 演示环境里 dept 不能留空：空值等于"不加权限条件"，那样整套权限模型就是摆设。
    # 演示档的部门白名单校验需要场景名（当前只有 ecom）。
    if settings.demo_mode:
        decision = demo.check_dept(payload.dept, scenario)
        if not decision.allow:
            raise HTTPException(status_code=decision.status, detail=decision.reason)
    return Filters(doc_type=payload.doc_type, equipment=payload.equipment, line=payload.line, dept=payload.dept)

def _traced_request(state: Any, *, question: str, route: str, task: str, dept: str | None,
                    scenario: str | None, source_scope: str,
                    feedback: str | None = None) -> tracing.Request:
    """开请求级 trace，并把 trace id 顺手记进演示档审计日志。

    为什么要留这个 id：Langfuse 里那棵树和容器里那行 JSONL 是两套存储，
    事后要核对"这条回答当时检索到什么"，有这个 id 才能逐条对回去。
    """
    trace = tracing.request(
        "process-query",
        input=question,
        metadata={"route": route, "task": task, "dept": dept, "scenario": scenario,
                  "source_scope": source_scope, "feedback": feedback},
    )
    if trace.trace_id:
        demo.note(state, langfuse_trace_id=trace.trace_id)
    return trace


def _retrieve(payload: QueryIn, state: Any = None,
              trace: tracing.Request | None = None) -> tuple[list, float, str]:
    name, entry = _scenario_entry(payload.scenario)
    # 先暂存"问了什么、以哪个部门问的"，再动检索：dept 校验不通过时这行信息也已经在
    # request.state 上了，中间件那笔日志就不会只留下一个光秃秃的 403。
    demo.note(state, question=payload.question, dept=payload.dept or "", top_k=payload.top_k or settings.top_k,
              scenario=name)
    span = (trace.retrieval(query=payload.question, dept=payload.dept, collection=entry["collection"])
            if trace is not None else None)
    started = time.perf_counter()
    try:
        hits = entry["retriever"].search(payload.question, top_k=payload.top_k,
                                         filters=_filters(payload, name))
    except Exception as exc:
        if span is not None:
            span.end(hits=[], latency_ms=round((time.perf_counter() - started) * 1000, 1), error=str(exc))
        raise
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    if span is not None:
        span.end(hits=hits, latency_ms=elapsed)
    demo.note(
        state,
        hits=len(hits),
        top1=round(hits[0].score, 4) if hits else 0.0,
        abstained=(not hits) or hits[0].score < ABSTAIN_THRESHOLD,
    )
    return hits, elapsed, name


def _index() -> HTMLResponse:
    """返回 React 构建产物（webapp 构建到 src/kbase/web/app）。"""
    index = _APP_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=500,
                            detail="前端未构建：在 webapp 目录执行 npm ci && npm run build")
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    return _index()


# SPA 客户端路由统一回同一份外壳，由 React Router 决定渲染哪个页面。
@app.get("/kb", response_class=HTMLResponse, include_in_schema=False)
def kb_page() -> HTMLResponse:
    return _index()


@app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
def chat_page() -> HTMLResponse:
    return _index()


@app.get("/manage", response_class=HTMLResponse, include_in_schema=False)
def manage_page() -> HTMLResponse:
    return _index()


@app.get("/badcases", response_class=HTMLResponse, include_in_schema=False)
def badcases_page() -> HTMLResponse:
    return _index()


@app.get("/health")
def health() -> dict:
    store: VectorStore = _state.get("store")
    if store is None:
        raise HTTPException(status_code=503, detail="服务未就绪")
    llm: LLMClient = _state["llm"]
    scenarios = {}
    for name, entry in _state["scenarios"].items():
        cfg = SCENARIOS[name]
        scenarios[name] = {
            "label": cfg["label"],
            "collection": entry["collection"],
            # 未就绪的场景不去 count()：Milvus 对不存在的 collection 会打一条
            # ERROR 日志，healthcheck 每 30 秒一次，日志会被刷满。
            "rows": entry["store"].count() if entry["ready"] else 0,
            "ready": entry["ready"],
            "allowed_depts": list(cfg["depts"]),
        }
    payload = {
        "status": "ok",
        "primary_scenario": _state["primary"],
        "scenarios": scenarios,
        # 顶层 milvus 保留为主场景，兼容旧前端与运维脚本
        "milvus": {"collection": store.collection, "rows": store.count()},
        "embedding": {"provider": settings.embedding_provider, "model": settings.embedding_model,
                      "dim": settings.embedding_dim},
        "llm": {"configured": llm.configured, "model": settings.llm_model},
        # 阈值从这里读，避免前后端各写一份导致漂移
        "abstain_threshold": ABSTAIN_THRESHOLD,
    }
    if settings.demo_mode:
        payload["demo_mode"] = True
        payload["demo"] = {
            "allowed_depts": list(SCENARIOS[_state["primary"]]["depts"]),
            "blocked_paths": list(demo.BLOCKED_PATHS),
            "rate_limit_per_min": settings.demo_rate_limit,
        }
    else:
        # 内网地址与模型服务端点只在开发/交付自检时有用，公网演示不给
        payload["milvus"]["uri"] = store.uri
        payload["llm"]["base_url"] = settings.llm_base_url or "-"
    return payload


# ── 知识库浏览（只读；演示档强制按部门过滤） ──────────────────────────────


def _kb_dept(dept: str | None, scenario: str) -> str | None:
    if settings.demo_mode:
        decision = demo.check_dept(dept, scenario)
        if not decision.allow:
            raise HTTPException(status_code=decision.status, detail=decision.reason)
    return dept or None


def _dept_visible(doc: dict, dept: str | None) -> bool:
    # dept_scope 是显式部门列表（语料刻意不用 all 通配），空 dept 只在开发档出现
    return dept is None or dept in (doc.get("dept_scope") or [])


def _enrich_docs(docs: list[dict]) -> list[dict]:
    """用注册表补全文档级信息，并滤掉已删除的文档。

    向量库里每行的 title 是"分块所属小节"，拿它当文档标题会显示成
    "总则 › 第一条"这种片段；注册表里才有真正的文档级标题与类型。
    两边职责不同，展示时合到一起。
    """
    registry: Registry | None = _state.get("registry")
    if registry is None:
        return docs
    enriched: list[dict] = []
    for doc in docs:
        row = registry.get(doc["doc_id"])
        if row is None:
            enriched.append(doc)
            continue
        if row["status"] == "deleted":
            continue
        merged = {**doc, "title": row["title"], "doc_type": row["doc_type"]}
        if row["dept_scope"]:
            merged["dept_scope"] = list(row["dept_scope"])
        enriched.append(merged)
    return enriched


@app.get("/kb/docs")
def kb_docs(request: Request, scenario: str | None = None, dept: str | None = None) -> dict:
    name, entry = _scenario_entry(scenario)
    dept = _kb_dept(dept, name)
    demo.note(request.state, scenario=name, dept=dept or "")
    docs = [doc for doc in _enrich_docs(entry["store"].browse_documents()) if _dept_visible(doc, dept)]
    return {
        "scenario": name,
        "dept": dept,
        "total_docs": len(docs),
        "total_chunks": sum(doc["chunk_count"] for doc in docs),
        "docs": docs,
    }


@app.get("/kb/docs/{doc_id}/chunks")
def kb_chunks(doc_id: str, request: Request, scenario: str | None = None, dept: str | None = None) -> dict:
    name, entry = _scenario_entry(scenario)
    dept = _kb_dept(dept, name)
    demo.note(request.state, scenario=name, dept=dept or "")
    docs = {doc["doc_id"]: doc for doc in _enrich_docs(entry["store"].browse_documents())}
    doc = docs.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id!r} 不存在于场景 {name}")
    if not _dept_visible(doc, dept):
        raise HTTPException(status_code=403, detail=f"部门 {dept!r} 无权查看文档 {doc_id!r}")
    return {"scenario": name, "doc": doc, "chunks": entry["store"].chunks_of(doc_id)}


# ── 文档管理（上传 / 新版本 / 删除；演示档只读） ─────────────────────────


def _scenario_store(name: str) -> VectorStore:
    entry = _state["scenarios"].get(name)
    if entry is None:
        raise HTTPException(status_code=400, detail=f"未知场景 {name!r}，可选：{', '.join(SCENARIOS)}")
    if not entry["ready"]:
        raise HTTPException(status_code=503, detail=f"场景 {name!r} 的向量库未就绪，无法写入")
    return entry["store"]


def _parse_depts(raw: str, scenario: str) -> list[str]:
    allowed = list(SCENARIOS[scenario]["depts"])
    values = [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]
    if not values:
        return allowed
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise HTTPException(status_code=400,
                            detail=f"未知部门 {', '.join(unknown)}，可选：{', '.join(allowed)}")
    return list(dict.fromkeys(values))


@app.get("/api/documents")
def documents_list(request: Request, scenario: str | None = None, dept: str | None = None,
                   include_deleted: bool = False) -> dict:
    name, _entry = _scenario_entry(scenario)
    dept = _kb_dept(dept, name)
    demo.note(request.state, scenario=name, dept=dept or "")
    registry: Registry = _state["registry"]
    docs = registry.list_documents(name, include_deleted=include_deleted)
    if dept:
        docs = [doc for doc in docs if dept in (doc.get("dept_scope") or [])]
    return {"scenario": name, "dept": dept, "total": len(docs), "docs": docs}


@app.get("/api/documents/{doc_id}/versions")
def documents_versions(doc_id: str) -> dict:
    registry: Registry = _state["registry"]
    doc = registry.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id!r} 不在注册表中")
    return {"doc": doc, "versions": registry.versions(doc_id)}


@app.post("/api/documents/upload")
def documents_upload(
    file: Annotated[UploadFile, File()],
    scenario: Annotated[str | None, Form()] = None,
    doc_id: Annotated[str | None, Form()] = None,
    title: Annotated[str, Form()] = "",
    doc_type: Annotated[str | None, Form()] = None,
    dept_scope: Annotated[str, Form()] = "",
) -> dict:
    """新文档上传，或带 doc_id 作为既有文档的新版本。解析失败也要在注册表留痕。"""
    _require_not_demo()
    name, _entry = _scenario_entry(scenario)
    store = _scenario_store(name)
    registry: Registry = _state["registry"]

    filename = safe_filename(file.filename or "upload")
    try:
        check_suffix(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="空文件")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 上限")

    sha = digest_of(data)
    revive = False
    existing = registry.get(doc_id) if doc_id else None
    if doc_id and existing is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id!r} 不存在，无法作为新版本上传")
    if existing is not None:
        if existing["scenario"] != name:
            raise HTTPException(status_code=409,
                                detail=f"文档 {doc_id} 属于场景 {existing['scenario']}，不能传到 {name}")
        if existing["status"] == "deleted":
            raise HTTPException(status_code=409,
                                detail="文档已删除，不能追加版本；如需恢复请直接重新上传原文件")
        if registry.has_sha(doc_id, sha):
            raise HTTPException(status_code=409, detail="内容与现有版本完全相同（sha256 一致），无需重复上传")
        version = registry.next_version(doc_id)
        new_title = title.strip() or existing["title"]
        new_type = doc_type or existing["doc_type"]
        depts = _parse_depts(dept_scope, name) if dept_scope.strip() else list(existing["dept_scope"])
    else:
        doc_id = make_doc_id(filename, sha)
        clash = registry.get(doc_id)
        if clash is not None and clash["scenario"] != name:
            raise HTTPException(status_code=409,
                                detail=f"同内容的文档 {doc_id} 属于场景 {clash['scenario']}，不能传到 {name}")
        if clash is not None and clash["status"] != "deleted":
            raise HTTPException(status_code=409,
                                detail=f"相同内容的文档已存在：{doc_id}（{clash['title']}）")
        if clash is not None:
            # 删除后重新上传同一份文件：复活该文档并按新版本入库，
            # 否则"删了就想恢复"会被 409 永久挡住（同一文件哈希相同、doc_id 相同）。
            revive = True
            existing = clash
            version = registry.next_version(doc_id)
            new_title = title.strip() or clash["title"]
            new_type = doc_type or clash["doc_type"]
            depts = _parse_depts(dept_scope, name) if dept_scope.strip() else list(clash["dept_scope"])
        else:
            version = 1
            new_title = title.strip() or Path(filename).stem
            new_type = doc_type or "manual"
            depts = _parse_depts(dept_scope, name)

    if new_type not in DOC_TYPES:
        raise HTTPException(status_code=400, detail=f"doc_type 只接受：{', '.join(DOC_TYPES)}")

    stored = save_upload(data, scenario=name, doc_id=doc_id, version=version, filename=filename)
    if existing is None:
        registry.create_document(doc_id=doc_id, title=new_title, doc_type=new_type,
                                 scenario=name, dept_scope=depts, current_version=version)
    elif revive:
        registry.restore_document(doc_id)
    registry.add_version(doc_id=doc_id, version=version, filename=filename,
                         stored_path=str(stored), sha256=sha, size_bytes=len(data))
    try:
        raw, _front = parse_upload(stored, doc_id=doc_id, title=new_title, doc_type=new_type,
                                   dept_scope=depts, version=version)
        written = ingest_upload(raw, store, _state["embedder"])
    except Exception as exc:  # noqa: BLE001 失败版本要留在注册表里，前端能看到"哪次传坏了"
        registry.finish_version(doc_id, version, error=str(exc)[:500])
        raise HTTPException(status_code=400, detail=f"解析入库失败：{exc}") from exc

    registry.finish_version(doc_id, version, chunk_count=written)
    registry.update_document(doc_id, title=new_title, doc_type=new_type,
                             dept_scope=depts, current_version=version)
    return {"doc": registry.get(doc_id), "version": version, "chunks": written, "filename": filename}


@app.delete("/api/documents/{doc_id}")
def documents_delete(doc_id: str) -> dict:
    """软删：注册表打删除标记，Milvus 删掉该文档全部块（检索立即不可见）。"""
    _require_not_demo()
    registry: Registry = _state["registry"]
    doc = registry.get(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id!r} 不在注册表中")
    if doc["status"] == "deleted":
        return {"deleted": doc_id, "already": True}
    store = _scenario_store(doc["scenario"])
    store.delete_doc(doc_id)
    try:
        store.client.flush(store.collection)
        store.client.load_collection(store.collection)
    except Exception:  # noqa: BLE001 flush/load 失败不影响逻辑删除，检索会由后台加载补齐
        pass
    registry.mark_deleted(doc_id)
    return {"deleted": doc_id, "scenario": doc["scenario"]}


# ── golden 标注后台（仅本地开发模式；演示档由 demo.BLOCKED_PATHS 整体关掉） ──

DEFAULT_GOLDEN = {"ecom": "ecom_golden_v2.json"}
MAX_CASES_BYTES = 2_000_000


def _require_not_demo() -> None:
    if settings.demo_mode:
        raise HTTPException(status_code=403, detail="演示环境为只读模式，该写操作已关闭")


def _golden_file(golden: str | None, scenario: str) -> Path:
    name = golden or DEFAULT_GOLDEN.get(scenario, "")
    if not name or "/" in name or "\\" in name or not name.endswith(".json"):
        raise HTTPException(status_code=400, detail="golden 只接受 eval 目录下的 .json 文件名")
    path = (settings.eval_dir / name).resolve()
    if path.parent != settings.eval_dir.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail=f"评测集不存在：{name}")
    return path


def _cases_scenario(scenario: str | None) -> str:
    name = scenario or _state.get("primary", "ecom")
    if name not in SCENARIOS:
        raise HTTPException(status_code=400, detail=f"未知场景 {name!r}，可选：{', '.join(SCENARIOS)}")
    return name


class CasesPayload(BaseModel):
    scenario: str | None = None
    golden: str | None = None
    cases: list[dict]


@app.get("/cases/list")
def cases_list(scenario: str | None = None, golden: str | None = None) -> dict:
    _require_not_demo()
    name = _cases_scenario(scenario)
    path = _golden_file(golden, name)
    cases = json.loads(path.read_text(encoding="utf-8"))
    case_types: dict[str, int] = {}
    for case in cases:
        key = str(case.get("case_type") or "未分类")
        case_types[key] = case_types.get(key, 0) + 1
    return {"scenario": name, "golden": path.name, "count": len(cases), "case_types": case_types, "cases": cases}


@app.post("/cases/save")
def cases_save(payload: CasesPayload) -> dict:
    _require_not_demo()
    name = _cases_scenario(payload.scenario)
    path = _golden_file(payload.golden, name)
    try:
        validate_cases(payload.cases)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    text = json.dumps(payload.cases, ensure_ascii=False, indent=2) + "\n"
    if len(text.encode("utf-8")) > MAX_CASES_BYTES:
        raise HTTPException(status_code=413, detail="评测集超过 2MB 上限")
    # 覆盖前留一份 .bak：这个页面是给人手改标注的，改坏了要能一键退回
    path.with_name(path.name + ".bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return {"saved": len(payload.cases), "scenario": name, "golden": path.name}


@app.post("/api/badcases")
def badcase_add(payload: BadcaseIn) -> dict:
    """用户在问答页点「仍不满意」时落一条记录。写操作，演示档关闭。"""
    _require_not_demo()
    scenario = _cases_scenario(payload.scenario)
    store: BadcaseStore = _state["badcases"]
    case = store.add(
        scenario=scenario,
        dept=payload.dept or "",
        task=payload.task,
        question=payload.question,
        answer=payload.answer,
        feedback=payload.feedback,
        hits=[hit.model_dump() for hit in payload.hits],
    )
    return {"badcase": case}


@app.get("/api/badcases")
def badcase_list(scenario: str | None = None, status: str | None = None,
                 limit: int = Query(default=100, ge=1, le=500)) -> dict:
    if status is not None and status not in STATUSES:
        raise HTTPException(status_code=400, detail=f"未知状态 {status!r}，可选：{', '.join(STATUSES)}")
    name = _cases_scenario(scenario)
    store: BadcaseStore = _state["badcases"]
    cases = store.list(scenario=name, status=status, limit=limit)
    return {"scenario": name, "total": len(cases), "cases": cases}


@app.patch("/api/badcases/{case_id}")
def badcase_set_status(case_id: int, payload: BadcaseStatusIn) -> dict:
    _require_not_demo()
    store: BadcaseStore = _state["badcases"]
    if not store.set_status(case_id, payload.status):
        raise HTTPException(status_code=404, detail=f"badcase {case_id} 不存在")
    return {"id": case_id, "status": payload.status}


def _web_scope_allowed() -> None:
    """全网搜索是按次计费的外部调用，演示档（公网入口）直接关闭，避免被刷成本。"""
    if settings.demo_mode:
        raise HTTPException(status_code=403, detail="演示环境为控制外部调用成本，全网搜索已关闭")


def _run_web_search(question: str) -> list[websearch.WebHit]:
    try:
        return websearch.search(question)
    except websearch.WebSearchError as exc:
        # 502：上游搜索服务失败，不是调用方的错；文案里已经带 HTTP 状态和平台原因
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _query_web(payload: QueryIn, request: Request) -> QueryOut:
    """知识库拒答后的全网兜底（非流式）。答案与来源链接一起返回，绝不混入库内 hits。"""
    _web_scope_allowed()
    scenario, _entry = _scenario_entry(payload.scenario)
    llm: LLMClient = _state["llm"]
    if not llm.configured:
        raise HTTPException(status_code=503, detail="LLM 未配置，无法调用全网搜索")
    demo.note(request.state, question=payload.question, dept=payload.dept or "",
              scenario=scenario, scope="web")
    trace = _traced_request(request.state, question=payload.question, route="/query", task="kb_qa",
                            dept=payload.dept, scenario=scenario, source_scope="web",
                            feedback=payload.feedback)
    span = trace.web_search(query=payload.question)
    started = time.perf_counter()
    try:
        web_hits = _run_web_search(payload.question)
    except Exception as exc:
        span.end(hits=[], latency_ms=round((time.perf_counter() - started) * 1000, 1), error=str(exc))
        trace.end(error=str(exc))
        raise
    search_ms = int((time.perf_counter() - started) * 1000)
    span.end(hits=web_hits, latency_ms=float(search_ms))
    outs = [WebHitOut(**asdict(h)) for h in web_hits]
    if not web_hits:
        # 没有来源就不让模型自由发挥，这是"可溯源"底线
        reason = "全网搜索也没有找到明确结果，建议换个问法或转人工。"
        trace.end(output=reason)
        return QueryOut(
            question=payload.question, scenario=scenario, task="kb_qa",
            answer=reason,
            citations=[], hits=[], abstained=True, low_confidence=True,
            latency_ms=search_ms, tokens={"prompt": 0, "completion": 0, "total": 0},
            model=None, source_scope="web", web_hits=outs,
        )
    try:
        answer = llm.answer_messages(
            build_web_messages(payload.question, web_hits, feedback=payload.feedback),
            n_hits=len(web_hits),
            meta={"source_scope": "web", "n_web_hits": len(web_hits), "scenario": scenario},
            trace_parent=trace,
        )
    except Exception as exc:
        trace.end(error=str(exc))
        raise
    trace.end(output=answer.text)
    return QueryOut(
        question=payload.question, scenario=scenario, task="kb_qa",
        answer=answer.text, citations=answer.citations, hits=[],
        abstained=False, low_confidence=False,
        latency_ms=answer.latency_ms + search_ms,
        tokens={"prompt": answer.prompt_tokens, "completion": answer.completion_tokens,
                "total": answer.total_tokens},
        model=answer.model, source_scope="web", web_hits=outs,
    )


@app.post("/query", response_model=QueryOut)
def query(payload: QueryIn, request: Request) -> QueryOut:
    if payload.scope == "web":
        return _query_web(payload, request)
    try:
        task = route_task(payload.question, payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    trace = _traced_request(request.state, question=payload.question, route="/query", task=task,
                            dept=payload.dept, scenario=payload.scenario or _state.get("primary", "ecom"),
                            source_scope="kb", feedback=payload.feedback)
    hits, retrieval_ms, scenario = _retrieve(payload, request.state, trace=trace)
    llm: LLMClient = _state["llm"]
    started = time.perf_counter()
    hit_outs = [HitOut(**asdict(h)) for h in hits]

    # 口播是生成任务：0.45 的检索拒答闸门不适用（骨架本身就能撑起一篇稿），
    # 素材召回只是加分项，所以这里不判 abstained。
    if task == "koubo":
        if not llm.configured:
            trace.end()
            return QueryOut(
                question=payload.question, scenario=scenario, task=task, answer=None, citations=[],
                hits=hit_outs, abstained=False, low_confidence=False,
                latency_ms=int(retrieval_ms), tokens={"prompt": 0, "completion": 0, "total": 0}, model=None,
            )
        try:
            answer = llm.answer_messages(
                build_koubo_messages(
                    question=payload.question,
                    references=build_context(hits),
                    feedback=payload.feedback,
                ),
                meta={"skill": "koubo", "n_hits": len(hits), "scenario": scenario,
                      "top1": round(hits[0].score, 4) if hits else 0.0, "retrieval_ms": retrieval_ms},
                temperature=KOUBO_TEMPERATURE,
                trace_parent=trace,
            )
        except Exception as exc:
            trace.end(error=str(exc))
            raise
        trace.end(output=answer.text)
        return QueryOut(
            question=payload.question,
            scenario=scenario,
            task=task,
            answer=answer.text,
            citations=[],
            hits=hit_outs,
            abstained=False,
            low_confidence=False,
            latency_ms=answer.latency_ms + int(retrieval_ms),
            tokens={"prompt": answer.prompt_tokens, "completion": answer.completion_tokens,
                    "total": answer.total_tokens},
            model=answer.model,
        )

    best = hits[0].score if hits else 0.0
    # 低置信度直接拒答，不进模型。这一条同时省下 100% 的推理成本
    if not hits or best < ABSTAIN_THRESHOLD:
        reason = "依据不足：知识库中没有与该问题足够相关的资料，已按拒答策略处理，建议转人工或补充对应文档。"
        trace.end(output=reason)
        return QueryOut(
            question=payload.question,
            scenario=scenario,
            task=task,
            answer=reason,
            citations=[],
            hits=hit_outs,
            abstained=True,
            low_confidence=True,
            latency_ms=int((time.perf_counter() - started) * 1000) + int(retrieval_ms),
            tokens={"prompt": 0, "completion": 0, "total": 0},
            model=None,
        )

    if not llm.configured:
        trace.end()
        return QueryOut(
            question=payload.question, scenario=scenario, task=task, answer=None, citations=[],
            hits=hit_outs,
            abstained=False, low_confidence=False,
            latency_ms=int(retrieval_ms), tokens={"prompt": 0, "completion": 0, "total": 0}, model=None,
        )

    try:
        answer = llm.answer_messages(
            llm.build_messages(payload.question, hits, feedback=payload.feedback),
            n_hits=len(hits),
            meta={"n_hits": len(hits), "context_chars": len(build_context(hits)), "scenario": scenario,
                  "task": task, "top1": round(best, 4), "retrieval_ms": retrieval_ms,
                  "dept": payload.dept},
            trace_parent=trace,
        )
    except Exception as exc:
        trace.end(error=str(exc))
        raise
    trace.end(output=answer.text)
    return QueryOut(
        question=payload.question,
        scenario=scenario,
        task=task,
        answer=answer.text,
        citations=answer.citations,
        hits=hit_outs,
        abstained="依据不足" in answer.text[:12],
        low_confidence=False,
        latency_ms=answer.latency_ms + int(retrieval_ms),
        tokens={"prompt": answer.prompt_tokens, "completion": answer.completion_tokens, "total": answer.total_tokens},
        model=answer.model,
    )


@app.post("/agent/query", response_model=AgentOut)
def agent_query(payload: QueryIn, request: Request) -> AgentOut:
    """ReAct-lite：模型自己决定查几次、换什么词；最多 3 步，用完没结论就拒答。

    和 /query 的分工：/query 是固定的一次召回 + 一次生成，便宜、可预测，是默认路径；
    这里只为多跳问题（两篇文档的规则叠在一起）准备，多花几次 LLM 调用换召回覆盖。
    全网搜索在这里不是固定兜底，而是模型可选的一个工具（演示档不提供）。
    """
    if payload.scope != "kb":
        raise HTTPException(status_code=400, detail="agent 模式只做库内检索；全网搜索是它可选的一个工具")
    try:
        task = route_task(payload.question, payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if task != "kb_qa":
        raise HTTPException(status_code=400, detail="agent 模式只处理知识问答；口播生成请用 /skills/koubo")
    name, entry = _scenario_entry(payload.scenario)
    demo.note(request.state, question=payload.question, dept=payload.dept or "",
              top_k=payload.top_k or settings.top_k, scenario=name)
    trace = _traced_request(request.state, question=payload.question, route="/agent/query", task=task,
                            dept=payload.dept, scenario=name, source_scope="kb")
    llm: LLMClient = _state["llm"]
    if not llm.configured:
        trace.end()
        return AgentOut(
            question=payload.question, scenario=name, task=task, answer=None, citations=[], hits=[],
            abstained=False, low_confidence=False, latency_ms=0,
            tokens={"prompt": 0, "completion": 0, "total": 0}, model=None,
        )
    try:
        result = agent.run(
            question=payload.question,
            scenario=name,
            collection=entry["collection"],
            retriever=entry["retriever"],
            filters=_filters(payload, name),
            llm=llm,
            trace=trace,
            top_k=payload.top_k,
            allow_web=not settings.demo_mode,
        )
    except Exception as exc:
        trace.end(error=str(exc))
        raise
    trace.end(output=result.answer)
    demo.note(request.state, agent_steps=len(result.steps),
              hits=len(result.hits), abstained=result.abstained)
    return AgentOut(
        question=payload.question, scenario=name, task=task, answer=result.answer,
        citations=result.citations,
        hits=[HitOut(**asdict(h)) for h in result.hits],
        abstained=result.abstained, low_confidence=result.abstained,
        latency_ms=result.latency_ms, tokens=result.tokens, model=result.model,
        web_hits=[WebHitOut(**asdict(h)) for h in result.web_hits],
        steps=[AgentStepOut(**step) for step in result.steps],
    )


async def _stream_web(payload: QueryIn, request: Request):
    """全网搜索的 SSE 版本。事件结构与库内一致，额外带 source_scope/web_hits。"""
    _web_scope_allowed()
    scenario, _entry = _scenario_entry(payload.scenario)
    llm: LLMClient = _state["llm"]
    demo.note(request.state, question=payload.question, dept=payload.dept or "",
              scenario=scenario, scope="web")
    trace = _traced_request(request.state, question=payload.question, route="/query/stream", task="kb_qa",
                            dept=payload.dept, scenario=scenario, source_scope="web",
                            feedback=payload.feedback)
    span = trace.web_search(query=payload.question)
    started = time.perf_counter()
    try:
        web_hits = _run_web_search(payload.question)
    except Exception as exc:
        span.end(hits=[], latency_ms=round((time.perf_counter() - started) * 1000, 1), error=str(exc))
        trace.end(error=str(exc))
        raise
    search_ms = round((time.perf_counter() - started) * 1000, 1)
    span.end(hits=web_hits, latency_ms=search_ms)
    messages = (build_web_messages(payload.question, web_hits, feedback=payload.feedback)
                if web_hits else None)

    async def gen():
        text = ""
        try:
            retrieval = {
                "scenario": scenario,
                "task": "kb_qa",
                "skill_label": SKILLS["kb_qa"].label,
                "hits": [],
                "best_score": 0.0,
                "retrieval_ms": search_ms,
                "abstained": False,
                "source_scope": "web",
                "web_hits": [asdict(h) for h in web_hits],
            }
            yield f"event: retrieval\ndata: {json.dumps(retrieval, ensure_ascii=False)}\n\n"

            if not web_hits or not llm.configured:
                if not web_hits:
                    text = "全网搜索也没有找到明确结果，建议换个问法或转人工。"
                else:
                    text = "LLM 未配置，仅返回全网来源列表。"
                yield f"event: token\ndata: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
                done = {"tokens": 0, "model": None, "task": "kb_qa", "source_scope": "web"}
                yield f"event: done\ndata: {json.dumps(done, ensure_ascii=False)}\n\n"
                return

            pieces: list[str] = []
            for piece in llm.stream_messages(
                messages,
                meta={"scenario": scenario, "task": "kb_qa", "source_scope": "web",
                      "n_web_hits": len(web_hits), "search_ms": search_ms},
                trace_parent=trace,
            ):
                pieces.append(piece)
                yield f"event: token\ndata: {json.dumps({'text': piece}, ensure_ascii=False)}\n\n"

            text = "".join(pieces)
            citations = _extract_citations(text, len(web_hits))
            done = {"citations": citations, "chars": len(text), "task": "kb_qa", "source_scope": "web"}
            yield f"event: done\ndata: {json.dumps(done, ensure_ascii=False)}\n\n"
        except Exception as exc:
            trace.end(error=str(exc))
            raise
        finally:
            # 客户端中途断开（GeneratorExit）也在这里收口，输出的是已生成的部分
            trace.end(output=text or None)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/query/stream")
async def query_stream(payload: QueryIn, request: Request):
    """SSE 流式问答。前端边收边渲染，首字延迟（TTFT）远小于等全文。

    事件顺序：event=retrieval（先给出处，让用户看到依据）→ event=token（正文）→ event=done（统计）。
    先推送出处再推送结论：答案还没说完，依据已经亮出来，用户可以直接核对原文。

    检索事件里带 task/skill_label：口播生成时前端把"检索依据"改叫"参考素材"，
    用户一眼能看出这次不是问答，而是按需求写稿。
    """
    if payload.scope == "web":
        return await _stream_web(payload, request)
    try:
        task = route_task(payload.question, payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    trace = _traced_request(request.state, question=payload.question, route="/query/stream", task=task,
                            dept=payload.dept, scenario=payload.scenario or _state.get("primary", "ecom"),
                            source_scope="kb", feedback=payload.feedback)
    hits, retrieval_ms, scenario = _retrieve(payload, request.state, trace=trace)
    llm: LLMClient = _state["llm"]
    if task == "koubo":
        messages = build_koubo_messages(
            question=payload.question,
            references=build_context(hits),
            feedback=payload.feedback,
        )
    else:
        messages = llm.build_messages(payload.question, hits, feedback=payload.feedback)
    skill = SKILLS[task]

    async def gen():
        text = ""
        try:
            payload_out = {
                "scenario": scenario,
                "task": task,
                "skill_label": skill.label,
                "hits": [asdict(h) for h in hits],
                "best_score": hits[0].score if hits else 0.0,
                "retrieval_ms": retrieval_ms,
                "abstained": task != "koubo" and ((not hits) or (hits[0].score < ABSTAIN_THRESHOLD)),
            }
            yield f"event: retrieval\ndata: {json.dumps(payload_out, ensure_ascii=False)}\n\n"

            if payload_out["abstained"] or not llm.configured:
                if payload_out["abstained"]:
                    text = "依据不足，已按拒答策略处理。"
                elif task == "koubo":
                    text = "LLM 未配置，无法生成口播稿，仅返回参考素材。"
                else:
                    text = "LLM 未配置，仅返回检索结果。"
                yield f"event: token\ndata: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
                yield f"event: done\ndata: {json.dumps({'tokens': 0, 'model': None, 'task': task}, ensure_ascii=False)}\n\n"
                return

            chunks = llm.stream_messages(
                messages,
                temperature=KOUBO_TEMPERATURE if task == "koubo" else None,
                meta={"scenario": scenario, "task": task, "retrieval_ms": retrieval_ms,
                      "n_hits": len(hits), "best_score": hits[0].score if hits else 0.0,
                      "source_scope": "kb"},
                trace_parent=trace,
            )
            pieces: list[str] = []
            for piece in chunks:
                pieces.append(piece)
                yield f"event: token\ndata: {json.dumps({'text': piece}, ensure_ascii=False)}\n\n"

            text = "".join(pieces)
            citations = [] if task == "koubo" else _extract_citations(text, len(hits))
            yield f"event: done\ndata: {json.dumps({'citations': citations, 'chars': len(text), 'task': task}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            trace.end(error=str(exc))
            raise
        finally:
            trace.end(output=text or None)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/skills/koubo")
def koubo_endpoint(payload: KouboIn) -> dict:
    """结构化口播生成：字段化需求 → 检索可用素材 → 选骨架 → 专用提示词生成。

    和 /query 的 task=koubo 是同一条生成链，区别只在需求来自表单而不是自由文本；
    给 MCP / 外部系统调用时字段比自然语言更稳。
    """
    question = format_koubo_request(
        payload.theme, payload.audience, payload.tone, payload.duration_seconds, payload.ad_slot)
    query_in = QueryIn(question=question, top_k=payload.top_k, dept=payload.dept, scenario=payload.scenario)
    trace = _traced_request(None, question=question, route="/skills/koubo", task="koubo",
                            dept=payload.dept, scenario=payload.scenario or _state.get("primary", "ecom"),
                            source_scope="kb", feedback=payload.feedback)
    hits, retrieval_ms, scenario = _retrieve(query_in, trace=trace)
    skeletons = select_skeletons(question, theme=payload.theme, audience=payload.audience, tone=payload.tone)
    skeleton_brief = [
        {"id": item["id"], "theme": item["theme"], "audience": item["audience"], "tone": item["tone"]}
        for item in skeletons
    ]
    llm: LLMClient = _state["llm"]
    if not llm.configured:
        trace.end()
        return {
            "task": "koubo", "scenario": scenario, "script": None, "citations": [],
            "skeletons": skeleton_brief, "hits": [asdict(h) for h in hits],
            "retrieval_ms": retrieval_ms, "tokens": {"prompt": 0, "completion": 0, "total": 0}, "model": None,
        }
    try:
        answer = llm.answer_messages(
            build_koubo_messages(
                question=question,
                references=build_context(hits),
                feedback=payload.feedback,
                skeletons=skeletons,
            ),
            meta={"skill": "koubo", "n_hits": len(hits), "scenario": scenario,
                  "top1": round(hits[0].score, 4) if hits else 0.0, "retrieval_ms": retrieval_ms},
            temperature=KOUBO_TEMPERATURE,
            trace_parent=trace,
        )
    except Exception as exc:
        trace.end(error=str(exc))
        raise
    trace.end(output=answer.text)
    return {
        "task": "koubo",
        "scenario": scenario,
        "script": answer.text,
        "citations": answer.citations,
        "skeletons": skeleton_brief,
        "hits": [asdict(h) for h in hits],
        "retrieval_ms": retrieval_ms,
        "latency_ms": answer.latency_ms + int(retrieval_ms),
        "tokens": {"prompt": answer.prompt_tokens, "completion": answer.completion_tokens,
                   "total": answer.total_tokens},
        "model": answer.model,
    }


@app.post("/ingest")
def ingest_endpoint(force: bool = False) -> dict:
    report, store, _ = ingest(force=force)
    return {**vars(report), "rows": store.count()}


@app.get("/eval")
def eval_endpoint(k: int | None = None, golden: str = "ecom_golden_v2.json", scenario: str | None = None) -> dict:
    retriever = _scenario_entry(scenario)[1]["retriever"] if scenario else _state["retriever"]
    try:
        report = run_eval(retriever, golden=golden, k=k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return report.to_dict()


# 与 evaluator 保持同一口径：低于此分认为"库里没有相关材料"
ABSTAIN_THRESHOLD = 0.45
