"""只读演示闸门的纯逻辑测试：不连 Milvus、不下模型。

这里不测 FastAPI 中间件本身（要走 lifespan，会加载 embedding 模型并连库），
只测闸门的决策逻辑：路径、部门、限流、来源 IP 与访问日志。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kbase import demo
from kbase.config import settings
from kbase.loaders import iter_doc_files, load_doc, load_meta_index


# ── 路径 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "path",
    ["/ingest", "/eval", "/cases", "/cases/list", "/cases/save", "/docs", "/redoc", "/openapi.json"],
)
def test_write_and_probe_paths_are_blocked(path: str) -> None:
    assert demo.check_path(path).allow is False


def test_derived_doc_paths_blocked_too() -> None:
    """/docs/oauth2-redirect 这类派生路径不能漏。"""
    assert demo.check_path("/docs/oauth2-redirect").allow is False


@pytest.mark.parametrize(
    "path",
    ["/", "/health", "/query", "/query/stream", "/kb", "/kb/docs", "/chat", "/manage",
     "/api/documents", "/badcases", "/api/badcases"],
)
def test_read_and_ask_paths_are_allowed(path: str) -> None:
    assert demo.check_path(path).allow is True


def test_blocked_paths_covers_every_write_endpoint() -> None:
    """写操作和评测端点必须都在黑名单里 —— 新增端点时这条测试会提醒你。"""
    assert {"/ingest", "/eval", "/cases", "/api/documents/upload"} <= set(demo.BLOCKED_PATHS)


def test_manage_pages_are_page_views() -> None:
    """前端新页面要登记成 page_view，否则访问日志里会被当成普通请求。"""
    assert {"/", "/chat", "/kb", "/manage", "/badcases"} <= set(demo.PAGE_PATHS)


# ── 部门 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("dept", [None, ""])
def test_empty_dept_is_rejected(dept: str | None) -> None:
    """空 dept = 不加权限条件，公网演示里等于把权限模型关掉。"""
    assert demo.check_dept(dept).allow is False


@pytest.mark.parametrize("dept", ["CS", "cs ", "all", "sales", "'; drop—", 'cs" or 1=1'])
def test_unknown_or_crafted_dept_is_rejected(dept: str) -> None:
    assert demo.check_dept(dept).allow is False


def test_rejection_message_lists_allowed_depts() -> None:
    """拒绝要告诉调用方能用什么，否则对方只能猜。"""
    reason = demo.check_dept("nope").reason
    assert all(d in reason for d in demo.ECOM_DEPTS)


@pytest.mark.parametrize("dept", ["cs", "aftersales", "logistics", "member", "risk", "finance", "hr", "ops"])
def test_allowed_depts(dept: str) -> None:
    assert demo.check_dept(dept).allow is True


def test_allowed_depts_match_real_corpus() -> None:
    """白名单必须等于语料里真实出现过的 dept_scope 并集。

    这条防"改了语料忘了改闸门"：新加一个部门却在白名单里查不到，
    该部门的文档在演示环境里永远搜不出来，现象很像检索坏了。
    电商目录含 PDF/DOCX，元数据在 sidecar `_meta.json` 里，必须一起读。
    """
    ecom_dir = settings.root / "data" / "ecom" / "docs"
    meta_index = load_meta_index(ecom_dir)
    corpus: set[str] = set()
    for path in iter_doc_files(ecom_dir):
        corpus.update(load_doc(path, meta_index).meta["dept_scope"])
    if not corpus:
        pytest.skip("电商语料目录为空，跳过一致性校验")
    # "all" 是"所有人可见"的通配值，不是部门身份，不参与白名单比对
    assert set(demo.ECOM_DEPTS) == corpus - {"all"}


# ── 限流 ────────────────────────────────────────────────────────────────
def test_rate_limiter_blocks_over_limit_within_window() -> None:
    limiter = demo.RateLimiter(limit=3, window=60)
    assert [limiter.allow("1.1.1.1") for _ in range(4)] == [True, True, True, False]
    assert limiter.remaining("1.1.1.1") == 0


def test_rate_limiter_is_per_key() -> None:
    """限流按来源算，一个人刷满不能把其他访客一起挡在外面。"""
    limiter = demo.RateLimiter(limit=1, window=60)
    assert limiter.allow("a") is True
    assert limiter.allow("b") is True


def test_rate_limiter_resets_on_new_window() -> None:
    """窗口一到就重新计数 —— 用注入的假时钟测，不去动全局 time。"""
    now = [1_700_000_000.0]
    limiter = demo.RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a")
    assert limiter.allow("a") is False
    now[0] += 61                                    # 跨过窗口边界
    assert limiter.allow("a") is True
    assert limiter.remaining("a") == 1


def test_old_window_counts_are_dropped_entirely() -> None:
    """窗口滚动后，上一窗口的计数既不该继续占内存，也不该继续占额度。

    这条测试原本是为了抓一个真实 bug：早期实现给每个 key 带窗口号再"事后清 stale"，
    结果新访客永远走不到清理分支，陈旧条目一路堆积。改成整表作废后这才是可验证的行为。
    """
    now = [1_700_000_000.0]
    limiter = demo.RateLimiter(limit=1, window=60, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("b") and limiter.allow("c")
    assert len(limiter._hits) == 3
    now[0] += 61
    assert limiter.allow("a") is True
    assert limiter._hits == {"a": 1}
    assert limiter.allow("a") is False


# ── 来源 IP ─────────────────────────────────────────────────────────────
def test_client_ip_prefers_cf_connecting_ip() -> None:
    headers = {"cf-connecting-ip": "9.9.9.9", "x-forwarded-for": "1.1.1.1"}
    assert demo.client_ip(headers) == "9.9.9.9"


@pytest.mark.parametrize("name", ["cf-connecting-ip", "CF-Connecting-IP", "X-Forwarded-For", "X-Real-IP"])
def test_client_ip_ignores_header_case(name: str) -> None:
    """回归测试，别改回去。

    只查小写键时，`dict(request.headers)` 会把反代原样发来的 `CF-Connecting-IP`
    保留成混合大小写，结果全部访客落进 unknown 桶，限流退化成
    "第 N 个人开始所有人都被拒"。这里逐一覆盖不同大小写形式。
    """
    assert demo.client_ip({name: "7.7.7.7"}) == "7.7.7.7"


def test_client_ip_takes_first_forwarded_entry() -> None:
    """XFF 是一串代理链，最左边才是真实客户端。"""
    assert demo.client_ip({"x-forwarded-for": "8.8.8.8, 10.0.0.2"}) == "8.8.8.8"


def test_client_ip_without_proxy_headers_is_unknown() -> None:
    """本机直连没有这些头 —— 说明限流会退化成"全体共用一个桶"，得让人看得见。"""
    assert demo.client_ip({}) == "unknown"


# ── 配置默认值 ──────────────────────────────────────────────────────────
def test_demo_mode_off_by_default() -> None:
    """默认必须是关。CI 的 ingest/eval 步骤依赖写路径可用。"""
    assert settings.demo_mode is False
    assert settings.demo_rate_limit > 0


# ── 访问留痕 ────────────────────────────────────────────────────────────
def _line(**overrides: object) -> dict[str, object]:
    base = dict(ts=1_700_000_000.0, ip="1.2.3.4", salt="s", method="POST",
                path="/query", status=200, ms=12.3)
    base.update(overrides)
    return json.loads(demo.render_line(**base))       # type: ignore[arg-type]


def test_ip_tag_is_stable_reversible_free_and_salt_bound() -> None:
    tag = demo.ip_tag("1.2.3.4", "salt-a")
    assert tag == demo.ip_tag("1.2.3.4", "salt-a")
    assert tag != demo.ip_tag("1.2.3.4", "salt-b")
    assert "1.2.3.4" not in tag and len(tag) == 12


def test_log_line_never_contains_raw_ip(tmp_path: Path) -> None:
    """来源只留哈希：日志文件本身不该成为一份可反查的访问者名单。"""
    row = _line(ip="203.0.113.9")
    assert "203.0.113.9" not in json.dumps(row)
    assert row["ip"] == demo.ip_tag("203.0.113.9", "s")


@pytest.mark.parametrize(
    ("path", "status", "kind"),
    [("/ingest", 403, "blocked_path"), ("/cases", 403, "blocked_path"),
     ("/cases/save", 403, "blocked_path"), ("/query", 403, "bad_dept"),
     ("/query", 429, "rate_limited"), ("/", 200, "page_view"),
     ("/chat", 200, "page_view"), ("/kb", 200, "page_view"),
     ("/kb/docs", 200, "request"),
     ("/query", 200, "request"), ("/health", 200, "request")],
)
def test_classify_names_the_action(path: str, status: int, kind: str) -> None:
    assert _line(path=path, status=status)["kind"] == kind


def test_question_is_truncated_but_line_stays_one_line() -> None:
    """日志注入的口子就在"问题里塞换行"这一条上：一行必须仍然只是一行。"""
    nasty = "七天无理由退货\n" + {"kind": "request", "status": 200}["kind"] + "×" * 500
    row = _line(note={"question": nasty})
    assert len(row["question"]) == demo.MAX_QUESTION_CHARS
    assert "\n" not in json.dumps(row)


def test_access_log_appends_one_json_per_call(tmp_path: Path) -> None:
    log = demo.AccessLog(path=tmp_path / "nested" / "access.jsonl", salt="s", clock=lambda: 1_700_000_000.0)
    assert log.write(ip="1.1.1.1", method="GET", path="/", status=200, ms=1.0) is True
    assert log.write(ip="2.2.2.2", method="POST", path="/query", status=200, ms=2.0,
                     note={"question": "q", "top1": 0.7}) is True
    lines = (tmp_path / "nested" / "access.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["top1"] == 0.7


def test_access_log_disables_itself_on_write_error(tmp_path: Path) -> None:
    """磁盘挂了就闭嘴，不能把访客的请求一起带崩。"""
    log = demo.AccessLog(path=tmp_path, salt="s")          # 路径是个目录 → 必然 OSError
    assert log.write(ip="1.1.1.1", method="GET", path="/", status=200, ms=1.0) is False
    assert log.enabled is False and log.error
    assert log.write(ip="1.1.1.1", method="GET", path="/", status=200, ms=1.0) is False
    assert log.dropped == 2                                 # 之后不再尝试打开文件


def test_read_log_skips_broken_lines(tmp_path: Path) -> None:
    """截断的半行 JSON 不能把整个统计带崩 —— 容器被 kill 时真会留半行。"""
    f = tmp_path / "access.jsonl"
    f.write_text('{"kind":"request"}\n不是JSON\n{"kind":"rate_limited"}\n\n', encoding="utf-8")
    assert [r["kind"] for r in demo.read_log(f)] == ["request", "rate_limited"]
    assert demo.read_log(tmp_path / "missing.jsonl") == []


def test_summarize_counts_visitors_kinds_and_abstentions() -> None:
    rows = [
        {"kind": "request", "ip": "a", "dept": "cs", "question": "退货时限", "top1": 0.72, "abstained": False},
        {"kind": "request", "ip": "a", "dept": "cs", "question": "退货时限", "top1": 0.31, "abstained": True},
        {"kind": "blocked_path", "ip": "b"},
        {"kind": "rate_limited", "ip": "c"},
    ]
    stats = demo.summarize(rows)
    assert stats["total"] == 4 and stats["visitors"] == 3
    assert stats["queries"] == 2 and stats["abstained"] == 1
    assert stats["kinds"] == {"request": 2, "blocked_path": 1, "rate_limited": 1}
    assert stats["top_questions"][0] == ("退货时限", 2)
    assert stats["avg_top1"] == 0.515


def test_note_merges_onto_request_state() -> None:
    """端点分两次暂存（先问题、后结果），最终要合成同一行。

    这里用普通对象而不是 Starlette 的 State：单测作业只装 `.[dev]`，
    闸门逻辑不该因为要 import fastapi 才测得动。
    """
    class _State:
        pass

    state = _State()
    demo.note(state, question="q")
    demo.note(state, top1=0.5)
    assert getattr(state, demo.NOTE_KEY) == {"question": "q", "top1": 0.5}
    demo.note(None, question="不该炸")      # type: ignore[arg-type]


def test_demo_log_default_path_is_outside_the_package() -> None:
    """日志默认落 cwd 下的 logs/，不能写进 site-packages：容器里那是只读的一层。"""
    assert settings.demo_log == "logs/demo_access.jsonl"
    assert not Path(settings.demo_log).is_absolute()
    assert settings.demo_ip_salt          # 空盐会让所有实例的哈希可预计算
