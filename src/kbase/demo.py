"""公网/演示环境的只读闸门：陌生人能对服务做什么。

`KB_DEMO_MODE=0` 时整个模块不参与；置 1 后 `api.py` 的中间件会拦掉写操作与结构探测接口，
并强制请求方声明一个真实部门。

拦哪些，为什么：

| 路径 | 性质 | 公网放开会怎样 |
|---|---|---|
| `POST /ingest` | 写操作：按 doc_id 删旧再重灌 | 任何人能触发全库重建 |
| `GET /eval` | 一次跑完整 golden set 检索 | 天然的 CPU 入口 |
| `/docs` `/redoc` `/openapi.json` | 结构信息 | 接口面、字段名、校验规则全部外泄 |
| `dept` 为空 | 等于"不过滤" | 权限模型失效 |

闸门放在应用里而不是只写反代配置：反代和应用在同一圈地址，规则放应用内，
换任何反代、任何云主机都不会出现"配置忘了同步 → 直连端口裸奔"。
反代再挡一层是纵深防御，不是唯一防线。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# 演示环境禁止访问的路径。写操作 + 结构探测两类，判断用前缀匹配，
# 这样 /docs/oauth2-redirect 这类派生路径也一并盖住。
# /cases 是 golden 标注后台（可增删改评测题并保存回文件），本质是写操作，
# 公网演示必须整个关掉；知识库浏览 /kb 是只读的，挂在 PAGE_PATHS 里正常开放。
# /api/documents/upload 是上传入库入口，演示档只读所以整条关闭；
# 删除走 DELETE /api/documents/{id}，由端点内的 _require_not_demo 拦截。
BLOCKED_PATHS = ("/ingest", "/eval", "/cases", "/docs", "/redoc", "/openapi.json",
                 "/api/documents/upload")

# 只读的页面路径。进日志时归为 page_view，好和真实问答请求分开看。
PAGE_PATHS = ("/", "/kb", "/chat", "/manage", "/badcases")

# 允许的部门 = 语料里真实出现过的 dept_scope 值。
# 刻意不含空值：空 dept 在检索层意味着"不加权限条件"。
ECOM_DEPTS = ("cs", "aftersales", "logistics", "member", "risk", "finance", "hr", "ops")

# 反代一定会写的头，按信任度排序。只有当入口必然经过可信反代时才采信它们，见文件末尾说明。
_IP_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "x-real-ip")

# 提问原文进日志时截断到这个长度：行宽可预测，也顺手挡住"拿问题字段当缓冲区"
MAX_QUESTION_CHARS = 200


@dataclass
class Decision:
    """一次放行/拒绝的判断结果。"""

    allow: bool
    status: int = 200
    reason: str = ""


class RateLimiter:
    """固定窗口计数：每个 key 在 window 秒内最多 limit 次。

    边界说明：
      - 状态在进程内，多副本部署时每个副本各算各的，实际限额要乘副本数；
      - 重启即清零；
      - key 来自反代头，防的是高频刷接口，不是真正的 DDoS。
    演示档真正该挡的写操作已由 BLOCKED_PATHS 关闭，这一层只做兜底。
    """

    def __init__(self, limit: int, window: int, clock=time.time) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock                # 单测注入假时钟，不靠改全局 time
        self._slot = -1
        self._hits: dict[str, int] = {}    # key → 本窗口已用次数

    def allow(self, key: str) -> bool:
        slot = int(self._clock() // self.window)
        if slot != self._slot:
            # 窗口滚动：表里所有计数都属于上一窗口，整表作废。
            # 早期版本是"每个 key 带自己的窗口号 + 事后清 stale"，
            # 但新访客走不到清理分支，计数会一直堆着（单测抓出来的）。
            self._slot = slot
            self._hits.clear()
        used = self._hits.get(key, 0)
        if used >= self.limit:
            return False
        self._hits[key] = used + 1
        return True

    def remaining(self, key: str) -> int:
        slot = int(self._clock() // self.window)
        if slot != self._slot:
            return self.limit
        return max(self.limit - self._hits.get(key, 0), 0)


def check_path(path: str) -> Decision:
    """这个路径在演示环境能不能访问。"""
    for blocked in BLOCKED_PATHS:
        if path == blocked or path.startswith(f"{blocked}/"):
            return Decision(False, 403, f"演示环境只开放检索问答，{blocked} 已关闭")
    return Decision(True)


def check_dept(dept: str | None, scenario: str = "ecom") -> Decision:
    """dept 必须是语料里真实存在的一个部门。"""
    allowed = ECOM_DEPTS
    if dept is None or dept == "":
        return Decision(False, 403, f"演示环境必须指定 dept（{scenario}），可选值：" + ", ".join(allowed))
    if dept not in allowed:
        return Decision(False, 403, f"未知部门 {dept!r}（{scenario}），可选值：" + ", ".join(allowed))
    return Decision(True)


def client_ip(headers: dict[str, str]) -> str:
    """取真实来源 IP，供限流计数用。

    HTTP 头名不区分大小写，而 Starlette 的 `Headers` 转成普通 dict 后会保留收到时的
    原始大小写。cloudflared 发的是 `CF-Connecting-IP`，只查小写名会让所有访客落进同一个
    unknown 桶，限流变成"超出一个人次后所有人被拒"。所以先统一转小写再查。

    信任边界：只有当所有流量必然经过可信反代时，`X-Forwarded-For` 才可信。
    生产入口是 cloudflared，它会覆盖写这两个头；应用端口只绑 `127.0.0.1`，
    直连者伪造的头只会污染自己的限流计数。
    """
    lowered = {str(key).lower(): value for key, value in headers.items()}
    for name in _IP_HEADERS:
        value = lowered.get(name)
        if value:
            return value.split(",")[0].strip() or "unknown"
    return "unknown"


# ── 访问留痕：谁问了什么、谁撞了闸门 ─────────────────────────────────────────
#
# 问题：只读档把门挡住了，但挡住之后什么都不留，事后无法核对——
# 访客问了什么、有没有人尝试 /ingest、限流有没有按来源分开。
# 一行 JSONL 记一次请求，事后可用 `python -m kbase demo-log` 读出来。
#
# 两个刻意的取舍：
#   1. **IP 只存加盐哈希**（12 位前缀）。演示场景要的是"区分开了几个人"，不是"知道是谁"，
#      存明文 IP 属于白背一个合规风险；盐默认每个进程随机，所以重启后同一访客会算成新人，
#      这是有意的：宁可统计断层，也不留可反查的长期标识。要长期串联就显式设
#      KB_DEMO_IP_SALT。
#   2. **不新开一个 HTTP 端点读日志**。demo 档的原则是把公网能碰的面缩到最小，
#      再加一个"读全部访问记录"的接口，等于自己开一个后门。日志落在挂载卷里，
#      用 CLI 或 docker exec 在机内读。


def ip_tag(ip: str, salt: str) -> str:
    """来源 IP → 稳定但不可逆的短标识。同盐同 IP 结果一致，换盐结果完全不同。"""
    digest = hashlib.sha256(f"{salt}|{ip}".encode()).hexdigest()
    return digest[:12]


# 提问细节先暂存在请求上，出响应时由中间件一行落盘。为什么不在端点里直接写：
# 端点写不了"被 403/429 挡掉"的那些请求，而那些恰恰是最想看的。
NOTE_KEY = "demo_note"


def note(state: Any, **fields: Any) -> None:
    """往请求上暂存几个字段，留给日志那一行用。state 为 None 时静默跳过（非 HTTP 调用方）。"""
    if state is None:
        return
    existing = getattr(state, NOTE_KEY, None)
    if existing is None:
        existing = {}
        setattr(state, NOTE_KEY, existing)
    existing.update(fields)


def classify(path: str, status: int) -> str:
    """把"路径 + 状态码"翻译成人看得懂的动作名，日志读的时候不用自己推。"""
    if status == 429:
        return "rate_limited"
    if status == 403:
        if path.startswith(BLOCKED_PATHS):
            return "blocked_path"
        if path.startswith("/query"):
            return "bad_dept"
        return "denied"
    return "page_view" if path in PAGE_PATHS else "request"


def render_line(*, ts: float, ip: str, salt: str, method: str, path: str,
                status: int, ms: int, note: dict[str, Any] | None = None) -> str:
    """拼出一行 JSONL（不带换行符）。拆成纯函数是为了能直接断言形状，不必碰磁盘。

    问题原文走 json.dumps，换行与控制字符会被转义，所以提问者**没法用问题里的换行
    伪造第二条日志**——这是日志注入的经典口子，一行一条记录的可信度就靠它。
    """
    record: dict[str, Any] = {
        "ts": datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="seconds"),
        "ip": ip_tag(ip, salt),
        "method": method,
        "path": path,
        "status": status,
        "ms": ms,
        "kind": classify(path, status),
    }
    for key, value in (note or {}).items():
        if isinstance(value, str) and key == "question":
            value = value[:MAX_QUESTION_CHARS]
        record[key] = value
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


@dataclass
class AccessLog:
    """追加式 JSONL 访问日志。写失败时自我关闭，绝不把演示请求带崩。

    磁盘满 / 卷挂成只读，是公网长跑真会遇到的事；为了记一条日志让访客吃 500，
    是本末倒置。关掉之后 stderr 上留一句原因，运维看得到。
    """

    path: Path
    salt: str
    clock: Callable[[], float] = time.time
    enabled: bool = True
    error: str = ""
    dropped: int = field(default=0, init=False, repr=False)

    def write(self, **fields: Any) -> bool:
        if not self.enabled:
            self.dropped += 1
            return False
        line = render_line(salt=self.salt, ts=self.clock(), **fields)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # 一次 open 一行 write：O_APPEND 下单次小写入是原子的，
            # FastAPI 把同步端点丢线程池里并发跑也不会把两行绞在一起。
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            self.enabled = False
            self.error = f"{type(exc).__name__}: {exc}"
            self.dropped += 1
            return False
        return True


def read_log(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """读日志；坏行直接跳过，不让半行截断的 JSON 把整个统计带崩。"""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return rows if limit is None else rows[-limit:]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """把一堆日志行压成几眼能看完的数。分开写是因为 CLI 和以后可能的报表要用同一套口径。"""
    kinds: dict[str, int] = {}
    depts: dict[str, int] = {}
    questions: dict[str, int] = {}
    scores: list[float] = []
    abstained = 0
    for row in rows:
        kinds[row.get("kind", "?")] = kinds.get(row.get("kind", "?"), 0) + 1
        if row.get("dept"):
            depts[row["dept"]] = depts.get(row["dept"], 0) + 1
        if row.get("question"):
            q = row["question"][:60]
            questions[q] = questions.get(q, 0) + 1
        if isinstance(row.get("top1"), int | float):
            scores.append(float(row["top1"]))
            abstained += 1 if row.get("abstained") else 0
    return {
        "total": len(rows),
        "visitors": len({row.get("ip") for row in rows}),
        "kinds": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
        "depts": dict(sorted(depts.items(), key=lambda kv: -kv[1])),
        "top_questions": sorted(questions.items(), key=lambda kv: (-kv[1], kv[0]))[:10],
        "queries": len(scores),
        "avg_top1": round(sum(scores) / len(scores), 4) if scores else None,
        "abstained": abstained,
    }
