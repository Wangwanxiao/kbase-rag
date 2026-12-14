"""配置中心：环境变量 → 类型化配置。其余模块只从这里取配置。"""

from __future__ import annotations

import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# ── Windows 中文控制台编码修正 ────────────────────────────────────────────────
# Python 在交互式终端下用 UTF-8，但一旦输出被管道或重定向（`| more`、写日志文件、
# CI 里收集 stdout），Windows 就回落到 GBK(cp936)，此时任何中文之外的符号（✓ ✗ ℃ ±）
# 都会抛 UnicodeEncodeError 直接崩掉进程。中文 Windows 服务器上输出被重定向时必现。
# 统一在最早被导入的 config 模块里把 stdout/stderr 钉成 UTF-8。
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001  某些被替换掉的流不支持 reconfigure，忽略即可
            pass

# 项目根目录（src/kbase/config.py 往上三层）
ROOT = Path(__file__).resolve().parents[2]

# 必须在 import sentence_transformers 之前设置 HF_HOME，
# 否则 HuggingFace 会把模型下载到用户目录下那个带中文的账户路径里，编码问题最容易出在那儿
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

# 读 .env（不存在也不报错，全部走默认值 → clone 下来即可运行）
load_dotenv(ROOT / ".env")


def _get(key: str, default: str = "") -> str:
    """取环境变量，空字符串视为"没设置"，回落默认值。"""
    value = os.getenv(key)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _get_int(key: str, default: int) -> int:
    return int(_get(key, str(default)))


def _get_float(key: str, default: float) -> float:
    return float(_get(key, str(default)))


@dataclass(frozen=True)
class Settings:
    env: str

    # ── 向量库 ──
    milvus_uri: str
    milvus_token: str
    collection: str

    # ── Embedding（把文字变向量） ──
    embedding_provider: str  # "local" 或 "openai"
    embedding_model: str
    embedding_dim: int       # 向量维度，必须和实际模型输出一致，否则建表就会失败
    embedding_base_url: str
    embedding_api_key: str
    # HuggingFace 端点。国内开发机直连 huggingface.co 会挂死；内网部署则完全没有外网，
    # 必须走"离线预置模型目录"这条路。所以它是配置项而不是写死的常量。
    hf_endpoint: str

    # ── LLM（读片段生成答案） ──
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_temperature: float   # 越低越"照本宣科"，问答场景压低以减少编造
    llm_max_tokens: int
    llm_optional: bool

    # ── 全网搜索兜底（知识库拒答后，用户二次确认才走） ──
    # 用同一个智谱 key 的 Web Search API；演示档在接口层关闭，见 api._web_scope_allowed()
    web_search_engine: str
    web_search_count: int
    web_search_timeout: float

    # ── 检索 ──
    top_k: int

    # ── 公网演示闸门（见 demo.py） ──
    # 默认 0：本机开发和 CI 都能用 /ingest、/eval。
    demo_mode: bool
    demo_rate_limit: int     # demo_mode=1 时，每个来源 IP 每 60 秒允许的请求数
    demo_log: str            # 访问留痕的 JSONL 路径（相对当前工作目录）
    demo_ip_salt: str        # 来源 IP 的哈希盐；默认每进程随机，重启后同一访客算新人

    # ── LLMOps 观测（可选）：两个 key 配齐才启用 Langfuse trace ──
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str

    # ── 本地路径 ──
    data_dir: Path           # CLI ingest 的默认语料目录
    ecom_data_dir: Path      # 服务启动时播种注册表的语料目录
    eval_dir: Path
    state_dir: Path         # 上传文件与 registry.db 的根；容器里必须挂卷

    @property
    def uploads_dir(self) -> Path:
        return self.state_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            env=_get("KB_ENV", "dev"),
            milvus_uri=_get("MILVUS_URI", "http://127.0.0.1:19530"),
            milvus_token=_get("MILVUS_TOKEN", ""),
            collection=_get("MILVUS_COLLECTION", "ecom_docs_v1"),
            embedding_provider=_get("EMBEDDING_PROVIDER", "local"),
            embedding_model=_get("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            embedding_dim=_get_int("EMBEDDING_DIM", 512),
            embedding_base_url=_get("EMBEDDING_BASE_URL", ""),
            embedding_api_key=_get("EMBEDDING_API_KEY", ""),
            hf_endpoint=_get("HF_ENDPOINT", "https://hf-mirror.com"),
            llm_base_url=_get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            llm_api_key=_get("LLM_API_KEY", ""),
            llm_model=_get("LLM_MODEL", "glm-4-flash"),
            llm_temperature=_get_float("LLM_TEMPERATURE", 0.1),
            llm_max_tokens=_get_int("LLM_MAX_TOKENS", 1200),
            llm_optional=_get("LLM_OPTIONAL", "true").lower() == "true",
            web_search_engine=_get("WEB_SEARCH_ENGINE", "search-prime"),
            web_search_count=_get_int("WEB_SEARCH_COUNT", 5),
            web_search_timeout=_get_float("WEB_SEARCH_TIMEOUT", 20),
            top_k=_get_int("RETRIEVAL_TOP_K", 5),
            demo_mode=_get("KB_DEMO_MODE", "false").lower() in {"1", "true", "yes"},
            demo_rate_limit=_get_int("KB_DEMO_RATE_LIMIT", 30),
            demo_log=_get("KB_DEMO_LOG", "logs/demo_access.jsonl"),
            # 不配就每进程换一个盐：日志里同一 IP 的哈希在重启前后对不上，
            # 换来的是"这份文件落到别人手里也反查不出是谁"。要长期串联再显式设。
            demo_ip_salt=_get("KB_DEMO_IP_SALT", secrets.token_hex(8)),
            langfuse_public_key=_get("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=_get("LANGFUSE_SECRET_KEY", ""),
            langfuse_host=_get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            data_dir=Path(_get("KB_DATA_DIR", str(ROOT / "data" / "ecom" / "docs"))),
            ecom_data_dir=Path(_get("KB_ECOM_DATA_DIR", str(ROOT / "data" / "ecom" / "docs"))),
            eval_dir=Path(_get("KB_EVAL_DIR", str(ROOT / "eval"))),
            state_dir=Path(_get("KB_STATE_DIR", str(ROOT / "data" / "state"))),
        )

    @property
    def llm_ready(self) -> bool:
        """API key 像真的（不是占位符）才算可用。"""
        key = self.llm_api_key
        return bool(key) and "请填" not in key

    @property
    def root(self) -> Path:
        return ROOT


settings = Settings.from_env()

# ── HuggingFace 缓存命中则自动离线 ─────────────────────────────────────────────
# 模型已在本地缓存时，SentenceTransformer(模型ID) 仍会向 Hub 发一次"有没有更新"的
# 网络请求；内网/断网环境下这不报错，而是长时间挂死（实测 1–2 分钟才退避结束）。
# 这就是"每条 ingest/pytest/切块命令都要手加 HF_HUB_OFFLINE=1"的根源。
# 缓存里确有模型快照 → 自动切离线；缓存不存在（全新环境、CI 首次下载）→ 保持联网。
# 要强制联网校验更新：把缓存里的 models--<org>--<name> 目录改名或删掉。
_HF_TRUTHY = {"1", "true", "yes", "on"}


def _hf_cache_has_model(model_id: str) -> bool:
    hub_cache = os.environ.get("HF_HUB_CACHE") or str(Path(os.environ["HF_HOME"]) / "hub")
    snapshots = Path(hub_cache) / ("models--" + model_id.replace("/", "--")) / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() not in _HF_TRUTHY:
    if _hf_cache_has_model(settings.embedding_model):
        os.environ["HF_HUB_OFFLINE"] = "1"
