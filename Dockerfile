# syntax=docker/dockerfile:1

# ─────────────────────────────────────────────────────────────────────────────
# 两阶段构建。为什么不是单阶段：
# torch 的 CUDA wheel 有 2.5GB+，会把最终镜像顶到 6GB 以上；而推理其实发生在
# vLLM 容器里，这个应用只需要 CPU embedding。所以显式装 CPU 版 torch，
# 并且用 venv 整体搬运，把编译器与构建缓存留在 builder 层。
#
# 内网离线交付时的做法：先在有网机器上 build 出镜像，docker save / docker load 带走；
# embedding 模型同理预置进 hf-cache 卷。落地时客户环境一次外网都不用连。
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# 先装 CPU 版 torch：显式指定 index，否则会拉到 CUDA 版（体积差 10 倍）。
# 这一行必须排在下面的 ARG/ENV 之前：ENV 一变，这层的缓存键就变了，
# 换一次镜像源就要白白重下 200MB（第一版就踩了，实测多花 137s）。
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# 依赖镜像源：默认官方 PyPI（CI 就用这个，行为不变），国内开发机可 --build-arg 换掉。
# 不是洁癖：弱网环境实测直连 PyPI 稳定在 30~40kB/s，一个 7.4MB 的 grpcio 要跑 3 分钟，
# 而且跑到一半连接被重置过（exit 255）；换 aliyun 后同一个包 68.9kB/s，不再断流。
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
# pip 默认 socket 超时 15s，这条链路会在一半处把连接断掉（实测
# `TimeoutError: The read operation timed out` 直接把整层构建打死）。
# 放宽到 120s 多试几次，配合下面的缓存卷，中断的重建不用从头下过。
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

# 依赖和代码分两步装，是为了让"改一行 Python"不再打掉整层依赖缓存。
# 原来是 COPY src 之后一句 pip install ".[api,local]"：src 一变，下面所有依赖
# 重新下过（这才是构建动辄十几分钟的真正原因，不是 torch 大）。
# 先用空包壳把依赖装齐 —— 缓存键只含 pyproject.toml；再 COPY 真代码做
# --no-deps 重装，秒级。wheel 的 entry point 与元数据两次都一致。
#
# pip 缓存挂成 BuildKit 卷而不是塞进镜像层：中断的重建不用从头下过。
# 注意用的是 `env -u PIP_NO_CACHE_DIR` 而不是 `PIP_NO_CACHE_DIR=0`：后者在部分
# pip 版本里被当成"非空即真"，实测一轮构建下来 0 次 "Using cache"，等于白挂。
# 缓存卷不进镜像，所以体积不受影响。
COPY pyproject.toml README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    sh -c 'mkdir -p src/kbase && touch src/kbase/__init__.py' \
 && env -u PIP_NO_CACHE_DIR pip install ".[api,local]"

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    env -u PIP_NO_CACHE_DIR pip install --no-deps --force-reinstall .


FROM python:3.11-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/var/lib/kbase-rag/hf

# 非 root 运行。客户安全审计第一条就会看这个
RUN groupadd -g 10001 rag && useradd -m -u 10001 -g 10001 rag

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# 语料与评测集随镜像走，POC 阶段这样最省事；生产应改为挂载客户卷
COPY data ./data
COPY eval ./eval
COPY scripts ./scripts

# /app/data/state 是注册表 SQLite 与上传原文件的落点，必须先建好并归 rag 用户，
# 否则挂命名卷时 Docker 会用 root 权限初始化空卷，应用起来写不进去。
RUN mkdir -p /var/lib/kbase-rag/hf /app/data/state && chown -R rag:rag /var/lib/kbase-rag /app

# 路径必须显式钉死。config.py 用 Path(__file__).parents[2] 推算"仓库根"，
# 而包被装在 /opt/venv/lib/python3.11/site-packages 下，那个推导结果变成
# /opt/venv/lib/python3.11 —— 语料与评测集都找不到，症状是 ingest 跑成功但一条没灌进去，
# 不报错、极难查。放在这里（而不是 docker-compose.yml）是为了 docker run 单独跑也能用。
ENV KB_DATA_DIR=/app/data/ecom/docs \
    KB_ECOM_DATA_DIR=/app/data/ecom/docs \
    KB_STATE_DIR=/app/data/state \
    KB_EVAL_DIR=/app/eval

USER rag

EXPOSE 8000

# healthcheck 用 stdlib 而不是 curl：slim 镜像里没装 curl，装了它又要多一层 apt
HEALTHCHECK --interval=30s --timeout=8s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=6).status==200 else 1)"]

CMD ["uvicorn", "kbase.api:app", "--host", "0.0.0.0", "--port", "8000"]
