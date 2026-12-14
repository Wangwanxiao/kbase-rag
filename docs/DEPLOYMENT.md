# 部署与交付

三种形态，按"要不要外网、要不要 GPU"区分。选错形态是私有化交付最常见的返工原因，所以先对号入座再动手。

| 形态 | 适用 | 外网 | GPU | 数据出域 |
|---|---|---|---|---|
| A 开发本机 | 学习链路、调分块与检索 | 需要（下模型） | 不需要 | ⚠️ LLM 走云端会把问题文本发出去 |
| B Docker 全栈 | POC、给业务方演示 | 首次构建时需要 | 不需要 | 同上 |
| C 内网离线 | 生产、涉密现场 | **一次都不需要** | 7B 需要 | 不出域 |

---

## A · 开发本机（无 Docker 应用，只容器化向量库）

```bash
docker compose up -d etcd standalone
docker compose ps                       # 等 standalone healthy，约 40s
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS 用 source .venv/bin/activate
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,local]"
copy .env.example .env                  # 填 LLM_API_KEY；不填则只做检索不生成
kbase-rag ingest --force                # data/ecom/docs 13 篇 → 308 块
kbase-rag eval                          # 37 题 golden set
```

想要可视化看看到底存了什么，把 Attu 也起来（可选，别默认起，它多占一份内存）：

```bash
docker compose --profile ui up -d attu  # http://127.0.0.1:8000 ，URI 填 standalone:19530
```

---

## B · Docker 全栈一条命令

```bash
docker compose --profile app up -d --build      # 首次构建约 3~5 分钟
docker compose ps                               # 三个服务都要 healthy/running
curl http://127.0.0.1:8081/health               # {"status":"ok",...}
```

界面与端口：

| 端口 | 服务 | 说明 |
|---|---|---|
| `127.0.0.1:8081` | 应用 FastAPI | 交互文档在 `/docs`，流式问答在 `/query/stream` |
| `127.0.0.1:19530` | Milvus gRPC | 只绑回环，**不对局域网暴露** |
| `127.0.0.1:9091` | Milvus metrics/healthz | |
| `127.0.0.1:8000` | Attu（profile ui） | 仅学习期开 |

所有端口都显式绑 `127.0.0.1`。安全扫描的第一条通常就是"数据库端口暴露在内网"，这里默认就关上。

灌库与评测在容器里跑（数据已经在镜像内，见 Dockerfile 注释）：

```bash
docker compose exec app python -m kbase ingest --force
docker compose exec app python -m kbase eval
```

### 容器里的数据目录为什么钉在 Dockerfile 而不是 compose

`config.py` 用 `Path(__file__).parents[2]` 推算仓库根，但包被安装到
`/opt/venv/lib/python3.11/site-packages/`，推导结果会变成 `/opt/venv/lib/python3.11`。
实测（不带任何 env 直接 `docker run`）：

```
data_dir exists: False  /opt/venv/lib/python3.11/data/ecom/docs
eval_dir exists: False  /opt/venv/lib/python3.11/eval
```

所以 `KB_DATA_DIR` / `KB_EVAL_DIR` 写在 Dockerfile 的 `ENV` 里，`docker run` 单独起也能用；
compose 只保留真正随环境变化的 `MILVUS_URI` 与 LLM 三件套，避免两处配置漂移。
少设这两个变量的症状是"ingest 跑成功但一条都没灌进去"，不报错，很难查。

### 镜像构建的六个决定

1. **显式装 CPU 版 torch**（`--index-url https://download.pytorch.org/whl/cpu`）。不指定的话 pip 会拉 CUDA wheel，镜像从约 1.2GB 变 6GB+，而推理本来就在外部 LLM 服务里做。
2. **非 root 运行**（uid 10001）。审计清单上的固定项。
3. **healthcheck 用 stdlib 不用 curl**：`python:3.11-slim` 里没有 curl，为它加一层 apt 不值。
4. **有 `.dockerignore`**。之前没有，于是每次 `docker build` 都把 `.venv`（含 torch，1GB+）
   和 `.cache/huggingface` 当上下文传给 daemon。弱网下这一步就会把连接耗死，
   现象是构建死在几十分钟处、报的是 read timeout 而不是编译错误——看着像镜像有问题，其实是上传目录。
5. **依赖层与代码层分开装**（`Dockerfile` 里先空包壳装依赖、再 `COPY src` 做 `--no-deps --force-reinstall`）。
   原来是 `COPY src` 之后一句 `pip install ".[api,local]"`：src 里改一行，下面全部依赖重新下过。
   这才是"构建动辄十几分钟"的真正原因，不是 torch 大。
6. **`ARG PIP_INDEX_URL` 可选换源 + pip 缓存挂 BuildKit 卷 + `PIP_DEFAULT_TIMEOUT=120`**。
   本机实测：PyPI 直连 30~40kB/s，aliyun 同一个 grpcio 68.9kB/s；
   pip 默认 15s socket 超时会在下载中途抛 `TimeoutError` 直接把整层打死，
   放宽到 120s 重试 10 次 + 缓存卷，中断的重建才不用从头下过。
   默认值仍是官方 PyPI，CI 行为不变；换源只影响那一层之后的缓存键，
   所以 `ARG/ENV` 排在 torch 那行**之后**，否则换个源要白重下 200MB（实测多花 137s）。

> 上面 4~6 是同一天里被三次失败构建逼出来的：`docker compose build` 连续 4 次没跑完
> （两次 580s 超时、一次 read timeout、一次被后台任务回收），最后一次改用基础镜像 +
> `COPY src/kbase` 覆盖 site-packages，**0.7 秒**出镜像。
> 等价性不是嘴上说的：镜像内 `kbase-0.1.0.dist-info/METADATA` 的 Requires-Dist 与当前
> `pyproject.toml` 逐条归一化比对，差异为 0 条——依赖集没变，变的只有 .py/.html。
> 完整重建仍应在 CI（GitHub runner 直连 PyPI）与有网机器上跑一次确认。

---

## C · 内网离线交付

目标：现场一条外网都不连。要预备三样东西。

### 1. 镜像

有网机器上：

```bash
docker compose --profile app build
docker save -o kbase-rag.tar kbase-rag:local \
  milvusdb/milvus:v2.4.15 quay.io/coreos/etcd:v3.5.5
```

内网机器上 `docker load -i kbase-rag.tar`，然后正常 `up -d`。

### 2. Embedding 模型（最容易漏）

模型走 `hf-cache` 卷，不在镜像里。有网机器上先跑一次 `ingest` 让它下载完，再把卷导出来：

```bash
docker run --rm -v kbase-rag_hf-cache:/data -v "$PWD":/out alpine:3.19 \
  tar -czf /out/hf-cache.tar.gz -C /data .
```

内网解开回填同名卷：

```bash
docker volume create kbase-rag_hf-cache
docker run --rm -v kbase-rag_hf-cache:/data -v "$PWD":/in alpine:3.19 \
  tar -xzf /in/hf-cache.tar.gz -C /data
```

同时在 `.env` 里设 **`HF_HUB_OFFLINE=1`**（compose 已透传这个变量）。

只把 `HF_ENDPOINT` 留空**不够**：`huggingface_hub` 还是会尝试联网并做 5 轮指数退避。本机 A/B 实测（模型已经在缓存卷里，权重都能 100% 加载）：

| 设置 | 启动结果 |
|---|---|
| `HF_HUB_OFFLINE=1` | 端口就绪 **6.9s**，日志里 0 次重试 |
| 不设（默认） | **2 分钟端口仍未监听**，日志全是 `Retrying in 8s`；再等会变成硬失败 `ValueError: Unrecognized processing class in BAAI/bge-small-zh-v1.5` |
| 容器不设 | healthcheck 连续约 **3 分钟 unhealthy** 才转绿（重启一次就要等 3 分钟，现场容易被当成部署失败） |

`config.py` 已加了自动判断：缓存卷里能找到模型快照就自动置 `HF_HUB_OFFLINE=1`，
保留默认 0 是因为全新环境第一次 `ingest` 必须真下载模型，CI 的 `image` job 依赖这条路。
所以规则是：**缓存卷已预热 → 自动离线；要强制联网校验更新 → 显式设 0 并清掉缓存里的模型目录。**

### 3. LLM 后端

三选一，改 `.env` 不改代码：

```bash
# C-1 内网 vLLM（需要 Linux + NVIDIA，单卡 24G 起可跑 7B-AWQ）
LLM_BASE_URL=http://<gpu-host>:8000/v1
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

# C-2 内网其它 OpenAI 兼容网关（如厂商私有化平台）
LLM_BASE_URL=http://<gateway>:port/v1
LLM_API_KEY=<现场发的 key>

# C-3 暂时无 LLM：接口只返回检索结果与引用片段，链路照样可演示
LLM_BASE_URL=
```

C-1 的 vLLM 起法见 [README 私有化部署](../README.md#私有化部署)。量化与吞吐压测**目前没有实测数据**——本机无 NVIDIA 独显，不要在交付材料里承诺吞吐数字。

### 4. 数据与持久性

| 卷 | 内容 | 备注 |
|---|---|---|
| `kbase-rag_milvus-data` | 段数据 + WAL | `COMMON_STORAGETYPE=local`，全在这一个卷里 |
| `kbase-rag_etcd-data` | 元数据 | 只有它也能重建库，但两个一起备份 |
| `kbase-rag_hf-cache` | embedding 模型 | 离线交付必备 |
| `kbase-rag_app-state` | `registry.db` + 上传的原始文件 | 文档管理的数据面，**和向量库必须一起备份** |

备份 = 停应用容器后打包四个卷。注册表和向量库是两份数据：只恢复其中之一，
会出现"列表里有这篇文档、但检索搜不到"的错位。恢复后跑一次 `ingest --force` 可以按注册表重建向量。

**换 embedding 模型或改切分参数后必须整库重灌**：向量维度或语义空间变了，检索会静默返回错乱结果而不报错。所以 `schema.py` 里 collection 名带 `v1`，升级时新建 `v2` 再切别名，不要原地改。

---

## D · 公网演示（只读档）

给面试官或试用方一个能点开的链接，用这条路径。**前提是先开 `KB_DEMO_MODE=1`**，
理由见 `src/kbase/demo.py` 开头那张表：本项目的 API 没有鉴权，
而 `/ingest` 是删旧重灌的写操作、`POST /api/documents` 会落盘、`/eval` 每次跑一整套检索，
原样上公网等于送给别人几个开关。

```bash
# 1) 用只读档起应用。国内开发机建议带上镜像源，否则依赖层能跑到连接被重置：
#    实测 PyPI 直连 30~40kB/s，aliyun 同一个 grpcio 68.9kB/s 且不断流
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
  KB_DEMO_MODE=1 docker compose up -d --build app

# 2) 自检：demo_mode 必须是 true，且返回里不该再有 milvus.uri / llm.base_url
curl -s http://127.0.0.1:8081/health

# 3) 起隧道（一次性免账号方案，出口只连 127.0.0.1，不需要公网 IP、不用改路由器）
cloudflared tunnel --url http://127.0.0.1:8081
# 日志里那行 https://xxxx.trycloudflare.com 就是公网链接，Ctrl+C 即下线
```

不想在开发机上装 cloudflared 二进制，就用官方镜像跑，效果一样（本机实测用的是这条）：

```bash
docker run -d --name kbase-tunnel \
  --add-host=host.docker.internal:host-gateway \
  cloudflare/cloudflared:latest \
  tunnel --no-autoupdate --url http://host.docker.internal:8081

docker logs kbase-tunnel 2>&1 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'  # 取链接
docker rm -f kbase-tunnel                                                       # 下线
```

`host.docker.internal` 指回宿主，所以只要应用容器在跑，隧道容器换成谁都行。
注意端口是 **8081**（compose 把宿主 8081 映射到容器 8000），不是 8000。

公网能访问到什么：

| 路径 | 只读档下 |
|---|---|
| `GET /` `/kb` `/chat` `/manage` `/badcases` | 放行（React 单页） |
| `GET /health` | 放行，但去掉内网地址与模型服务端点，并回显 `demo_mode`、配额与 `allowed_depts` |
| `POST /query`、`POST /query/stream`、`POST /agent/query` | 放行，**必须带真实 dept**（`cs / aftersales / logistics / member / risk / finance / hr / ops`） |
| `POST /ingest`、`GET /eval`、`POST /api/documents*` | 403，写操作与批量评测不开放 |
| `/docs`、`/redoc`、`/openapi.json` | 403，不把接口结构送到公网 |
| `scope=web`（全网搜索） | 403，按次计费的外部调用不对公网开放 |

### 谁问过什么、谁撞过闸门：访问留痕

只把门挡住是不够的——挡住之后什么都不留，事后就是两眼一抹黑。所以演示档每笔请求落一行
JSONL（`logs/demo_access.jsonl`，compose 已把它挂到宿主）：

```bash
python -m kbase demo-log            # 最近 20 条明细 + 汇总 + 问得最多的问题
python -m kbase demo-log --stats    # 只看汇总
python -m kbase demo-log -n 100     # 多看几条
python -m kbase demo-log --all      # 连 /health 心跳一起看（默认藏掉）
# 容器里：docker compose exec -T app python -m kbase demo-log
```

`/health` 心跳默认不列：compose 的 healthcheck 每 30 秒打一发，量比真人访客大两个数量级，
不藏的话"独立来源数"会被那个 unknown 桶顶掉，看到的统计就不是访客统计了。
标题里会写明藏了多少条，`--all` 全看。

显示时间是本地时区（容器里靠 compose 的 `TZ` 环境变量，默认 `Asia/Shanghai`；
不设的话容器里读出来是 UTC，比墙上钟慢 8 小时，很容易误判"几点来的"）。存储始终是 UTC。

每行的字段与口径（`src/kbase/demo.py` 的 `render_line`）：

| 字段 | 说明 |
|---|---|
| `ts` | UTC，带时区偏移。**存 UTC、显示换本地**，读的人不用心算 |
| `ip` | 来源 IP 的**加盐 SHA-256 前 12 位**。要的是"区分了几个人"，不是"是谁" |
| `method` `path` `status` `ms` | 每次请求都有 |
| `kind` | `request` / `page_view` / `blocked_path` / `bad_dept` / `rate_limited`，由路径+状态码推导 |
| `question` `dept` `top_k` | 提问类请求才有；`question` 截断到 200 字 |
| `hits` `top1` `abstained` | 检索结果，顺带能看出演示里有多少问题被拒答 |

三个刻意的设计：

- **403 与 429 也记**。有人拿 `/ingest` 试运气、或者用 `cs" or 1=1` 猜部门，
  日志里留的是"这个问题的原文 + 被哪个规则挡下"，而不只是一个状态码。
- **问题原文经过 `json.dumps`**，换行和控制字符被转义，所以提问里塞换行
  **伪造不出第二条日志**（`tests/test_demo_guard.py` 有这条）。
- **不新开读日志的 HTTP 接口**。公网实例上再加一个"返回全部访问记录"的路由，
  等于自己开后门；读它走命令行。

容量是有界的，不用写轮转：限流默认每来源 30 次/分钟，一行 ~300 字节，
单访客满打满算 9KB/分钟；真要清理就直接 `: > logs/demo_access.jsonl`。
`.gitignore` 里已经排除 `logs/`——里面是访客说的话，不该进仓库。

安全性靠三层叠加，缺一层都要在文档里说明：

1. **端口只绑回环**（`127.0.0.1:8081:8000`，Milvus 的 19530/9091 同理）：
   不接隧道，局域网根本进不来。这是 compose 从一开始就有的设定，不是为演示临时加的。
2. **应用层闸门**：规则写在代码里而不是只写在反代配置里。换反代、换云主机时，
   "配置忘了同步 → 端口裸奔"是最常见的事故形态，这一层保证漏配也不会破。
3. **数据面本来就低敏**：`data/ecom/docs/` 全是手写仿真语料，没有真实业务资料；
   且演示档不配 `LLM_API_KEY`，公网调用碰不到你的模型额度。

已知边界，讲的时候要主动说，别等人问：

- `trycloudflare.com` 是**快速隧道**，官方定位是开发/演示而非生产：链接随机、进程重启就换、
  有隐性流量限制。笔记本合盖即下线。
- 只读不等于私有。链接一旦被转发，任何人都能用那 8 个 dept 提问。
  真要按人管控，得加鉴权（`X-Demo-Key` 或接统一登录），那属于接入层改造。
- 限流是**单进程固定窗口**，多副本部署时实际限额乘副本数，重启清零。
  它防的是手快连点，不是 DDoS。
- 访问留痕的来源哈希**默认每个进程换一个盐**（`KB_DEMO_IP_SALT` 不设就是随机），
  所以重启前后同一访客会被算成两个人，`demo-log` 的"独立来源数"是**本次进程内**的数。
  要跨重启串联就显式固定盐——但那意味着你选择保留一个可反查的标识，想清楚再设。
- 长期公网部署建议直接走云主机：`docker compose --profile app up -d` 加一个反代做 TLS，
  安全组只放 443。中国大陆用域名走 80/443 需要 ICP 备案；不备案就退化成
  `IP:非常规端口` 或海外的免费 PaaS（国内访问会慢）。

## 故障排查（都是真实踩过的）

| 症状 | 原因 | 处理 |
|---|---|---|
| `error from registry: denied` 拉 minio | MinIO 2025 年从 Docker Hub 撤了公共镜像，quay.io 401 | 本实现已改成免对象存储；见 compose 顶部注释 |
| `STL_SORT are only supported on numeric field`（code=1100） | VARCHAR/ARRAY 不能用 STL_SORT | 用 `INVERTED`；`store.py` 已按类型分流 |
| `UnicodeEncodeError: 'gbk' codec` | 中文 Windows 一旦输出被重定向就回落 GBK | `config.py` 启动时重设 stdout 为 UTF-8 |
| 下载模型无进展、连缓存目录都不建 | 直连 huggingface.co 挂死 | `HF_ENDPOINT` 默认 hf-mirror.com；内网则预置缓存卷 |
| 客户端 `docker pull` 卡在 torch | 默认 PyPI 慢 | 用清华镜像；或改用离线镜像 |
| ingest "成功"但检索为空 | 版本号没变被跳过 / 容器里数据目录没设 | `ingest --force`；检查 `KB_DATA_DIR` |
| 模型明明在缓存里，启动还是要卡 2 分钟；容器重启后 3 分钟才 healthy | `huggingface_hub` 仍在联网重试（5 轮退避），与缓存无关 | 设 `HF_HUB_OFFLINE=1`；实测 6.9s vs 2 分钟，见上文形态 C |
| Milvus 起来但连不上 | 健康检查有 45s 预热，`depends_on` 不够 | compose 用 `condition: service_healthy`；手工起就等 healthz 变绿 |
| 中文 Windows 上用 `curl` 调接口报 `There was an error parsing the body` | 终端把中文请求体按 GBK 编码发出去，服务端拿到的不是合法 UTF-8 JSON | 把 body 写成 UTF-8 文件用 `--data-binary @body.json`，或改用 Python/Postman 发；**这不是应用 bug，现场很容易被误判成接口坏了** |
| 端口 8080 起不来：`ports are not available ... bind: Only one usage of...` | 同一台机器别的项目已在占 8080 | 本仓库应用端口用 **8081**；换环境时先 `netstat -ano \| findstr :8080` |

`docker compose logs -f standalone` 与 `docker compose exec app python -m kbase info` 是这两个形态里最先看的两条命令。
