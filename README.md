# kbase-rag · 电商内部知识库 RAG

![CI](https://github.com/Wangwanxiao/kbase-rag/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.11-blue)

> Milvus 向量检索 + 部门权限下推 + 编号引用问答 + 低分拒答 + 文档全流程管理 + 离线评测。
> 语料是 AIGC 虚构的「星辰商城」内部文档，不含任何真实企业或个人信息。

一线客服查退货政策、运营查活动规则，常见做法是把 PDF 翻一遍，或者直接问通用大模型。
前者慢，后者会给出"看起来合理但没有出处"的答案。这个项目把内部文档做成可检索、
可追溯、按部门隔离的知识库：每条结论都带 `[n]` 引用，资料不够就明确拒答。

## 能力

| 能力 | 实现 |
|---|---|
| 检索 | `bge-small-zh-v1.5` + Milvus HNSW-COSINE；切分按 token 预算，表格整块保护，块首带「文档标题 › 章节」面包屑 |
| 权限 | `dept_scope` 直接下推成 Milvus 过滤条件，不是召回后再在 Python 里筛 |
| 问答 | SSE 流式；答案带编号引用；Top-1 相似度低于 0.45 直接拒答，不进模型 |
| 兜底 | 拒答后用户二次确认，可改走全网搜索，答案标注「非内部资料」并附来源链接 |
| 文档管理 | 上传解析入库、更新为新版本、软删除；SQLite 注册表记录版本/状态/部门 |
| 评测 | 37 题 golden（fact / multi_hop / adversarial / aggregate / reject），CI 门禁 `--min-hit-rate 0.90` |
| 可选组件 | Langfuse trace、RAGAS 生成层评测、ReAct 检索循环 `/agent/query`、MCP server、口播生成 skill |

## 30 秒跑起来

前置：Docker Desktop（给 Milvus 分配 ≥ 6GB 内存）、Python 3.11+。

```bash
# 1) 起 Milvus（不需要 MinIO/S3，见下方说明）
docker compose up -d

# 2) 装依赖（国内网络建议加镜像源）
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,local]"

# 3) 灌库 + 跑评测
cp .env.example .env             # 不填 LLM key 也能跑检索与评测
python -m kbase ingest
python -m kbase eval --json reports/ecom_baseline_v1.json
```

没有 LLM API Key 时：`search` 与 `eval` 完全不依赖大模型，`ask` 会降级成只输出召回片段。

一条命令起全栈（FastAPI + React 单页，首次构建需下载 torch）：

```bash
docker compose --profile app up -d --build
# http://127.0.0.1:8081/       首页
# http://127.0.0.1:8081/chat   问答（流式、引用、反馈修改、去全网搜索）
# http://127.0.0.1:8081/kb     知识库浏览（按部门过滤）
# http://127.0.0.1:8081/manage 文档管理（上传/新版本/删除）
# http://127.0.0.1:8081/docs   接口控制台
```

容器里的向量库是空的：镜像只带语料，不带向量。首次启动后需要执行一次
`docker compose exec -T app python -m kbase ingest --force`，否则检索永远为空。

前端是 React 单页应用（Vite 构建，产物提交在 `src/kbase/web/app/`，容器里不跑 Node），
源码在 `webapp/`。四个页面之外还有一个 golden 标注后台 `/cases`：增删改评测题、
存回 `eval/*.json`、就地跑评测看 badcase；演示档整体关闭。

同一入口按任务分流：`task=auto` 时"退换货政策"这类问题走知识问答 `kb_qa`，必须标注引用；
"帮我写一段口播"这类需求走口播生成 `koubo`，直接出稿而不是复述语料。口播也可走
`POST /skills/koubo`。MCP 客户端接入：`pip install -e ".[api,mcp]"` 后运行
`KB_API_BASE=http://127.0.0.1:8081 python -m kbase.mcp_server`，提供
`list_skills` / `ask` / `generate_koubo` 三个工具。

## 架构

```mermaid
flowchart LR
    UI[React 单页<br/>首页 · 问答 · 知识库 · 文档管理] --> API[FastAPI<br/>/query · /agent/query · /skills/koubo · /api/documents · /health]
    API --> ROUTE{任务路由<br/>kb_qa / koubo}
    ROUTE --> RET[Retriever<br/>top-k + 元数据/权限过滤下推]
    RET --> MV[(Milvus<br/>向量 + dept_scope 标量过滤)]
    RET --> GATE{问答且最高分 < 0.45?}
    GATE -->|是| REFUSE[拒答 · 不进模型]
    GATE -->|否| GEN[LLM 生成<br/>问答标引用 / 口播直接出稿]
    GEN --> LLM[OpenAI 兼容端点<br/>云端 API ↔ vLLM]
```

## 几个关键设计

| 问题 | 做法 | 原因 |
|---|---|---|
| 权限过滤放在哪 | 检索时把 `array_contains(dept_scope, …)` 下推进 Milvus | 召回后再筛会出现"前 100 条恰好都不属于你"，用户看到假的"知识库没答案" |
| 文档改版怎么更新 | 按 `doc_id` **先删后插** | 新版分块数变少时，upsert 只覆盖同 id 部分，多出的旧块会变成幽灵数据继续被召回 |
| 长文档怎么切 | 按 Markdown 标题树切；超预算再按段落 → 中文标点 → token 细切 | 硬切会把"判定标准"和它的数值切到两个块里；预算按 token 算，避免 embedding 静默截断 |
| 表格怎么处理 | 切分期间整表保护，超长时按行分组并补回表头 | 半张表检索回来没有意义 |
| PDF 水印/页码 | 按「跨页重复频次」整行删除，再把编号还原成标题层级 | 水印每页都有、正文不会；不还原标题，一万字的报告只能按字数硬砍 |
| 对象存储 | Milvus `local storage` 模式，两容器 | 内网环境不应依赖外部对象存储；一条命令起库、离线可交付 |

拒答闸门放在检索之后、生成之前：不进模型既省推理费用，也从流程上杜绝"资料不够硬编一个"。

## 实测结果

语料：13 篇文档（8 篇 md + 3 篇水印 PDF + 2 篇 DOCX），切分为 308 块（256 token / overlap 0）。
检索配置：`bge-small-zh-v1.5` 512 维 / HNSW-COSINE / `ef=64` / `k=5`。

37 题 golden（有答案 35 / 应拒答 2），基线报告见
[reports/ecom_baseline_v1.json](reports/ecom_baseline_v1.json)：

| 指标 | 值 | 口径 |
|---|---|---|
| `hit_rate@5` | **100%**（35 题） | Top-5 含期望文档 |
| `MRR` | **0.967** | 首个命中排名的倒数均值 |
| `top1_keyword` | **94.3%**（33/35） | 期望关键词出现在 Top-1 |
| `keyword_hit@5` | **97.1%**（34/35） | 期望关键词出现在 Top-5 任意一条 |
| `evidence_recall@5` | **91.7%** | 证据句 3-gram 在 Top-5 上下文覆盖率 |
| 拒答正确 | **50%**（1/2） | 应拒答题 Top-1 相似度 < 0.45 |
| 空召回率 | 0% | — |

两点需要如实说明：

- **`hit_rate = 100%` 是这批语料与题目的结果，不代表生产表现**。题目使用了语料里的术语，
  真实用户的口语化提问会拉低命中率。它证明的是链路与评测口径可用，不是"检索已经完美"。
- **拒答只有 1/2 正确**。股票题 Top-1 是财务报告（0.4537），刚好压过 0.45 阈值 0.0037。
  单一相似度阈值对"域内词汇恰好相似"的问题没有区分度，这是已知限制而非参数没调好。
  逐条根因见 [reports/ecom_baseline_v1_badcases.md](reports/ecom_baseline_v1_badcases.md)。

切分参数来自 6 组网格对照（256/320/480 token × overlap 0/0.1），256/0 在该语料上
hit_rate 与 MRR 最好，报告见 [reports/chunk_grid.json](reports/chunk_grid.json)。

### 生成层评测（RAGAS）

`python scripts/ragas_eval.py --golden ecom_golden_v2.json`，裁判 `glm-4-flash`，
35 道可回答题（报告 [reports/ragas_ecom_golden_v2_20261209-130647.json](reports/ragas_ecom_golden_v2_20261209-130647.json)）：

| faithfulness | context precision | context recall | answer relevancy |
|---|---|---|---|
| **0.92** | **0.93** | **0.93** | **0.50** |

前三项说明答案有据、该给的材料都给了。relevancy 偏低主要是智谱免费档一次只回 1 个
反向问题（默认要 3 个），看趋势即可，不要拿绝对值跨供应商对比。

### ReAct 检索循环（可选接口）

`POST /agent/query` 把固定的"查一次"改成 3 步以内的循环：模型自己决定查什么、换词再查、
什么时候停。同样查询不执行第二遍，步数用完还没收敛就拒答，答案仍走引用校验。
5 道电商多跳题的对比（[reports/agent_compare.json](reports/agent_compare.json)）：

| | 作答 | 带引用 | 结论超出语料 | token 合计 |
|---|---|---|---|---|
| 单轮 `/query` | 5/5 | 3/5 | 2 题 | 3756 |
| agent | 2/5 | 2/2 | 0 题 | 11034 |

多跳题里 agent 能同时引到两篇文档的规则，也压住了"资料没写就编个通常情况"的毛病；
代价是 token 约 3 倍，且有 3 题拒答/漏检。因此保留为可选接口，默认链路仍是单轮。

## CI

三个 job 依次递进，反馈速度从秒级到分钟级：

| Job | 内容 |
|---|---|
| `quality` | `ruff check src tests scripts` + `pytest --cov`，不连库、不下模型 |
| `retrieval-eval` | 用仓库自带的 compose 起 Milvus → 灌电商语料 → `eval --min-hit-rate 0.90`，指标写进 Step Summary 并作为 artifact 上传 |
| `image` | 仅主干触发：`docker compose --profile app up -d --build` → 等 healthcheck → 容器内灌库 → 接口冒烟 |

`image` job 刻意用 README 里那条 compose 命令，而不是单独的 `docker build` + `docker run`，
这样 CI 验证的就是用户照文档敲的那串字。权限过滤的回归断言在
`scripts/ci_smoke_api.py`：换一个部门请求，召回结果不得包含其他部门的专属文档。

## LLMOps 与可观测性（可选）

不装包、不配 key 时全部是空操作，业务代码里没有额外的 `if`。

| 能力 | 怎么开 | 用途 |
|---|---|---|
| Langfuse trace | `pip install -e '.[observability]'`，`.env` 填 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | 一次请求一棵 trace：根 span 记问题与答案，检索是 `retriever` 观察，LLM 调用是带 token 用量的 `generation` |
| RAGAS | `pip install -e '.[ragas]'`，LLM key 可用 | faithfulness / answer relevancy / context precision / context recall |

`eval`（检索层）秒级、免费、能当 CI 门禁；RAGAS 要 LLM 当裁判，分钟级、有费用、有随机性，
只适合发版前手动跑。两者的报告都落 `reports/`。

## 演示档（公网只读）

`KB_DEMO_MODE=1` 时，中间件会关闭写操作与结构探测接口（`/ingest`、`/eval`、`/cases/*`、
`/docs`、`/redoc`、`/openapi.json`），强制请求带真实 `dept`，并按来源 IP 限流；
访问留痕写入 JSONL（IP 只存加盐哈希），用 `python -m kbase demo-log` 查看。
完整的拦截清单与理由见 [src/kbase/demo.py](src/kbase/demo.py) 和
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## 私有化部署

`.env` 改两行即可从云端切到内网 vLLM：

```bash
# 云端（默认，智谱 glm-4-flash 有免费档）
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
LLM_MODEL=glm-4-flash

# 内网私有化（vLLM OpenAI 兼容端点）
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
EMBEDDING_PROVIDER=local          # 数据不出域
```

离线交付：在有网机器上跑一次 `ingest`，把 `.cache/huggingface` 与镜像一起带进内网，
落地时不需要外网。三种部署形态、端口暴露面、备份口径和排障对照表见
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## 目录

```
docker-compose.yml        Milvus（免对象存储）+ 应用服务（profile）
Dockerfile                两阶段构建，CPU torch，非 root，stdlib healthcheck
data/ecom/docs/           13 篇电商语料（8 md + 3 PDF + 2 DOCX，AIGC 虚构）
data/ecom/README.md       语料元数据、字段口径、PDF/DOCX 解析约定
eval/ecom_golden_v2.json  37 题评测集：fact 13 / multi_hop 11 / adversarial 8 / aggregate 3 / reject 2
src/kbase/
  config schema loaders formats chunking embeddings store search llm evaluator pipeline cli
  registry documents        文档注册表（SQLite）与上传解析入库
  agent demo tracing websearch badcases skills
  api mcp_server             HTTP 服务与 MCP 薄壳
  web/app/                  React 单页构建产物（随 wheel 发布）
webapp/                    React 源码：首页/问答/知识库/文档管理
scripts/import_ecom_kit.py 电商语料导入脚本（可重跑，幂等）
scripts/smoke_milvus.py    随机向量验证建表/权限下推/先删后插，不依赖模型
scripts/agent_compare.py   单轮 /query vs ReAct /agent/query 的 5 题多跳对比
scripts/ragas_eval.py      RAGAS 生成层评测
tests/                     纯逻辑单测（不连库、不下模型，CI 秒级反馈）+ 语料/黄金集一致性检查
docs/ARCHITECTURE.md       分层设计、数据流、已知限制
docs/DEPLOYMENT.md         部署形态、端口暴露面、离线交付与排障
docs/API_GUIDE.md          接口手册：参数、返回字段、"现象 → 改哪一行"
reports/                   基线、切分网格、RAGAS、agent 对比的原始 JSON
```

## 命令一览

```bash
python -m kbase info                              # 库结构与运行态
python -m kbase ingest [--force]                  # 灌库
python -m kbase search "七天无理由退货的范围" -k 5  # 只看检索
python -m kbase ask    "生鲜变质运费谁承担"         # 检索 + 带引用答案
python -m kbase eval --min-hit-rate 0.9           # 出指标；低于门禁阈值则退出码非 0
python scripts/smoke_milvus.py                    # 30 秒验证 Milvus 链路
uvicorn kbase.api:app --port 8084                 # HTTP/SSE 服务
python -m kbase demo-log                          # 读演示档访问留痕
```

## 已知限制

- 单轮问答：需要澄清的模糊问题（"我的订单怎么还没到"）没有追问能力，作为已知 badcase
  保留在 golden 里。
- 拒答判据是单一相似度阈值，域内词汇相近的问题会漏放；候选方案（领域分类前置、
  分数分布判据、reranker）尚未落地。
- 跨文档 multi-hop 在 `k=5` 下名额会被单跳文档挤占，`evidence_recall` 因此没有拿满。
- PDF 只读文字层，不做 OCR；扫描版需要先自行 OCR。
- 权限模型是"请求参数 + 服务端校验"的演示级实现，接入真实系统时应由网关注入可信身份。

## License

MIT — 见 [LICENSE](LICENSE)。
