# 接口手册

这份文档说明每个接口怎么调、返回的字段是什么意思、想改行为该动哪一行。
服务默认跑在 `http://127.0.0.1:8081`（`docker compose --profile app`）或
`uvicorn kbase.api:app --port 8084`（本机进程）。

## 一、页面与接口控制台

| 地址 | 是什么 | 用途 |
|---|---|---|
| `/` | 首页 | 文档数、分块数、部门入口 |
| `/chat` | 问答页 | 流式答案、引用、反馈修改、全网搜索、badcase |
| `/kb` | 知识库浏览 | 文档清单与分块原文，按部门过滤 |
| `/manage` | 文档管理 | 上传、更新版本、软删除 |
| `/badcases` | badcase 列表 | 查看"仍不满意"记录，可标记已修复 |
| `/cases` | golden 标注后台 | 增删改评测题、保存回 `eval/`、就地跑评测（演示档 403） |
| `/docs`、`/redoc`、`/openapi.json` | FastAPI 自动生成 | 给集成方查字段；演示档 403 |

`/docs` 的内容来自 `api.py` 里的函数签名和 pydantic 模型，不另维护。

## 二、接口总表

| 方法 | 路径 | 作用 |
|---|---|---|
| `GET` | `/health` | 库是否就绪、行数、模型配置、拒答阈值 |
| `POST` | `/query` | 检索 + 生成（同步） |
| `POST` | `/query/stream` | 同上，SSE 流式 |
| `POST` | `/agent/query` | ReAct 检索循环（可选） |
| `POST` | `/skills/koubo` | 结构化口播生成 |
| `GET` | `/kb/docs` | 文档清单（按部门过滤） |
| `GET` | `/kb/docs/{doc_id}/chunks` | 单篇文档的分块原文 |
| `GET` | `/api/documents` | 注册表视角的文档清单（含版本状态） |
| `GET` | `/api/documents/{doc_id}/versions` | 版本历史 |
| `POST` | `/api/documents/upload` | 上传/更新文档（multipart） |
| `DELETE` | `/api/documents/{doc_id}` | 软删除 |
| `POST` | `/api/badcases` | 记一条 badcase |
| `GET` | `/api/badcases` | 列出 badcase |
| `PATCH` | `/api/badcases/{id}` | 改状态 `open` / `fixed` |
| `GET` | `/cases/list`、`POST /cases/save` | golden 标注（本机开发用） |
| `POST` | `/ingest` | 灌库 |
| `GET` | `/eval` | 跑 golden set |

写操作（`/ingest`、`/eval`、`/cases/*`、文档上传/删除、badcase 写）在演示档
`KB_DEMO_MODE=1` 下全部 403。

## 三、`GET /health`

```json
{
  "status": "ok",
  "primary_scenario": "ecom",
  "scenarios": {
    "ecom": {
      "label": "电商内部知识库",
      "collection": "ecom_docs_v1",
      "rows": 308,
      "ready": true,
      "allowed_depts": ["cs", "aftersales", "logistics", "member", "risk", "finance", "hr", "ops"]
    }
  },
  "milvus": {"collection": "ecom_docs_v1", "rows": 308, "uri": "http://127.0.0.1:19530"},
  "embedding": {"provider": "local", "model": "BAAI/bge-small-zh-v1.5", "dim": 512},
  "llm": {"configured": false, "model": "glm-4-flash", "base_url": "-"},
  "abstain_threshold": 0.45
}
```

- `rows: 0` 表示向量库是空的：先 `ingest`，否则所有检索都是空召回。
- `llm.configured: false` 表示没有可用的 `LLM_API_KEY`；`/query` 只返回检索结果，
  `answer` 为 `null`。这不是故障。
- 演示档会多返回 `demo_mode` 与 `demo.blocked_paths`，并隐藏 `milvus.uri` / `llm.base_url`。

## 四、`POST /query`

### 请求体

```json
{
  "question": "客服电话是多少，人工服务时间到几点？",
  "top_k": 5,
  "dept": "cs"
}
```

| 字段 | 必填 | 约束 | 说明 |
|---|---|---|---|
| `question` | 是 | 2~500 字 | 少于 2 字返回 422 |
| `top_k` | 否 | 1~20，默认 5 | 返回几段 |
| `dept` | 否 | 8 个部门之一 | 不填 = 不加权限过滤；演示档必须填 |
| `scenario` | 否 | 当前只有 `ecom` | 不传用主场景 |
| `doc_type` | 否 | `manual` / `case` / `expert_qa` | 按文档类型收窄 |
| `equipment` | 否 | 字符串 | 按业务域收窄 |
| `line` | 否 | 字符串 | 按组织范围收窄 |
| `task` | 否 | `auto` / `kb_qa` / `koubo` | 不传按问题意图判断 |
| `feedback` | 否 | ≤300 字 | 对上一版答案的修改意见 |
| `scope` | 否 | `kb`（默认）/ `web` | `web` = 拒答后的全网搜索兜底 |

### 返回

```jsonc
{
  "question": "...",
  "scenario": "ecom",
  "task": "kb_qa",
  "answer": "客服电话是 400-800-1234，人工服务时间为 9:00–22:00 [1]。",
  "citations": [1],
  "hits": [
    {
      "chunk_id": "ecom-account#004",
      "doc_id": "ecom-account",
      "title": "平台介绍与账户注册 › 客服与联系方式",
      "doc_type": "manual",
      "source": "01_平台介绍与账户注册.md",
      "score": 0.6507,
      "text": "..."
    }
  ],
  "abstained": false,
  "low_confidence": false,
  "latency_ms": 22,
  "tokens": {"prompt": 0, "completion": 0, "total": 0},
  "model": null,
  "source_scope": "kb",
  "web_hits": []
}
```

只需要关注两个字段：`hits[0].score`（第一条有多像）和 `abstained`（是否拒答）。
`score` 为 0.6507 的示例来自 `reports/ecom_baseline_v1.json` 的 gs-001。

### 权限下推的效果

同一个问题换 `dept`，返回的 `hits` 只包含该部门可见的文档：

| `dept` | 可见范围（按语料 `dept_scope`） |
|---|---|
| `cs` | 8 篇通用文档 + 组织手册 |
| `finance` | 财务报告、退换货制度、组织手册、隐私安全、运营报告 |
| `hr` | 招聘制度、考勤制度、组织手册、隐私安全 |
| `logistics` | 配送物流、组织手册、隐私安全 |

过滤条件写在 Milvus 检索表达式里（`array_contains(dept_scope, "…")`），
不是召回后再在 Python 里筛。验证方法：拉大 `top_k`，用 `dept=hr` 搜招聘问题，
其他部门的文档不会出现在结果里——不是"排在后面没显示"，是根本没被捞出来。

### 口播（`task=koubo` 或 `POST /skills/koubo`）

`task=auto` 时，问题里出现"口播 / 文案 / 脚本 / 生成一段"等意图词走 `koubo`，
其余走 `kb_qa`。两者输出契约不同：`kb_qa` 依据资料作答并标引用，`koubo` 直接出成品稿。

```json
POST /skills/koubo
{
  "theme": "励志", "audience": "中年妈妈", "tone": "沉稳",
  "duration_seconds": 60, "ad_slot": "服饰",
  "feedback": "上一版太像说教，重写得更口语"
}
```

返回 `script`（口播稿）、`skeletons`（用到的虚构骨架）、`hits`（参考素材）。
口播不走 0.45 拒答闸门：骨架本身能撑起一篇稿，素材召回只是加分项；但提示词仍禁止
编造政策、价格、疗效与机构名称。

### 全网搜索（`scope=web`）

知识库拒答后，前端弹窗二次确认，用户确认才带 `scope=web` 重发。后端调用智谱
Web Search API，把标题/摘要/链接拼成独立提示词，答案标注"非内部资料"。
返回 `source_scope="web"` 与 `web_hits`（`title` / `link` / `snippet` / `media` / `publish_date`），
`hits` 恒为空，库内与全网的来源不混在同一个列表里。

```json
{ "question": "今天上海天气怎么样？", "scope": "web", "dept": "cs" }
```

搜索无结果直接回"没有找到"，不让模型自由发挥；外部搜索失败返回 502；
演示档 403（按次计费）。参数：`WEB_SEARCH_ENGINE` / `WEB_SEARCH_COUNT` / `WEB_SEARCH_TIMEOUT`。

### Agent 循环（`POST /agent/query`，可选）

只做库内问答（`scope=kb`、`task=kb_qa`，否则 400）。硬上限 3 步，同样查询不执行第二遍，
步数用完或依据不足 → 拒答。返回在 `/query` 字段之外多一个 `steps`，每步含
`action` / `query` / `n_hits` / `top1` / `latency_ms`。引用编号跨步全局递增，
回答里的 `[n]` 永远能在 `hits[n-1]` 对上。

```json
POST /agent/query
{ "question": "保修期内换货的运费谁出？和七天无理由退货的运费规则一样吗？", "dept": "aftersales" }
```

## 五、灌库与评测

```bash
POST /ingest?force=true     # 改了语料或切分参数后必须带 force
GET  /eval?k=5              # 默认跑 ecom_golden_v2.json
```

`/eval` 的分母：`hit_rate@k` 只算有答案的 35 题，`abstention_correct` 只算 2 道拒答题。
当前基线 `hit_rate@5=100%`、`MRR=0.967`、`top1_keyword=94.3%`、拒答正确率 **50%**。
拒答的已知缺陷见 [ARCHITECTURE.md §6](ARCHITECTURE.md#6-拒答判据的已知问题)。

## 六、文档管理

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/documents?scenario=ecom&dept=cs` | 注册表清单；`include_deleted=true` 可看已删除 |
| `GET` | `/api/documents/{doc_id}/versions` | 版本历史（文件名、sha256、块数、状态） |
| `POST` | `/api/documents/upload` | multipart：`file` 必填；`doc_id` 为空=新文档，否则=新版本；`title` / `doc_type` / `dept_scope`（逗号分隔）可选 |
| `DELETE` | `/api/documents/{doc_id}` | 软删除：注册表标 `deleted`，向量库里删掉全部块 |

上传限制：支持 `.md/.markdown/.txt/.pdf/.docx`，单文件 ≤ 20MB。
解析失败也会在注册表留一条 `failed` 版本并带错误原因，不会留下"传了但不知道去哪了"的状态。

## 七、Badcase 库

问答页点「仍不满意」时写入；演示档只开放 `GET`。

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/badcases` | `question` / `answer` / `feedback` / `task` / `dept` / `hits` |
| `GET` | `/api/badcases?status=open` | 按状态列出，新的在前 |
| `PATCH` | `/api/badcases/{id}` | `{"status": "fixed"}` 或 `{"status": "open"}` |

`hits` 只存 `chunk_id` / `title` / `source` / `score`，不重复存正文。

## 八、部门取值

`dept` 的合法值来自语料 `dept_scope`，不是代码里写死的枚举：

| 值 | 部门 | 典型可见文档 |
|---|---|---|
| `cs` | 客服 | 8 篇通用制度 + 组织手册 + 隐私安全 |
| `aftersales` | 售后 | 退换货、售后保修、物流、组织手册 |
| `logistics` | 物流 | 配送物流、组织手册、隐私安全 |
| `member` | 会员 | 会员积分、优惠券、组织手册、隐私安全 |
| `risk` | 风控 | 组织手册、隐私安全 |
| `finance` | 财务 | 财务报告、退换货、运营报告、组织手册、隐私安全 |
| `hr` | 人力 | 招聘、考勤、组织手册、隐私安全 |
| `ops` | 运营 | 运营报告、组织手册、隐私安全 |

加部门不是改代码：在相关语料的 `dept_scope` 里加上新值，然后 `POST /ingest?force=true`。
注意 `dept_scope` 刻意不写 `all`：过滤表达式是 `array_contains(dept_scope, dept)`，
`all` 不是通配符，写了反而谁都查不到。

## 九、两个常见报错

**1. Windows 上用 curl 发中文，报 `{"detail":"There was an error parsing the body"}`**

Git Bash 的 curl 会把中文按 GBK 发出去，服务端收到非法 UTF-8。把请求体写成 UTF-8 文件再发：

```bash
curl -X POST http://127.0.0.1:8081/query -H "Content-Type: application/json" \
     --data-binary @body.json
```

或者直接用浏览器打开 `/chat`。

**2. 422 是请求体校验失败，不是服务端故障**

```json
{"detail":[{"type":"string_too_short","loc":["body","question"],
            "msg":"String should have at least 2 characters","input":"退"}]}
```

`loc` 最后一项就是出错的字段。前端会把这类错误翻成人话显示。

## 十、想改行为，从这里找

| 现象 | 改哪里 |
|---|---|
| 拒答太松/太严 | `ABSTAIN_THRESHOLD`，[api.py](../src/kbase/api.py) |
| 默认返回几段 | `RETRIEVAL_TOP_K`，[config.py](../src/kbase/config.py) |
| 某部门看不到某篇文档 | 语料头部 `dept_scope` 或 `_meta.json` |
| 召回段落不对 | [chunking.py](../src/kbase/chunking.py)，改完必须 `ingest --force` |
| 加一个部门 | 语料 `dept_scope` + `demo.ECOM_DEPTS`（演示档白名单），再 `ingest --force` |
| 加一道评测题 | `eval/ecom_golden_v2.json`；`answerable:false` 的题不进 hit_rate 分母 |
| 换 embedding 模型 | `config.py` 的 `embedding_model`；换完阈值作废，必须重跑 eval |
| 换 LLM 后端 | `.env` 的 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` |
| 全网搜索的引擎/条数/超时 | `WEB_SEARCH_ENGINE` / `WEB_SEARCH_COUNT` / `WEB_SEARCH_TIMEOUT` |
| 换搜索供应商 | [websearch.py](../src/kbase/websearch.py) 的 `search()`，返回 `WebHit` 列表即可 |
| 演示档要不要开放全网搜索 | `_web_scope_allowed()`，[api.py](../src/kbase/api.py) |
| 开 Langfuse 观测 | 装 `[observability]`，配 `LANGFUSE_*`，见 [tracing.py](../src/kbase/tracing.py) |
| 测答案本身好不好 | `scripts/ragas_eval.py`，需要 `[ragas]` 与 LLM key |
| agent 查几轮 | `MAX_STEPS`，[agent.py](../src/kbase/agent.py) |

改完在容器里生效要重建镜像（前端产物是打进镜像的）：

```bash
docker compose up -d --build app
```
