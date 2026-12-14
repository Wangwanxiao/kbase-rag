# 参与贡献

这个仓库是**电商内部知识库 RAG 的工程实现**：Milvus 向量检索 + 结构感知切分 +
部门权限下推 + 编号引用问答 + 离线评测。语料全部是 AIGC 虚构的「星辰商城」文档。

## 一条硬约束

**不要提交任何真实企业或个人信息。** 包括真实制度文件、订单数据、员工名册、
内网 IP、账号、以及任何能从文档反推出真实组织或个人的字段。

`data/ecom/docs/` 里的内容都是虚构的。想加"更真实的语料"时请继续手写：
保留业务术语与流程逻辑，替换掉一切可识别信息。这条约束优先于功能——
指标再好看，泄露一次真实资料就白做。

`.env` 已在 `.gitignore` 里（里面有 `LLM_API_KEY`）。新增配置项请只更新 `.env.example`。

## 环境准备

```bash
# 1) 起向量库（COMMON_STORAGETYPE=local，不需要 MinIO/S3）
docker compose up -d etcd standalone
docker compose ps            # 等 standalone 变 healthy，约 40s

# 2) 装依赖。国内网络直接装 torch 会卡在 CUDA wheel，建议加镜像源
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,local]"

# 3) 自检：不连库、不下模型，纯逻辑
pytest -q
ruff check src tests scripts
```

灌库和评测需要下载 embedding 模型（bge-small-zh）。`config.py` 默认走
`HF_ENDPOINT=https://hf-mirror.com`；海外环境改成 `https://huggingface.co`。

## 跑一遍完整流程

```bash
python -m kbase ingest --force            # 13 篇文档 → 308 块（256 token / overlap 0）
python -m kbase search "七天无理由退货的范围" -k 5
python -m kbase eval                      # 出指标表
python -m kbase eval --min-hit-rate 0.90  # CI 用的门槛写法
```

## 最常见的两类改动

### 加一篇语料

1. 在 `data/ecom/docs/` 新建 Markdown，带 front-matter（`doc_id` / `title` / `doc_type` /
   `equipment` / `line` / `dept_scope` / `version`）。
2. **改了内容就把 `version` 加一**。`ingest` 按版本号跳过未变更文档；版本没变时改动会被
   静默忽略——这是为增量同步设计的。
3. `dept_scope` 决定谁能召回它。要验证权限下推，就造一篇只属于某个部门的文档，然后对比：
   ```bash
   python -m kbase search "..."                 # 无过滤
   python -m kbase search "..." --dept finance  # 只财务部可见
   ```
4. PDF/DOCX 塞不进 front-matter，元数据写在同目录 `_meta.json` 里，键是文件名。
   两处 `doc_id` 必须一致，`tests/test_ecom_corpus.py` 会校验。

### 加一道评测题

编辑 `eval/ecom_golden_v2.json`。每题需要 `question` 与期望命中的 `expect_doc_ids`；
问不到答案的题要显式写 `"answerable": false`。

**分母规则**：`answerable: false` 的题**不进** `hit_rate@k` / `MRR` / `top1_keyword`，
只进 `abstention_correct`。把拒答题混进召回率会让数字虚高。改这段逻辑前先读
`tests/test_evaluator.py`，它用一个小样例把分母语义钉死了。

写题时请刻意避开"题干直接抄原文术语"。当前 `hit_rate@5` 是 100%，原因是题目偏易、
用了语料里的术语；这个数字不能当生产表现。

## PR 检查清单

- [ ] `pytest -q` 与 `ruff check src tests scripts` 通过
- [ ] 有 Milvus 时 `python -m kbase eval --min-hit-rate 0.90` 通过
- [ ] 指标变了就在 README 的实测表同步，并写清**怎么测、样本多少、分母是什么**
- [ ] 改了语料或 golden，`tests/test_ecom_corpus.py` 通过
- [ ] 没有真实企业/个人信息，没有密钥

## 关于指标

这个仓库拒绝"只能复述不能复现"的数字。任何写进 README 的指标，都必须能由
`python -m kbase eval`、`pytest` 或 `scripts/` 下的脚本重新产出；做不到就写进
README 的「已知限制」，不要放进成果里。

## 设计争议先讨论再动手

改这几处之前请先开 issue：`schema.py` 的字段与索引、`search.py` 的过滤下推方式、
`chunking.py` 的分块与面包屑策略、`evaluator.py` 的指标定义。它们各自有非显然的
理由，记在 `docs/ARCHITECTURE.md` 的取舍表里。
