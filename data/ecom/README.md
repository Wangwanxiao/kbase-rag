# 星辰商城内部知识库语料

这是演示用的**虚构**电商公司内部文档。公司名、部门、人员、金额全部是仿真数据，
由 AIGC 生成，不对应任何真实企业或真实个人。原始资料来自 `rag-eval-kit` v2.0。

## 为什么有 13 篇

- 8 篇短文档（Markdown）：账户、交易、物流、售后、会员、营销、安全，覆盖一线客服高频问题。
- 5 篇长文档（PDF/DOCX）：财务、组织、招聘、考勤、运营，用来验证多格式解析、
  文字层水印清洗和长文档切分。每篇 5000 字以上，md 源文件保留在
  `data/ecom_source_md/`，只做解析校验，**不入库**（否则同一内容会被检索到两次）。

## 5 篇 PDF/DOCX 的元数据

`_meta.json` 是 PDF/DOCX 的 sidecar（它们塞不进 front-matter）；8 篇 md 的元数据
写在文件头的 `--- ... ---` 里。两处 `doc_id` 必须一致，单测会校验。

| 文件 | doc_id | 标题 | 可见部门 |
|---|---|---|---|
| `docs/01_2025年度财务分析报告_水印版.pdf` | `ecom-fin-2025` | 星辰商城 2025 年度财务分析报告 | finance |
| `docs/02_组织架构与部门职责手册.docx` | `ecom-org` | 星辰商城组织架构与部门职责手册 | cs, aftersales, logistics, member, risk, finance, hr, ops |
| `docs/03_招聘管理制度与岗位说明书_水印版.pdf` | `ecom-hr-recruit` | 星辰商城招聘管理制度与岗位说明书 | hr |
| `docs/04_人员名册与考勤管理制度.docx` | `ecom-hr-attendance` | 星辰商城人员名册与考勤管理制度 | hr |
| `docs/05_2025年度综合运营报告_水印版.pdf` | `ecom-ops-2025` | 星辰商城 2025 年度综合运营报告 | ops, finance |

## 字段映射

向量库表结构固定，电商语料的口径如下：

| 字段 | 含义 |
|---|---|
| `equipment` | 业务域（账户与平台 / 财务 / 人力资源……） |
| `line` | 组织范围（商城 / 总部） |
| `dept_scope` | 可见部门，检索时下推成 Milvus 过滤条件 |

`dept_scope` 刻意不写 `all`：检索表达式是 `array_contains(dept_scope, dept)`，
`all` 不是通配符，写了反而谁都查不到。公开文档就把 8 个部门全列出来。

## PDF/DOCX 解析约定

- PDF 水印在文字层，每页重复出现（如「内部资料 · 财务专用」×8 页），
  按**跨页重复频次**整行删除；页眉里的文件名与「第 N 页」同样处理。
- PDF 没有 Markdown 标题层级，按 `第X部分`、`一、`、`2.1` 这类编号还原成 `##/###`。
- DOCX 直接读 `Heading 1/2/3` 样式，表格转成 Markdown 表格行。

## 重新生成

```bash
python scripts/import_ecom_kit.py --kit "C:/path/to/rag-eval-kit"
```
