"""把 rag-eval-kit 的「星辰商城」语料导入本仓库。

一次性脚本，但留在仓库里：kit 升到 v2.1 时可以重跑，语料与评测集的
对应关系不用靠记忆维护。

做四件事：
1. 8 篇短 Markdown 补 front-matter，落到 data/ecom/
2. 5 篇长文档的 PDF/DOCX 原件复制到 data/ecom/，元数据写 _meta.json
   （PDF/DOCX 塞不进 front-matter，sidecar 是唯一不骗人的做法）
3. 5 篇长文档的 md 源文件复制到 data/ecom_source_md/，只用于校验解析结果，不入库
4. golden_set_criteria.jsonl → eval/ecom_golden_v2.json（本地评测格式）

用法：
    python scripts/import_ecom_kit.py --kit "C:/path/to/rag-eval-kit"
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 正文单独放 docs/：data/ecom/README.md 是给人看的，不能和语料混在一起，
# 否则 iter_doc_files 会把它当成第 14 篇文档灌进向量库。
OUT_DIR = ROOT / "data" / "ecom" / "docs"
README_DIR = ROOT / "data" / "ecom"
SOURCE_MD_DIR = ROOT / "data" / "ecom_source_md"
EVAL_DIR = ROOT / "eval"

# 演示/查询用的部门。语料里每篇文档显式列出可见部门，不使用 "all" 通配：
# 检索层是 array_contains(dept_scope, dept)，"all" 并不会被当成通配符。
DEPTS = ["cs", "aftersales", "logistics", "member", "risk", "finance", "hr", "ops"]

# (源文件名, doc_id, 标题, 业务域, 组织范围, 可见部门)
SHORT_DOCS = [
    ("01_平台介绍与账户注册.md", "ecom-account", "平台介绍与账户注册", "账户与平台", "商城", DEPTS),
    ("02_下单与支付.md", "ecom-order", "下单与支付", "交易与支付", "商城", DEPTS),
    ("03_配送与物流.md", "ecom-logistics", "配送与物流", "物流配送", "商城",
     ["cs", "aftersales", "logistics"]),
    ("04_退换货与退款.md", "ecom-returns", "退换货与退款", "售后与退换", "商城",
     ["cs", "aftersales", "finance"]),
    ("05_售后服务与保修.md", "ecom-warranty", "售后服务与保修", "售后服务", "商城",
     ["cs", "aftersales"]),
    ("06_会员体系与积分.md", "ecom-member", "会员体系与积分", "会员运营", "商城",
     ["cs", "member"]),
    ("07_优惠券与促销活动.md", "ecom-coupon", "优惠券与促销活动", "营销活动", "商城",
     ["cs", "member"]),
    ("08_隐私与安全.md", "ecom-privacy", "隐私与安全", "安全合规", "商城", DEPTS),
]

# (源文件名, md 源文件名, doc_id, 标题, 业务域, 组织范围, 可见部门)
LONG_DOCS = [
    ("01_2025年度财务分析报告_水印版.pdf", "01_2025年度财务分析报告.md",
     "ecom-fin-2025", "星辰商城 2025 年度财务分析报告", "财务", "总部", ["finance"]),
    ("02_组织架构与部门职责手册.docx", "02_组织架构与部门职责手册.md",
     "ecom-org", "星辰商城组织架构与部门职责手册", "组织人事", "总部", DEPTS),
    ("03_招聘管理制度与岗位说明书_水印版.pdf", "03_招聘管理制度与岗位说明书.md",
     "ecom-hr-recruit", "星辰商城招聘管理制度与岗位说明书", "人力资源", "总部", ["hr"]),
    ("04_人员名册与考勤管理制度.docx", "04_人员名册与考勤管理制度.md",
     "ecom-hr-attendance", "星辰商城人员名册与考勤管理制度", "人力资源", "总部", ["hr"]),
    ("05_2025年度综合运营报告_水印版.pdf", "05_2025年度综合运营报告.md",
     "ecom-ops-2025", "星辰商城 2025 年度综合运营报告", "运营", "总部", ["ops", "finance"]),
]

# 检索关键词：人工按「这条题在原文里长什么样」标注，而不是把 hard_criteria
# 里的指令词（"说明""列出"）直接当关键词。评测的是检索命中，不是答题措辞。
# 拒答题不设关键词。
KEYWORDS = {
    "gs-001": ["400-800-1234", "9:00", "21:00"],
    "gs-002": ["5次", "30分钟"],
    "gs-003": ["30分钟", "自动取消"],
    "gs-004": ["微信支付", "支付宝", "银联云闪付", "星辰支付"],
    "gs-005": ["99元", "10元"],
    "gs-006": ["定制商品", "生鲜食品", "贴身衣物", "数字商品"],
    "gs-007": ["12个月", "50元"],
    "gs-008": ["9折", "100积分", "30%"],
    "gs-009": ["满100减20", "7天"],
    "gs-010": ["1至3个工作日", "3至7个工作日", "原支付路径"],
    "gs-011": ["一线城市", "寄送", "维修中心"],
    "gs-012": ["免邮券", "偏远地区", "新疆"],
    "gs-013": ["30分钟", "9:00", "21:00"],
    "gs-014": ["提交售后申请", "客服审核", "寄送或上门服务", "维修完成", "商品返回",
               "7至15个工作日", "30个工作日"],
    "gs-015": ["银卡会员", "金卡会员", "钻石会员", "1000元", "5000元", "20000元"],
    "gs-016": ["我的订单", "7个工作日", "90天"],
    "gs-019": ["7天", "无理由退货"],
    "gs-020": ["第三方", "自营"],
    "gs-021": ["退货申请", "寄回商品", "仓库验收"],
    # 这题考的是"主动追问订单号"，语料里不一定出现「订单号」；
    # 检索关键词取文档里真实存在的时效数字，行为判据留给生成层。
    "gs-022": ["48小时", "1至2天", "4至7天"],
    "gs-023": ["99元", "10元"],
    "gs-024": ["双倍积分", "生日"],
    "gs-025": ["西藏", "48小时", "4至7天"],
    "gs-026": ["7天", "退货流程"],
    "gs-027": ["质量问题", "商家承担", "买家承担"],
    "gs-028": ["1,286,540.32", "1,218,120.17", "68,420.15", "增值税"],
    "gs-029": ["74,600.00", "4,320.00", "79,000.00"],
    "gs-030": ["法务总监", "财务总监", "CEO"],
    "gs-031": ["COO", "人力资源部", "双线汇报"],
    "gs-032": ["三轮", "四轮", "CTO", "P-001"],
    "gs-033": ["3个月", "6个月", "5个工作日", "70分"],
    "gs-034": ["44人", "数据修正"],
    "gs-035": ["加班申请", "调休", "不自动"],
    "gs-036": ["18分钟", "12.6万笔", "860", "94.2%", "7308"],
    "gs-037": ["2,184,620.50", "1,286,540.32", "未支付", "退款"],
}


def _front_matter(doc_id: str, title: str, equipment: str, line: str, depts: list[str]) -> str:
    return (
        "---\n"
        f"doc_id: {doc_id}\n"
        f"title: {title}\n"
        "doc_type: manual\n"
        f"equipment: {equipment}\n"
        f"line: {line}\n"
        f"dept_scope: [{', '.join(depts)}]\n"
        "version: 1\n"
        "---\n\n"
    )


def _write_readme(meta: dict[str, dict]) -> None:
    rows = []
    for filename, item in meta.items():
        rows.append(
            f"| `docs/{filename}` | `{item['doc_id']}` | {item['title']} | "
            f"{', '.join(item['dept_scope'])} |"
        )
    table = "\n".join(rows)
    content = f"""# 星辰商城内部知识库语料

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
{table}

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
"""
    (README_DIR / "README.md").write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="导入星辰商城语料到 data/ecom")
    parser.add_argument("--kit", required=True, help="rag-eval-kit 目录")
    args = parser.parse_args()

    kit = Path(args.kit)
    short_dir = kit / "demo-corpus"
    long_dir = kit / "complex-corpus"
    formatted_dir = long_dir / "formatted"
    if not short_dir.exists() or not formatted_dir.exists():
        raise SystemExit(f"kit 目录不完整：{kit}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_MD_DIR.mkdir(parents=True, exist_ok=True)

    meta: dict[str, dict] = {}
    for filename, doc_id, title, equipment, line, depts in SHORT_DOCS:
        src = short_dir / filename
        body = src.read_text(encoding="utf-8")
        (OUT_DIR / filename).write_text(
            _front_matter(doc_id, title, equipment, line, depts) + body,
            encoding="utf-8",
        )

    for filename, md_name, doc_id, title, equipment, line, depts in LONG_DOCS:
        shutil.copy2(formatted_dir / filename, OUT_DIR / filename)
        shutil.copy2(long_dir / md_name, SOURCE_MD_DIR / md_name)
        meta[filename] = {
            "doc_id": doc_id,
            "title": title,
            "doc_type": "manual",
            "equipment": equipment,
            "line": line,
            "dept_scope": depts,
            "version": 1,
        }

    (OUT_DIR / "_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_readme(meta)

    # ── golden：criteria → 本地评测格式 ──────────────────────────────
    # 本地 evaluator 只认 id/question/expect_doc_ids/expect_keywords/dept/answerable；
    # 其余字段原样保留，方便以后接生成层评测（hard_criteria 是答案级判据）。
    file_to_doc = {name: doc_id for name, doc_id, *_ in SHORT_DOCS}
    file_to_doc.update({name: item["doc_id"] for name, item in meta.items()})
    # 长文档的 target_file 在 criteria 里可能写成 md 源文件名，也要能映射
    file_to_doc.update({md_name: doc_id for _, md_name, doc_id, *_ in LONG_DOCS})

    criteria = [
        json.loads(line)
        for line in (kit / "golden_set_criteria.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    golden = []
    missing = []
    for row in criteria:
        target = row.get("target_file") or ""
        is_reject = row.get("case_type") == "reject"
        if target and target not in file_to_doc:
            missing.append(f"{row['id']}: {target}")
        golden.append({
            "id": row["id"],
            "question": row["query"],
            "expect_doc_ids": [] if is_reject else [file_to_doc[target]],
            "expect_keywords": KEYWORDS.get(row["id"], []),
            "dept": None,
            "answerable": not is_reject,
            "case_type": row.get("case_type"),
            "expected_answer": row.get("expected_answer", ""),
            "hard_criteria": row.get("hard_criteria", []),
            "evidence": row.get("evidence", []),
            "tags": row.get("tags", []),
        })
    if missing:
        raise SystemExit("有 target_file 没映射到 doc_id：\n" + "\n".join(missing))

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "ecom_golden_v2.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"语料 {len(SHORT_DOCS) + len(LONG_DOCS)} 篇 → {OUT_DIR}")
    print(f"说明文档 → {README_DIR / 'README.md'}")
    print(f"源 md {len(LONG_DOCS)} 篇 → {SOURCE_MD_DIR}")
    print(f"评测集 {len(golden)} 条（拒答 {sum(1 for x in golden if not x['answerable'])} 条）"
          f" → {EVAL_DIR / 'ecom_golden_v2.json'}")


if __name__ == "__main__":
    main()
