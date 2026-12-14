"""命令行入口：灌库、检索、问答、评测与演示日志都在这里，CI 也调用同一套命令。

用法：
    python -m kbase info                        查看库结构与运行态
    python -m kbase ingest [--force]            灌库（改切分参数后必须 --force）
    python -m kbase search "七天无理由怎么算" -k 5   只看检索
    python -m kbase ask    "七天无理由怎么算"       检索 + 生成带引用答案
    python -m kbase eval   [--json reports/eval.json]   跑 golden set 指标
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import demo
from .config import settings
from .evaluator import run_eval
from .pipeline import ask, build_stack, ingest
from .search import Filters

console = Console()


def _filters(args: argparse.Namespace) -> Filters:
    return Filters(doc_type=args.type, equipment=args.equipment, line=args.line, dept=args.dept)


def _print_hits(hits) -> None:
    if not hits:
        console.print("[red]没有召回任何片段。[/red] 检查是否忘了 ingest，或 --dept 过滤太严。")
        return
    table = Table(title=f"召回 {len(hits)} 条", header_style="bold cyan")
    for col in ("#", "相似度", "文档", "类型", "章节", "片段预览"):
        table.add_column(col, overflow="fold")
    for idx, hit in enumerate(hits, start=1):
        preview = hit.text.replace("\n", " ")[:90]
        table.add_row(str(idx), f"{hit.score:.4f}", hit.doc_id, hit.doc_type, hit.title, preview)
    console.print(table)


def cmd_info(args: argparse.Namespace) -> None:
    store, _embedder, _retriever = build_stack(collection=args.collection)
    info = store.describe()
    console.print(Panel(
        f"后端: [bold]{info['uri']}[/bold]（{'milvus-lite 单文件' if store.is_lite else 'Milvus Standalone'}）\n"
        f"collection: [bold]{info['collection']}[/bold]  行数: [bold]{info['rows']}[/bold]\n"
        f"向量维度: {info['dim']}   索引: {info['index']['index_type']}/{info['index']['params']}\n"
        f"字段: {', '.join(info['fields'])}\n"
        f"Embedding: {settings.embedding_provider}:{settings.embedding_model}\n"
        f"LLM: {'已配置 ' + settings.llm_model if settings.llm_ready else '未配置（仍可跑 search/eval）'}",
        title="kbase-rag 运行态",
    ))


def cmd_ingest(args: argparse.Namespace) -> None:
    report, _store, _emb = ingest(
        Path(args.data_dir) if args.data_dir else None,
        force=args.force,
        collection=args.collection,
    )
    console.print(
        f"\n[bold green]灌库完成[/bold green]：扫描 {report.files} 个文件，"
        f"写入 {report.docs} 个文档 / {report.chunks} 个分块，耗时 {report.seconds}s"
    )
    if report.skipped:
        console.print(f"[dim]版本未变跳过：{', '.join(report.skipped)}[/dim]")
    console.print(f"[dim]按类型分布：{report.by_type}[/dim]")


def cmd_search(args: argparse.Namespace) -> None:
    _store, _emb, retriever = build_stack(collection=args.collection)
    _print_hits(retriever.search(args.query, top_k=args.k, filters=_filters(args)))


def cmd_ask(args: argparse.Namespace) -> None:
    hits, answer = ask(args.query, top_k=args.k, filters=_filters(args))
    _print_hits(hits)
    if answer is None:
        console.print("\n[yellow]LLM 未配置，只输出检索结果。[/yellow]"
                      "在 .env 填 LLM_API_KEY 即可启用生成；接内网模型时把 LLM_BASE_URL 指向 vLLM")
        return
    console.print(Panel(answer.text, title=f"答案（{answer.model}｜{answer.latency_ms}ms｜"
                                          f"{answer.total_tokens} tokens｜引用 {answer.citations}）",
                        border_style="green"))


def cmd_eval(args: argparse.Namespace) -> None:
    _store, _emb, retriever = build_stack(collection=args.collection)
    report = run_eval(retriever, golden=args.golden, k=args.k)

    table = Table(title=f"检索评测 · golden={args.golden} · k={report.k}", header_style="bold cyan")
    table.add_column("题目", overflow="fold")
    table.add_column("判定")
    table.add_column("排名")
    table.add_column("Top1关键词")
    for case in report.cases:
        if case.abstain_ok is not None:
            # 无答案题：期望是"检索层认出没有资料"，所以不显示命中/未命中
            verdict = "[green]拒答✓[/green]" if case.abstain_ok else "[yellow]误召回[/yellow]"
        else:
            verdict = "[green]命中✓[/green]" if case.hit else "[red]未命中[/red]"
        table.add_row(
            case.question[:34],
            verdict,
            str(case.rank or "-"),
            "[green]✓[/green]" if case.top1_keyword_ok else "[red]✗[/red]",
        )
    console.print(table)
    console.print(Panel(
        f"hit_rate@{report.k} = [bold green]{report.hit_rate:.1%}[/bold green]（分母 = 有答案的 {report.answerable} 题）   "
        f"MRR = [bold]{report.mrr:.3f}[/bold]\n"
        f"top1_keyword = {report.top1_keyword:.1%}   keyword_hit@{report.k} = {report.keyword_hit:.1%}\n"
        f"evidence_recall@{report.k} = {'-' if report.evidence_recall is None else f'{report.evidence_recall:.1%}'}"
        f"（分母 = 标了证据句的 {report.n_evidence} 题）\n"
        f"应拒答题 = {report.abstain_total} 题，正确拒识 = {report.abstain_ok_rate:.1%}   "
        f"空召回率 = {report.empty_rate:.1%}",
        title="检索指标",
    ))

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[dim]已写 {out}[/dim]")

    # CI 门禁：低于阈值就非 0 退出，让流水线红掉
    if args.min_hit_rate is not None and report.hit_rate < args.min_hit_rate:
        console.print(f"[red]门禁失败：hit_rate {report.hit_rate:.1%} < 要求 {args.min_hit_rate:.1%}[/red]")
        sys.exit(1)


def cmd_demo_log(args: argparse.Namespace) -> None:
    """把演示档的访问留痕读出来：谁问了什么、谁撞了闸门。

    刻意只做命令行，不做 HTTP 接口 —— 公网实例上再加一个"返回全部访问记录"的路由，
    等于自己给自己开后门。日志在挂载卷里，机内 `docker compose exec app python -m kbase demo-log` 就够。
    """
    path = Path(args.file)
    all_rows = demo.read_log(path, limit=None)
    if not all_rows:
        console.print(
            f"[yellow]没读到日志：{path}[/yellow]\n"
            "只有 [bold]KB_DEMO_MODE=1[/bold] 起的实例会写这个文件；"
            "路径随当前工作目录走，容器里在 /app/logs/，可用 --file 指定。"
        )
        return
    # 容器自己的 healthcheck 每 30s 打一发 /health，量比真人访客大两个数量级，
    # 混在"谁访问过"里会把统计冲淡（独立来源数会被那个 unknown 桶顶掉）。默认藏掉。
    rows = all_rows if args.all else [r for r in all_rows if r.get("path") != "/health"]
    hidden = len(all_rows) - len(rows)
    if not rows:
        console.print(f"[yellow]{path} 里有 {hidden} 行，但全是 /health 心跳 —— 加 --all 看[/yellow]")
        return

    if not args.stats:
        suffix = f"（另有 {hidden} 条 /health 心跳未列，--all 全看）" if hidden else ""
        table = Table(title=f"演示档访问留痕 · {path} · 共 {len(rows)} 行{suffix}", header_style="bold cyan")
        for col in ("时间", "动作", "来源", "状态", "耗时", "部门", "问题 / 结果"):
            table.add_column(col, overflow="fold")
        for row in rows[-args.tail:]:
            kind = str(row.get("kind", "?"))
            # 存的是 UTC（日志的常规），看的人在北京时间，所以显示时换回本地时区
            stamp = _local_time(str(row.get("ts", "")))
            # 问题原文里可能真带换行（有人拿它试过日志注入），显示时压成 ⏎，别把表格撑散
            question = str(row.get("question", "")).replace("\n", "⏎")
            if question:
                detail = f"{question[:40]}  → top1={row.get('top1', '-')} 命中={row.get('hits', '-')}"
            else:
                detail = f"{row.get('method', '-')} {row.get('path', '-')}"
            color = {"blocked_path": "red", "rate_limited": "yellow", "bad_dept": "red"}.get(kind, "white")
            table.add_row(stamp, f"[{color}]{status_mark(kind)}[/{color}]", str(row.get("ip", "-"))[:8],
                          str(row.get("status", "-")), f"{row.get('ms', '-')}ms",
                          str(row.get("dept") or "-"), detail)
        console.print(table)

    stats = demo.summarize(rows)
    blocked = stats["kinds"].get("blocked_path", 0)
    bad_dept = stats["kinds"].get("bad_dept", 0)
    limited = stats["kinds"].get("rate_limited", 0)
    console.print(Panel(
        f"独立来源 [bold]{stats['visitors']}[/bold] 个（IP 加盐哈希，反查不回明文）   "
        f"提问 [bold]{stats['queries']}[/bold] 次，其中拒答 {stats['abstained']} 次   "
        f"平均 top1 [bold]{stats['avg_top1']}[/bold]\n"
        f"撞闸门：写接口/文档 [red]{blocked}[/red] 次，部门不合法 [red]{bad_dept}[/red] 次，"
        f"超频率 [yellow]{limited}[/yellow] 次\n"
        f"部门分布：{stats['depts']}\n"
        f"动作分布：{stats['kinds']}",
        title="汇总",
    ))
    if stats["top_questions"]:
        console.print("[bold]被问得最多的问题：[/bold]")
        for question, count in stats["top_questions"]:
            console.print(f"  {count}× {question.replace(chr(10), '⏎')}")


def _local_time(iso: str) -> str:
    """UTC 存储 → 本地显示。解析不了就原样给出来，别让一条坏时间戳弄崩整张表。"""
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%m-%d %H:%M:%S")
    except ValueError:
        return iso or "-"


def status_mark(kind: str) -> str:
    return {
        "blocked_path": "挡·写接口",
        "bad_dept": "挡·部门",
        "rate_limited": "限流",
        "page_view": "开页面",
        "request": "请求",
    }.get(kind, kind)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kbase", description="电商知识库 RAG（Milvus 稠密检索 + 引用问答 + 离线评测）")
    p.add_argument("--collection", default=None, help="覆盖 collection 名，做对照实验时用")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("info", help="查看库结构与运行态")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("ingest", help="切分并向量化语料入库")
    sp.add_argument("--force", action="store_true", help="全量重灌（改了切分参数必须加）")
    sp.add_argument("--data-dir", default=None, help="语料目录，默认取配置的 KB_DATA_DIR")
    sp.set_defaults(func=cmd_ingest)

    for name in ("search", "ask"):
        sp = sub.add_parser(name, help="检索并作答" if name == "ask" else "只看检索结果")
        sp.add_argument("query")
        sp.add_argument("-k", "--k", type=int, default=settings.top_k)
        sp.add_argument("--type", choices=["manual", "case", "expert_qa"], help="只搜某类文档")
        sp.add_argument("--equipment", help="按业务域过滤")
        sp.add_argument("--line", help="按组织范围过滤")
        sp.add_argument("--dept", help="按部门权限过滤（检索时下推，不是事后筛）")
        sp.set_defaults(func=cmd_ask if name == "ask" else cmd_search)

    sp = sub.add_parser("eval", help="跑 golden set 出检索指标")
    sp.add_argument("--golden", default="ecom_golden_v2.json")
    sp.add_argument("-k", "--k", type=int, default=settings.top_k)
    sp.add_argument("--json", help="把明细写成 json，供 CI 归档")
    sp.add_argument("--min-hit-rate", type=float, default=None, help="CI 门禁阈值，如 0.7")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("demo-log", help="读演示档访问留痕（谁问了什么 / 谁撞了闸门）")
    sp.add_argument("--file", default=settings.demo_log, help="JSONL 路径，默认取配置的演示日志")
    sp.add_argument("-n", "--tail", type=int, default=20, help="最近多少条明细")
    sp.add_argument("--stats", action="store_true", help="只看汇总，不列明细")
    sp.add_argument("--all", action="store_true", help="连 /health 心跳一起列（默认藏掉）")
    sp.set_defaults(func=cmd_demo_log)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
