"""MCP server：把知识问答与口播生成封装成标准工具，供任意 MCP 客户端调用。

设计上是薄壳：真正的检索与生成仍在 HTTP 服务里，MCP 只负责把工具参数
翻译成 /query 或 /skills/koubo 的请求。这样客户端换（Claude Desktop、
自研 Agent、IDE 插件）不用改服务端，服务端换端口也只改一个环境变量。

启动（先确保 API 已起）：
    KB_API_BASE=http://127.0.0.1:8084 python -m kbase.mcp_server
"""

from __future__ import annotations

import os

import httpx
from mcp.server.fastmcp import FastMCP

from .skills import SKILLS

mcp = FastMCP("kbase-rag-skills")

API_BASE = os.environ.get("KB_API_BASE", "http://127.0.0.1:8084").rstrip("/")


def _post(path: str, payload: dict) -> dict:
    with httpx.Client(timeout=120) as client:
        resp = client.post(f"{API_BASE}{path}", json=payload)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"POST {path} 返回 {resp.status_code}：{detail}")
    return resp.json()


@mcp.tool()
def list_skills() -> list[dict]:
    """列出服务端支持的技能：kb_qa 知识问答、koubo 口播生成。"""
    return [
        {"key": skill.key, "label": skill.label, "description": skill.description}
        for skill in SKILLS.values()
    ]


@mcp.tool()
def ask(question: str, scenario: str = "ecom", dept: str | None = None, task: str = "auto") -> dict:
    """向知识库提问。task=auto 按问题意图自动判断问答或口播；也可显式传 kb_qa / koubo。

    演示档必须传 dept（如 运营中心 / 财务部），服务端会按部门做权限过滤。
    """
    return _post("/query", {"question": question, "scenario": scenario, "dept": dept, "task": task})


@mcp.tool()
def generate_koubo(
    theme: str = "励志",
    audience: str = "中年妈妈",
    tone: str = "沉稳",
    duration_seconds: int = 60,
    ad_slot: str | None = None,
    feedback: str | None = None,
    scenario: str = "ecom",
    dept: str | None = None,
) -> dict:
    """按主题/受众/语气生成一段口播稿。feedback 填上一版的问题或修改意见即可重写。"""
    return _post(
        "/skills/koubo",
        {
            "theme": theme,
            "audience": audience,
            "tone": tone,
            "duration_seconds": duration_seconds,
            "ad_slot": ad_slot,
            "feedback": feedback,
            "scenario": scenario,
            "dept": dept,
        },
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
