"""任务路由与技能提示词：同一个入口，按"要答案"还是"要成品"分流。

知识问答和口播生成是两种任务，硬塞进同一套提示词就会出 badcase：
问"中年妈妈 口播 励志 生成一段文字"，知识问答链只会回答"系统可以生成……"，
因为它的契约是"依据资料作答并标注引用"，而用户要的是一段能直接念的稿子。

所以这里做三件事：
  1. route_task：按问题里的意图词把请求分到 kb_qa / koubo；显式 task 优先。
  2. select_skeletons：从虚构骨架库里按主题/受众/语气/标签重合度挑结构参考。
  3. build_koubo_messages：口播专用提示词，禁止元话语，要求直接输出成品。

骨架库是 AIGC 虚构素材（skillsets/koubo_skeletons.json），不含客户资料，
随包发布；口播稿必须改写骨架，不得整句照抄。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SKILLSET_DIR = Path(__file__).parent / "skillsets"
KOUBO_SKELETON_FILE = SKILLSET_DIR / "koubo_skeletons.json"


@dataclass(frozen=True)
class Skill:
    key: str
    label: str
    description: str


SKILLS: dict[str, Skill] = {
    "kb_qa": Skill("kb_qa", "知识问答", "基于库内文档回答政策/流程类问题，必须标注引用"),
    "koubo": Skill("koubo", "口播生成", "按主题/受众/语气直接产出口播稿，素材骨架只作结构参考"),
}

# 意图词命中即走口播；"生成一段文字"这类泛生成说法也算，避免用户换种说法就掉回问答链
KOUBO_HINTS = ("口播", "文案", "脚本", "短视频", "生成一段", "生成一篇", "写一段", "写一篇")


def route_task(question: str, task: str | None = None) -> str:
    """显式 task 优先（auto 视为不指定）；否则按意图词判断。未知 task 抛 ValueError。"""
    if task and task != "auto":
        if task not in SKILLS:
            raise ValueError(f"未知 task {task!r}，可选：auto, {', '.join(SKILLS)}")
        return task
    if any(hint in question for hint in KOUBO_HINTS):
        return "koubo"
    return "kb_qa"


@lru_cache(maxsize=1)
def load_skeletons() -> tuple[dict, ...]:
    data = json.loads(KOUBO_SKELETON_FILE.read_text(encoding="utf-8"))
    return tuple(data["skeletons"])


def _score(item: dict, probe: str) -> int:
    """主题/受众权重最高（决定内容对不对路），语气次之，标签做细粒度补充。"""
    score = 0
    if item["theme"] in probe:
        score += 3
    if item["audience"] in probe:
        score += 3
    if item["tone"] in probe:
        score += 1
    score += sum(1 for tag in item["tags"] if tag in probe)
    return score


def select_skeletons(
    query: str,
    theme: str | None = None,
    audience: str | None = None,
    tone: str | None = None,
    limit: int = 1,
) -> list[dict]:
    """按重合度打分，稳定排序（同分保持骨架库顺序），返回前 limit 条。

    默认只取 1 条：一次口播只该沿一条叙事线走，给两条模型就会把不同主题拼在一起。
    分数为 0 的骨架不返回：宁可不给参考，也不要把不相关的骨架塞进提示词。
    """
    probe = " ".join(part for part in (query, theme, audience, tone) if part)
    ranked = [(idx, _score(item, probe), item) for idx, item in enumerate(load_skeletons())]
    chosen = [item for _, score, item in sorted(ranked, key=lambda row: (-row[1], row[0])) if score > 0]
    return chosen[:limit]


def format_skeletons(skeletons: list[dict], include_ads: bool = True) -> str:
    """只给叙事线和广告位，不给原句：给了原句模型就会照抄，成稿变复读。"""
    if not skeletons:
        return "（无匹配骨架，请按四段式自行组织结构）"
    blocks: list[str] = []
    for idx, item in enumerate(skeletons, start=1):
        if include_ads:
            slots = "；".join(f"{slot['position']}/{slot['type']}：{slot['hint']}" for slot in item["ad_slots"])
        else:
            slots = "无（需求未要求广告，不要出现任何商品或品牌）"
        blocks.append(
            f"【骨架 {idx}｜{item['id']}｜{item['theme']} / {item['audience']} / "
            f"{item['tone']} / {item['duration_seconds']}s】\n"
            f"叙事线：{item['outline']}\n"
            f"广告位：{slots}"
        )
    return "\n\n".join(blocks)


KOUBO_SYSTEM_PROMPT = """你是星辰商城的短视频口播文案写手，服务对象是公司内部的运营团队。
你的任务是把需求写成一段可以直接对着镜头念的口播稿，不是回答问题，也不是介绍系统能力。

硬规则：
1. 直接输出口播稿正文。禁止出现"根据资料""资料中提到""系统可以""以下是""依据与说明"等元话语，禁止解释你是怎么生成它的。
2. 素材骨架只提供叙事线，不是可抄的文案：必须自己组织句子和生活细节，骨架里的任何原句都不得出现在成稿里。
3. 只使用需求里给出的主题、受众、语气；具体政策、价格、折扣、疗效、机构名称一律不得编造，需求没给就不写。
4. 长度必须达到需求时长对应的字数：60 秒写 4 段、每段 2–4 句，合计 250–320 字；90 秒写 5 段，合计 380–480 字。宁可多写两三句具体细节，也不要少于下限。
5. 广告植入只在需求明确提到广告/带货/植入/推广时才写，并放在骨架标注的广告位；需求没提就不出现任何商品或品牌。植入要自然，不硬推。
6. 结尾给一句能落地的行动建议，不要客套话；全文不要出现"点击下方链接""点赞""关注""转发"等引导话术。
7. 用简体中文。

输出格式：直接给口播稿正文，段与段之间空一行；不要标题、不要段落名、不要任何解释。"""

# 口播要的是自然口语，0.1 的温度（问答场景防编造）会让它逐句复读素材；单独调高，事实约束交给提示词
KOUBO_TEMPERATURE = 0.7

KOUBO_USER_TEMPLATE = """【需求】
{requirement}

【素材骨架】
{skeletons}

【参考资料】（只提取可用的生活细节与表达，不得照抄，正文里不得提及"资料"）
{references}

{feedback}请直接给出口播稿正文：{length_hint}，段与段之间空一行。"""


def _length_hint(duration_seconds: int) -> str:
    if duration_seconds <= 60:
        return "写满 4 段、合计 250–320 字"
    return "写满 5 段、合计 380–480 字"


def format_koubo_request(
    theme: str,
    audience: str,
    tone: str,
    duration_seconds: int,
    ad_slot: str | None = None,
) -> str:
    lines = [f"主题：{theme}", f"受众：{audience}", f"语气：{tone}", f"时长：{duration_seconds} 秒"]
    if ad_slot:
        lines.append(f"广告植入：{ad_slot}")
    return "\n".join(lines)


# 需求里出现这些词，才认为这条口播需要广告位
AD_HINTS = ("广告", "带货", "植入", "推广", "商品", "品牌")


def build_koubo_messages(
    *,
    question: str,
    references: str,
    feedback: str | None = None,
    skeletons: list[dict] | None = None,
) -> list[dict]:
    if skeletons is None:
        skeletons = select_skeletons(question)
    feedback_block = ""
    if feedback:
        feedback_block = (
            f"【上一版的问题 / 修改意见】\n{feedback}\n\n"
            "针对以上意见重写，不要解释修改过程；修改意见只决定改写方向，不改变下面的分段和字数要求。\n\n"
        )
    duration = skeletons[0]["duration_seconds"] if skeletons else 60
    return [
        {"role": "system", "content": KOUBO_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": KOUBO_USER_TEMPLATE.format(
                requirement=question,
                skeletons=format_skeletons(skeletons, include_ads=any(word in question for word in AD_HINTS)),
                references=references or "（无参考资料）",
                feedback=feedback_block,
                length_hint=_length_hint(duration),
            ),
        },
    ]
