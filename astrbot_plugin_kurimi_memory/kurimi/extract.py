"""从一段对话里抽长期有用的记忆。

原则和 <记忆库目录>\README.md 一致：只写偏好、约定、共同经历、她自己的变化，
不写一次性的琐事、不写对话里没出现过的内容。
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Sequence

EXTRACT_PROMPT = """你在给一个叫「栗弥」的人整理长期记忆。

{who_line}
下面是刚从 QQ 上发生的一段对话：

【{speaker}说】
{user}

【栗弥回】
{bot}

请判断里面有没有值得长期记住的东西，只考虑这四类：
1. 主人（或对话者）的偏好、习惯、雷点
2. 两个人的约定、称呼、边界
3. 共同经历里以后还会提到的事
4. 栗弥自己想法上的变化（成长）

严格规则：
- 没有就输出 []，宁可不记，也不要凑数。
- 一条记忆一句话，30 字以内，写事实不写评价。
- 不写“用户在聊天”这种废话，不写时间戳。
- 说话人不是主人时，条目里必须写清是谁说的，写成“姐姐喜欢……”这样，不写没有主语的偏好。
- 最多 {max_items} 条。

只输出 JSON 数组，每项形如 {{"tag": "偏好", "text": "内容", "who": "说话人QQ号"}}，不要任何解释。
- who 填这段话里「{speaker}」对应的 QQ 号；这条记忆说的是栗弥自己的变化时，也填他。
- 只记这个人自己的事。别人说过的话、别人的偏好，一律不写进来。
"""


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text


def parse_items(raw: str, max_items: int = 3) -> list[tuple[str, str, str]]:
    text = _strip_code_fence(raw)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    out: list[tuple[str, str, str]] = []
    for item in data[:max_items]:
        who = ""
        if isinstance(item, str):
            tag, body = "见闻", item
        elif isinstance(item, dict):
            tag = str(item.get("tag") or "见闻").strip() or "见闻"
            body = str(item.get("text") or "").strip()
            who = re.sub(r"\D", "", str(item.get("who") or ""))
        else:
            continue
        body = body.strip(" 。.")
        if 2 <= len(body) <= 80:
            out.append((tag[:8], body, who))
    return out


async def extract(
    provider: Any,
    user_text: str,
    bot_text: str,
    max_items: int = 3,
    timeout: float = 25.0,
    user_limit: int = 600,
    bot_limit: int = 800,
    speaker_id: str = "",
    speaker_name: str = "",
    owner_id: str = "",
) -> list[tuple[str, str, str]]:
    if not user_text.strip() or not bot_text.strip():
        return []
    # 截断长度直接决定这次调用的输入 token。判断「这句值不值得记」用不着看两千字，
    # 六百字足够，省下来的都是真金白银。
    speaker_id = (speaker_id or "").strip()
    label = (speaker_name or "").strip() or (f"QQ {speaker_id}" if speaker_id else "对方")
    if speaker_id and owner_id and speaker_id == owner_id:
        who_line = f"现在跟你说话的是「{label}」，也就是主人本人。"
    elif speaker_id:
        who_line = f"现在跟你说话的是「{label}」（QQ {speaker_id}），不是主人，是个普通聊天对象。"
    else:
        who_line = ""
    prompt = EXTRACT_PROMPT.format(
        user=user_text[: max(80, user_limit)],
        bot=bot_text[: max(80, bot_limit)],
        max_items=max_items,
        speaker=label,
        who_line=who_line,
    )
    resp = await asyncio.wait_for(
        provider.text_chat(prompt=prompt, session_id="kurimi-memory-extract"),
        timeout=timeout,
    )
    raw = getattr(resp, "completion_text", "") or ""
    items = parse_items(raw, max_items=max_items)
    # 模型偶尔漏填 who，就按当前说话人兜上；宁可按人记，也别记成无主的
    out: list[tuple[str, str, str]] = []
    for tag, body, who in items:
        out.append((tag, body, who or speaker_id))
    return out
