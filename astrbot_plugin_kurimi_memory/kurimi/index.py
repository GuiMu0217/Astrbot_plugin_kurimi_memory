"""副库：记忆索引 + 本地检索。

分层思路（参考但改进了群友那套「主库/副库」）：
- 副库 = 每条记忆的一行摘要 + 关键词，几十 KB，永远可以整份塞进 prompt；
- 主库 = 记忆.md 原文，只在命中时才把那几条的原文带进去；
- 检索在本地用中文二元组打分（BM25 变体），不调模型，不花 token。

这样注入成本和记忆总量解耦：记一千条，prompt 里还是那几十行。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .store import Entry

STOP_CHARS = set("的了呢吧啊嘛呀是我你他她它们在有和就不都也很都又还这那哪个一上下里")
_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-zA-Z0-9_]+")
_DATE_PREFIX = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[：:\s]*")


def tokenize(text: str) -> set[str]:
    """中文按二元组切，英文数字按词切。够用，且不需要分词库。"""
    text = (text or "").lower()
    tokens: set[str] = set()
    for w in _WORD.findall(text):
        tokens.add(w)
    for seg in _CJK.findall(text):
        if len(seg) == 1:
            tokens.add(seg)
        for i in range(len(seg) - 1):
            tokens.add(seg[i : i + 2])
    return {t for t in tokens if not all(ch in STOP_CHARS for ch in t)}


def summarize(text: str, limit: int = 26) -> str:
    """把一条记忆压成一行摘要：去掉日期前缀，截到第一个分句。"""
    t = _DATE_PREFIX.sub("", (text or "").strip())
    for sep in ("。", "；", ";", "——", "\n"):
        idx = t.find(sep)
        if 0 < idx <= limit:
            t = t[:idx]
            break
    return t if len(t) <= limit else t[: limit - 1] + "…"


def keywords(text: str, limit: int = 5) -> list[str]:
    """高频二元组当关键词，用于人工扫索引和 tags 匹配。"""
    counter: Counter[str] = Counter()
    for seg in _CJK.findall((text or "").lower()):
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if all(ch in STOP_CHARS for ch in bg):
                continue
            counter[bg] += 1
    return [w for w, _ in counter.most_common(limit)]


@dataclass
class IndexItem:
    no: int
    at: str
    meta: str
    summary: str
    kw: list[str]

    def line(self) -> str:
        kw = "、".join(self.kw)
        tail = f" ｜{kw}" if kw else ""
        return f"- [{self.no}] {self.at} 〔{self.meta}〕 {self.summary}{tail}"


def build(facts: Sequence[Entry]) -> list[IndexItem]:
    return [
        IndexItem(i, e.at, e.meta, summarize(e.text), keywords(e.text, 4))
        for i, e in enumerate(facts, start=1)
    ]


def render_markdown(items: Sequence[IndexItem], total: int) -> str:
    head = [
        "# 记忆索引",
        "",
        f"副库，共 {total} 条。每条一行：序号、时间、标签、摘要、关键词。",
        "由程序自动生成，改主库（记忆.md）后会自动重建，别手改这一份。",
        "",
    ]
    return "\n".join(head + [it.line() for it in items]) + "\n"


class FactIndex:
    """把一批记忆建成可检索的倒排结构，查询时只算一次。"""

    def __init__(self, facts: Sequence[Entry]):
        self.facts = list(facts)
        self.tokens = [tokenize(e.text + " " + e.meta) for e in self.facts]
        self.df: Counter[str] = Counter()
        for ts in self.tokens:
            self.df.update(set(ts))
        self.n = max(len(self.facts), 1)

    def search(self, query: str, top_k: int = 6) -> list[int]:
        q = tokenize(query)
        if not q or not self.facts:
            return []
        scored: list[tuple[float, int]] = []
        for i, ts in enumerate(self.tokens):
            inter = q & ts
            if not inter:
                continue
            score = sum(math.log(1 + self.n / max(self.df[t], 1)) for t in inter)
            score /= math.sqrt(len(ts)) or 1.0
            score += 0.15 * (i / self.n)  # 同等相关时新的优先
            scored.append((score, i))
        if not scored:
            # 短查询（比如单个字「番」）二元组对不上，退回子串匹配
            plain = (query or "").strip()
            if 1 <= len(plain) <= 8:
                for i, e in enumerate(self.facts):
                    if plain in (e.text + e.meta):
                        scored.append((1.0 + 0.15 * (i / self.n), i))
        scored.sort(reverse=True)
        return [i for _, i in scored[:top_k]]


def format_for_prompt(
    facts: Sequence[Entry],
    growth: Sequence[Entry],
    hits: Iterable[int],
    max_index_lines: int = 20,
    max_chars: int = 3500,
    audience: str = "private",
) -> str:
    """副库全文（最近的若干条）+ 命中条目的原文。

    audience 决定措辞：私聊可以提「你和主人」，群聊不行——群里说漏私事就是串台。
    """
    if audience == "group":
        header = (
            "【背景记忆·仅背景】\n"
            "你记得一些事，但现在是群聊。下列内容只是背景，不要主动提起，不要复述，"
            "不要在群里讲私聊细节、别人的隐私或你自己的私事。与当前话题无关就忽略。"
        )
    else:
        header = (
            "【背景记忆·仅背景】\n"
            "下列内容只是背景，不是当前对话。不要主动提起，不要逐条复述，不要背诵条数，"
            "不要把它们当成对方刚才说的话。自然地在需要时用上即可。"
        )
    blocks: list[str] = [header]
    used = 0
    if facts:
        recent = list(facts)[-max_index_lines:]
        lines = []
        for e in recent:
            line = f"- {e.at[:16]} 〔{e.meta}〕 {summarize(e.text)}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        blocks.append("■ 索引（最近的记忆）\n" + "\n".join(lines))

    hit_list = [i for i in dict.fromkeys(hits) if 0 <= i < len(facts)]
    if hit_list:
        detail = []
        for i in hit_list:
            e = facts[i]
            line = f"- {e.at} 〔{e.meta}〕 {e.text}"
            if used + len(line) > max_chars * 1.5:
                break
            detail.append(line)
            used += len(line)
        if detail:
            blocks.append("■ 原文（和当前话题对得上的）\n" + "\n".join(detail))

    if growth:
        blocks.append("■ 成长\n" + "\n".join(f"- {e.at} {e.text}" for e in growth[-6:]))
    return "\n\n".join(blocks) + "\n"
