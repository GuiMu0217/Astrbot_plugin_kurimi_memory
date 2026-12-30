"""导入/导出：在手机和电脑之间搬记忆。

导出格式就是记忆原文，人看得懂、程序也认得：

    # 栗弥记忆导出 · 2026-10-27 15:20
    # 事实
    - 2026-10-21 22:04 〔dsh·偏好〕 内容
    # 成长
    - 2026-10-21 22:04 内容
    # 结束

导入时只认 `- 日期 〔标签〕 内容` 和 `- 日期 内容` 两种行，其它（标题、空行、
聊天废话）一律忽略，所以贴歪一点也能救回来。
"""

from __future__ import annotations

import re
from typing import Sequence

from .store import Entry, now_text

FACT_LINE = re.compile(r"^\s*[-*]\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s*〔([^〕]*)〕\s*(.+?)\s*$")
GROWTH_LINE = re.compile(r"^\s*[-*]\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s+(.+?)\s*$")
SECTION = re.compile(r"^\s*#\s*(事实|成长|结束)")
HEADER = re.compile(r"^\s*#")


def build_export(facts: Sequence[Entry], growth: Sequence[Entry], at: str | None = None) -> str:
    lines = [f"# 栗弥记忆导出 · {at or now_text()}", "# 事实"]
    lines += [e.line() for e in facts]
    lines.append("# 成长")
    lines += [f"- {e.at} {e.text}" for e in growth]
    lines.append("# 结束")
    return "\n".join(lines)


def parse_payload(text: str) -> tuple[list[Entry], list[Entry]]:
    """从一段文字里捞出所有记忆行。分节标题只用于区分事实和成长。"""
    facts: list[Entry] = []
    growth: list[Entry] = []
    section = "fact"
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = SECTION.match(line)
        if m:
            section = "end" if m.group(1) == "结束" else ("growth" if m.group(1) == "成长" else "fact")
            continue
        if section == "end":
            continue
        fm = FACT_LINE.match(line)
        if fm:
            facts.append(Entry(fm.group(1), fm.group(2), fm.group(3)))
            continue
        gm = GROWTH_LINE.match(line)
        if gm and section == "growth":
            growth.append(Entry(gm.group(1), "", gm.group(2)))
            continue
        if gm and not HEADER.match(line) and section == "fact" and "〔" not in line:
            # 没写「# 成长」就混进来的成长行：没标签、又不是事实格式，算成长
            growth.append(Entry(gm.group(1), "", gm.group(2)))
    return facts, growth


def chunk_text(text: str, size: int = 1200) -> list[str]:
    """按行切块，尽量不把一个条目切成两半。"""
    chunks: list[str] = []
    cur: list[str] = []
    used = 0
    for line in text.splitlines():
        if cur and used + len(line) + 1 > size:
            chunks.append("\n".join(cur))
            cur, used = [], 0
        cur.append(line)
        used += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks or [""]
