"""检查「一直在的记忆」选取层：去重、分桶配额、边界情况。

用法：
    python tools/check_core_selection.py        # 全部通过就打印 OK
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kurimi.memory_state import key_of, pick_core  # noqa: E402
from kurimi.store import Entry  # noqa: E402


class FakeState:
    """只给 pick_core 用得到的那点东西：items 和 strength。"""

    def __init__(self, facts):
        self.items = {
            key_of(f.text): {"layer": "L1", "hits": 1, "emotion": 0.2, "created": "2026-10-31"}
            for f in facts
        }

    def strength(self, _item) -> float:
        return 0.5


def E(at, meta, text):
    return Entry(at=at, meta=meta, text=text)


def run() -> list[str]:
    bad: list[str] = []

    facts = [
        E("2026-10-31", "astrbot·约定", "主人说以后不催他睡觉"),
        E("2026-10-31", "astrbot·约定", "主人说别再催他睡觉这件事"),
        E("2026-10-31", "astrbot·称呼", "主人叫栗弥小栗弥"),
        E("2026-10-31", "astrbot·偏好", "主人喜欢下雨天"),
        E("2026-10-31", "astrbot·偏好", "主人喜欢喝冰美式"),
        E("2026-10-31", "astrbot·偏好", "主人怕冷"),
        E("2026-10-31", "astrbot·经历", "一起看过一次日落"),
        E("2026-10-31", "astrbot·计划", "下周要改检索层"),
    ]
    st = FakeState(facts)

    picked = pick_core(facts, st, [], limit=6)
    texts = [facts[i].text for i in picked]
    if len(texts) != 6:
        bad.append(f"没填满六格：{len(texts)}")
    if "主人说别再催他睡觉这件事" in texts and "主人说以后不催他睡觉" in texts:
        bad.append("同一件事的两种说法同时进了常驻")
    if len(set(texts)) != len(texts):
        bad.append("出现了完全重复的条目")

    if pick_core(facts, st, [], limit=0) != []:
        bad.append("limit=0 应该返回空")

    skip = [0, 1]
    if set(pick_core(facts, st, skip, limit=6)) & set(skip):
        bad.append("排除项没生效")

    if any(not (0 <= i < len(facts)) for i in pick_core(facts, st, [], limit=99)):
        bad.append("索引越界")

    if pick_core([], st, [], limit=6) != []:
        bad.append("空记忆库不该报错也不该返回东西")

    only_l2 = FakeState(facts)
    for it in only_l2.items.values():
        it["layer"] = "L2"
    if pick_core(facts, only_l2, [], limit=6) != []:
        bad.append("非 L1 的条目不该进常驻")

    return bad


if __name__ == "__main__":
    problems = run()
    if problems:
        for p in problems:
            print("FAIL", p)
        raise SystemExit(1)
    print("OK")
