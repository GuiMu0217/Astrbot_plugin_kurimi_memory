"""会话缓冲：记着自己这边聊了多少轮，超出就把最早的几轮"沉淀"下去。

AstrBot 自己的上下文窗口是它管的，插件看不到它什么时候截断。
所以我们自己数：按会话记最近 N 轮，多出来的先送去抽取，能记的记，不能记的放走。
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple

Round = Tuple[str, str]  # (用户说的, 她回)


class SessionBuffer:
    def __init__(self, max_rounds: int = 10, keep_recent: int = 3):
        self.max_rounds = max(2, int(max_rounds))
        # 溢出时优先保留最近几轮，剩下的才沉降
        self.keep_recent = max(0, min(int(keep_recent), self.max_rounds - 1))
        self._buf: Dict[str, Deque[Round]] = {}

    def push(self, umo: str, user: str, bot: str) -> List[Round]:
        """压进一轮，返回被挤出去、该去沉淀的轮次（可能为空）。"""
        dq = self._buf.setdefault(umo, deque())
        dq.append(((user or "").strip(), (bot or "").strip()))
        spill: List[Round] = []
        while len(dq) > self.max_rounds:
            spill.append(dq.popleft())
        return spill

    def tail(self, umo: str, n: int = 3) -> List[Round]:
        dq = self._buf.get(umo)
        return list(dq)[-n:] if dq else []

    def clear(self, umo: str) -> None:
        self._buf.pop(umo, None)

    def stats(self) -> dict:
        return {
            "sessions": len(self._buf),
            "rounds": sum(len(v) for v in self._buf.values()),
            "max": self.max_rounds,
        }
