"""主库的原始层：对话存档。

索引和摘要是压缩过的，会丢细节；这里按月存原文，只在 `/记忆 搜索` 时才翻，
平时不进 prompt，所以不烧 token。

文件：<记忆库>/存档/YYYY-MM.md
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from .index import tokenize
from .store import LOCK_FILE, now_text

ARCHIVE_DIR = "存档"
_BLOCK_SPLIT = re.compile(r"(?m)^## ")


class ChatArchive:
    def __init__(self, root: Optional[str], replica: Path, logger=None):
        self.root = Path(root) if root and str(root).strip() else None
        self.replica = Path(replica) / ARCHIVE_DIR
        self.replica.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self._mu = threading.RLock()

    # ---------------- 写 ----------------

    def _remote_dir(self) -> Optional[Path]:
        if self.root is None:
            return None
        return self.root / ARCHIVE_DIR

    def _target(self) -> tuple[Path, bool]:
        """返回 (写入路径, 是否远端)。远端不可用时退回本地副本。"""
        month = datetime.now().strftime("%Y-%m")
        remote_dir = self._remote_dir()
        if remote_dir is not None:
            try:
                remote_dir.mkdir(exist_ok=True)
                return remote_dir / f"{month}.md", True
            except OSError:
                pass
        return self.replica / f"{month}.md", False

    def append_turn(
        self,
        session: str,
        user_text: str,
        bot_text: str,
        at: Optional[str] = None,
        user_name: str = "对方",
    ) -> bool:
        user_text = (user_text or "").strip()
        bot_text = (bot_text or "").strip()
        if not user_text and not bot_text:
            return False
        stamp = at or now_text()
        block = (
            f"## {stamp} · {session}\n\n"
            f"- {user_name}：{user_text[:800]}\n"
            f"- 栗弥：{bot_text[:800]}\n\n"
        )
        path, remote = self._target()
        with self._mu:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(block)
                if not remote:  # 远端不可用，同时留一份副本
                    local = self.replica / path.name
                    if local != path:
                        with open(local, "a", encoding="utf-8", newline="\n") as fh:
                            fh.write(block)
                return True
            except OSError as exc:
                if self.logger:
                    self.logger.debug(f"[kurimi-memory] 存档失败：{exc}")
                return False

    # ---------------- 读 ----------------

    def _files(self, limit_months: int = 3) -> list[Path]:
        files: list[Path] = []
        remote_dir = self._remote_dir()
        if remote_dir is not None and remote_dir.exists():
            files = sorted(remote_dir.glob("*.md"), reverse=True)[:limit_months]
        if not files:
            files = sorted(self.replica.glob("*.md"), reverse=True)[:limit_months]
        return files

    def search(self, query: str, limit: int = 4) -> list[str]:
        q = tokenize(query)
        if not q:
            return []
        plain = (query or "").strip()
        scored: list[tuple[float, str]] = []
        for path in self._files():
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            parts = _BLOCK_SPLIT.split(text)
            for part in parts[1:]:
                block = "## " + part.strip()
                ts = tokenize(block)
                inter = q & ts
                if inter:
                    scored.append((len(inter) / (len(ts) ** 0.5 or 1), block))
                elif 1 <= len(plain) <= 8 and plain in block:
                    scored.append((0.5, block))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for _, block in scored[:limit]:
            if len(block) > 400:
                block = block[:400] + "…"
            out.append(block)
        return out
