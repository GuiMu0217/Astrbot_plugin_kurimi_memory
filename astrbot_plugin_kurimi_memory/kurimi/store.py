"""记忆库读写层。

设计目标：
- 与 <记忆库目录> 里的 Markdown 保持完全兼容（格式、文件名、memory.json 镜像）。
- 记忆库在本机（主人的电脑）时，直接读写原文件；
- 记忆库在另一台机器上（局域网 / UNC 路径）时，同样直接读写，另外保留本地副本，
  这样断网、对方关机时仍然能读、能写，恢复后自动补写。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

FACT_FILE = "记忆.md"
GROWTH_FILE = "成长.md"
MIRROR_FILE = "memory.json"
INDEX_FILE = "索引.md"
OUTBOX_FILE = "outbox.jsonl"
LOCK_FILE = ".memory.lock"

# 每条记忆可以带一个 [说话人] 前缀（QQ 号），用来把不同人的事分开放。
# 老数据没有这个前缀，解析成 who=""，按"主人/公共"处理，不用迁移。
FACT_RE = re.compile(
    r"^-\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s*〔([^〕]*)〕\s*(?:\[([^\]\s]{1,32})\]\s*)?(.+?)\s*$"
)
GROWTH_RE = re.compile(r"^-\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s+(.+?)\s*$")


CST = timezone(timedelta(hours=8))


def now_text() -> str:
    """写记忆用的时间，固定东八区。

    不跟着容器的时区走——手机上那个 proot 容器常常是 UTC，
    直接用 datetime.now() 会写出比北京时间早八小时的时间，
    之后所有「多少天没提了」的判断都跟着错。
    """
    return datetime.now(CST).strftime("%Y-%m-%d %H:%M")


@dataclass
class Entry:
    at: str
    meta: str
    text: str
    who: str = ""          # 说话人 QQ 号；空 = 老数据，算主人/公共

    def line(self) -> str:
        tag = f"[{self.who}] " if self.who else ""
        return f"- {self.at} 〔{self.meta}〕 {tag}{self.text}"


def parse_facts(text: str) -> list[Entry]:
    out: list[Entry] = []
    for raw in text.splitlines():
        m = FACT_RE.match(raw.strip())
        if m:
            out.append(Entry(m.group(1), m.group(2), m.group(4), (m.group(3) or "").strip()))
    return out


def parse_growth(text: str) -> list[Entry]:
    out: list[Entry] = []
    for raw in text.splitlines():
        m = GROWTH_RE.match(raw.strip())
        if m:
            out.append(Entry(m.group(1), "", m.group(2)))
    return out


# ---------------- 写入查重 ----------------
# 写入时判「是不是同一件事」用：二元组重合度 + 实字覆盖率 + 长度比，
# 和 memory_state.pick_core 的选常驻口径保持一致，免得两边判得不一样。

_DEDUP_STOP = set("的了是在和就都也很不没这那你我他她它们有吗呢啊吧呀个")
DUP_JAC = 0.62          # 二元组 Jaccard：措辞几乎一样
DUP_COVER = 0.80        # 实字被盖住的比例
DUP_RATIO = 0.55        # 长度比，太短的别去吞长的
DUP_WINDOW = 400        # 只跟最近这么多条比，全库比太慢


def _grams(text: str) -> set[str]:
    out: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text or ""):
        if len(run) == 1:
            out.add(run)
            continue
        for j in range(len(run) - 1):
            out.add(run[j:j + 2])
    return out


def _kernel(text: str) -> set[str]:
    return {ch for ch in (text or "") if ch not in _DEDUP_STOP and not ch.isspace()}


_NEG_RE = re.compile(r"[不别没勿甭]")


def _has_negation(text: str) -> bool:
    """带不带否定词。带与不带的两句话，字面再像也不能当同一件事。"""
    return bool(_NEG_RE.search(text or ""))


def similarity(a: str, b: str) -> tuple[float, float, float]:
    """返回 (二元组相似度, 实字覆盖率, 长度比)。"""
    ga, gb = _grams(a), _grams(b)
    ka, kb = _kernel(a), _kernel(b)
    jac = len(ga & gb) / max(1, len(ga | gb))
    cover = len(ka & kb) / max(1, min(len(ka), len(kb)))
    ratio = min(len(ka), len(kb)) / max(1, max(len(ka), len(kb)))
    return jac, cover, ratio


def is_same_thing(a: str, b: str) -> bool:
    """两句话是不是在说同一件事（不要求字面完全一致）。"""
    a, b = (a or "").strip(), (b or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    # 否定词保护：「不喜欢被叫宝」和「不喜欢被叫小栗弥」字面像到 0.8，
    # 一条可能允许、一条禁止，合并了就是把她的话记反。
    if _has_negation(a) != _has_negation(b):
        return False
    # 短句（不到 6 个实字）容易被误判，只认完全一样
    if min(len(_kernel(a)), len(_kernel(b))) < 6:
        return False

    jac, cover, ratio = similarity(a, b)
    ka, kb = _kernel(a), _kernel(b)
    n = max(len(ka), len(kb))

    # 句子越长，公共部分占比越高，一个词之差在词袋里几乎看不出来。
    # 「特别喜欢吃西瓜和香蕉」和「……和苹果」相似度 0.69，凭这个合并就是错的。
    # 所以按长度把门槛往上抬，同时看「差了几个字」。
    diff = len(ka ^ kb)
    jac_gate = DUP_JAC + 0.025 * max(0, n - 8)
    cover_gate = DUP_COVER + 0.010 * max(0, n - 8)
    if diff >= 2:
        # 差两个字以上，基本是换了实体或改了修饰，要求更严
        jac_gate += 0.13
        cover_gate += 0.10

    if jac >= min(jac_gate, 0.95):
        return True
    if cover >= min(cover_gate, 0.97) and ratio >= DUP_RATIO:
        return True
    return False


def _swap_line(body: str, old_line: str, new_line: str) -> Optional[str]:
    """在全文里找到那行换掉，返回新全文；找不到返回 None。"""
    lines = body.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == old_line.strip():
            lines[i] = new_line
            return "\n".join(lines) + "\n"
    return None


class MemoryStore:
    """一份记忆库的读写代理。

    root        记忆库根目录（本地路径或 UNC 路径）。留空 = 记忆就存在插件自己的数据目录里
    replica_dir 本地副本目录（AstrBot 插件数据目录下的 memory/）
    seed_dir    首次启动时用来播种的记忆目录（插件自带的 seed/）
    """

    def __init__(self, root: str, replica_dir: Path, logger=None, seed_dir: Optional[Path] = None):
        self.replica = Path(replica_dir)
        self.replica.mkdir(parents=True, exist_ok=True)
        cleaned = str(root).strip() if root else ""
        self.local_only = not cleaned
        self.root: Optional[Path] = None if self.local_only else Path(cleaned)
        self.logger = logger
        self._mu = threading.RLock()
        self._sig: Optional[tuple] = None
        self._sig_checked_at = 0.0
        self.online = self.local_only
        self.last_error: str = ""
        self.last_fact_action: str = "added"  # 上一次写事实的结果：added / updated / dup
        self.last_replaced_text: Optional[str] = None  # 近似更新时，被换掉的那条原文
        self._seed(seed_dir)

    def _seed(self, seed_dir: Optional[Path]) -> None:
        """第一次跑：把插件自带的记忆拷进副本，让机器人一上线就记得。"""
        if seed_dir is None:
            return
        for name in (FACT_FILE, GROWTH_FILE):
            src = Path(seed_dir) / name
            dst = self._local(name)
            if not src.exists() or (dst.exists() and dst.stat().st_size > 0):
                continue
            try:
                dst.write_bytes(src.read_bytes())
                self._log("info", f"已用 seed 初始化 {name}")
            except OSError as exc:
                self._log("warning", f"播种 {name} 失败：{exc}")

    # ---------------- 基础路径 ----------------

    def _remote(self, name: str) -> Optional[Path]:
        return None if self.root is None else self.root / name

    def _local(self, name: str) -> Path:
        return self.replica / name

    def _log(self, level: str, msg: str) -> None:
        if self.logger is None:
            return
        try:
            getattr(self.logger, level)(f"[kurimi-memory] {msg}")
        except Exception:
            pass

    # ---------------- 同步 ----------------

    def _remote_signature(self) -> Optional[tuple]:
        path = self._remote(FACT_FILE)
        if path is None:
            return None
        try:
            s1 = path.stat()
            g = self._remote(GROWTH_FILE)
            s2 = g.stat() if g and g.exists() else None
            return (s1.st_mtime_ns, s1.st_size, s2.st_mtime_ns if s2 else 0, s2.st_size if s2 else 0)
        except OSError:
            return None

    def pull(self, force: bool = False, min_interval: float = 1.0) -> bool:
        """把远端记忆库拉到本地副本。返回是否发生了变化。"""
        with self._mu:
            if self.local_only:
                self.online = True
                return False
            if time.time() - self._sig_checked_at < min_interval and not force:
                return False
            self._sig_checked_at = time.time()

            sig = self._remote_signature()
            if sig is None:
                self.online = False
                if self.root is not None:
                    self.last_error = f"读不到记忆库：{self.root}"
                    self._log("warning", self.last_error + "，先用本地副本")
                return False

            self.online = True
            if sig == self._sig and self._local(FACT_FILE).exists():
                return False

            changed = False
            for name in (FACT_FILE, GROWTH_FILE, MIRROR_FILE):
                src = self._remote(name)
                if src is None:
                    continue
                try:
                    data = src.read_bytes()
                except OSError:
                    continue
                dst = self._local(name)
                if not dst.exists() or dst.read_bytes() != data:
                    dst.write_bytes(data)
                    changed = True
            self._sig = sig
            return changed

    # ---------------- 读取 ----------------

    def _read_local(self, name: str) -> str:
        p = self._local(name)
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            return ""

    def facts(self, refresh: bool = True) -> list[Entry]:
        if refresh:
            self.pull()
        return parse_facts(self._read_local(FACT_FILE))

    def growth(self, refresh: bool = True) -> list[Entry]:
        if refresh:
            self.pull()
        return parse_growth(self._read_local(GROWTH_FILE))

    # ---------------- 写入 ----------------

    def _append_remote(self, name: str, line: str) -> bool:
        path = self._remote(name)
        if path is None:
            return False
        lock = self._remote(LOCK_FILE)
        acquired = False
        try:
            for _ in range(40):
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    acquired = True
                    break
                except FileExistsError:
                    time.sleep(0.05)
                except OSError as exc:
                    self.last_error = f"加锁失败：{exc}"
                    return False
            if not acquired:
                self.last_error = "记忆库被其它进程锁住，稍后重试"
                return False
            with open(path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
            return True
        except OSError as exc:
            self.last_error = f"写记忆库失败：{exc}"
            self._log("warning", self.last_error)
            return False
        finally:
            if acquired:
                try:
                    os.remove(lock)
                except OSError:
                    pass

    def _append_local(self, name: str, line: str) -> None:
        with open(self._local(name), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")

    def _queue_outbox(self, kind: str, entry: Entry) -> None:
        rec = {"kind": kind, "at": entry.at, "meta": entry.meta, "text": entry.text}
        with open(self.replica / OUTBOX_FILE, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _outbox(self) -> list[dict]:
        p = self.replica / OUTBOX_FILE
        if not p.exists():
            return []
        out = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return out

    def _write_outbox(self, items: list[dict]) -> None:
        p = self.replica / OUTBOX_FILE
        if not items:
            if p.exists():
                p.unlink()
            return
        body = "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n"
        p.write_text(body, encoding="utf-8")

    def flush_outbox(self) -> int:
        """把离线期间攒下的记忆补写到远端。返回成功条数。"""
        with self._mu:
            items = self._outbox()
            if not items:
                return 0
            remaining: list[dict] = []
            written = 0
            for item in items:
                name = GROWTH_FILE if item.get("kind") == "growth" else FACT_FILE
                entry = Entry(
                    item.get("at", now_text()),
                    item.get("meta", ""),
                    item.get("text", ""),
                    item.get("who", ""),
                )
                line = entry.line() if item.get("kind") != "growth" else f"- {entry.at} {entry.text}"
                if self._append_remote(name, line):
                    self._append_local(name, line)
                    written += 1
                else:
                    remaining.append(item)
            self._write_outbox(remaining)
            if written:
                self.rebuild_mirror()
            return written

    def append_fact(
        self, text: str, tag: str = "astrbot", at: Optional[str] = None, who: str = ""
    ) -> Entry:
        text = (text or "").strip()
        if not text:
            raise ValueError("记忆内容为空")
        entry = Entry(at or now_text(), tag, text, (who or "").strip())
        with self._mu:
            self.last_fact_action = "added"
            self.last_replaced_text = None
            kind, old = self._find_duplicate(entry.text, entry.who)
            if kind == "same":
                self._log("info", f"内容重复，跳过写入：{entry.text}")
                self.last_fact_action = "dup"
                return entry
            if kind == "near":
                # 同一件事换个说法：不新开一行，信息更全就把旧的那行升级
                if old is not None and self._is_richer(entry.text, old.text):
                    newer = Entry(old.at, old.meta, entry.text, old.who or entry.who)
                    if self._replace_fact_line(old.line(), newer.line()):
                        self._log("info", f"近似条目，已更新旧记录：{newer.text}")
                        self.last_fact_action = "updated"
                        self.last_replaced_text = old.text
                        self._sig = None
                        self.rebuild_mirror()
                        return newer
                self._log("info", f"近似条目，跳过写入：{entry.text}")
                self.last_fact_action = "dup"
                return old or entry
            if self.local_only:
                self._append_local(FACT_FILE, entry.line())
                self.rebuild_mirror()
                return entry
            if self._append_remote(FACT_FILE, entry.line()):
                self._append_local(FACT_FILE, entry.line())
                self._sig = None
                self.rebuild_mirror()
            else:
                self._append_local(FACT_FILE, entry.line())
                self._queue_outbox("fact", entry)
                self._log("warning", "远端不可用，已存本地副本，等恢复后补写")
            return entry

    def append_growth(self, text: str, at: Optional[str] = None) -> Entry:
        text = (text or "").strip()
        if not text:
            raise ValueError("成长内容为空")
        entry = Entry(at or now_text(), "", text)
        with self._mu:
            line = f"- {entry.at} {entry.text}"
            if self.local_only:
                self._append_local(GROWTH_FILE, line)
                self.rebuild_mirror()
                return entry
            if self._append_remote(GROWTH_FILE, line):
                self._append_local(GROWTH_FILE, line)
                self._sig = None
                self.rebuild_mirror()
            else:
                self._append_local(GROWTH_FILE, line)
                self._queue_outbox("growth", entry)
            return entry

    def clear_forget_archive(self) -> dict:
        """彻底删掉遗忘档案。不可恢复。返回删了多少条、多少个文件。"""
        total = 0
        files = 0
        dirs = []
        if self.root is not None:
            dirs.append(self.root / "存档")
        dirs.append(self.replica / "存档")
        seen = set()
        for d in dirs:
            try:
                key = str(d.resolve()).lower()
            except Exception:
                key = str(d).lower()
            if key in seen:
                continue
            seen.add(key)
            if not d.exists():
                continue
            for p in sorted(d.glob("遗忘_*.md")):
                try:
                    text = p.read_text(encoding="utf-8")
                    total += sum(1 for line in text.splitlines() if line.strip().startswith("- "))
                    p.unlink()
                    files += 1
                except OSError:
                    continue
        return {"facts": total, "files": files}

    def forget(self, texts: list, reason: str = "容量淘汰") -> int:
        """从主库删掉这些记忆，但先写进 存档/遗忘_YYYY-MM.md，可回溯。

        一条可以是纯文本（不分人，谁说的都删），也可以是 (文本, who) 二元组
        （只删这个人的）。返回实际删掉的条数。
        """
        any_drop: set[str] = set()
        pair_drop: set[tuple[str, str]] = set()
        for t in texts:
            if isinstance(t, (tuple, list)):
                text, who = (str(t[0]).strip(), str(t[1]).strip()) if len(t) > 1 else (str(t[0]).strip(), "")
                if text:
                    pair_drop.add((text, who))
            else:
                text = (str(t) or "").strip()
                if text:
                    any_drop.add(text)
        if not any_drop and not pair_drop:
            return 0

        def _match(text: str, who: str) -> bool:
            return text in any_drop or (text, who) in pair_drop

        with self._mu:
            raw = self._read_local(FACT_FILE)
            keep_lines: list[str] = []
            removed: list[Entry] = []
            for line in raw.splitlines():
                m = FACT_RE.match(line.strip())
                if m and _match(m.group(4).strip(), (m.group(3) or "").strip()):
                    removed.append(Entry(m.group(1), m.group(2), m.group(4), (m.group(3) or "").strip()))
                    continue
                keep_lines.append(line)
            if not removed:
                return 0

            # 先落一份遗忘档案，再动主库
            month = datetime.now().strftime("%Y-%m")
            archive = f"# 遗忘 · {reason}\n\n" + "\n".join(e.line() for e in removed) + "\n"
            for base in ((self._remote("存档") if self.root else None), self.replica / "存档"):
                if base is None:
                    continue
                try:
                    base.mkdir(parents=True, exist_ok=True)
                    with open(base / f"遗忘_{month}.md", "a", encoding="utf-8", newline="\n") as fh:
                        fh.write("\n" + archive)
                    break
                except OSError:
                    continue

            body = "\n".join(keep_lines).rstrip() + "\n"
            try:
                if self.local_only:
                    self._local(FACT_FILE).write_text(body, encoding="utf-8")
                else:
                    remote = self._remote(FACT_FILE)
                    assert remote is not None
                    remote.write_text(body, encoding="utf-8")
                    self._local(FACT_FILE).write_text(body, encoding="utf-8")
            except OSError as exc:
                self.last_error = f"写回失败：{exc}"
                return 0

            self._sig = None
            self.rebuild_mirror()
            self._log("info", f"遗忘了 {len(removed)} 条（{reason}）")
            return len(removed)

    def merge(self, new_facts: list[Entry], new_growth: list[Entry]) -> dict:
        """批量并入一批记忆，按内容去重。返回统计。"""
        with self._mu:
            seen_f = {(e.who.strip(), e.text.strip()) for e in parse_facts(self._read_local(FACT_FILE))}
            seen_g = {e.text.strip() for e in parse_growth(self._read_local(GROWTH_FILE))}

            facts, dup_f = [], 0
            for e in new_facts:
                key = ((e.who or "").strip(), e.text.strip())
                if not key[1] or key in seen_f:
                    dup_f += 1
                    continue
                seen_f.add(key)
                facts.append(e)

            growth, dup_g = [], 0
            for e in new_growth:
                key = e.text.strip()
                if not key or key in seen_g:
                    dup_g += 1
                    continue
                seen_g.add(key)
                growth.append(e)

            if facts:
                blob = "\n".join(e.line() for e in facts)
                if self.local_only or self._append_remote(FACT_FILE, blob):
                    self._append_local(FACT_FILE, blob)
                else:
                    for e in facts:
                        self._append_local(FACT_FILE, e.line())
                        self._queue_outbox("fact", e)

            if growth:
                blob = "\n".join(f"- {e.at} {e.text}" for e in growth)
                if self.local_only or self._append_remote(GROWTH_FILE, blob):
                    self._append_local(GROWTH_FILE, blob)
                else:
                    for e in growth:
                        self._append_local(GROWTH_FILE, f"- {e.at} {e.text}")
                        self._queue_outbox("growth", e)

            if facts or growth:
                self._sig = None
                self.rebuild_mirror()

            return {
                "facts_added": len(facts),
                "facts_dup": dup_f,
                "growth_added": len(growth),
                "growth_dup": dup_g,
            }

    def _find_duplicate(self, text: str, who: str = "") -> tuple[str, Optional[Entry]]:
        """写入前查一遍：返回 ("same" / "near" / "", 命中的那条)。

        same = 字面完全一样；near = 说的是同一件事，只是换个说法。
        只在同一个人的记忆里查重：两个人说了一样的话，那是两条，不能互相吞。
        """
        mine = text.strip()
        who = (who or "").strip()
        best: Optional[Entry] = None
        best_jac = 0.0
        for e in parse_facts(self._read_local(FACT_FILE))[-DUP_WINDOW:]:
            if (e.who or "").strip() != who:
                continue
            if e.text.strip() == mine:
                return "same", e
            if not is_same_thing(mine, e.text):
                continue
            jac = similarity(mine, e.text)[0]
            if jac > best_jac:
                best, best_jac = e, jac
        if best is not None:
            return "near", best
        return "", None

    def _is_duplicate(self, text: str, who: str = "") -> bool:
        return self._find_duplicate(text, who)[0] != ""

    @staticmethod
    def _is_richer(new: str, old: str) -> bool:
        """新的说法是不是把旧的完整盖住了，还多说了点。"""
        kn, ko = _kernel(new), _kernel(old)
        return bool(ko) and ko <= kn and len(kn) > len(ko)

    def _replace_fact_line(self, old_line: str, new_line: str) -> bool:
        """把记忆.md 里的某一行整行换掉。远端先写，成了再写本地副本。"""
        if not self.local_only and not self._rewrite_remote(FACT_FILE, old_line, new_line):
            return False
        local = self._local(FACT_FILE)
        try:
            body = local.read_text(encoding="utf-8")
        except OSError:
            body = ""
        new_body = _swap_line(body, old_line, new_line)
        if new_body is None:
            return False
        local.write_text(new_body, encoding="utf-8")
        return True

    def _rewrite_remote(self, name: str, old_line: str, new_line: str) -> bool:
        """远端改一行：加锁 → 读全文 → 换行 → 写回。"""
        path = self._remote(name)
        if path is None:
            return False
        lock = self._remote(LOCK_FILE)
        acquired = False
        try:
            for _ in range(40):
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    acquired = True
                    break
                except FileExistsError:
                    time.sleep(0.05)
                except OSError as exc:
                    self.last_error = f"加锁失败：{exc}"
                    return False
            if not acquired:
                self.last_error = "记忆库被其它进程锁住，稍后重试"
                return False
            try:
                body = path.read_text(encoding="utf-8")
            except OSError as exc:
                self.last_error = f"读记忆库失败：{exc}"
                return False
            new_body = _swap_line(body, old_line, new_line)
            if new_body is None:
                return False
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(new_body)
            return True
        except OSError as exc:
            self.last_error = f"改记忆库失败：{exc}"
            self._log("warning", self.last_error)
            return False
        finally:
            if acquired:
                try:
                    os.remove(lock)
                except OSError:
                    pass

    # ---------------- 镜像 ----------------

    def rebuild_mirror(self) -> None:
        """从两个 Markdown 重建 memory.json，保持和 douyin-lite 写的格式一致。"""
        facts = parse_facts(self._read_local(FACT_FILE))
        growth = parse_growth(self._read_local(GROWTH_FILE))
        folder = str(self.root) if self.root is not None else ""
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        payload = {
            "version": 1,
            "updatedAt": stamp,
            "folder": folder,
            "total": len(facts),
            "growthTotal": len(growth),
            "growth": [{"at": e.at, "meta": "", "text": e.text} for e in growth],
            "facts": [
                {"at": e.at, "meta": e.meta, "text": e.text, "who": e.who} for e in facts
            ],
        }
        body = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        local = self._local(MIRROR_FILE)
        local.write_text(body, encoding="utf-8")
        remote = self._remote(MIRROR_FILE)
        if remote is not None:
            try:
                tmp = remote.with_suffix(".json.tmp")
                tmp.write_text(body, encoding="utf-8")
                os.replace(tmp, remote)
            except OSError:
                try:
                    remote.write_text(body, encoding="utf-8")
                except OSError as exc:
                    self._log("warning", f"镜像同步失败：{exc}")

        self._rebuild_index(facts)

    def _rebuild_index(self, facts: list[Entry]) -> None:
        """副库：每行一条摘要，供快速浏览和人工抽查。"""
        try:
            from .index import build, render_markdown
        except Exception:  # 循环导入兜底
            return
        try:
            body = render_markdown(build(facts), len(facts))
        except Exception as exc:
            self._log("warning", f"生成索引失败：{exc}")
            return
        try:
            self._local(INDEX_FILE).write_text(body, encoding="utf-8")
        except OSError:
            pass
        remote = self._remote(INDEX_FILE)
        if remote is not None:
            try:
                remote.write_text(body, encoding="utf-8")
            except OSError as exc:
                self._log("warning", f"索引同步失败：{exc}")

    # ---------------- 状态 ----------------

    def status(self) -> dict:
        facts = parse_facts(self._read_local(FACT_FILE))
        growth = parse_growth(self._read_local(GROWTH_FILE))
        return {
            "root": str(self.root) if self.root else "",
            "online": self.online,
            "facts": len(facts),
            "growth": len(growth),
            "pending": len(self._outbox()),
            "last_error": self.last_error,
            "latest": facts[-1].text if facts else "",
        }
