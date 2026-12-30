"""记忆强度模型：让记忆像人脑一样，会淡、会亮、会被联想带出来。

三层设计：
- 原文（记忆.md）：不变，人看得懂。
- 状态（记忆状态.json）：每条记忆的强度、情绪、访问次数、层级。
- 行为：检索命中 → 强度回升；长时间不碰 → 按艾宾浩斯曲线衰减；
        命中一条 → 沿关联扩散，把邻居也带亮。

不改 Markdown 格式，douyin-lite 那些老工具照常能读。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .store import Entry

STATE_FILE = "记忆状态.json"

# 情绪词表：越靠前权重越高
HOT_WORDS = {
    "哭": 1.0, "崩溃": 1.0, "怕": 0.9, "害怕": 0.9, "舍不得": 1.0, "别走": 1.0,
    "生气": 0.8, "吵架": 0.8, "分手": 1.0, "离开": 0.8, "对不起": 0.8,
    "难过": 0.8, "委屈": 0.8, "心疼": 0.9, "想你": 0.8, "喜欢": 0.7,
    "唯一": 0.9, "答应": 0.7, "约定": 0.7, "第一次": 0.8, "担心": 0.7,
    "开心": 0.7, "高兴": 0.7, "感动": 0.8, "抱歉": 0.7, "谢谢": 0.5,
    "告别": 0.9, "再见": 0.6, "病了": 0.7, "生病": 0.7, "死": 0.9,
}

# 层级的基础稳定度（天）：数值越大，忘得越慢。
# 这几个数是按「掉层节奏」反解出来的，不是拍的：
#   L1 边缘（hits=5）→ 45 天掉 L2；L2 零命中 → 50 天掉 L3。
# 掉层阈值 0.12 对应 ln(1/0.12)≈2.12 倍 stability。
BASE_STABILITY = {"L0": 3650.0, "L1": 13.1, "L2": 23.6, "L3": 6.0}

# 命中次数的加成系数。原来是 0.55，太猛——叫一次就几乎不掉，
# 现在 0.124：命中有用，但边际收益递减，不会被叫一次就锁死。
HITS_BOOST = 0.124

# 稳定度上限（天）：最顽固的 L1/L2 也只能撑 2.12×42≈90 天。
# L0 绝对豁免——身份锚要是也有上限，她迟早会忘了自己是谁。
STABILITY_CAP = 42.0

# 新鲜度衰减：30 天没被想起，活跃度剩 37%
FRESH_TAU = 30.0

# 进 L1 的门槛：被想起这么多次，才算「长期底色」
L1_HITS_GATE = 5

# 沉底线：强度低于这个值就往下沉一层
DEMOTE_THRESHOLD = 0.12

# 常规位（每轮都在提示词里的那几条）
BENCH_SIZE = 6            # 座位数
BENCH_ROTATE_HOURS = 24   # 多久换一条
BENCH_COOLDOWN_DAYS = 6   # 换下去之后多久才能再被选
BENCH_PER_BUCKET = 2      # 同一个概念桶最多占几个座

# 一出现就该钉住的词（日期类重要事件，一年只提一次也不能丢）
PIN_WORDS = ("生日", "纪念日", "周年", "每年", "忌日", "结婚", "第一次见", "约定日")

# 概念桶：同一个概念换个说法写好几遍，光靠字面相似度去不掉，用词表兜一层。
# 一组里任意一个词命中就归同一个桶，比如「小栗弥」和「称呼」算一件事。
CONCEPT_GROUPS = (
    ("唯一", ("唯一",)),
    ("称呼", ("称呼", "小栗弥", "宝")),
    ("白名单", ("白名单",)),
    ("姐姐", ("姐姐",)),
    ("主动", ("主动",)),
    ("睡眠", ("催", "睡")),
    ("待办", ("待办", "提醒")),
    ("漏消息", ("漏",)),
    ("模型", ("模型", "flash", "deepseek", "400")),
    ("日志", ("日志",)),
    ("表情", ("表情",)),
    ("人格卡", ("人格卡",)),
    ("边界", ("边界",)),
    ("记住", ("记住",)),
)


def key_of(text: str, who: str = "") -> str:
    """状态键：人和内容一起算，两个不同的人说了同一句话，是两条。"""
    raw = f"{(who or '').strip()}|{text.strip()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def estimate_emotion(text: str, tag: str = "") -> float:
    """不调模型，用词表和标点估一个 0—1 的情绪强度。"""
    score = 0.0
    for w, weight in HOT_WORDS.items():
        if w in text:
            score += weight * 0.45
    score += 0.10 * text.count("！")
    score += 0.06 * text.count("……")
    score += 0.05 * text.count("？")
    if any(k in tag for k in ("经历", "故障", "共同经历", "成长")):
        score += 0.15
    if len(text) > 80:
        score += 0.1
    return round(min(1.0, score), 2)


def classify_layer(text: str, tag: str, emotion: float) -> str:
    if "核心" in tag:
        return "L0"
    if any(k in text for k in ("唯一", "永远", "不许", "记住我", "别忘了")) or "称呼" in tag:
        return "L1"
    if emotion >= 0.55 or any(k in tag for k in ("约定", "边界")):
        return "L1"
    return "L2"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def at_to_iso(at: str) -> Optional[str]:
    """把记忆里的本地时间（2026-10-21 22:04）转成 UTC ISO，作为衰减起点。"""
    try:
        dt = datetime.strptime(at.strip(), "%Y-%m-%d %H:%M")
    except Exception:
        return None
    dt = dt.replace(tzinfo=timezone.utc) - timedelta(hours=8)  # 机器在东八区
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def days_since(iso: str) -> float:
    try:
        t = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return 999.0
    return max(0.0, (datetime.now(timezone.utc) - t).total_seconds() / 86400)


class MemoryState:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: dict[str, dict] = {}
        self.load()

    # ---------- 存取 ----------

    def load(self) -> None:
        self.items: dict[str, dict] = {}
        self.bench: list[dict] = []
        self.bench_cooldown: dict[str, str] = {}
        self.bench_last: str = ""
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.items = data.get("items", {})
                self.bench = data.get("bench", []) or []
                self.bench_cooldown = data.get("bench_cooldown", {}) or {}
                self.bench_last = data.get("bench_last", "") or ""
            except Exception:
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "items": self.items,
                    "bench": self.bench,
                    "bench_cooldown": self.bench_cooldown,
                    "bench_last": self.bench_last,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )

    # ---------- 建档 ----------

    def _migrate_legacy_keys(self, facts: Sequence[Entry]) -> int:
        """把老版本的状态键迁到带说话人的新键上。

        老版本 key_of(text) 只算正文，新版本算了「人|正文」。不迁移的话，
        老状态的 hits、层级、last 全都对不上号，等于所有记忆重新投胎一遍。
        """
        moved = 0
        for e in facts:
            new_k = key_of(e.text, getattr(e, "who", ""))
            if new_k in self.items:
                continue
            old_k = hashlib.sha1(e.text.strip().encode("utf-8")).hexdigest()[:12]
            if old_k in self.items:
                self.items[new_k] = self.items.pop(old_k)
                moved += 1
        return moved

    def ensure(self, facts: Sequence[Entry]) -> int:
        """给新出现的记忆建档。返回新建数量。"""
        self._migrate_legacy_keys(facts)
        added = 0
        for e in facts:
            k = key_of(e.text, getattr(e, "who", ""))
            if k in self.items:
                self.items[k]["at"] = e.at
                self.items[k]["meta"] = e.meta
                continue
            emo = estimate_emotion(e.text, e.meta)
            layer = classify_layer(e.text, e.meta, emo)
            born = at_to_iso(e.at) or now_iso()
            self.items[k] = {
                "at": e.at,
                "meta": e.meta,
                "emotion": emo,
                "layer": layer,
                "hits": 0,
                "created": born,
                "last": born,
                "text": e.text,
            }
            added += 1
        return added

    # ---------- 强度 ----------

    def stability(self, item: dict) -> float:
        layer = item.get("layer", "L2")
        base = BASE_STABILITY.get(layer, 9.0)
        s = base * (1 + HITS_BOOST * item.get("hits", 0)) * (1 + float(item.get("emotion", 0)))
        if layer != "L0":
            s = min(s, STABILITY_CAP)
        return s

    def strength(self, item: dict) -> float:
        """当前可回忆度：艾宾浩斯式的指数衰减。"""
        if item.get("layer") == "L0":
            return 1.0
        d = days_since(item.get("last", "2000-01-01T00:00:00Z"))
        s = self.stability(item)
        r = math.exp(-d / max(s, 0.5))
        # 情绪会给一个底，不至于彻底消失
        return round(max(0.02, min(1.0, r)), 3)

    def weight(self, item: dict) -> float:
        """竞争常规位用的活跃度：历史热度 × 现在还新不新鲜。

        hits 只增不减，所以光比 hits 新记忆永远追不上；乘上新鲜度之后，
        三年没人理的功臣会输给刚被想起三次的新事——这才是想要的。
        钉住的记忆不衰减，它们的重要跟频率无关。
        """
        hits = float(item.get("hits", 0))
        if item.get("pin"):
            return hits
        fresh = math.exp(-days_since(item.get("last", "2000-01-01T00:00:00Z")) / FRESH_TAU)
        return hits * fresh

    def touch(self, text: str, who: str = "") -> dict | None:
        """被想起来了：访问次数 +1，衰减计时归零。"""
        k = key_of(text, who)
        it = self.items.get(k)
        if not it:
            return None
        it["hits"] = int(it.get("hits", 0)) + 1
        it["last"] = now_iso()
        # 记多了自动升层：常被想起来的，就是重要的
        if it["hits"] >= L1_HITS_GATE and it.get("layer") in ("L2", "L3"):
            it["layer"] = "L1"
        return it

    def demote(self, threshold: float = DEMOTE_THRESHOLD) -> int:
        """长期想不起来的，一层一层往下沉。不跳级——L1 先到 L2，再待够了才到 L3。"""
        n = 0
        for it in self.items.values():
            layer = it.get("layer")
            if layer in ("L0", "L3"):
                continue
            if self.strength(it) < threshold:
                it["layer"] = "L2" if layer == "L1" else "L3"
                n += 1
        return n

    # ---------- 常规位：每轮都摆在她面前的六条 ----------

    def bench_keys(self) -> list[str]:
        return [s.get("key", "") for s in self.bench if s.get("key")]

    def bench_item(self, key: str) -> dict:
        return self.items.get(key, {})

    def _bucket_of(self, item: dict) -> str:
        return _core_bucket(item.get("text", ""), item.get("meta", ""))

    def rotate_bench(self, facts: Sequence[Entry], force: bool = False) -> dict:
        """常规位轮换。没满就补满；满了就每 24 小时换掉入驻最早的一条。

        为什么按入驻时间换而不是按权重换：权重实时在变，按权重选会让
        同一条反复进出，节奏不可预测。排队换人至少保证「每条都有机会」。
        """
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        alive = {key_of(e.text, getattr(e, "who", "")) for e in facts}

        # 记忆被删了，座位跟着撤
        self.bench = [s for s in self.bench if s.get("key") in alive]
        for k in list(self.bench_cooldown.keys()):
            until = self.bench_cooldown[k]
            try:
                expired = datetime.strptime(until, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                ) <= now
            except Exception:
                expired = True
            if k not in alive or expired:
                self.bench_cooldown.pop(k, None)

        seated = {s["key"] for s in self.bench}
        result = {"added": None, "removed": None, "reason": ""}

        def candidates(exclude: set[str]) -> list[tuple[float, str]]:
            counts: dict[str, int] = {}
            for s in self.bench:
                b = self._bucket_of(self.bench_item(s["key"]))
                counts[b] = counts.get(b, 0) + 1
            out = []
            for e in facts:
                k = key_of(e.text, getattr(e, "who", ""))
                if k in exclude or k in seated:
                    continue
                it = self.items.get(k)
                if not it or it.get("layer") != "L1" or it.get("pin"):
                    continue
                if counts.get(self._bucket_of(it), 0) >= BENCH_PER_BUCKET:
                    continue
                out.append((self.weight(it), k))
            out.sort(reverse=True)
            return out

        # 1. 有空位就先补满
        while len(self.bench) < BENCH_SIZE:
            pool = candidates(set(self.bench_cooldown))
            if not pool:
                break
            _w, k = pool[0]
            self.bench.append({"key": k, "since": stamp})
            seated.add(k)
            result["added"] = k
            result["reason"] = "fill"

        if result["reason"]:
            self.bench_last = stamp
            return result

        # 2. 满了就看是不是到点了
        if not force and self.bench_last:
            try:
                gap = now - datetime.strptime(self.bench_last, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                )
            except Exception:
                gap = timedelta(days=99)
            if gap < timedelta(hours=BENCH_ROTATE_HOURS):
                return result

        if len(self.bench) < BENCH_SIZE:
            return result

        # 3. 换掉入驻最早的那条
        oldest = min(self.bench, key=lambda s: s.get("since", ""))
        self.bench = [s for s in self.bench if s["key"] != oldest["key"]]
        seated.discard(oldest["key"])
        until = (now + timedelta(days=BENCH_COOLDOWN_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.bench_cooldown[oldest["key"]] = until
        result["removed"] = oldest["key"]

        pool = candidates(set(self.bench_cooldown))
        if pool:
            _w, k = pool[0]
            self.bench.append({"key": k, "since": stamp})
            result["added"] = k

        self.bench_last = stamp
        result["reason"] = "rotate"
        return result

    # ---------- 查询 ----------

    def summary(self, facts: Sequence[Entry]) -> list[dict]:
        out = []
        for e in facts:
            it = self.items.get(key_of(e.text, getattr(e, "who", "")), {})
            out.append({
                "text": e.text,
                "at": e.at,
                "meta": e.meta,
                "emotion": float(it.get("emotion", 0)),
                "layer": it.get("layer", "L2"),
                "hits": int(it.get("hits", 0)),
                "strength": self.strength(it) if it else 0.6,
            })
        return out

    def hottest(self, facts: Sequence[Entry], limit: int = 8) -> list[Entry]:
        """最亮的那几条：层级高、强度大。"""
        scored = []
        for e in facts:
            it = self.items.get(key_of(e.text, getattr(e, "who", "")), {})
            if not it:
                continue
            scored.append((self.strength(it) * float(it.get("emotion", 0.3) + 0.4), e))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:limit]]

    # ---------- 跨设备：导出 / 导入 / 合并 ----------

    def export_compact(self) -> str:
        """紧凑导出：一行一条，够小，发 QQ 不会太长。"""
        lines = ["# 记忆状态 1"]
        for k, it in self.items.items():
            lines.append(
                f"{k}|{int(it.get('hits', 0))}|{it.get('last', '')}|"
                f"{it.get('layer', 'L2')}|{float(it.get('emotion', 0)):.2f}"
            )
        return "\n".join(lines)

    def import_compact(self, text: str) -> dict:
        """并入另一台设备的状态。hits 取大、last 取新、层级取高、情绪取大。"""
        rank = {"L0": 4, "L1": 3, "L2": 2, "L3": 1}
        added = updated = 0
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 5:
                continue
            k, hits, last, layer, emo = parts[:5]
            k = k.strip()
            if len(k) != 12:
                continue
            try:
                hits_i = int(hits)
                emo_f = float(emo)
            except ValueError:
                continue
            cur = self.items.get(k)
            if cur is None:
                self.items[k] = {
                    "at": "", "meta": "", "emotion": emo_f, "layer": layer,
                    "hits": hits_i, "created": last or now_iso(),
                    "last": last or now_iso(), "text": "",
                }
                added += 1
                continue
            changed = False
            if hits_i > int(cur.get("hits", 0)):
                cur["hits"] = hits_i
                changed = True
            if last and last > cur.get("last", ""):
                cur["last"] = last
                changed = True
            if rank.get(layer, 0) > rank.get(cur.get("layer", "L2"), 0):
                cur["layer"] = layer
                changed = True
            if emo_f > float(cur.get("emotion", 0)):
                cur["emotion"] = emo_f
                changed = True
            if changed:
                updated += 1
        return {"added": added, "updated": updated}

    def merge_from(self, other: "MemoryState") -> dict:
        """直接合并另一份状态对象。"""
        return self.import_compact(other.export_compact())


# ---------------- 组装提示词：分层 + 扩散激活 ----------------

def _short(text: str, limit: int = 30) -> str:
    t = re.sub(r"^\s*\d{4}-\d{2}-\d{2}[：:\s]*", "", text.strip())
    return t if len(t) <= limit else t[: limit - 1] + "…"


def spread_activate(facts: Sequence[Entry], seeds: Iterable[int], limit: int = 3) -> list[int]:
    """顺着联想往外走一步：跟命中条目共享关键词的邻居。"""
    from .index import tokenize

    seed = list(dict.fromkeys(seeds))
    if not seed or limit <= 0:
        return []
    toks = [tokenize(e.text + " " + e.meta) for e in facts]
    out: list[int] = []
    for i in seed:
        if not (0 <= i < len(toks)):
            continue
        scored = []
        for j in range(len(toks)):
            if j == i or j in seed or j in out:
                continue
            w = len(toks[i] & toks[j])
            if w >= 2:
                scored.append((w, j))
        scored.sort(reverse=True)
        for _, j in scored[:2]:
            if j not in out:
                out.append(j)
        if len(out) >= limit:
            break
    return out[:limit]


_SUBJECT_HINTS = ("主人", "栗弥", "姐姐", "白名单", "记住", "约定")

# 同一个概念换个说法写好几遍，光靠字面相似度去不掉，用词表兜一层。
# 一组里任意一个词命中就归同一个桶，比如「小栗弥」和「称呼」算一件事。
_CONCEPT_GROUPS = (
    ("唯一", ("唯一",)),
    ("称呼", ("称呼", "小栗弥", "宝")),
    ("白名单", ("白名单",)),
    ("姐姐", ("姐姐",)),
    ("主动", ("主动",)),
    ("睡眠", ("催", "睡")),
    ("待办", ("待办", "提醒")),
    ("漏消息", ("漏",)),
    ("模型", ("模型", "flash", "deepseek", "400")),
    ("日志", ("日志",)),
    ("表情", ("表情",)),
    ("人格卡", ("人格卡",)),
    ("边界", ("边界",)),
    ("记住", ("记住",)),
)

_STOP_CHARS = set("的了是在和就都也很不没这那你我他她它们有吗呢啊吧呀个")


def _bigrams(text: str) -> set[str]:
    """粗粒度切词：连续的中文/字母/数字串，切成长度 2 的片段。"""
    out: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text or ""):
        if len(run) == 1:
            out.add(run)
            continue
        for j in range(len(run) - 1):
            out.add(run[j:j + 2])
    return out


def _core_bucket(text: str, meta: str) -> str:
    """核心名额的分桶键：先认概念词，认不出再用标签尾段 + 主体词。

    同一桶名额有限，防止一件事（比如「唯一」）换个说法占满整格。
    """
    for name, words in _CONCEPT_GROUPS:
        if any(w in (text or "") for w in words):
            return f"概念|{name}"
    tag = (meta or "").split("·")[-1] or "其他"
    subject = "-"
    for w in _SUBJECT_HINTS:
        if w in (text or ""):
            subject = w
            break
    return f"{tag}|{subject}"


def _kernel(text: str) -> set[str]:
    """去掉虚词和停用字，只留实字的字符集合。用来判断一句话是否被另一句盖住。"""
    return {ch for ch in (text or "") if ch not in _STOP_CHARS and not ch.isspace()}


def _core_score(state: "MemoryState", item: dict) -> float:
    """合成分：强度、被想起的次数、情绪、新鲜度。

    强度在 L1 内部几乎拉不开差距（稳定度太大），所以不能只靠它排。
    """
    hits = min(1.0, float(item.get("hits", 0)) / 3.0)
    emo = min(1.0, float(item.get("emotion", 0)))
    d = days_since(item.get("created") or item.get("last") or "")
    fresh = math.exp(-d / 60.0)
    return 0.40 * state.strength(item) + 0.25 * hits + 0.20 * emo + 0.15 * fresh


def pick_core(
    facts: Sequence[Entry],
    state: "MemoryState",
    exclude: Iterable[int],
    limit: int = 6,
    per_bucket: int = 2,
    dup_threshold: float = 0.5,
) -> list[int]:
    """选长期常驻的那几条：先去重，再按桶配额分名额。"""
    skip = set(exclude)
    scored: list[tuple[float, int, set[str], str]] = []
    for i, e in enumerate(facts):
        if i in skip:
            continue
        it = state.items.get(key_of(e.text, getattr(e, "who", "")))
        if not it or it.get("layer") != "L1":
            continue
        scored.append(
            (_core_score(state, it), i, _bigrams(e.text), _core_bucket(e.text, e.meta))
        )
    scored.sort(reverse=True)
    if limit <= 0:
        return []

    kept: list[int] = []
    kept_grams: list[set[str]] = []
    kept_kernel: list[set[str]] = []
    kept_buckets: list[str] = []
    for _score, i, grams, bucket in scored:
        kern = _kernel(facts[i].text)
        dup = False
        for g, k, b in zip(kept_grams, kept_kernel, kept_buckets):
            jac = len(grams & g) / max(1, len(grams | g))
            cover = len(kern & k) / max(1, min(len(kern), len(k)))
            ratio = min(len(kern), len(k)) / max(1, max(len(kern), len(k)))
            # 同一个概念里再放宽一点，字面对不上也算重复
            if jac >= dup_threshold or (cover >= 0.75 and ratio >= 0.5):
                dup = True
                break
            if b == bucket and cover >= 0.75 and ratio >= 0.5:
                dup = True
                break
        if dup:
            continue  # 同一件事的另一个说法，留分高的那条就够
        kept.append(i)
        kept_grams.append(grams)
        kept_kernel.append(kern)
        kept_buckets.append(bucket)

    # 配额在去重之后才生效：同一桶先各出一个，没填满再放宽
    for cap in (per_bucket, None):
        out: list[int] = []
        seen: dict[str, int] = {}
        concept_cap = per_bucket if cap is None else 1
        for i in kept:
            b = _core_bucket(facts[i].text, facts[i].meta)
            limit_here = concept_cap if b.startswith("概念|") else (10 ** 9 if cap is None else cap)
            if seen.get(b, 0) >= limit_here:
                continue
            seen[b] = seen.get(b, 0) + 1
            out.append(i)
            if len(out) >= limit:
                break
        if len(out) >= limit:
            return out
        if cap is None:
            return out
    return kept[:limit]


def assemble_prompt(
    facts: Sequence[Entry],
    state: "MemoryState",
    query: str,
    hit_indices: Sequence[int],
    max_anchor: int = 6,
    max_core: int = 6,
    max_hits: int = 4,
    max_spread: int = 3,
    max_chars: int = 2600,
    report: dict | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """拼提示词，同时返回「这次被想起的条目」，交给上层 touch。

    report 传一个 dict 进来，会被填上这次选中的各类条目指纹（给星图做动画用）。
    """
    n = len(facts)

    # 锚：L0 单开一格，固定压在最前面。不按强度排序——强度会随天数漂，
    # 排序一变，身份底线在 prompt 里就跟着换位置，那样她每轮看到的「自己」都是浮的。
    # 所以按第一次记下的时间排，顺序锁死，也不跟召回抢名额。
    anchor_scored = []
    for i, e in enumerate(facts):
        it = state.items.get(key_of(e.text, getattr(e, "who", "")))
        if not it or it.get("layer") != "L0":
            continue
        anchor_scored.append((str(it.get("created") or e.at or ""), i))
    anchor_scored.sort()
    anchors = [i for _, i in anchor_scored[:max_anchor]]
    anchor_set = set(anchors)

    hits = [
        i for i in dict.fromkeys(hit_indices)
        if 0 <= i < n and i not in anchor_set
    ][:max_hits]
    spread = [
        i for i in spread_activate(facts, hits, limit=max_spread)
        if i not in anchor_set and i not in hits
    ]

    # 钉住的：日期类的重要事件，不衰减也不轮换，永远摆出来
    pinned = []
    for i, e in enumerate(facts):
        it = state.items.get(key_of(e.text, getattr(e, "who", "")))
        if it and it.get("pin") and i not in anchor_set:
            pinned.append(i)

    # 核心：优先用常规位（那六个座位），有空缺再按权重补
    taken = set(anchor_set) | set(hits) | set(spread) | set(pinned)
    core: list[int] = []
    seat_keys = set(state.bench_keys())
    if seat_keys:
        for i, e in enumerate(facts):
            if i in taken:
                continue
            if key_of(e.text, getattr(e, "who", "")) in seat_keys:
                core.append(i)
    if len(core) < max_core:
        extra = pick_core(
            facts, state, exclude=list(taken) + core, limit=max_core - len(core)
        )
        core.extend(extra)

    blocks = []
    used = 0

    def add(title: str, idxs: Sequence[int], detail: bool):
        nonlocal used
        lines = []
        for i in idxs:
            e = facts[i]
            line = f"- {e.at[:10]} 〔{e.meta}〕 {e.text if detail else _short(e.text)}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        if lines:
            blocks.append(title + "\n" + "\n".join(lines))

    if anchors:
        add("■ 锚·我是谁", anchors, detail=False)
    if pinned:
        add("■ 记着的日子", pinned, detail=False)
    if core:
        add("■ 一直在的记忆", core, detail=False)
    if hits:
        add("■ 此刻被想起来的", hits, detail=True)
    if spread:
        add("■ 顺着这些想起来的", spread, detail=False)

    if not blocks:
        return "", []

    if report is not None:
        def keys(idxs: Sequence[int]) -> list[str]:
            return [key_of(facts[i].text, getattr(facts[i], "who", "")) for i in idxs]

        report["anchors"] = keys(anchors)
        report["pinned"] = keys(pinned)
        report["core"] = keys(core)
        report["hits"] = keys(hits)
        report["spread"] = keys(spread)

    head = (
        "【记忆·仅背景】\n"
        "下面是你记得的事，不是对方刚说的话。别复述，别背诵，别当成新发生的事。"
        "越靠前的记得越牢，靠后的已经开始模糊，用词可以跟着模糊一点。"
    )
    touched = [(facts[i].text, getattr(facts[i], "who", "")) for i in list(hits) + list(spread)]
    return head + "\n\n" + "\n\n".join(blocks) + "\n", touched
