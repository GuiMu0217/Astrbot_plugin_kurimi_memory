"""存量记忆去重合并（一次性整理工具）。

只合并「一条能盖住另一条」的情况：
  同一说话人（who）+ is_same_thing(a,b) + b 的实字把 a 盖住 78% 以上
才把 a 合进 b，被合掉的行写进 存档/遗忘-整理.md，不直接丢。

用法：
  python tools/dedupe.py                 # 只看，不改
  python tools/dedupe.py --apply         # 备份后真正写回
  python tools/dedupe.py --dir <路径>     # 指定记忆库目录
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from kurimi.store import FACT_RE, Entry, _kernel, is_same_thing  # noqa: E402

COVER_OK = 0.78          # b 盖住 a 的实字比例下限
DEFAULT_DIR = Path("/persistent/astrbot/data/plugin_data/astrbot_plugin_kurimi_memory/memory")


def cover(src: str, dst: str) -> float:
    """dst 把 src 的实字盖住了多少。"""
    ks, kd = _kernel(src), _kernel(dst)
    if not ks:
        return 0.0
    return len(ks & kd) / len(ks)


def collect(rows: list[tuple[int, Entry]]) -> list[tuple[int, int]]:
    """返回 [(被删的行号, 保留的行号)]。"""
    taken: dict[int, int] = {}
    for i, (li, a) in enumerate(rows):
        if li in taken:
            continue
        best, best_cover = None, 0.0
        for j, (lj, b) in enumerate(rows):
            if i == j or lj in taken or (a.who or "") != (b.who or ""):
                continue
            if not is_same_thing(a.text, b.text):
                continue
            if len(_kernel(b.text)) < len(_kernel(a.text)):
                continue
            c = cover(a.text, b.text)
            if c >= COVER_OK and c > best_cover:
                best, best_cover = lj, c
        if best is not None:
            taken[li] = best
    return list(taken.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--show", type=int, default=40)
    args = ap.parse_args()

    folder = Path(args.dir)
    fact_file = folder / "记忆.md"
    if not fact_file.exists():
        print(f"找不到 {fact_file}")
        return 1
    raw = fact_file.read_text(encoding="utf-8")

    rows: list[tuple[int, Entry]] = []
    for no, line in enumerate(raw.splitlines()):
        m = FACT_RE.match(line.strip())
        if m:
            rows.append((no, Entry(m.group(1), m.group(2), m.group(4), (m.group(3) or "").strip())))

    pairs = collect(rows)
    drop = {li: keep for li, keep in pairs}
    print(f"总条数 {len(rows)}，可合并 {len(drop)} 条，整理后 {len(rows) - len(drop)} 条\n")

    by_no = {no: e for no, e in rows}
    for k, (li, keep) in enumerate(sorted(drop.items())[: args.show], 1):
        a, b = by_no[li], by_no[keep]
        print(f"{k}. 合掉：{a.text}\n   保留：{b.text}  （盖住 {cover(a.text, b.text):.0%}）")
    if len(drop) > args.show:
        print(f"...还有 {len(drop) - args.show} 条")

    if not args.apply:
        print("\n只是预览，没动文件。确认后加 --apply")
        return 0
    if not drop:
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = folder / "存档" / f"整理前备份-{stamp}"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("记忆.md", "成长.md", "memory.json", "索引.md"):
        src = folder / name
        if src.exists():
            shutil.copy2(src, backup / name)

    keep_lines, removed = [], []
    for no, line in enumerate(raw.splitlines()):
        if no in drop:
            removed.append(by_no[no])
            continue
        keep_lines.append(line)
    body = "\n".join(keep_lines) + "\n"
    tmp = fact_file.with_suffix(".md.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, fact_file)

    archive_dir = folder / "存档"
    archive_dir.mkdir(exist_ok=True)
    archive = archive_dir / "遗忘-整理.md"
    head = "" if archive.exists() else "# 遗忘 · 去重整理\n\n"
    with archive.open("a", encoding="utf-8") as f:
        f.write(f"\n## {datetime.now():%Y-%m-%d %H:%M} 合并 {len(removed)} 条\n\n")
        f.write(head)
        f.write("\n".join(e.line() for e in removed) + "\n")

    # 重建 memory.json 镜像
    mirror = folder / "memory.json"
    old_folder = ""
    if mirror.exists():
        try:
            old_folder = json.loads(mirror.read_text(encoding="utf-8")).get("folder", "")
        except Exception:
            old_folder = ""
    from kurimi.store import parse_facts, parse_growth
    facts = parse_facts(body)
    growth = parse_growth((folder / "成长.md").read_text(encoding="utf-8") if (folder / "成长.md").exists() else "")
    payload = {
        "version": 1,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "folder": old_folder,
        "total": len(facts),
        "growthTotal": len(growth),
        "growth": [{"at": e.at, "meta": "", "text": e.text} for e in growth],
        "facts": [{"at": e.at, "meta": e.meta, "text": e.text, "who": e.who} for e in facts],
    }
    mirror.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n已写回。备份在 {backup}")
    print(f"被合掉的 {len(removed)} 条记在 {archive}")
    print("记得重载 kurimi_memory 插件，让它重新读一遍文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
