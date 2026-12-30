"""在电脑上生成一段「导入记忆」文本，直接贴进 QQ 发 /导入记忆 就能推给机器人。

用法：
    python tools/make_import.py --dir <记忆库目录>  # 输出到 导入记忆.txt
    python tools/make_import.py --dir <记忆库目录>  # 指定记忆库
    python tools/make_import.py --only-new      # 只导最近 7 天的（增量推）
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kurimi import importer  # noqa: E402
from kurimi.store import parse_facts, parse_growth  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="记忆库目录（必填，例如插件数据目录或共享目录）")
    ap.add_argument("--out", default="导入记忆.txt", help="输出文件")
    ap.add_argument("--only-new", action="store_true", help="只导最近 7 天")
    args = ap.parse_args()

    if not args.dir:
        ap.error("请用 --dir 指定记忆库目录")
    root = Path(args.dir)
    fact_file = root / "记忆.md"
    growth_file = root / "成长.md"
    if not fact_file.exists():
        print(f"[x] 找不到 {fact_file}")
        return 1

    facts = parse_facts(fact_file.read_text(encoding="utf-8"))
    growth = parse_growth(growth_file.read_text(encoding="utf-8")) if growth_file.exists() else []

    if args.only_new:
        since = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M")
        facts = [e for e in facts if e.at >= since]
        growth = [e for e in growth if e.at >= since]

    text = importer.build_export(facts, growth)
    chunks = importer.chunk_text(text, 1200)
    out = Path(args.out)
    out.write_text(text, encoding="utf-8")

    print(f"记忆：事实 {len(facts)} 条，成长 {len(growth)} 条")
    print(f"字符：{len(text)}，分 {len(chunks)} 段发送")
    print(f"已写到：{out.resolve()}")
    print()
    print("用法：把文件内容复制到 QQ，和命令一起发（第一行就是命令）：")
    print("    /导入记忆")
    print("    <粘贴内容>")
    if len(chunks) > 1:
        print(f"提示：内容超过一条消息上限，分成 {len(chunks)} 次发，每次都以 /导入记忆 开头。")
        for i, chunk in enumerate(chunks, 1):
            print(f"  ---- 第 {i}/{len(chunks)} 段，{len(chunk)} 字符 ----")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
