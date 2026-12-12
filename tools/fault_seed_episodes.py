"""故障注入スイート用: エピソード記憶のシード投入。

MemoryStore の SQLite へ直接 INSERT する。エンジン起動後（StreamDigest
のセッション開始時刻より後）に実行すれば、投入分は「今セッションの
web/auto エピソード」として圧縮対象の数え方に乗る。エンジン側の接続と
競合しうるため busy_timeout を長めに取り、コミットまでを短く保つ。

使い方:
  py -3.10 tools/fault_seed_episodes.py --db <memories.db> --count 12 --tag B1
  -> {"inserted_ids": [...], "total": N} を標準出力へ（id 昇順 = created_at 昇順）
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description="エピソード記憶のシード投入")
    ap.add_argument("--db", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--tag", default="SEED")
    ap.add_argument("--source", default="web")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db, timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        now = time.time()
        ids: list[int] = []
        for i in range(args.count):
            text = (f"故障注入シード記憶 {args.tag}-{i + 1:02d}: "
                    "検証用のエピソードです（内容に意味はありません）。")
            cur = conn.execute(
                "INSERT INTO memories (text, source, viewer_name, created_at,"
                " last_used_at, use_count, importance, pinned)"
                " VALUES (?, ?, NULL, ?, NULL, 0, 1.0, 0)",
                (text, args.source, now + i * 0.001))
            ids.append(int(cur.lastrowid))
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    finally:
        conn.close()
    print(json.dumps({"inserted_ids": ids, "total": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
