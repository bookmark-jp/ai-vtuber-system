"""第5段検証用: エピソード記憶のシード投入（MemoryStore API 経由）。

設計書 improvement-plan2 §6.1(iii) の指定どおり、SQLite 直接 INSERT では
なく MemoryStore の公開 API（add / set_pinned）で投入する。投入先は
エンジン起動後（StreamDigest のセッション開始時刻より後）に実行すれば、
投入分は「今セッションの web エピソード」として圧縮対象に乗る。

グループ構成（created_at 昇順に used → old → recent）:
  pinned : 3件。set_pinned でピン留め（圧縮の母数から除外される）
  used   : 3件。last_used_at を現在時刻にし、protect_sec の保護対象にする
  old    : 24件。通常の古いエピソード（うち最古の need 件が圧縮対象）
  recent : 15件。keep_recent で無条件に残る直近分

created_at は add() が実時刻を打つが、同値・逆転を避けて順序を決定的に
するため、投入後に store の接続で単調増加へ正規化する（投入そのものは
API 経由。正規化は faultsuite の直接 INSERT 版が created_at を
+i*0.001 で付けていたのと同じ決定性のための簿記）。
last_used_at の設定に公開 API は無いため、これも同じ接続で付ける。

使い方:
  py -3.10 tools/stage5_seed_episodes.py --db <memories.db> --tag S5C
  -> {"groups": {"pinned": [ids], "used": [...], "old": [...],
                 "recent": [...]}, "total": N} を標準出力へ
"""
from __future__ import annotations

import argparse
import json
import sys
import time

sys.path.insert(0, r"")

from backend.memory.memory_store import MemoryStore  # noqa: E402

BODIES = {
    "pinned": [
        "検証シード（ピン留め）: 毎週金曜の夜に近所の公園で星を見る約束の話",
        "検証シード（ピン留め）: 青い表紙のノートに旅の計画を書きためている話",
        "検証シード（ピン留め）: 祖母から教わった味噌汁の隠し味についての話",
    ],
    "used": [
        "検証シード（使用直後）: 昨日買った赤いマフラーを巻いて出かけた話",
        "検証シード（使用直後）: 駅前のパン屋で新作のあんパンを見つけた話",
        "検証シード（使用直後）: 窓辺の多肉植物に小さな芽が出てきた話",
    ],
    "old": [
        "検証シード（旧）: 川沿いの桜並木を自転車で走った話",
        "検証シード（旧）: 古いカメラのフィルムを現像に出した話",
        "検証シード（旧）: 図書館で借りた天文の本を読んだ話",
        "検証シード（旧）: 雨上がりの虹を写真に撮った話",
        "検証シード（旧）: 手作りの陶器のマグカップが完成した話",
        "検証シード（旧）: 近所の駄菓子屋で懐かしいお菓子を買った話",
        "検証シード（旧）: 山の上の展望台までハイキングした話",
        "検証シード（旧）: 友人とボードゲームで対戦した話",
        "検証シード（旧）: ベランダでハーブのプランターを始めた話",
        "検証シード（旧）: 夜行列車の切符を予約した話",
        "検証シード（旧）: 蚤の市で古い腕時計を見つけた話",
        "検証シード（旧）: 川で魚釣りをしたら小魚が釣れた話",
        "検証シード（旧）: 焼き芋屋のトラックを追いかけた話",
        "検証シード（旧）: 紙飛行機を遠くまで飛ばす工夫をした話",
        "検証シード（旧）: 押し花のしおりを作った話",
        "検証シード（旧）: 地元の合唱団の発表会を見に行った話",
        "検証シード（旧）: 雪の日に雪だるまを作った話",
        "検証シード（旧）: 古本市で絶版の絵本を手に入れた話",
        "検証シード（旧）: 屋上の菜園でトマトが赤くなった話",
        "検証シード（旧）: 星空観察会で土星の輪を見た話",
        "検証シード（旧）: 海辺で貝殻を拾い集めた話",
        "検証シード（旧）: 風鈴の音色を聴き比べた話",
        "検証シード（旧）: 折り紙で鶴を千羽折る挑戦の話",
        "検証シード（旧）: 朝市で新鮮な野菜を買い込んだ話",
    ],
    "recent": [
        "検証シード（直近）: 今日の朝ごはんに目玉焼きを焼いた話",
        "検証シード（直近）: 玄関の靴を磨いて揃えた話",
        "検証シード（直近）: 新しい水筒をおろした話",
        "検証シード（直近）: 窓ガラスを拭いて景色が明るくなった話",
        "検証シード（直近）: お気に入りの曲を口ずさんだ話",
        "検証シード（直近）: 冷蔵庫のプリンを食べた話",
        "検証シード（直近）: 手帳に今週の予定を書き込んだ話",
        "検証シード（直近）: 散歩中に白い猫と目が合った話",
        "検証シード（直近）: 温かいお茶を淹れて一息ついた話",
        "検証シード（直近）: 部屋の模様替えを少しだけ進めた話",
        "検証シード（直近）: 読みかけの本の続きが気になる話",
        "検証シード（直近）: 明日の天気予報をチェックした話",
        "検証シード（直近）: 小さな花瓶に野花を生けた話",
        "検証シード（直近）: おやつに焼き菓子を用意した話",
        "検証シード（直近）: 肩の凝りをほぐす体操をした話",
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser(description="第5段検証用エピソードシード")
    ap.add_argument("--db", required=True)
    ap.add_argument("--tag", default="S5C")
    args = ap.parse_args()

    store = MemoryStore(args.db)
    groups: dict[str, list[int]] = {}
    order = ["pinned", "used", "old", "recent"]
    for group in order:
        ids = []
        for body in BODIES[group]:
            entry = store.add(f"{body} [{args.tag}-{group}]",
                              source="web", importance=1.0)
            if entry is None:
                print(json.dumps({"error": f"add returned None ({group})"}))
                return 1
            ids.append(int(entry.id))
        groups[group] = ids
    for pid in groups["pinned"]:
        store.set_pinned(pid, True)

    # created_at の単調正規化（used が最古、recent が最新になる順序）と
    # used グループの last_used_at 設定。いずれも store の接続で行う。
    base = time.time()
    conn = store._conn
    seq = 0
    for group in order:
        for eid in groups[group]:
            seq += 1
            conn.execute("UPDATE memories SET created_at = ? WHERE id = ?",
                         (base + seq * 0.01, eid))
    now = time.time()
    for eid in groups["used"]:
        conn.execute("UPDATE memories SET last_used_at = ? WHERE id = ?",
                     (now, eid))
    conn.commit()
    total = store.count()
    print(json.dumps({"groups": groups, "total": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
