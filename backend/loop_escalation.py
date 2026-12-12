"""反復ループの段階エスカレーション（時間軸の検出）。

既存の防御はどちらも「ループの実態」を完全には見ていなかった
（2026-11-23 最終検証ラン、最大無音286秒の復元から）:

- 逐語・反復ガードの block streak は話者別で、放送が1回成功する
  たびにリセットされる。言い換え変種がまばらに通るループでは、
  両話者合算で20件超のブロックが発生しても個別には最大4にしか
  見えなかった。
- LoopGuard（backend/loop_guard.py）は放送された発話だけを見て、
  窓16発話×再演6件を要求する。ブロックされた生成（ループの主活動）
  は見えておらず、最終ラン全体で発火は1回のみだった。
- 回復フローはターン単位（ヒント→話者交代）で完結し、「何分も
  新規発話が出ていない」という時間軸の状態を持つ者がいなかった。

本モジュールは検出だけを担当する純粋な状態機械で、介入は持たない:

- blocks_since_novel: 最終の新規発話以降にブロックされた生成の
  件数（両話者合算。新規発話で 0 に戻る）
- last_novel_speech_at: LoopGuard の類似度で「新規」と判定できる
  放送発話の最終時刻
- loop_pressure: 直近 window_sec のブロック件数（観測用）

発火条件は全段とも「新規発話の途絶（時間軸）×ブロックの蓄積」の
AND とする（2026-11-24 再較正、loopfix-20261124/REPORT.md §9）。
初版（ブロック窓集計の OR 条件）は過去3ランの再生で誤発動62件
だった: 窓内のブロック件数は通常運用でも平均 8.8〜25.5件/10分
あり弁別できない。一方、最終新規発話以降のブロック件数（BSN）は
通常区間の途絶では区間合計でも最大9件、本物のループの途絶区間
では15件と分かれたため、ブロック軸は BSN へ変更した。

介入の段階化（L2=プリフェッチ破棄＋強制話題切替、L3=スレッド
リセット＋導入フレーミング、L4=既存フェイルオーバー機構への
トリガ連動）は Orchestrator 側が本モジュールの発火判定を受けて
行う。設計: improvement-plan2-20261124/REPORT.md §3。

2026-11-24 フォローアップ（故障注入の所見 F-1／F-2 への是正）:

- F-1（評価順序）: 初版は高い段から評価していたため、ブロックが
  バーストで届き BSN が評価間隔内に閾値を飛び越えると、L2 を
  経由せず L3 経路B が先に発火した。評価は「現在の段の次の1段」
  を優先し、同一評価で複数段の条件が初めて同時に満たされても
  最も低い未発火の段から発火させる。例外は従来仕様の維持:
  L2 がクールダウンで発火できない場合に限り経路B の直接 L3
  を許す（回復後の再ループで L2 を使い切っているケース）。
- F-2（圧力軸に反復放送を含める）: 短句（正規化15字以下）の再演は
  反復ガードの段階許可（120秒窓に3回未満は放送可）に収まり、
  周期が約60秒を超えると永遠にブロックされず BSN が 0 のまま
  だった。圧力軸に「同一正規化文の反復集中度」（dup 放送と
  段階許可を文キーで数えた最大反復回数）を追加する。反復ガード
  側の許可判断そのものは変えない（あちらは放送可否、こちらは
  行き詰まり検出の信号で役割が別）。重みではなく集中度で見る
  のは実測に基づく: 過去3ランの通常区間では dup 放送が最大10件
  蓄積しても全て異なる文（定型文プールの循環）で、同一文の反復は
  D>=120 の区間で最大1回だった。一方、短句ループでは同一文が
  約65秒周期で反復される（loopfix-20261124/REPORT.md §9.10）。
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass


@dataclass
class EscalationEvent:
    """エスカレーションの発火イベント（介入は Orchestrator が行う）"""
    level: int              # 2 / 3 / 4
    reason: str             # 発火経路（blocks_and_no_novel /
                            # repeats_and_no_novel /
                            # after_l2 / after_l3）
    blocks_in_window: int   # 発火時点の窓内ブロック数（両話者合算）
    blocks_since_novel: int  # 発火時点の最終新規発話以降のブロック数
    no_novel_sec: float     # 発火時点で新規発話が途絶えている秒数
    repeat_pressure: int = 0  # 発火時点の同一文反復の集中度（F-2）


class LoopEscalationTracker:
    """両話者合算・時間軸のループ検出（介入を持たない判定器）"""

    def __init__(self, *, enabled: bool = True,
                 window_sec: float = 600.0,
                 l2_no_novel_sec: float = 120.0,
                 l2_blocks_since_novel: int = 10,
                 l2_repeat_threshold: int = 2,
                 l3_no_novel_sec: float = 180.0,
                 l3_blocks_since_novel: int = 12,
                 l3_repeat_threshold: int = 3,
                 l3_after_l2_sec: float = 120.0,
                 l4_after_l3_sec: float = 180.0,
                 cooldown_l2_sec: float = 600.0,
                 cooldown_l3_sec: float = 1200.0,
                 cooldown_l4_sec: float = 1800.0) -> None:
        self.enabled = enabled
        self.window_sec = max(1.0, float(window_sec))
        self.l2_no_novel_sec = max(1.0, float(l2_no_novel_sec))
        self.l2_blocks_since_novel = max(1, int(l2_blocks_since_novel))
        self.l2_repeat_threshold = max(1, int(l2_repeat_threshold))
        self.l3_no_novel_sec = max(1.0, float(l3_no_novel_sec))
        self.l3_blocks_since_novel = max(1, int(l3_blocks_since_novel))
        self.l3_repeat_threshold = max(1, int(l3_repeat_threshold))
        self.l3_after_l2_sec = max(1.0, float(l3_after_l2_sec))
        self.l4_after_l3_sec = max(1.0, float(l4_after_l3_sec))
        self._cooldowns = {2: max(0.0, float(cooldown_l2_sec)),
                           3: max(0.0, float(cooldown_l3_sec)),
                           4: max(0.0, float(cooldown_l4_sec))}
        self._blocks: list[float] = []        # 窓内のブロック時刻（観測用）
        self._blocked_total = 0               # 累計ブロック数（観測用）
        # 最終新規発話以降のブロック件数（発火条件のブロック軸）。
        # 窓の prune に影響されないよう専用カウンタで持つ
        self._blocks_since_novel = 0
        # 最終新規発話以降の「同一正規化文の出現回数」（F-2 の圧力軸）。
        # 区間の開始となった新規発話の文を 1 として種付けし、dup 放送と
        # 段階許可のたびに当該文のカウントを進める。反復集中度
        # （repeat_pressure）は最大カウント - 1 ＝最も反復された文の
        # 反復回数。新規発話が出たら数え直す
        self._repeat_counts: Counter = Counter()
        self._repeats_since_novel = 0        # 反復イベントの総数（観測用）
        # 新規発話の基準時刻。セッション開始（session_started）か
        # 最初の新規発話で確定する。それまでは構築時刻を仮の基準に
        # し、開始直後を「無音」と誤認しない
        self._baseline_at = time.time()
        self._last_novel_at: float | None = None
        self._level = 0                       # 現在のエスカレーション段（0/2/3/4）
        self._fired_at: dict[int, float] = {}  # 段ごとの最終発火時刻（クールダウン用）
        self._fires: dict[int, int] = {2: 0, 3: 0, 4: 0}

    # ── 記録 ──────────────────────────────────────────────

    def session_started(self, now: float | None = None) -> None:
        """セッション開始。無音判定の基準をここへ合わせ直す"""
        now = time.time() if now is None else now
        self._baseline_at = now
        self._last_novel_at = None
        self._blocks_since_novel = 0
        self._repeat_counts = Counter()
        self._repeats_since_novel = 0
        self._level = 0

    def note_block(self, now: float | None = None) -> None:
        """ブロックされた生成を1件記録する（両話者合算）"""
        if not self.enabled:
            return
        now = time.time() if now is None else now
        self._blocks.append(now)
        self._blocked_total += 1
        self._blocks_since_novel += 1
        self._prune(now)

    def _count_repeat(self, key: str | None) -> None:
        """反復イベントを1件、文キーで数える（F-2）。

        既に区間内で数えた文の再出現だけを「反復」として総数に
        加える（初出は反復ではない）。text が無い呼び出しは
        匿名キーに寄せる。
        """
        self._repeat_counts[key] += 1
        if self._repeat_counts[key] >= 2:
            self._repeats_since_novel += 1

    @property
    def repeat_pressure(self) -> int:
        """同一文反復の集中度: 最も反復された文の反復回数。

        区間の開始となった新規発話は count=1 で種付けされるため、
        最大カウント - 1 が「その文が何回繰り返されたか」になる。
        異なる文が1回ずつ再演されるだけなら 0 のまま（通常運用の
        定型文循環はここに乗らない）。
        """
        if not self._repeat_counts:
            return 0
        return max(self._repeat_counts.values()) - 1

    def note_repeat_allowed(self, text: str | None,
                            now: float | None = None) -> None:
        """段階許可された反復を記録する（F-2）。

        反復ガードが短句の再演を差し止めず放送へ進めた事実だけを
        数える。許可判断そのもの（放送可否）には干渉しない。
        text は正規化済みの文（呼び出し側の _normalize_speech）。
        """
        if not self.enabled:
            return
        self._count_repeat(text)

    def note_speech(self, is_dup: bool, now: float | None = None, *,
                    text: str | None = None) -> None:
        """放送された発話を記録する。

        is_dup=True（LoopGuard が再演と判定）なら「新規発話」に
        数えない代わりに、反復として文キーで数える（F-2）。新規
        発話が出たらエスカレーションは回復として段を 0 へ戻し、
        ブロック軸（BSN）と反復軸も数え直す（クールダウンの発火
        時刻は保持する）。text は正規化済みの文で、新規発話の
        文は反復軸の種付け（count=1）になる。
        """
        if not self.enabled:
            return
        now = time.time() if now is None else now
        if is_dup:
            self._count_repeat(text)
            return
        self._last_novel_at = now
        self._blocks_since_novel = 0
        self._level = 0
        self._repeat_counts = Counter()
        if text:
            self._repeat_counts[text] = 1
        self._repeats_since_novel = 0

    # ── 判定 ──────────────────────────────────────────────

    def _prune(self, now: float) -> None:
        self._blocks = [t for t in self._blocks
                        if now - t <= self.window_sec]

    def blocks_in_window(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        self._prune(now)
        return len(self._blocks)

    def _novel_ref(self) -> float:
        """新規発話の途絶を測る基準時刻（最終新規発話か開始基準）"""
        return self._last_novel_at if self._last_novel_at is not None \
            else self._baseline_at

    def _cooldown_ok(self, level: int, now: float) -> bool:
        last = self._fired_at.get(level)
        if last is None:
            return True
        return now - last >= self._cooldowns[level]

    def _fire(self, level: int, reason: str, now: float,
              blocks: int, bsn: int, no_novel: float,
              rp: int = 0) -> EscalationEvent:
        self._level = level
        self._fired_at[level] = now
        self._fires[level] = self._fires.get(level, 0) + 1
        return EscalationEvent(level=level, reason=reason,
                               blocks_in_window=blocks,
                               blocks_since_novel=bsn,
                               no_novel_sec=no_novel,
                               repeat_pressure=rp)

    def evaluate(self, now: float | None = None, *,
                 comment_active: bool = False) -> EscalationEvent | None:
        """現在の圧力を見て、発火すべき段があれば1つだけ返す。

        コメント応答中は発火させない（視聴者対応の途中で話題や
        文脈を切らない。判定は idle 経路に限定する）。1回の評価で
        進むのは1段だけとし、評価は「現在の段の次の1段」を優先
        する（F-1 の順序保証）: 同一評価で複数段の条件が初めて
        同時に満たされても、最も低い未発火の段から発火させる。
        全段とも時間軸（新規発話の途絶）を必須条件とする
        （2026-11-24 再較正）: 圧力の蓄積だけでは発火しない。
        圧力軸はブロック（BSN）と同一文反復の集中度（F-2）の
        どちらか一方を満たせばよい。
        """
        if not self.enabled or comment_active:
            return None
        now = time.time() if now is None else now
        self._prune(now)
        blocks = len(self._blocks)
        bsn = self._blocks_since_novel
        rp = self.repeat_pressure
        novel_ref = self._novel_ref()
        no_novel = now - novel_ref

        # L4: L3 の後も回復しない（新規発話が L3 以来なく、追加で
        # l4_after_l3_sec 経過）。バックエンド切替のトリガになる
        if self._level == 3:
            l3_at = self._fired_at.get(3)
            if l3_at is not None and novel_ref <= l3_at \
                    and now - l3_at >= self.l4_after_l3_sec \
                    and self._cooldown_ok(4, now):
                return self._fire(4, "after_l3", now, blocks, bsn,
                                  no_novel, rp)

        # L3 経路B の圧力条件（L2 の条件を包含する: 時間・BSN・
        # 反復集中度の全てで経路B の方が強い）
        path_b = (no_novel >= self.l3_no_novel_sec
                  and (bsn >= self.l3_blocks_since_novel
                       or rp >= self.l3_repeat_threshold))
        path_b_reason = ("blocks_and_no_novel"
                         if bsn >= self.l3_blocks_since_novel
                         else "repeats_and_no_novel")

        if self._level == 2:
            # L3: 「時間＋圧力継続」の AND。
            # 経路A: L2 の後も新規発話なしが l3_after_l2_sec 続く
            # （L2 自体が AND 条件で発火しているため、前提として
            # 圧力蓄積＋途絶は満たされている）。
            # 経路B: 上記の強い圧力条件
            l2_at = self._fired_at.get(2)
            path_a = (l2_at is not None and novel_ref <= l2_at
                      and now - l2_at >= self.l3_after_l2_sec)
            if (path_a or path_b) and self._cooldown_ok(3, now):
                return self._fire(3, "after_l2" if path_a
                                  else path_b_reason,
                                  now, blocks, bsn, no_novel, rp)
            return None

        if self._level < 2:
            # まず L2 を評価する（F-1）。経路B の条件は L2 の条件を
            # 包含するため、L2 が発火可能なら必ずこちらが先に立つ
            l2_pressure_ok = (bsn >= self.l2_blocks_since_novel
                              or rp >= self.l2_repeat_threshold)
            if no_novel >= self.l2_no_novel_sec and l2_pressure_ok \
                    and self._cooldown_ok(2, now):
                reason = ("blocks_and_no_novel"
                          if bsn >= self.l2_blocks_since_novel
                          else "repeats_and_no_novel")
                return self._fire(2, reason, now, blocks, bsn,
                                  no_novel, rp)
            # L2 がクールダウンで発火できない場合に限り、経路B の
            # 直接 L3 を許す（従来仕様の維持: 回復後の再ループで
            # L2 の発火枠を使い切っているケース）
            if path_b and self._cooldown_ok(3, now):
                return self._fire(3, path_b_reason, now, blocks, bsn,
                                  no_novel, rp)
        return None

    # ── 観測 ──────────────────────────────────────────────

    def stats(self, now: float | None = None) -> dict:
        """ダッシュボード/API 用の計測スナップショット"""
        now = time.time() if now is None else now
        self._prune(now)
        return {
            "enabled": self.enabled,
            "level": self._level,
            "loop_pressure": len(self._blocks),
            "blocks_in_window": len(self._blocks),
            "blocks_since_novel": self._blocks_since_novel,
            "repeat_pressure": self.repeat_pressure,
            "repeats_since_novel": self._repeats_since_novel,
            "blocked_total": self._blocked_total,
            "last_novel_speech_at": self._last_novel_at,
            "no_novel_sec": round(now - self._novel_ref(), 1),
            "fires": dict(self._fires),
            "window_sec": self.window_sec,
        }
