"""第3段（loopfix、2026-11-24）: 反復ループの段階エスカレーションの回帰テスト。

設計: improvement-plan2-20261124/REPORT.md §3
- 検出は「新規発話なしの経過時間（時間軸）×最終新規発話以降の
  ブロック件数」の AND（2026-11-24 再較正。窓集計のブロック数は
  通常運用でも常時高く、単独では弁別できない）。
- L2: 新規発話なし >=120秒 かつ最終新規発話以降のブロック >=10件
  -> 全プリフェッチ破棄＋強制話題切替＋ループ断ちヒント。
- L3: L2 の後も新規発話なし >=120秒、または新規発話なし >=180秒
  かつ最終新規発話以降のブロック >=12件（経路B）
  -> スレッドリセット＋新規話題の導入フレーミング。
- L4: L3 の後も >=180秒回復しない -> 既存フェイルオーバー機構への
  トリガ連動のみ（primary 側はフェイルオーバー、fallback 側は
  強制プローブ）。
- コメント応答中は L2 以降を発火させない。
- F-1（評価順序）: 同一評価で複数段の条件が初めて同時に満たされ
  ても、最も低い未発火の段から発火させる（L2 クールダウン中の
  経路B 直接 L3 は従来仕様として維持）。
- F-2（反復圧力軸）: 同一正規化文の反復集中度（dup 放送＋段階
  許可を文キーで計上）が L2 で >=2、L3 経路B で >=3 でも圧力
  条件を満たす。異なる文の再演が1回ずつでは集中度は上がらない。
"""
from __future__ import annotations

import time

import pytest

from helpers import RAW, StubLLM, StubTTS, make_orchestrator
from backend.config import AppConfig
from backend.llm.base import LLMBackend, LLMResponse
from backend.loop_escalation import LoopEscalationTracker

T = 1_000_000.0   # 偽時計の起点


def make_tracker(**kw) -> LoopEscalationTracker:
    tr = LoopEscalationTracker(**kw)
    tr.session_started(T)
    return tr


def blocks(tr: LoopEscalationTracker, n: int, at: float) -> None:
    for _ in range(n):
        tr.note_block(at)


# ── 判定器（純粋ロジック） ────────────────────────────────

def test_l2_blocks_alone_never_fires():
    """ブロックの蓄積だけでは発火しない（時間軸が必須）"""
    tr = make_tracker()
    blocks(tr, 20, T + 10)
    # 新規発話が流れ続けていれば、ブロックが多くても発火しない
    tr.note_speech(False, T + 30)
    blocks(tr, 20, T + 40)
    assert tr.evaluate(T + 60) is None
    assert tr.stats(T + 60)["blocks_since_novel"] == 20


def test_l2_time_alone_never_fires():
    """新規発話の途絶だけでは発火しない（ブロック軸が必須）"""
    tr = make_tracker()
    assert tr.evaluate(T + 300) is None
    blocks(tr, 9, T + 310)                  # 軸の片方だけでは届かない
    assert tr.evaluate(T + 310) is None


def test_l2_fires_on_blocks_and_no_novel():
    """時間軸（途絶 >=120秒）とブロック軸（BSN >=10）の AND で L2"""
    tr = make_tracker()
    blocks(tr, 9, T + 60)
    assert tr.evaluate(T + 121) is None     # BSN 9 では届かない
    blocks(tr, 1, T + 70)
    ev = tr.evaluate(T + 121)
    assert ev is not None and ev.level == 2
    assert ev.reason == "blocks_and_no_novel"
    assert ev.blocks_since_novel == 10


def test_window_prunes_old_blocks():
    tr = make_tracker()
    blocks(tr, 5, T + 10)
    tr.note_speech(False, T + 600)          # 新規発話で途絶を解消
    blocks(tr, 1, T + 611)                  # 最初の5件は窓(600秒)から外れる
    assert tr.blocks_in_window(T + 611) == 1
    assert tr.evaluate(T + 611) is None     # 途絶も 11秒しかない


def test_dup_speech_does_not_count_as_novel():
    tr = make_tracker()
    tr.note_speech(False, T + 10)           # 新規発話
    tr.note_speech(True, T + 100)           # 再演は新規に数えない
    # 再演では時計が戻らない（途絶は T+10 から測って 121秒）
    assert tr.stats(T + 131)["no_novel_sec"] == 121.0
    assert tr.evaluate(T + 131) is None     # 時間軸だけでは発火しない
    blocks(tr, 10, T + 140)
    ev = tr.evaluate(T + 140)               # ブロック軸も揃って L2
    assert ev is not None and ev.level == 2
    assert ev.reason == "blocks_and_no_novel"


def test_novel_speech_recovers_and_cooldown_blocks_refire():
    tr = make_tracker()
    blocks(tr, 10, T + 10)
    assert tr.evaluate(T + 130).level == 2  # 途絶 130秒・BSN 10 で L2
    tr.note_speech(False, T + 140)          # 回復: 段は 0 へ、BSN も 0 へ
    assert tr.stats(T + 140)["level"] == 0
    assert tr.stats(T + 140)["blocks_since_novel"] == 0
    blocks(tr, 10, T + 150)
    # AND 条件は再び満たすが、L2 クールダウン（600秒）で再発火しない
    assert tr.evaluate(T + 270) is None
    ev = tr.evaluate(T + 731)               # クールダウン明けに再発火
    assert ev is not None and ev.level == 2


def test_l3_after_l2_path():
    tr = make_tracker()
    blocks(tr, 10, T + 10)
    assert tr.evaluate(T + 130).level == 2
    assert tr.evaluate(T + 249) is None     # L2 から 119秒では届かない
    ev = tr.evaluate(T + 250)               # L2 から 120秒継続で L3
    assert ev is not None and ev.level == 3 and ev.reason == "after_l2"


def test_l3_blocks_path_requires_no_novel_and():
    """L3 経路B は途絶 >=180秒 と BSN >=12 の AND（段階を踏む）"""
    tr = make_tracker()
    tr.note_speech(False, T)
    blocks(tr, 12, T + 10)
    assert tr.evaluate(T + 60) is None      # 途絶 60秒: どの段にも届かない
    ev = tr.evaluate(T + 150)               # 途絶 150秒: まず L2
    assert ev is not None and ev.level == 2
    assert tr.evaluate(T + 179) is None     # 経路B の時間軸に届かない
    ev = tr.evaluate(T + 181)               # 途絶 181秒・BSN 12: 経路B で L3
    assert ev is not None and ev.level == 3
    assert ev.reason == "blocks_and_no_novel"


def test_l3_direct_fire_while_l2_on_cooldown():
    """L2 がクールダウン中でも、L3 経路B の AND が立てば直接 L3 へ進む"""
    tr = make_tracker()
    blocks(tr, 10, T + 10)
    assert tr.evaluate(T + 130).level == 2
    tr.note_speech(False, T + 140)          # 回復
    blocks(tr, 12, T + 150)
    ev = tr.evaluate(T + 320)               # 途絶 180秒・BSN 12 で L3
    assert ev is not None and ev.level == 3
    assert ev.reason == "blocks_and_no_novel"


def test_l4_after_l3_and_terminal_until_recovery():
    tr = make_tracker()
    blocks(tr, 10, T + 10)
    assert tr.evaluate(T + 130).level == 2
    assert tr.evaluate(T + 250).level == 3
    assert tr.evaluate(T + 429) is None     # L3 から 179秒では届かない
    ev = tr.evaluate(T + 430)               # L3 から 180秒で L4
    assert ev is not None and ev.level == 4 and ev.reason == "after_l3"
    assert tr.evaluate(T + 700) is None     # L4 は終段（回復まで進まない）
    tr.note_speech(False, T + 701)          # 新規発話で回復
    assert tr.stats(T + 701)["level"] == 0


def test_comment_active_suppresses_firing():
    tr = make_tracker()
    blocks(tr, 10, T + 10)
    assert tr.evaluate(T + 130, comment_active=True) is None
    assert tr.evaluate(T + 130) is not None


def test_stats_shape():
    tr = make_tracker()
    blocks(tr, 3, T + 5)
    st = tr.stats(T + 5)
    assert st["loop_pressure"] == 3
    assert st["blocks_since_novel"] == 3
    assert st["blocked_total"] == 3
    assert st["repeat_pressure"] == 0
    assert st["repeats_since_novel"] == 0
    assert st["level"] == 0
    assert st["fires"] == {2: 0, 3: 0, 4: 0}
    assert st["last_novel_speech_at"] is None


# ── F-1: 評価順序（段階を飛ばさない） ─────────────────────

def test_burst_does_not_skip_l2():
    """BSN が評価間隔内に 9->12 へ跳んでも、まず L2 が発火する"""
    tr = make_tracker()
    tr.note_speech(False, T, text="最初の発話")
    blocks(tr, 9, T + 10)
    assert tr.evaluate(T + 150) is None     # BSN 9 ではどの段にも届かない
    blocks(tr, 3, T + 190)                  # バーストで BSN 12 に跳ぶ
    ev = tr.evaluate(T + 195)               # 経路B の条件も同時に成立
    assert ev is not None and ev.level == 2  # L3 ではなく L2 が先
    assert ev.reason == "blocks_and_no_novel"
    ev = tr.evaluate(T + 205)               # 次の評価で L3（経路B）
    assert ev is not None and ev.level == 3
    assert ev.reason == "blocks_and_no_novel"


def test_burst_via_repeats_does_not_skip_l2():
    """反復軸でもバースト時に段階を飛ばさない"""
    tr = make_tracker()
    unit = "今日も元気にいくよ"
    tr.note_speech(False, T, text=unit)
    # 評価を挟まずに反復を一気に積む（RP は一挙に 4 へ）
    for i in range(4):
        tr.note_repeat_allowed(unit, T + 60 + i)
        tr.note_speech(True, T + 65 + i, text=unit)
    ev = tr.evaluate(T + 200)               # L3 経路B の条件も成立
    assert ev is not None and ev.level == 2
    assert ev.reason == "repeats_and_no_novel"
    ev = tr.evaluate(T + 210)
    assert ev is not None and ev.level == 3
    assert ev.reason == "repeats_and_no_novel"


# ── F-2: 反復圧力軸（同一文の集中度） ─────────────────────

def test_l2_fires_on_repeat_pressure_without_blocks():
    """ブロック 0件でも、同一文の反復集中で L2 が発火する（短句ループ）"""
    tr = make_tracker()
    unit = "今日も元気にいくよ"
    tr.note_speech(False, T, text=unit)             # 種付け（初出は新規）
    tr.note_repeat_allowed(unit, T + 60)            # 段階許可（count 2）
    tr.note_speech(True, T + 65, text=unit)         # dup 放送（count 3）
    st = tr.stats(T + 65)
    assert st["repeat_pressure"] == 2
    assert st["blocks_since_novel"] == 0
    assert tr.evaluate(T + 119) is None             # 時間軸がまだ届かない
    ev = tr.evaluate(T + 121)
    assert ev is not None and ev.level == 2
    assert ev.reason == "repeats_and_no_novel"
    assert ev.repeat_pressure == 2
    assert ev.blocks_since_novel == 0


def test_single_repeat_below_threshold_never_fires():
    """同一文の反復が1回だけでは、時間が経っても発火しない"""
    tr = make_tracker()
    unit = "今日も元気にいくよ"
    tr.note_speech(False, T, text=unit)
    tr.note_speech(True, T + 60, text=unit)         # RP は 1 止まり
    assert tr.stats(T + 60)["repeat_pressure"] == 1
    assert tr.evaluate(T + 600) is None


def test_varied_dups_do_not_raise_repeat_pressure():
    """異なる文の再演が多くても集中度は上がらない（5hランの通常区間）"""
    tr = make_tracker()
    tr.note_speech(False, T, text="最初の発話")
    for i in range(10):
        tr.note_speech(True, T + 30 * (i + 1), text=f"定型文その{i}")
    st = tr.stats(T + 300)
    assert st["repeat_pressure"] == 0
    assert st["repeats_since_novel"] == 0
    assert tr.evaluate(T + 300) is None             # 途絶 300秒でも発火しない


def test_repeat_pressure_resets_on_novel_speech():
    tr = make_tracker()
    unit = "今日も元気にいくよ"
    tr.note_speech(False, T, text=unit)
    tr.note_repeat_allowed(unit, T + 60)
    tr.note_speech(True, T + 65, text=unit)
    assert tr.stats(T + 65)["repeat_pressure"] == 2
    tr.note_speech(False, T + 70, text="新しい話題の発話")   # 回復
    st = tr.stats(T + 70)
    assert st["repeat_pressure"] == 0
    assert st["repeats_since_novel"] == 0
    assert tr.evaluate(T + 400) is None


def test_l3_path_b_via_repeat_pressure():
    """L2（反復軸）の後、経路B でも反復軸で L3 へ進める"""
    tr = make_tracker()
    unit = "今日も元気にいくよ"
    tr.note_speech(False, T, text=unit)
    for i, at in enumerate((60, 65, 124, 129)):
        if i % 2 == 0:
            tr.note_repeat_allowed(unit, T + at)
        else:
            tr.note_speech(True, T + at, text=unit)
    assert tr.stats(T + 129)["repeat_pressure"] == 4
    ev = tr.evaluate(T + 130)                       # まず L2
    assert ev is not None and ev.level == 2
    assert ev.reason == "repeats_and_no_novel"
    assert tr.evaluate(T + 179) is None             # 経路B の時間軸に届かない
    ev = tr.evaluate(T + 181)                       # 途絶 181秒・RP 4 で L3
    assert ev is not None and ev.level == 3
    assert ev.reason == "repeats_and_no_novel"


# ── Orchestrator への配線 ─────────────────────────────────

def test_note_blocked_feeds_tracker():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    orch._note_blocked(agent)
    orch._note_blocked(agent)
    st = orch._loop_escalation.stats()
    assert st["loop_pressure"] == 2
    assert st["blocked_total"] == 2


def test_note_loop_guard_novelty_wiring():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    text = "今日はいい天気ですね。お散歩に行きましょうか。"
    orch._note_loop_guard(text)
    first = orch._loop_escalation.stats()["last_novel_speech_at"]
    assert first is not None
    orch._note_loop_guard(text)             # 同一文の再演は新規に数えない
    assert orch._loop_escalation.stats()["last_novel_speech_at"] == first


def test_config_defaults_and_status_section():
    cfg = AppConfig()
    le = cfg.orchestrator.loop_escalation
    assert le.enabled is True
    assert le.window_sec == 600.0
    assert le.l2_no_novel_sec == 120.0
    assert le.l2_blocks_since_novel == 10
    assert le.l2_repeat_threshold == 2
    assert le.l3_no_novel_sec == 180.0
    assert le.l3_blocks_since_novel == 12
    assert le.l3_repeat_threshold == 3
    assert le.l3_after_l2_sec == 120.0
    assert le.l4_after_l3_sec == 180.0
    assert le.cooldown_l2_sec == 600.0
    assert le.cooldown_l3_sec == 1200.0
    assert le.cooldown_l4_sec == 1800.0
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    snap = orch.status_snapshot()
    assert snap["loop_escalation"]["loop_pressure"] == 0
    assert snap["loop_escalation"]["level"] == 0


def test_repeat_allowed_feeds_tracker_pressure():
    """段階許可（_should_block_repeat の許可分岐）が反復軸に数えられる"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    text = "今日も元気にいくよ！"
    norm = orch._normalize_speech(text)
    orch._recent_speech_norms.append(norm)   # 直近発話に同一文がある状態
    # 許可判断そのものは従来どおり「ブロックしない」
    assert orch._should_block_repeat(text) is False
    assert orch._loop_escalation.stats()["repeat_pressure"] == 0
    assert orch._should_block_repeat(text) is False
    # 同一文の許可が重なると集中度が上がる（種付けなしの初出は数えない）
    assert orch._loop_escalation.stats()["repeat_pressure"] == 1
    assert orch._loop_escalation.stats()["repeats_since_novel"] == 1


def test_note_loop_guard_repeat_text_feeds_pressure():
    """dup 放送は文キーで反復軸に数えられる（_note_loop_guard 配線）"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    text = "今日も元気にいくよ！今日も元気にいくよ！"
    orch._note_loop_guard(text)             # 初出は新規（種付け）
    assert orch._loop_escalation.stats()["repeat_pressure"] == 0
    orch._note_loop_guard(text)             # 同一文の再演は dup
    st = orch._loop_escalation.stats()
    assert st["repeat_pressure"] == 1
    assert st["repeats_since_novel"] == 1


class _Event:
    def __init__(self, level, reason="blocks_and_no_novel"):
        self.level = level
        self.reason = reason
        self.blocks_in_window = 6
        self.blocks_since_novel = 10
        self.repeat_pressure = 0
        self.no_novel_sec = 130.0


@pytest.mark.asyncio
async def test_l2_apply_discards_prefetch_and_sets_switches():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    orch._prefetched = {"mention_id": 0, "response": None}
    await orch._apply_loop_escalation_l2(_Event(2))
    assert orch._prefetched is None
    assert orch._force_switch_pending is True
    assert orch._loop_hint_pending is True


@pytest.mark.asyncio
async def test_l3_apply_sets_intro_framing_and_resets():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    await orch._apply_loop_escalation_l3(_Event(3, "after_l2"))
    assert orch._intro_framing_pending is True
    # 文脈リセットが実際に走った（共有クールダウンの起点が更新された）
    assert orch._last_context_reset_at > 0
    out = orch._consume_intro_framing("SYS")
    assert "新しい話題の導入" in out
    assert orch._intro_framing_pending is False
    assert orch._consume_intro_framing("SYS") == "SYS"   # 消費は1回だけ


@pytest.mark.asyncio
async def test_l4_apply_registers_triggers():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    primary_side = orch.agents[0]
    if primary_side.llm_fallback is None:
        primary_side.llm_fallback = StubLLM(RAW)
    primary_side._on_fallback = False
    await orch._apply_loop_escalation_l4(_Event(4, "after_l3"))
    assert primary_side.key in orch._loop_failover_requested

    orch2, hub2 = make_orchestrator(StubLLM(RAW), StubTTS())
    fallback_side = orch2.agents[0]
    fallback_side._on_fallback = True
    await orch2._apply_loop_escalation_l4(_Event(4, "after_l3"))
    assert fallback_side.key in orch2._failback_force_probe_requested


# ── L4 の連動先（既存フェイルオーバー機構） ───────────────

def test_failover_force_semantics():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary, fallback = StubLLM(RAW), StubLLM(RAW)
    agent.llm, agent.llm_fallback = primary, fallback
    agent._on_fallback = False
    # 健全な primary は通常経路では切り替わらない
    assert agent.failover_llm() is False
    assert agent.llm is primary
    # force（サーキットブレーカ）では退避する
    assert agent.failover_llm(force=True) is True
    assert agent.on_fallback is True
    assert agent.llm is fallback


@pytest.mark.asyncio
async def test_health_cycle_executes_loop_failover():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary, fallback = StubLLM(RAW), StubLLM(RAW)
    agent.llm, agent.llm_fallback = primary, fallback
    agent._on_fallback = False
    orch._loop_failover_requested.add(agent.key)
    await orch._health_check_cycle()
    assert agent.on_fallback is True
    assert agent.llm is fallback
    assert agent.key not in orch._loop_failover_requested
    assert orch._failback_since.get(agent.key) is not None


class FakeDeadPrimary(LLMBackend):
    """落ちた primary 役（probe は回復を返す）"""

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="", skip=True)

    async def probe(self):
        return True

    @property
    def name(self):
        return "fake-primary"

    @property
    def is_healthy(self):
        return False


@pytest.mark.asyncio
async def test_health_cycle_loop_forced_probe():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    dead, current = FakeDeadPrimary(), StubLLM(RAW)
    agent.llm, agent.llm_fallback = dead, current
    assert agent.failover_llm() is True     # fallback へ退避した状態にする
    assert agent.on_fallback is True

    calls = []

    async def fake_probe(a):
        calls.append(a.key)
        return True

    orch._probe_primary = fake_probe
    orch._is_speaking = True                # 谷間なし（強制経路を通す）
    orch._failback_force_probe_requested.add(agent.key)
    await orch._health_check_cycle()
    assert calls == [agent.key]
    # 要求はプローブ実行で消費され、成功は1回分として数えられる
    assert agent.key not in orch._failback_force_probe_requested
    assert orch._failback_probe_success.get(agent.key) == 1
