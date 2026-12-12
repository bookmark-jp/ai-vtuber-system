"""fbcircuit（2026-11-28）: フォールバック・サーキットブレーカーと
No speech 経路計測の回帰テスト。

依頼1（サーキットブレーカー）:
  2026-11-27 ランで、モデルをアンロードされた LM Studio への
  フォールバックが 120 秒タイムアウトを繰り返し、failback プローブは
  成功しても「通常成功が1回必要」の条件と生成飽和による飢餓で復帰
  できず、735 秒の無言区間＋ラン終了までの滞留になった。フォール
  バック先自身の連続失敗（生成の skip／空への帰着）を数え、閾値で
  そのバックエンドをクールダウンの間無効化し、主系へ強制復帰させる。
  検証する3点: (a) 閾値でブレーカーが開く（＋主系へ即復帰する）、
  (b) クールダウン中はフォールバックへ行かない、(c) クールダウン後は
  半開プローブ（試行）で回復判定できる。

依頼2（No speech 計測）:
  集約行 `no speech event` に経路フィールド（backend／served／
  on_fallback／num_ctx／prefetch／route 等）が付くことと、
  tools/genlog_report.py が経路別に数えられることを固定する。
"""
from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path

import pytest

from helpers import RAW, StubLLM, StubTTS, make_orchestrator
from backend.llm.base import LLMBackend, LLMResponse


class FakePrimary(LLMBackend):
    """primary 役。probe は健全を返し、健全フラグも追随する"""

    def __init__(self, healthy=True):
        self._healthy = healthy

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="primary の応答")

    async def probe(self):
        self._healthy = True
        return True

    @property
    def name(self):
        return "fake-primary"

    @property
    def is_healthy(self):
        return self._healthy


class FakeFallback(LLMBackend):
    """フォールバック先役（probe を持たない）"""

    def __init__(self, healthy=True):
        self._healthy = healthy

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="つなぎ")

    @property
    def name(self):
        return "fake-fallback"

    @property
    def is_healthy(self):
        return self._healthy


class DeadFallback(LLMBackend):
    """応答しないフォールバック先役（常に skip を返す）"""

    def __init__(self):
        self.calls = 0

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        self.calls += 1
        return LLMResponse(speech="", skip=True)

    @property
    def name(self):
        return "dead-fallback"

    @property
    def is_healthy(self):
        # タイムアウトは健全フラグを下げない（openai_compat の作法）
        return True


def _on_fallback(orch):
    """agent を primary/fallback の組でフェイルオーバー状態にする"""
    agent = orch.agents[0]
    primary = FakePrimary(healthy=False)   # 落ちた primary 役
    current = FakeFallback(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    assert agent.failover_llm() is True
    assert agent.on_fallback
    return agent, primary, current


def _fail(orch, agent, n=1):
    for _ in range(n):
        orch._note_fallback_quality_event(agent, "generation_failed")


# ── (a) 閾値で開き、主系へ即復帰する ────────────────────────

@pytest.mark.asyncio
async def test_breaker_opens_at_threshold_and_forces_failback():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = _on_fallback(orch)
    _fail(orch, agent, 2)
    assert orch._fb_breaker_state(agent.key) == "closed"
    assert agent.on_fallback
    _fail(orch, agent, 1)   # 3連続で閾値到達
    assert orch._fb_breaker_state(agent.key) == "open"
    # 主系へ即復帰している（通常プローブ成功の条件を待たない）
    assert not agent.on_fallback
    assert agent.llm is primary
    # クールダウンが設定され、連続失敗はリセットされている
    assert orch._fb_breaker_open_until[agent.key] > time.monotonic()
    assert orch._fb_breaker_failures.get(agent.key, 0) == 0
    await asyncio.sleep(0)   # hub への通知タスクを流す
    assert any("サーキットブレーカー" in ev[1].get("message", "")
               for ev in hub.events if ev[0] == "log")


@pytest.mark.asyncio
async def test_breaker_counts_only_consecutive_failures():
    """成功が挟まれば連続失敗はリセットされ、閾値には届かない"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = _on_fallback(orch)
    _fail(orch, agent, 2)
    orch._fb_breaker_note_success(agent)
    assert orch._fb_breaker_failures.get(agent.key, 0) == 0
    _fail(orch, agent, 2)
    assert orch._fb_breaker_state(agent.key) == "closed"
    assert agent.on_fallback
    _fail(orch, agent, 1)
    assert orch._fb_breaker_state(agent.key) == "open"


def test_blocked_events_do_not_count_toward_breaker():
    """コンテンツ側ブロック（反復・フィルタ）は先の死活と無関係"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = _on_fallback(orch)
    for _ in range(5):
        orch._note_fallback_quality_event(agent, "blocked")
    assert orch._fb_breaker_failures.get(agent.key, 0) == 0
    assert orch._fb_breaker_state(agent.key) == "closed"
    assert agent.on_fallback


def test_breaker_ignores_events_on_primary():
    """primary 側では数えない（_note_fallback_quality_event の素通り）"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    assert not agent.on_fallback
    _fail(orch, agent, 5)
    assert agent.key not in orch._fb_breaker_failures
    assert orch._fb_breaker_state(agent.key) == "closed"


@pytest.mark.asyncio
async def test_breaker_disabled_by_config():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS(),
                                  fallback_breaker_enabled=False)
    agent, primary, current = _on_fallback(orch)
    _fail(orch, agent, 5)
    assert orch._fb_breaker_state(agent.key) == "closed"
    assert agent.on_fallback
    assert agent.llm is current


@pytest.mark.asyncio
async def test_breaker_opens_via_real_generation_path():
    """故障注入: 応答しないフォールバック先を実生成経路（プリフェッチ）
    へ繋ぎ、閾値でブレーカーが開いて主系へ戻ることを確認する"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary = FakePrimary(healthy=False)
    dead = DeadFallback()
    agent.llm = primary
    agent.llm_fallback = dead
    assert agent.failover_llm() is True
    for _ in range(2):
        resp, _actions = await orch._generate_idle_response("sys", agent)
        assert resp is None
        assert agent.on_fallback
    resp, _actions = await orch._generate_idle_response("sys", agent)
    assert resp is None
    assert dead.calls == 3
    assert orch._fb_breaker_state(agent.key) == "open"
    assert not agent.on_fallback
    assert agent.llm is primary


# ── (b) クールダウン中はフォールバックへ行かない ───────────

@pytest.mark.asyncio
async def test_failover_suppressed_while_breaker_open():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary = FakePrimary(healthy=False)   # primary は不健全のまま
    current = FakeFallback(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    orch._fb_breaker_open_until[agent.key] = time.monotonic() + 300.0
    await orch._health_check_cycle()
    # フェイルオーバーが抑止され、primary に留まる
    assert not agent.on_fallback
    assert agent.llm is primary


@pytest.mark.asyncio
async def test_immediate_failover_suppressed_while_breaker_open():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary = FakePrimary(healthy=False)
    current = FakeFallback(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    orch._fb_breaker_open_until[agent.key] = time.monotonic() + 300.0
    await orch._maybe_immediate_failover(agent, primary)
    assert not agent.on_fallback
    assert agent.llm is primary


# ── (c) 半開プローブ（試行）で回復判定できる ───────────────

async def _half_open_trial(orch):
    """クールダウン明け（半開）でフェイルオーバーさせ、試行状態にする"""
    agent = orch.agents[0]
    primary = FakePrimary(healthy=False)
    current = FakeFallback(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    orch._fb_breaker_open_until[agent.key] = time.monotonic() - 1.0  # 期限切れ
    assert orch._fb_breaker_state(agent.key) == "half_open"
    orch._main_gen_in_flight = 1   # 同周期の failback プローブを延期させる
    await orch._health_check_cycle()
    assert agent.on_fallback
    assert agent.key in orch._fb_breaker_trial
    return agent, primary, current


@pytest.mark.asyncio
async def test_half_open_trial_success_closes_breaker():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = await _half_open_trial(orch)
    orch._fb_breaker_note_success(agent)
    assert orch._fb_breaker_state(agent.key) == "closed"
    assert agent.key not in orch._fb_breaker_open_until
    assert agent.key not in orch._fb_breaker_trial
    assert agent.on_fallback   # 成功した先に留まるのが正しい


@pytest.mark.asyncio
async def test_half_open_trial_failure_reopens_breaker():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = await _half_open_trial(orch)
    _fail(orch, agent, 1)   # 試行の初回失敗で即再オープン
    assert orch._fb_breaker_state(agent.key) == "open"
    assert orch._fb_breaker_open_until[agent.key] > time.monotonic()
    # 主系へ強制復帰している
    assert not agent.on_fallback
    assert agent.llm is primary


# ── 設定と status 露出 ──────────────────────────────────────

def test_breaker_config_defaults():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    cfg = orch._cfg.orchestrator
    assert cfg.fallback_breaker_enabled is True
    assert cfg.fallback_breaker_failure_threshold == 3
    assert cfg.fallback_breaker_cooldown_sec == 300.0


def test_status_snapshot_has_breaker_section():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = _on_fallback(orch)
    _fail(orch, agent, 2)
    snap = orch.status_snapshot()
    br = snap["failback"][agent.key]["breaker"]
    assert br["state"] == "closed"
    assert br["consecutive_failures"] == 2
    assert br["backend"] == "fake-fallback"
    assert br["cooldown_remaining_sec"] == 0.0


# ── 依頼2: No speech の経路計測 ─────────────────────────────

class _RecordingLogger:
    def __init__(self):
        self.infos = []

    def info(self, msg, **kwargs):
        self.infos.append((msg, kwargs))

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass

    def debug(self, *a, **k):
        pass


class _HybridLike(LLMBackend):
    """hybrid ルーター役: last_served_name と context_status を持つ"""

    def __init__(self):
        self._healthy = True

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="", skip=True)

    @property
    def name(self):
        return "hybrid(ollama+gemini)"

    @property
    def last_served_name(self):
        return "ollama"

    def context_status(self):
        return {"num_ctx": 8192}

    @property
    def is_healthy(self):
        return self._healthy


def test_no_speech_event_carries_route_fields(monkeypatch):
    """集約行に backend／served／on_fallback／num_ctx／prefetch 等が付く"""
    import backend.orchestrator as orch_mod
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent.llm = _HybridLike()
    rec = _RecordingLogger()
    monkeypatch.setattr(orch_mod, "logger", rec)
    orch._log_no_speech_event(
        agent, origin="streaming", route="idle", topic_kind="news",
        mention_id=4, gen_meta={"done_reason": "stop", "eval_count": 0},
        tag_outcome="no_speech", stream_error="")
    events = [kw for msg, kw in rec.infos if msg == "no speech event"]
    assert len(events) == 1
    ev = events[0]
    assert ev["character"] == agent.name
    assert ev["backend"] == "hybrid(ollama+gemini)"
    assert ev["served"] == "ollama"
    assert ev["on_fallback"] is False
    assert ev["source"] == "streaming"
    assert ev["route"] == "idle"
    assert ev["topic_kind"] == "news"
    assert ev["mention_id"] == 4
    assert ev["prefetch"] is False
    assert ev["num_ctx"] == 8192
    assert ev["tag_outcome"] == "no_speech"
    assert ev["eval_count"] == 0


def _load_genlog():
    path = Path(__file__).resolve().parent.parent / "tools" / "genlog_report.py"
    spec = importlib.util.spec_from_file_location("genlog_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_genlog_no_speech_breakdown(tmp_path):
    """集計ツールが経路別に数え、旧形式の行は数えない"""
    genlog = _load_genlog()
    log = tmp_path / "aivt.log"
    log.write_text(
        "18:32:41 [info     ] no speech event            character=Character1 backend=lmstudio served=lmstudio on_fallback=True source=streaming route=idle topic_kind=news mention_id=4 prefetch=False num_ctx=None tag_outcome=no_speech stream_error= done_reason=None eval_count=None prompt_eval_count=None\n"
        "18:34:41 [info     ] no speech event            character=Character1 backend=lmstudio served=lmstudio on_fallback=True source=non-streaming route=idle topic_kind=news mention_id=4 prefetch=False num_ctx=None tag_outcome= stream_error= done_reason=None eval_count=None prompt_eval_count=None\n"
        "18:35:00 [info     ] no speech event            character=Character2 backend=hybrid(ollama+gemini) served=ollama on_fallback=False source=prefetch route=idle topic_kind= mention_id=0 prefetch=True num_ctx=8192 tag_outcome=no_speech stream_error= done_reason=stop eval_count=0 prompt_eval_count=4151\n"
        "18:36:00 [info     ] Streaming produced no speech, falling back to non-streaming\n"
        "18:36:01 [warning  ] No speech in tag output        raw_preview=x source=streaming\n",
        encoding="utf-8")
    records = genlog.parse_no_speech(log)
    assert len(records) == 3   # 旧形式の2行は数えない
    summary = genlog.summarize_no_speech(records)
    assert summary["total"] == 3
    assert summary["by_backend"] == {"lmstudio": 2, "hybrid(ollama+gemini)": 1}
    assert summary["by_on_fallback"] == {"fallback": 2, "primary": 1}
    assert summary["by_prefetch"] == {"main": 2, "prefetch": 1}
    assert summary["by_num_ctx"] == {"8192": 1, "-": 2}
    assert summary["by_route"] == {"idle": 3}
