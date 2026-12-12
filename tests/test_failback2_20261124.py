"""第2段（failback2、2026-11-24）: フェイルバック・プローブ飢餓対策の回帰テスト。

設計: improvement-plan2-20261124/REPORT.md §2
- 案A: 延期上限（連続延期回数／滞留時間）で強制プローブへ昇格する。
  強制の実行条件は全体カウンタではなく当該キャラ自身の生成状態だけ。
  強制プローブ失敗で延期カウンタを戻す。復帰には通常プローブの
  成功が少なくとも1回必要。
- 案B: フォールバック専用プロンプト variant（履歴切り詰め＋送信前
  見積もり）と max_tokens の上書き（フォールバック時のみ）。
- 案C(i): 品質トリップワイヤ（窓内の生成失敗・ブロック件数）で
  強制プローブ条件が即時成立する。
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from helpers import RAW, StubLLM, StubTTS, make_orchestrator
from backend.config import LLMBackendConfig
from backend.llm.base import LLMBackend, LLMResponse
from backend.llm.openai_compat import OpenAICompatBackend


class FakePrimaryBackend(LLMBackend):
    """primary 役。probe は常に健全を返す"""

    def __init__(self, healthy=True):
        self._healthy = healthy
        self.probe_calls = 0

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="", skip=True)

    async def probe(self):
        self.probe_calls += 1
        self._healthy = True   # プローブ成功 = 回復したものとして扱う
        return True

    @property
    def name(self):
        return "fake-primary"

    @property
    def is_healthy(self):
        return self._healthy


class FakeCurrentBackend(LLMBackend):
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


def _on_fallback(orch):
    """agent を primary/fallback の組でフェイルオーバー状態にする"""
    agent = orch.agents[0]
    primary = FakePrimaryBackend(healthy=False)   # 落ちた primary 役
    current = FakeCurrentBackend(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    assert agent.failover_llm() is True
    assert agent.on_fallback
    return agent, primary, current


def _stub_probe(orch, result=True):
    calls = []

    async def fake_probe(agent):
        calls.append(agent.key)
        return result

    orch._probe_primary = fake_probe
    return calls


# ── 案A: 延期上限と強制プローブ ─────────────────────────────

@pytest.mark.asyncio
async def test_deferral_cap_forces_probe_while_busy():
    """谷間が一切なくても、連続延期が上限に達したら強制プローブが走る"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    calls = _stub_probe(orch, True)
    orch._main_gen_in_flight = 1   # 全体は常に busy（最終ランの再現）
    for _ in range(3):
        await orch._health_check_cycle()
        assert calls == []
    assert orch._failback_probe_deferrals[agent.key] == 3
    await orch._health_check_cycle()
    assert calls == [agent.key]
    assert orch._failback_probe_success[agent.key] == 1


@pytest.mark.asyncio
async def test_forced_probe_waits_for_own_generation_only():
    """強制プローブの実行条件は、そのキャラ自身の生成状態だけ"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    calls = _stub_probe(orch, True)
    orch._failback_probe_deferrals[agent.key] = 3   # 強制条件は成立済み
    orch._main_gen_in_flight = 1                    # 全体は busy
    orch._gen_in_flight_by_key[agent.key] = 1       # 自身も生成中
    await orch._health_check_cycle()
    assert calls == []          # 自身の生成中は強制でも待つ
    orch._gen_in_flight_by_key[agent.key] = 0
    await orch._health_check_cycle()
    assert calls == [agent.key]  # 全体 busy でも自身が空けば実行する


@pytest.mark.asyncio
async def test_forced_probe_failure_resets_deferrals():
    """強制プローブが失敗したら延期カウンタを戻し、強制の連打を防ぐ"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    calls = _stub_probe(orch, False)
    orch._failback_probe_deferrals[agent.key] = 3
    orch._failback_probe_success[agent.key] = 1
    await orch._health_check_cycle()
    assert calls == [agent.key]
    assert orch._failback_probe_deferrals[agent.key] == 0
    assert orch._failback_probe_success[agent.key] == 0
    assert orch._failback_normal_success.get(agent.key) is False


@pytest.mark.asyncio
async def test_duration_cap_forces_probe():
    """フォールバック滞留が上限を超えたら、延期回数によらず強制する"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    calls = _stub_probe(orch, True)
    orch._failback_since[agent.key] = time.monotonic() - 601.0
    orch._main_gen_in_flight = 1
    await orch._health_check_cycle()
    assert calls == [agent.key]


@pytest.mark.asyncio
async def test_failback_requires_normal_probe_success():
    """強制プローブの成功だけでは復帰せず、通常成功が1回要る"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent, primary, current = _on_fallback(orch)
    orch._main_gen_in_flight = 1   # 谷間なし
    for _ in range(4):             # 延期3回＋強制プローブ成功1回
        await orch._health_check_cycle()
    assert agent.on_fallback
    assert orch._failback_probe_success[agent.key] == 1
    await orch._health_check_cycle()   # 強制プローブ成功2回目
    assert orch._failback_probe_success[agent.key] == 2
    assert agent.on_fallback           # それでも復帰しない
    assert agent.llm is current
    orch._main_gen_in_flight = 0       # 谷間が来た
    await orch._health_check_cycle()   # 通常プローブ成功 → 復帰
    assert not agent.on_fallback
    assert agent.llm is primary


@pytest.mark.asyncio
async def test_failback_state_cleared_when_not_on_fallback():
    """primary 側では強制系の状態を持たず、残っていたら掃除される"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    calls = _stub_probe(orch, True)
    orch._failback_probe_deferrals[agent.key] = 5
    orch._failback_since[agent.key] = time.monotonic() - 5000.0
    await orch._health_check_cycle()
    assert calls == []
    assert agent.key not in orch._failback_probe_deferrals
    assert agent.key not in orch._failback_since


class ScriptedPrimaryBackend(LLMBackend):
    """probe の結果列を返す primary 役（尽きたら True）。failover 用に
    初期状態は不健全で、probe の結果が is_healthy に反映される"""

    def __init__(self, probe_results):
        self._results = list(probe_results)
        self._healthy = False
        self.probe_calls = 0

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None, max_tokens=None):
        return LLMResponse(speech="", skip=True)

    async def probe(self):
        self.probe_calls += 1
        ok = self._results.pop(0) if self._results else True
        self._healthy = ok
        return ok

    @property
    def name(self):
        return "scripted-primary"

    @property
    def is_healthy(self):
        return self._healthy


@pytest.mark.asyncio
async def test_starvation_scenario_probes_never_starve():
    """設計 §2.4 の飢餓ケース（単体シミュレーション）:
    primary が落ちている間も生成が止まらなければ（谷間なし）、
    プローブ自体は上限周期で発火し続け（飢餓しない）、復帰後は
    強制プローブ成功＋谷間1回で滞留が解消する"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    primary = ScriptedPrimaryBackend([False] * 2)   # ダウン中の強制プローブ2回分
    current = FakeCurrentBackend(healthy=True)
    agent.llm = primary
    agent.llm_fallback = current
    assert agent.failover_llm() is True
    assert agent.on_fallback

    orch._main_gen_in_flight = 1   # 谷間なし（最終ランの再現）
    # ダウン中: 延期3回 → 強制プローブ失敗 → カウンタリセット、を繰り返す
    for _ in range(8):
        await orch._health_check_cycle()
    assert primary.probe_calls == 2      # プローブは飢餓していない
    assert agent.on_fallback             # 落ちている間は戻らない
    assert orch._failback_probe_deferrals[agent.key] == 0

    # 復帰後: 強制プローブ成功が2回積み上がる（それだけでは戻らない）
    for _ in range(5):
        await orch._health_check_cycle()
    assert orch._failback_probe_success[agent.key] == 2
    assert agent.on_fallback
    assert agent.llm is current

    # 谷間が1回でも来れば通常成功として数えられ、滞留が解消する
    orch._main_gen_in_flight = 0
    await orch._health_check_cycle()
    assert not agent.on_fallback
    assert agent.llm is primary


# ── 案C(i): 品質トリップワイヤ ──────────────────────────────

@pytest.mark.asyncio
async def test_tripwire_forces_probe():
    """窓内の劣化イベントが閾値に達したら強制プローブ条件が成立する"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    calls = _stub_probe(orch, True)
    for _ in range(3):
        orch._note_fallback_quality_event(agent, "generation_failed")
    assert orch._failback_tripwire_tripped(agent)
    orch._main_gen_in_flight = 1
    await orch._health_check_cycle()
    assert calls == [agent.key]


def test_quality_events_ignored_on_primary():
    """primary 側では劣化イベントを数えない（誤発火防止）"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    assert not agent.on_fallback
    orch._note_fallback_quality_event(agent, "blocked")
    assert not orch._failback_tripwire_tripped(agent)
    assert agent.key not in orch._failback_quality_events


# ── 案B: プロンプト variant と max_tokens ───────────────────

def _msgs(n, size=10):
    return [SimpleNamespace(role="user", content="x" * size)
            for _ in range(n)]


def test_variant_trims_history_to_fallback_turns():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    out = orch._apply_fallback_prompt_variant(agent, "sys", _msgs(40))
    assert len(out) == 16   # fallback_history_turns(8ターン) × 2


def test_variant_halves_until_budget_or_floor():
    """見積もりが予算を超える間は履歴を半減し、最低2件は残す"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    agent._on_fallback = True
    out = orch._apply_fallback_prompt_variant(agent, "", _msgs(16, size=5000))
    assert len(out) == 2


def test_variant_passthrough_on_primary():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    msgs = _msgs(40)
    out = orch._apply_fallback_prompt_variant(agent, "sys", msgs)
    assert out is msgs


def test_fallback_max_tokens_only_on_fallback():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    assert orch._fallback_max_tokens(agent) is None
    agent._on_fallback = True
    assert orch._fallback_max_tokens(agent) == 512


def test_topic_documents_trimmed_on_fallback():
    """参照資料はフォールバック時だけ件数を絞り、本体は書き換えない"""
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    topic = SimpleNamespace(documents=["d1", "d2", "d3", "d4", "d5"])
    assert len(orch._topic_documents_for(agent, topic)) == 5
    agent._on_fallback = True
    assert len(orch._topic_documents_for(agent, topic)) == 3
    assert len(topic.documents) == 5


def test_openai_compat_payload_max_tokens_override():
    """max_tokens の上書きがペイロードへ届き、未指定時は設定値のまま"""
    backend = OpenAICompatBackend(LLMBackendConfig(
        base_url="http://127.0.0.1:1/v1", model="m", max_tokens=1600))
    payload = backend._build_payload("sys", [], stream=False)
    assert payload["max_tokens"] == 1600
    payload = backend._build_payload("sys", [], stream=False, max_tokens=512)
    assert payload["max_tokens"] == 512
    # 400 の切り分け用に、直近リクエストのプロンプト文字数が残る
    assert backend._last_prompt_chars == len("sys")


# ── 設定と観測 ──────────────────────────────────────────────

def test_failback2_config_defaults():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    cfg = orch._cfg.orchestrator
    assert cfg.failback_probe_deferral_cap == 3
    assert cfg.failback_probe_duration_cap_sec == 600.0
    assert cfg.failback_tripwire_threshold == 3
    assert cfg.fallback_max_tokens == 512
    assert cfg.fallback_prompt_token_budget == 6000


def test_status_snapshot_has_failback_section():
    orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch.agents[0]
    snap = orch.status_snapshot()
    assert snap["failback"][agent.key]["on_fallback"] is False
    assert snap["failback"][agent.key]["deferrals"] == 0
