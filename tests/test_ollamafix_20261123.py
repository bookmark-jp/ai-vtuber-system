# -*- coding: utf-8 -*-
"""ollamafix（2026-11-23 第5段）: Ollama 対策の回帰テスト。

第5段の分析結論: 長時間配信で生成が遅くなる主因はモデル・
スラッシング（2つの12Bモデルが16GB GPUに同時常駐できず、話者
交代ごとに約12秒のロード＋プロンプト全量再評価が発生）。

対策と本ファイルの対応:
- 対策A（プロンプト削減）: L3 注入予算の既定値を引き下げた
  （config の既定値テストで固定）。
- 対策B（同時生成の抑制）: プリフェッチ生成は本生成の実行中は
  開始しない（開始時チェック＋生成直前の再確認）。failback の
  実生成プローブは生成・発話中は次の周期へ延期する。
- 対策C（先読み）: 現在の話者の生成完了後、再生区間に相方の
  モデルを先読みする。先読みは実生成と同じ num_ctx（適応制御の
  現在段）で読み込む——段が違うと生成時にランナーが作り直され
  先読みが無駄になるため、ensure_model が段の照合と載せ直しを
  担う。
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from structlog.testing import capture_logs

from backend.config import AppConfig, CharacterConfig, EnsembleConfig, LLMBackendConfig
from backend.llm import ollama_service
from backend.llm.base import LLMBackend
from backend.llm.hybrid_router import HybridRouter
from backend.llm.ollama_backend import OllamaBackend
from backend.llm.ollama_service import OllamaService
from backend.orchestrator import Orchestrator
from helpers import FakeHub, NoAudio, RAW, StubLLM, StubTTS, comment, make_orchestrator

MODEL = "test-model:latest"


# ── 1. 対策A: L3 注入予算の既定値 ─────────────────────────

def test_measure_a_config_defaults():
    """プロンプト中央値を引き下げる注入予算の既定値（対策A）"""
    orch_cfg = AppConfig().orchestrator
    assert orch_cfg.response_history_turns == 16
    assert orch_cfg.idle_core_memory_chars == 900
    assert orch_cfg.idle_episodic_entries == 6
    assert orch_cfg.stream_digest_max_chars == 650
    # 視聴者向け想起の件数は質を守るため据え置き
    assert orch_cfg.memory_top_k == 3


# ── 2. ensure_model の num_ctx 照合（対策Cの土台） ────────

class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeHTTP:
    """httpx.AsyncClient の差し替え（installed/running を分けて持つ）"""

    installed: list[str] = []
    running: list[dict] = []
    posts: list[dict] = []

    def __init__(self, timeout=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        if url.endswith("/api/ps"):
            return _Resp({"models": list(type(self).running)})
        if url.endswith("/api/tags"):
            return _Resp({"models": [{"name": n} for n in type(self).installed]})
        raise AssertionError(url)

    async def post(self, url, json=None):
        type(self).posts.append(json)
        if json.get("keep_alive") == 0:
            type(self).running = [e for e in type(self).running
                                  if e["name"] != json["model"]]
        elif url.endswith("/api/generate"):
            ctx = (json.get("options") or {}).get("num_ctx")
            type(self).running.append({"name": json["model"],
                                       "context_length": ctx})
        return _Resp({})


@pytest.fixture
def fake_ollama(monkeypatch):
    FakeHTTP.installed = [MODEL]
    FakeHTTP.running = []
    FakeHTTP.posts = []
    monkeypatch.setattr(ollama_service.httpx, "AsyncClient", FakeHTTP)
    svc = OllamaService("http://127.0.0.1:11434")

    async def _running_ok():
        return True

    monkeypatch.setattr(svc, "ensure_running", _running_ok)
    return svc


@pytest.mark.asyncio
async def test_ensure_model_loaded_no_ctx_is_noop(fake_ollama):
    """num_ctx 無指定で載っていれば従来どおり即 True（POST なし）"""
    FakeHTTP.running = [{"name": MODEL, "context_length": 4096}]
    assert await fake_ollama.ensure_model(MODEL) is True
    assert FakeHTTP.posts == []


@pytest.mark.asyncio
async def test_ensure_model_same_ctx_is_noop(fake_ollama):
    """先読み: 同じ段で載っていれば載せ直さない"""
    FakeHTTP.running = [{"name": MODEL, "context_length": 8192}]
    assert await fake_ollama.ensure_model(MODEL, num_ctx=8192) is True
    assert FakeHTTP.posts == []


@pytest.mark.asyncio
async def test_ensure_model_ctx_mismatch_reloads(fake_ollama):
    """先読み: 段が違うランナーは一度落として目的の段で載せ直す"""
    FakeHTTP.running = [{"name": MODEL, "context_length": 4096}]
    assert await fake_ollama.ensure_model(MODEL, num_ctx=8192) is True
    assert len(FakeHTTP.posts) == 2
    assert FakeHTTP.posts[0].get("keep_alive") == 0
    assert FakeHTTP.posts[1].get("options", {}).get("num_ctx") == 8192
    assert FakeHTTP.running[0]["context_length"] == 8192


@pytest.mark.asyncio
async def test_ensure_model_loads_with_ctx(fake_ollama):
    """未ロードなら num_ctx を付けて読み込む"""
    assert await fake_ollama.ensure_model(MODEL, num_ctx=8192) is True
    assert FakeHTTP.posts[0].get("options", {}).get("num_ctx") == 8192


@pytest.mark.asyncio
async def test_ensure_model_loads_without_ctx_legacy(fake_ollama):
    """num_ctx=None の従来呼び出しは options を付けない"""
    assert await fake_ollama.ensure_model(MODEL) is True
    assert "options" not in FakeHTTP.posts[0]


# ── 3. バックエンドの preload（対策C） ────────────────────

class FakeService:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []

    async def ensure_model(self, model, num_ctx=None):
        self.calls.append((model, num_ctx))
        return True


def _backend(monkeypatch, extra_payload):
    svc = FakeService()
    monkeypatch.setattr(ollama_service, "get_service", lambda url: svc)
    backend = OllamaBackend(LLMBackendConfig(
        base_url="http://127.0.0.1:11434", model=MODEL,
        extra_payload=extra_payload))
    return backend, svc


@pytest.mark.asyncio
async def test_backend_preload_uses_extra_payload_ctx(monkeypatch):
    """適応制御が無効なら extra_payload の固定 num_ctx で先読みする"""
    backend, svc = _backend(monkeypatch, {"num_ctx": 6144})
    assert await backend.preload() is True
    assert svc.calls == [(MODEL, 6144)]


@pytest.mark.asyncio
async def test_backend_preload_uses_adaptive_current_ctx(monkeypatch):
    """適応制御が有効なら現在段で先読みする（生成時の段と一致させる）"""
    backend, svc = _backend(monkeypatch, {"num_ctx": 6144})
    backend._adaptive = SimpleNamespace(current_num_ctx=12288)
    assert await backend.preload() is True
    assert svc.calls == [(MODEL, 12288)]


@pytest.mark.asyncio
async def test_base_backend_preload_default_is_noop():
    """既定実装は False（先読み未対応のバックエンドは従来動作）"""
    assert await StubLLM(RAW).preload() is False


@pytest.mark.asyncio
async def test_router_preload_delegates_to_idle(monkeypatch):
    """HybridRouter の先読みは待機系（idle）バックエンドへ委譲する"""
    idle, svc = _backend(monkeypatch, {"num_ctx": 6144})
    router = HybridRouter(idle_backend=idle, fast_backend=StubLLM(RAW))
    assert await router.preload() is True
    assert svc.calls == [(MODEL, 6144)]


# ── 4. オーケストレータ側の発火条件（対策B/C） ───────────

def _write_char(dirpath: Path, name: str) -> str:
    path = dirpath / f"{name}.yaml"
    path.write_text(yaml.safe_dump(
        {"name": name, "description": f"{name}の説明",
         "personality": f"{name}の口調"}, allow_unicode=True),
        encoding="utf-8")
    return str(path)


def make_duo() -> tuple[Orchestrator, FakeHub]:
    tmp = Path(tempfile.mkdtemp(prefix="aivt_duo_"))
    cfg = AppConfig()
    cfg.stt.enabled = False
    cfg.ollama.auto_start = False
    cfg.ollama.preload_on_start = False
    cfg.tts.irodori_server.auto_start = False
    cfg.knowledge.enabled = False
    cfg.characters = [
        CharacterConfig(name="Character1", id="Character1", data_dir=str(tmp),
                        prompt_file=_write_char(tmp, "Character1")),
        CharacterConfig(name="Character2", id="Character2", data_dir=str(tmp),
                        prompt_file=_write_char(tmp, "Character2")),
    ]
    cfg.ensemble = EnsembleConfig(turn_gap_sec=0)
    hub = FakeHub()
    orch = Orchestrator(cfg, hub)
    for agent in orch.agents:
        agent.llm, agent.tts = StubLLM(RAW), StubTTS()
    orch._audio = NoAudio()
    orch._audio_cache = Path(tempfile.mkdtemp(prefix="aivt_audio_"))
    return orch, hub


class PreloadLLM(StubLLM):
    """preload の呼ばれ方を記録するスタブ"""

    def __init__(self, raw: str = RAW):
        super().__init__(raw)
        self.preload_calls = 0

    async def preload(self) -> bool:
        self.preload_calls += 1
        return True


@pytest.mark.asyncio
async def test_prefetch_not_started_during_main_generation():
    """対策B: 本生成の実行中はプリフェッチを開始しない"""
    orch, _hub = make_duo()
    orch._running = True
    orch._main_gen_in_flight = 1
    orch._maybe_start_prefetch()
    assert orch._prefetch_task is None
    # 対照: 本生成が終われば開始できる
    orch._main_gen_in_flight = 0
    orch._maybe_start_prefetch()
    assert orch._prefetch_task is not None
    orch._prefetch_task.cancel()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_prefetch_inner_rechecks_main_generation():
    """対策B: 生成直前の再確認でも本生成中なら生成しない"""
    orch, _hub = make_duo()
    orch._running = True
    orch._planner = None  # 話題計画を介さず再確認地点まで進める
    orch._main_gen_in_flight = 1
    await orch._prefetch_idle_inner()
    assert orch._lead.llm.generate_calls == 0
    assert orch._prefetched is None


@pytest.mark.asyncio
async def test_failback_probe_deferred_while_busy():
    """対策B: 生成中・発話中はプローブを延期し、成功カウントは保持。
    空けば次の周期でプローブが進む"""
    orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
    agent = orch._lead
    agent._on_fallback = True
    calls: list[str] = []

    async def probe(agent_):
        calls.append(agent_.key)
        return True

    orch._probe_primary = probe
    orch._failback_probe_success[agent.key] = 1

    orch._main_gen_in_flight = 1
    await orch._health_check_cycle()
    assert calls == []  # 延期され、プローブは走っていない
    assert orch._failback_probe_success[agent.key] == 1  # カウント保持

    orch._main_gen_in_flight = 0
    orch._is_speaking = True
    await orch._health_check_cycle()
    assert calls == []  # 発話中も延期

    orch._is_speaking = False
    await orch._health_check_cycle()
    assert calls == [agent.key]  # 谷間でプローブが進む


@pytest.mark.asyncio
async def test_partner_preload_scheduled_and_runs():
    """対策C: 相方のモデル先読みがスケジュールされ実行される"""
    orch, _hub = make_duo()
    orch._running = True
    lead, partner = orch.agents
    partner_llm = PreloadLLM()
    partner.llm = partner_llm
    with capture_logs() as logs:
        orch._schedule_partner_preload(lead)
        assert orch._preload_task is not None
        await orch._preload_task
    assert partner_llm.preload_calls == 1
    assert "partner model preloaded" in [e.get("event") for e in logs]


@pytest.mark.asyncio
async def test_partner_preload_skipped_when_comments_queued():
    """対策C: コメントが溜まっているときは先読みより応答を優先する"""
    orch, _hub = make_duo()
    orch._running = True
    lead, partner = orch.agents
    partner_llm = PreloadLLM()
    partner.llm = partner_llm
    orch._comment_queue.put_nowait(comment("こんにちは"))
    orch._schedule_partner_preload(lead)
    assert orch._preload_task is None
    assert partner_llm.preload_calls == 0


@pytest.mark.asyncio
async def test_partner_preload_skipped_for_single_agent():
    """対策C: 単体構成では相方がいないので何もしない"""
    orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
    orch._schedule_partner_preload(orch._lead)
    assert orch._preload_task is None


@pytest.mark.asyncio
async def test_partner_preload_noop_backend_is_silent():
    """対策C: 先読み未対応バックエンド（既定 preload=False）では
    成功ログを出さず、例外にもならない"""
    orch, _hub = make_duo()
    orch._running = True
    lead, _partner = orch.agents
    with capture_logs() as logs:
        orch._schedule_partner_preload(lead)
        assert orch._preload_task is not None
        await orch._preload_task
    assert "partner model preloaded" not in [e.get("event") for e in logs]
