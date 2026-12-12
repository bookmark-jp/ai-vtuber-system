"""2026-11-21 配信テスト2h分析の修正（streamfix）のテスト

修正1: video.html の early_replay 再設計（静的検証。JS の振る舞い
       自体はヘッドレス検証済みで、ここでは設計パラメータと
       イベント名の退行を防ぐ）
修正4: 定型相づち同一文の差し止めが続いたら話者交代を早める
修正5: プリフェッチ破棄理由のログ（_take_prefetched）
（修正2は test_watchdog.py、修正3は test_loop_guard.py で検証）
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import pytest
import yaml
from structlog.testing import capture_logs

from backend.config import AppConfig, CharacterConfig, EnsembleConfig
from backend.models import LLMResponse
from backend.orchestrator import Orchestrator

from helpers import FakeHub, NoAudio, StubLLM, StubTTS

# 2026-11-21 の実事象の文（定型相づち型 douiu_koto に一致する）
AIZUCHI = "あらあら、Character1ちゃん、それはどういうことなの？わたしにも教えて？"


def _json_raw(speech: str) -> str:
    return json.dumps({"emotion": "neutral", "motion": "idle",
                       "skip": False, "speech": speech}, ensure_ascii=False)


class ScriptedLLM(StubLLM):
    """呼び出しごとに返す原稿を切り替えるLLM（最後の原稿を使い続ける）。

    test_phase2_recovery の同名クラスと同じ方式。受け取った
    system_prompt を prompts に記録する。生成回数の判定には
    StubLLM 側の stream_calls / generate_calls を使う。
    """

    def __init__(self, raws: list[str]):
        super().__init__(raws[0])
        self._raws = list(raws)
        self.prompts: list[str] = []
        self._calls = 0

    def _next_raw(self, system_prompt) -> None:
        self.prompts.append(system_prompt)
        idx = min(self._calls, len(self._raws) - 1)
        self._calls += 1
        self._raw = self._raws[idx]

    async def generate_stream(self, system_prompt, messages, *,
                              route="respond", temperature=None):
        self._next_raw(system_prompt)
        async for chunk in super().generate_stream(
                system_prompt, messages, route=route):
            yield chunk

    async def generate(self, system_prompt, messages, *,
                       route="respond", temperature=None):
        self._next_raw(system_prompt)
        return await super().generate(
            system_prompt, messages, route=route, temperature=temperature)


def _write_char(dirpath: Path, name: str) -> str:
    path = dirpath / f"{name}.yaml"
    path.write_text(yaml.safe_dump(
        {"name": name, "description": f"{name}の説明",
         "personality": f"{name}の口調"}, allow_unicode=True),
        encoding="utf-8")
    return str(path)


def make_duo(llm_a=None, llm_b=None, streaming: bool = True):
    """掛け合いなし（確率0）の2体オーケストレータを作る"""
    tmp = Path(tempfile.mkdtemp(prefix="aivt_streamfix_"))
    cfg = AppConfig()
    cfg.stt.enabled = False
    cfg.orchestrator.streaming_tts = streaming
    cfg.ollama.auto_start = False
    cfg.ollama.preload_on_start = False
    cfg.tts.irodori_server.auto_start = False
    cfg.knowledge.enabled = False
    cfg.characters = [
        CharacterConfig(name="Character1", id="Character1", data_dir=str(tmp),
                        prompt_file=_write_char(tmp, "Character1"),
                        aliases=["character1"]),
        CharacterConfig(name="Character2", id="Character2", data_dir=str(tmp),
                        prompt_file=_write_char(tmp, "Character2")),
    ]
    cfg.ensemble = EnsembleConfig(
        turn_gap_sec=0, idle_banter_probability=0.0,
        banter_probability=0.0)
    hub = FakeHub()
    orch = Orchestrator(cfg, hub)
    a, b = orch.agents
    a.llm, a.tts = llm_a or StubLLM("{}"), StubTTS()
    b.llm, b.tts = llm_b or StubLLM("{}"), StubTTS()
    orch._audio = NoAudio()
    orch._audio_cache = Path(tempfile.mkdtemp(prefix="aivt_audio_"))
    return orch, hub


def _speakers(hub: FakeHub) -> list[str]:
    return [d["character"] for ch, d in hub.events if ch == "speech_end"]


# ── 修正1: video.html の early_replay 再設計（静的検証） ──────

def test_video_html_early_replay_redesigned():
    html = (Path(__file__).resolve().parent.parent
            / "frontend" / "video.html").read_text(encoding="utf-8")
    # 進捗確認まで繰り返す方式の定数（2026-11-22 panelfix でペース
    # 判定に変更: 「経過時間に対する再生位置の割合」で progressed を
    # 判定し、0.25秒まで進んで凍結する型の誤判定を防ぐ）
    assert "EARLY_REPLAY_PACE_RATIO = 0.5" in html
    assert "EARLY_REPLAY_MAX_CHECKS = 4" in html
    assert "function watchEarlyReplay" in html
    assert "watchEarlyReplay(url, els[front])" in html
    # 判定結果（発火・不発火の理由）を残すイベント
    assert "early_replay_check" in html
    assert "result=progressed" in html
    assert "'lagging'" in html
    # 旧・単発チェック（再生位置 <0.05 の即時判定）が残っていないこと
    assert "(startedEl.currentTime || 0) < 0.05" not in html


# ── 修正5: プリフェッチ破棄理由のログ ────────────────────────

def _set_prefetch(orch: Orchestrator, *, at: float, agent_key: str,
                  speech: str = "先行生成した発話だよ。") -> None:
    orch._prefetched = {
        "at": at, "agent_key": agent_key, "topic": None,
        "response": LLMResponse(speech=speech), "actions": [],
        "premise_speech": "",
    }


def test_take_prefetched_logs_expired_reason():
    orch, _hub = make_duo()
    speaker = orch._lead
    _set_prefetch(orch, at=time.time() - 1000, agent_key=speaker.key)
    with capture_logs() as logs:
        assert orch._take_prefetched(speaker) is None
    hits = [e for e in logs if e.get("event") == "prefetch discarded"]
    assert hits and hits[0]["reason"] == "expired"


def test_take_prefetched_logs_speaker_changed_reason():
    orch, _hub = make_duo()
    speaker = orch._lead
    _set_prefetch(orch, at=time.time(), agent_key="someone_else")
    with capture_logs() as logs:
        assert orch._take_prefetched(speaker) is None
    hits = [e for e in logs if e.get("event") == "prefetch discarded"]
    assert hits and hits[0]["reason"] == "speaker changed"


def test_take_prefetched_usable_returns_without_discard_log():
    orch, _hub = make_duo()
    speaker = orch._lead
    _set_prefetch(orch, at=time.time(), agent_key=speaker.key)
    with capture_logs() as logs:
        pf = orch._take_prefetched(speaker)
    assert pf is not None
    assert not [e for e in logs if e.get("event") == "prefetch discarded"]


# ── 第6段 (a): 定型相づち専用連鎖の廃止 ────────────────────

def test_aizuchi_chain_removed():
    """あいづち専用のクールダウン／同一文カウンタ／早期交代は廃止され、
    定型文の反復は汎用ガード（反復ブロック等）へ一本化されたこと。
    オフライン再生で現行ラン 9.11 時間・再設計案とも発火 0 件だった
    ことが廃止の根拠（qualitytune-20261123/REPORT.md (a)）。"""
    orch, _hub = make_duo()
    assert not hasattr(Orchestrator, "_AIZUCHI_PATTERNS")
    assert not hasattr(orch, "_aizuchi_cooldown_until")
    assert not hasattr(orch, "_aizuchi_drop_count")
    assert not hasattr(orch, "_aizuchi_early_switch")
    assert not hasattr(orch, "_note_aizuchi_drop")
