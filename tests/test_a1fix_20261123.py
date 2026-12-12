# -*- coding: utf-8 -*-
"""a1fix（2026-11-23）: 故障注入スイート所見A-1の回帰テスト。

中途ストール時にパーサのバッファへ未完の断片が残っていると、
1. その断片が不完全な文のまま放送され、
2. spoke=True 扱いのため即時フォールバック分岐がバイパスされ、
   回復が健全性チェック周期（約90秒）任せになっていた
（faultsuite-20261123 ケースA1 = 2026-11-21 BFランの再現型）。

修正は2点:
- 異常終了時（stream_error）の flush では、未完の断片を放送せず
  破棄する。パーサは flush(aborted=True)、呼び出し側（produce）は
  バックエンドの生成メタから異常を判定する。文として確定した文は
  異常終了でも従来どおり払い出す。
- stream_error が立っている場合は spoke でもフェイルオーバー判定を
  行う（_speak_streaming が stream_error を spoke でも伝播させ、
  _generate_and_speak が spoke 分岐で _maybe_immediate_failover を
  呼ぶ）。発話済みの文の記録経路（戻り値）には触れない。
"""
from __future__ import annotations

import pytest
from structlog.testing import capture_logs

from backend.llm.streaming import SpeechStreamParser, TagSpeechStreamParser
from backend.models import LLMResponse
from backend.orchestrator import _StreamSpeakResult
from helpers import RAW, StubLLM, StubTTS, make_orchestrator

FRAGMENT = "この応答は途中で"
COMPLETE = "今日は良い天気だね。"
FRAGMENT_RAW = ('{"emotion":"happy","motion":"wave","speech":"'
                + FRAGMENT)
MIXED_RAW = ('{"emotion":"happy","motion":"wave","speech":"'
             + COMPLETE + FRAGMENT)


def _feed_all(parser, raw: str) -> list[str]:
    out: list[str] = []
    for i in range(0, len(raw), 4):
        out += parser.feed(raw[i:i + 4])
    return out


# ── 1. パーサ: 異常終了時の flush で断片を破棄する ──────────

def test_json_flush_aborted_discards_fragment():
    """JSON版: 断片だけが残った異常終了では何も払い出さない"""
    normal = SpeechStreamParser()
    assert _feed_all(normal, FRAGMENT_RAW) == []
    # 従来動作（通常終了）は断片を末尾の文として払い出す
    assert normal.flush() == [FRAGMENT]

    aborted = SpeechStreamParser()
    assert _feed_all(aborted, FRAGMENT_RAW) == []
    assert aborted.flush(aborted=True) == []


def test_json_flush_aborted_keeps_completed_sentences():
    """JSON版: 確定した文は異常終了でも払い出し、断片だけ捨てる"""
    parser = SpeechStreamParser()
    assert _feed_all(parser, MIXED_RAW) == [COMPLETE]
    assert parser.flush(aborted=True) == []

    normal = SpeechStreamParser()
    assert _feed_all(normal, MIXED_RAW) == [COMPLETE]
    assert normal.flush() == [FRAGMENT]


def test_json_flush_aborted_keeps_sentence_completed_at_flush():
    """JSON版: flush 時点で確定する文（feed で保留された短い文）は
    異常終了でも払い出す（破棄されるのは未完の断片だけ）"""
    raw = '{"emotion":"happy","motion":"wave","speech":"そうだね。'
    parser = SpeechStreamParser()
    assert _feed_all(parser, raw) == []  # 短い文は feed では保留される
    assert parser.flush(aborted=True) == ["そうだね。"]


def test_tag_flush_aborted_discards_fragment():
    """タグ版: 断片だけが残った異常終了では何も払い出さない"""
    raw = "[emo:happy][mot:nod]" + FRAGMENT
    normal = TagSpeechStreamParser()
    assert _feed_all(normal, raw) == []
    assert normal.flush() == [FRAGMENT]

    aborted = TagSpeechStreamParser()
    assert _feed_all(aborted, raw) == []
    assert aborted.flush(aborted=True) == []


def test_tag_flush_aborted_keeps_completed_sentences():
    """タグ版: 確定した文は異常終了でも払い出し、断片だけ捨てる"""
    raw = "[emo:happy][mot:nod]" + COMPLETE + FRAGMENT
    parser = TagSpeechStreamParser()
    assert _feed_all(parser, raw) == [COMPLETE]
    assert parser.flush(aborted=True) == []


# ── 2. 実経路: ストール再現で断片を放送せず即フォールバック ──

class StalledLLM(StubLLM):
    """途中まで流して止まるバックエンドの再現。

    本物の Ollama バックエンドと同じく、例外は生成メタ
    （stream_error）に残して不健全を自己申告し、ストリーム自体は
    静かに終わる（produce 側には例外が届かない）。
    """

    def __init__(self, raw, error: str = "ReadTimeout"):
        super().__init__(raw)
        self._last_gen_meta = {"stream_error": error}

    @property
    def is_healthy(self):
        return False


@pytest.mark.asyncio
async def test_stalled_stream_discards_fragment_and_fails_over():
    """ケースA1の再現: 断片は放送されず、即時分岐でフェイルオーバー"""
    llm, tts = StalledLLM(FRAGMENT_RAW), StubTTS()
    orch, _hub = make_orchestrator(llm, tts)
    fallback = StubLLM(RAW)
    orch._lead.llm_fallback = fallback

    with capture_logs() as logs:
        response = await orch._generate_and_speak("sys")

    assert response is None
    assert tts.calls == []                    # 断片は放送されていない
    assert orch._lead.llm is fallback         # 即時フェイルオーバー発火
    events = [e.get("event") for e in logs]
    assert "Stream fragment discarded (aborted)" in events
    assert ("Streaming timed out; skipping non-streaming retry "
            "on the same backend") in events


@pytest.mark.asyncio
async def test_partial_speech_with_stream_error_still_fails_over():
    """完全な文＋断片＋異常終了: 文だけ放送され、spoke でも切替判定が
    行われる（発話の戻り値・記録経路は従来どおり）"""
    llm, tts = StalledLLM(MIXED_RAW), StubTTS()
    orch, _hub = make_orchestrator(llm, tts)
    fallback = StubLLM(RAW)
    orch._lead.llm_fallback = fallback

    with capture_logs() as logs:
        response = await orch._generate_and_speak("sys")

    assert response is not None
    assert tts.calls == [COMPLETE]            # 完全な文だけ放送
    assert response.speech == COMPLETE        # 断片は記録にも混ざらない
    assert orch._lead.llm is fallback         # spoke でもフェイルオーバー
    events = [e.get("event") for e in logs]
    assert ("Streaming ended with error after partial speech; "
            "running immediate failover check") in events


@pytest.mark.asyncio
async def test_clean_stream_end_unchanged_no_failover():
    """対照: 正常終了（stream_error なし）は従来どおり。文末記号の
    ない末尾の文も払い出され、フェイルオーバーは起きない"""
    raw = ('{"emotion":"happy","motion":"wave","speech":"'
           + COMPLETE + '明日も晴れるといいな"}')
    llm, tts = StubLLM(raw), StubTTS()
    orch, _hub = make_orchestrator(llm, tts)
    orch._lead.llm_fallback = StubLLM(RAW)

    response = await orch._generate_and_speak("sys")

    assert response is not None
    assert tts.calls == [COMPLETE, "明日も晴れるといいな"]
    assert orch._lead.llm is llm              # 切り替わっていない


# ── 3. 分岐の固定: spoke + stream_error で判定が呼ばれる ─────

def _fake_streaming(result: _StreamSpeakResult):
    async def fake(system_prompt, messages, agent=None, allow_intro=False,
                   temperature=None):
        return result
    return fake


@pytest.mark.asyncio
async def test_spoke_with_stream_error_invokes_failover_check():
    """spoke でも stream_error があれば _maybe_immediate_failover が
    呼ばれ、戻り値は従来どおり発話した応答"""
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    agent = orch._lead
    calls = []

    async def recorder(agent_, llm_):
        calls.append(agent_.key)

    orch._maybe_immediate_failover = recorder
    orch._speak_streaming = _fake_streaming(_StreamSpeakResult(
        spoke=True, stream_error="ReadTimeout",
        response=LLMResponse(speech=COMPLETE), spoken=[COMPLETE]))

    result = await orch._generate_and_speak("sys", agent, route="idle")

    assert result is not None
    assert calls == [agent.key]


@pytest.mark.asyncio
async def test_spoke_without_stream_error_skips_failover_check():
    """対照: spoke + stream_error なしでは判定は呼ばれない"""
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    agent = orch._lead
    calls = []

    async def recorder(agent_, llm_):
        calls.append(agent_.key)

    orch._maybe_immediate_failover = recorder
    orch._speak_streaming = _fake_streaming(_StreamSpeakResult(
        spoke=True, stream_error="",
        response=LLMResponse(speech=COMPLETE), spoken=[COMPLETE]))

    result = await orch._generate_and_speak("sys", agent, route="idle")

    assert result is not None
    assert calls == []
