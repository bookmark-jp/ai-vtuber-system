"""知見取り込み実験2（transfer-exp、2026-11-24）感情分類→モーション連動の回帰テスト

報告書 transfer-exp-20261124/REPORT.md の決定:
- 発話の1文目をキーワード規則ベースの分類器（desktop-companion
  EmotionClassifier 移植、LLM フォールバックなし）で分類する
- 非 neutral（happy/sad/angry/surprised）なら、バックエンドが
  speech_start に emotion_cls を付け、フロントが感情クリップを
  LLM モーションより優先表示する
- 「えっへん」は Character1の口癖として surprised から除外するガード必須
- config フラグ avatar.emotion_motion_override（既定は有効）で切替可能
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from helpers import StubLLM, StubTTS, make_orchestrator
from backend.avatar import video as video_util
from backend.avatar.ws_hub import WebSocketHub
from backend.config import AvatarConfig, VideoAvatarConfig
from backend.emotion_classifier import (
    OVERRIDE_EMOTIONS,
    classify,
    classify_speech_head,
    first_sentence,
)
from backend.orchestrator import Orchestrator


# ── 分類器（規則と優先順） ─────────────────────────────────────

@pytest.mark.parametrize("text,want", [
    ("やったー！嬉しい！", "happy"),
    ("今日は悲しいなあ", "sad"),
    ("ええっ、本当なの？", "surprised"),
    ("びっくりしたー", "surprised"),
    ("もう、怒ったぞ", "angry"),
    ("うーん、どうしようかな", "thinking"),
    ("今日は普通の天気だね", "neutral"),
    ("", "neutral"),
])
def test_classifier_rules(text, want):
    assert classify(text) == want


def test_classifier_priority_happy_before_surprised():
    # 参照実装の優先順どおり、happy のキーワードが先に当たる
    assert classify("えっ、すごい！") == "happy"


def test_ehhen_guard():
    # 口癖「えっへん」は surprised にしない
    assert classify("えっへん、ボクに任せなさい") == "neutral"
    assert classify("えっへん") == "neutral"
    # ガードは他の規則を妨げない
    assert classify("えっへん！すごいでしょ") == "happy"
    # 本物の驚きは従来どおり拾う
    assert classify("えっ、マジで？") == "surprised"


def test_first_sentence_split():
    assert first_sentence("一つ目。二つ目！三つ目") == "一つ目。"
    assert first_sentence("区切りなし") == "区切りなし"
    assert first_sentence("") == ""


def test_classify_speech_head_uses_first_sentence_only():
    # 2文目以降の感情キーワードでは分類しない（実運用の制約どおり）
    assert classify_speech_head("今日は普通の日だよ。でもやったー！") == "neutral"
    assert classify_speech_head("やったー！今日は普通の日だよ。") == "happy"


def test_override_emotions_membership():
    assert OVERRIDE_EMOTIONS == frozenset({"happy", "sad", "angry", "surprised"})
    assert "thinking" not in OVERRIDE_EMOTIONS
    assert "neutral" not in OVERRIDE_EMOTIONS


# ── オーケストレータの判定ヘルパ ───────────────────────────────

def _agent(override: bool):
    return SimpleNamespace(
        avatar=AvatarConfig(video=VideoAvatarConfig(
            emotion_motion_override=override)))


def test_emotion_cls_for_flag_on():
    f = Orchestrator._emotion_cls_for
    assert f(_agent(True), "やったー！嬉しい！") == "happy"
    assert f(_agent(True), "ええっ、本当？") == "surprised"
    # neutral / thinking は優先表示の対象外
    assert f(_agent(True), "今日は普通の日だよ") is None
    assert f(_agent(True), "うーん、どうしよう") is None
    # 1文目だけを見る
    assert f(_agent(True), "普通の日だよ。やったー！") is None


def test_emotion_cls_for_flag_off():
    f = Orchestrator._emotion_cls_for
    assert f(_agent(False), "やったー！嬉しい！") is None


# ── WebSocketHub のメッセージ形状 ───────────────────────────────

def _capture_hub():
    hub = WebSocketHub()
    sent = []

    async def fake_broadcast(channel, data):
        sent.append((channel, data))

    hub.broadcast = fake_broadcast
    return hub, sent


def test_speech_start_includes_emotion_cls():
    hub, sent = _capture_hub()
    asyncio.run(hub.send_speech_start("やったー！", "happy",
                                      emotion_cls="happy",
                                      character="Character1"))
    avatar_msgs = [d for ch, d in sent if ch == "avatar"]
    assert avatar_msgs[0]["emotion_cls"] == "happy"


def test_speech_start_omits_emotion_cls_by_default():
    hub, sent = _capture_hub()
    asyncio.run(hub.send_speech_start("普通の文", "neutral",
                                      character="Character1"))
    avatar_msgs = [d for ch, d in sent if ch == "avatar"]
    assert "emotion_cls" not in avatar_msgs[0]


# ── avatar_config ペイロード ────────────────────────────────────

def test_video_payload_carries_override_flag(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        '{"character": "Character1", "idle": [], "motion_map": {},'
        ' "emotion_map": {"happy": []}}', encoding="utf-8")
    cfg_off = SimpleNamespace(catalog_path=str(catalog),
                              emotion_motion_override=False)
    assert video_util.payload(cfg_off, tmp_path)["emotion_motion_override"] is False
    cfg_on = SimpleNamespace(catalog_path=str(catalog),
                             emotion_motion_override=True)
    assert video_util.payload(cfg_on, tmp_path)["emotion_motion_override"] is True
    # 属性が無い旧設定オブジェクトでは既定（有効）に倒す
    cfg_plain = SimpleNamespace(catalog_path=str(catalog))
    assert video_util.payload(cfg_plain, tmp_path)["emotion_motion_override"] is True


def test_config_default_override_enabled():
    assert VideoAvatarConfig().emotion_motion_override is True


# ── 発話経路の統合（FakeHub で speech_start を観測） ────────────

def _speech_starts(hub):
    return [d for kind, d in hub.events if kind == "speech_start"]


async def _speak(orch, raw):
    return await orch._generate_and_speak("sys")


def test_streaming_speech_start_carries_emotion_cls():
    raw = ('{"emotion":"happy","motion":"wave",'
           '"speech":"やったー！嬉しいな。今日は普通の日だよ。"}')
    orch, hub = make_orchestrator(StubLLM(raw), StubTTS())
    asyncio.run(_speak(orch, raw))
    starts = _speech_starts(hub)
    assert starts, "speech_start が送られていない"
    assert starts[0].get("emotion_cls") == "happy"


def test_streaming_no_emotion_cls_for_neutral_head():
    raw = ('{"emotion":"neutral","motion":"nod",'
           '"speech":"今日は普通の日だよ。でもやったー！嬉しい。"}')
    orch, hub = make_orchestrator(StubLLM(raw), StubTTS())
    asyncio.run(_speak(orch, raw))
    starts = _speech_starts(hub)
    assert starts, "speech_start が送られていない"
    assert all("emotion_cls" not in d for d in starts)


def test_streaming_flag_off_suppresses_emotion_cls():
    raw = ('{"emotion":"happy","motion":"wave",'
           '"speech":"やったー！嬉しいな。"}')
    orch, hub = make_orchestrator(StubLLM(raw), StubTTS())
    orch._cfg.avatar.video.emotion_motion_override = False
    asyncio.run(_speak(orch, raw))
    starts = _speech_starts(hub)
    assert starts, "speech_start が送られていない"
    assert all("emotion_cls" not in d for d in starts)
