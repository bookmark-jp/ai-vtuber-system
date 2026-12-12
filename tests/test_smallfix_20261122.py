# -*- coding: utf-8 -*-
"""smallfix（2026-11-22）: 2時間検証ランで残った小物3件の回帰テスト。

1. テーマ言及カウンタの取りこぼし: ストリーミング発話が「1文目を
   放送した後に後続文の反復ブロックで打ち切られた」場合、放送済み
   部分が _after_speech を素通りし、プランナーの言及計数（note_speech）
   に届かなかった。放送された発話は必ず _after_speech の一元経路で
   記録されることを固定する（戻り値 None の意味論は不変）。
2. 任期ログの表記: reached 側の speeches（チェーン集計）と completed
   側の speeches（弧自身）が同名で対で読めなかった。chain_speeches /
   arc_speeches に分離し、締め発話には専用マーカー行が出ることを固定。
3. §3-C3 の観測手段: build_idle_memory が注入した記憶とフィルタで
   除外した記憶を recent_injection_status / knowledge_status から
   見られることを固定する。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from backend.config import AppConfig
from backend.ensemble.agent import CharacterAgent
from backend.knowledge.models import WebDocument
from backend.knowledge.topic_planner import Topic, TopicPlanner
from backend.models import LLMResponse
from backend.orchestrator import Orchestrator, _StreamSpeakResult
from helpers import StubLLM, StubTTS, make_orchestrator


# ── 1. 言及カウンタのカバレッジ ─────────────────────────────

THEME = "ブラックフライデー"
MENTION = "ブラックフライデーのセール情報がたっぷり見つかったよ！"


def _planner_with_theme() -> TopicPlanner:
    return TopicPlanner(state_path="", theme_provider=lambda: THEME)


def _fake_streaming(result: _StreamSpeakResult):
    async def fake(system_prompt, messages, agent=None, allow_intro=False,
                   temperature=None):
        return result
    return fake


@pytest.mark.asyncio
async def test_partial_blocked_streaming_is_recorded_and_counted():
    """放送済み＋後続ブロックの発話が記録され、言及も計数される"""
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    planner = _planner_with_theme()
    orch._planner = planner
    agent = orch._lead
    orch._speak_streaming = _fake_streaming(_StreamSpeakResult(
        spoke=True, blocked="repeat speech",
        response=LLMResponse(speech=MENTION), spoken=[MENTION]))

    result = await orch._generate_and_speak("sys", agent, route="idle")

    # 呼び出し側の意味論は従来どおり（ブロックは None）
    assert result is None
    # しかし放送された発話は記録され、テーマ言及も計数される
    assert agent.speak_count == 1
    assert planner._theme_stat_speeches == 1
    assert planner._theme_stat_mentions == 1
    # ブロック自体も従来どおり数える（記録の streak リセット後に加算）
    assert orch._block_streak[agent.key] == 1


@pytest.mark.asyncio
async def test_fully_blocked_streaming_is_not_recorded():
    """1文も放送されていないブロックは記録されない（従来どおり）"""
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    planner = _planner_with_theme()
    orch._planner = planner
    agent = orch._lead
    orch._speak_streaming = _fake_streaming(_StreamSpeakResult(
        spoke=False, blocked="repeat speech", response=None))

    result = await orch._generate_and_speak("sys", agent, route="idle")

    assert result is None
    assert agent.speak_count == 0
    assert planner._theme_stat_speeches == 0
    assert planner._theme_stat_mentions == 0


@pytest.mark.asyncio
async def test_successful_streaming_not_recorded_inside():
    """成功経路の記録は従来どおり呼び出し側の _after_speech が担う
    （二重記録にならないこと）"""
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    planner = _planner_with_theme()
    orch._planner = planner
    agent = orch._lead
    orch._speak_streaming = _fake_streaming(_StreamSpeakResult(
        spoke=True, blocked="",
        response=LLMResponse(speech=MENTION), spoken=[MENTION]))

    result = await orch._generate_and_speak("sys", agent, route="idle")

    assert result is not None
    assert agent.speak_count == 0
    assert planner._theme_stat_mentions == 0


# ── 2. 任期ログの表記 ───────────────────────────────────────

TITLE = "新型ロボットが発表"
FOLLOWUP = WebDocument(title="新型ロボットが発表 続報まとめ",
                       url="https://a.com/robot2", snippet="続報",
                       source="google_news", site="テスト")


class _FakeSearch:
    last_error = ""

    def __init__(self, docs=None):
        self._docs = docs or []

    async def search(self, query, limit=None, use_cache=True):
        return list(self._docs)


class _FakeNews:
    def __init__(self, docs):
        self._docs = list(docs)

    def unused_items(self):
        return list(self._docs)

    def mark_used(self, doc):
        self._docs = [d for d in self._docs if d.key != doc.key]


def _make_planner(**kw) -> TopicPlanner:
    args = dict(
        news=None, search=None,
        keyword_provider=lambda: [],
        theme_provider=lambda: "",
        memory_provider=lambda: {"text": "思い出の記録です"},
        state_path="",
        topic_tenure_speeches=6, topic_tenure_sec=1200.0,
        topic_tenure_cooldown_sec=1800.0, topic_tenure_window_sec=1800.0,
    )
    args.update(kw)
    return TopicPlanner(**args)


def _ledger(title, n):
    import time
    now = time.time()
    return [{"kind": "news", "title": title, "query": title,
             "at": now - i * 10} for i in range(n)]


def _open_thread(planner, title=TITLE, speeches=2):
    import time
    now = time.time()
    key = planner._arc_key_for(title, title)
    planner._thread = {
        "kind": "news", "title": title, "query": title,
        "arc_key": key, "speeches": speeches, "continuations": 0,
        "started_at": now - 60, "at": now - 5, "closing": False,
    }
    return key


def _by_event(logs, event):
    return [e for e in logs if e.get("event") == event]


@pytest.mark.asyncio
async def test_tenure_logs_distinguish_chain_and_arc_speeches():
    """締め材料なしの tenure 完遂で、到達→完遂→除外が対で読める"""
    planner = _make_planner(news=_FakeNews([]), search=_FakeSearch([]))
    _open_thread(planner, speeches=2)
    planner._ledger = _ledger(TITLE, 6)

    with capture_logs() as logs:
        await planner.plan()

    reached = _by_event(logs, "topic tenure reached")
    assert len(reached) == 1
    assert reached[0]["chain_speeches"] == 6
    assert "speeches" not in reached[0]

    completed = _by_event(logs, "topic arc completed")
    assert len(completed) == 1
    assert completed[0]["arc_speeches"] == 2        # 弧自身の発話数
    assert completed[0]["chain_speeches"] == 6      # チェーン集計
    assert completed[0]["closing_speech"] is False  # 締め発話なしで閉じた
    assert "speeches" not in completed[0]

    excluded = _by_event(logs, "topic tenure exclusion registered")
    assert len(excluded) == 1
    assert excluded[0]["chain_speeches"] == 6
    assert "speeches" not in excluded[0]


@pytest.mark.asyncio
async def test_closing_speech_has_marker_log():
    """締め発話が実際に喋れたら、識別できる専用ログ行が出る"""
    planner = _make_planner(news=_FakeNews([FOLLOWUP]),
                            search=_FakeSearch([]))
    _open_thread(planner, speeches=2)
    planner._ledger = _ledger(TITLE, 6)

    topic = await planner.plan()
    assert topic is not None and topic.arc_stage == "close"
    with capture_logs() as logs:
        planner.commit(topic)

    closing = _by_event(logs, "topic arc closing speech")
    assert len(closing) == 1
    assert closing[0]["tenure"] is True
    assert isinstance(closing[0]["arc_speeches"], int)

    completed = _by_event(logs, "topic arc completed")
    assert len(completed) == 1
    assert "arc_speeches" in completed[0]
    assert "speeches" not in completed[0]


# ── 3. §3-C3 の観測手段 ─────────────────────────────────────

class _Entry:
    def __init__(self, id, text):
        self.id = id
        self.text = text


class _Store:
    def __init__(self, entries):
        self._entries = entries

    def sample_recent(self, limit=5):
        return list(self._entries[:limit])


TOPIC_TEXT = "お菓子作りの思い出の本文です"
OTHERS = ["別の記憶Aです", "別の記憶Bです", "別の記憶Cです"]


def _bare_agent(store, entries_limit=2) -> CharacterAgent:
    agent = CharacterAgent.__new__(CharacterAgent)
    agent.long_term_memory = None
    agent.memory_store = store
    agent._topic_planner = None
    agent._last_recent_injection = {}
    orch = SimpleNamespace(idle_episodic_entries=entries_limit,
                           idle_core_memory_chars=4000)
    agent.app = SimpleNamespace(orchestrator=orch)
    return agent


def _commit_memory_topic(planner, text):
    topic = Topic(kind="memory", label="記憶からの話題", documents=[
        WebDocument(title="タイトル", snippet=text, source="memory")])
    planner.commit(topic)


def test_injection_status_shows_filtered_and_injected():
    entries = [_Entry(1, TOPIC_TEXT)] + [
        _Entry(i + 2, t) for i, t in enumerate(OTHERS)]
    agent = _bare_agent(_Store(entries))
    planner = TopicPlanner(state_path="")
    _commit_memory_topic(planner, TOPIC_TEXT)
    agent.set_topic_planner(planner)

    agent.build_idle_memory()
    status = agent.recent_injection_status()

    assert status["filtered_count"] == 1
    assert [f["id"] for f in status["filtered"]] == [1]
    injected_ids = [e["id"] for e in status["injected"]]
    assert 1 not in injected_ids
    assert injected_ids == [2, 3]  # 枠は別の記憶で埋まる


def test_injection_status_without_planner_filters_nothing():
    entries = [_Entry(1, TOPIC_TEXT), _Entry(2, OTHERS[0])]
    agent = _bare_agent(_Store(entries))

    agent.build_idle_memory()
    status = agent.recent_injection_status()

    assert status["filtered_count"] == 0
    assert [e["id"] for e in status["injected"]] == [1, 2]


def test_injection_status_caps_filtered_list():
    texts = [f"話題化した記憶その{i}の本文です" for i in range(25)]
    entries = [_Entry(i + 1, t) for i, t in enumerate(texts)]
    agent = _bare_agent(_Store(entries), entries_limit=30)
    planner = TopicPlanner(state_path="")
    for t in texts:
        _commit_memory_topic(planner, t)
    agent.set_topic_planner(planner)

    agent.build_idle_memory()
    status = agent.recent_injection_status()

    assert status["filtered_count"] == 25
    assert len(status["filtered"]) == 20  # 一覧は上限つき
    assert status["injected"] == []


def test_knowledge_status_exposes_recent_injection():
    orch, _hub = make_orchestrator(StubLLM("{}"), StubTTS())
    status = orch.knowledge_status()
    assert "recent_memory_injection" in status
    per_agent = status["recent_memory_injection"]
    assert set(per_agent) == {a.key for a in orch._agents}
    assert all(isinstance(v, dict) for v in per_agent.values())
