"""第4段（実視聴者負荷試験）の仕様変更2件の固定テスト（2026-11-23）

1. NGワードのコメントでも反応は返す。ただしNGワードの話題自体は発話の
   題材に使わない（生成プロンプト・会話履歴へ本文を渡さない）。
   ポイントは付けない（来訪記録のみ）。スパチャがNGの場合も同じ。
   同一文の再送（連投）は従来どおり duplicate で落とす。
2. TTL切れで拾われなかったコメントの件数を数える指標
   （Orchestrator._comments_ttl_expired → status_snapshot）。

あわせて、負荷試験ハーネスの忠実度（MockSource のチャンネルID安定化と
factory のシナリオ差し込み）もここで固定する。
"""
import asyncio
import json
import time
from datetime import datetime
from typing import AsyncIterator

from backend.config import CommentFilterConfig
from backend.models import Comment
from backend.orchestrator import _QueueItem
from backend.selection.comment_triage import CommentTriage
from backend.sources.base import CommentSource
from helpers import RAW, StubLLM, StubTTS, make_orchestrator

NAMES = ["Character1", "Character2"]
NG_WORD = "禁止ワード"
NG_TEXT = "禁止ワードの株価の話をしようよ"


def make_comment(msg: str, author: str = "視聴者A", channel: str = "chA",
                 **kw) -> Comment:
    return Comment(id="c", author=author, author_channel_id=channel,
                   message=msg, timestamp=datetime.now(), **kw)


def make_triage(rng=None, **cfgkw):
    cfg = CommentFilterConfig(**cfgkw)
    now = [1000.0]
    triage = CommentTriage(cfg, NAMES, rng=rng or (lambda: 0.0),
                           clock=lambda: now[0])
    return triage, now


# ── トリアージ: NG反応分岐 ──────────────────────────────────

class TestNgReactionTriage:
    def test_ng_is_picked_as_reaction(self):
        triage, _ = make_triage(ng_words=[NG_WORD])
        r = triage.evaluate(make_comment(NG_TEXT), score=3.5, queue_size=0)
        assert r.picked and r.category == "ng_reaction" and r.ng_reaction

    def test_ng_superchat_is_reaction_not_always(self):
        triage, _ = make_triage(ng_words=[NG_WORD])
        r = triage.evaluate(
            make_comment("禁止ワードだけど応援！", is_superchat=True,
                         superchat_amount=5000),
            score=10.0, queue_size=0)
        assert r.picked and r.category == "ng_reaction" and r.ng_reaction

    def test_ng_resend_within_window_is_duplicate(self):
        triage, _ = make_triage(ng_words=[NG_WORD])
        r1 = triage.evaluate(make_comment(NG_TEXT), score=3.5, queue_size=0)
        assert r1.category == "ng_reaction"
        r2 = triage.evaluate(make_comment(NG_TEXT), score=3.5, queue_size=0)
        assert not r2.picked and r2.category == "duplicate"

    def test_ng_resend_after_window_is_reaction_again(self):
        triage, now = make_triage(ng_words=[NG_WORD])
        triage.evaluate(make_comment(NG_TEXT), score=3.5, queue_size=0)
        now[0] += 61.0  # duplicate_window_sec=60 を過ぎる
        r = triage.evaluate(make_comment(NG_TEXT), score=3.5, queue_size=0)
        assert r.picked and r.category == "ng_reaction"

    def test_ng_from_other_author_is_reaction(self):
        triage, _ = make_triage(ng_words=[NG_WORD])
        triage.evaluate(make_comment(NG_TEXT, author="視聴者A", channel="chA"),
                        score=3.5, queue_size=0)
        r = triage.evaluate(make_comment(NG_TEXT, author="視聴者B", channel="chB"),
                            score=3.5, queue_size=0)
        assert r.picked and r.category == "ng_reaction"


# ── Orchestrator 結合 ───────────────────────────────────────

class FakeSource(CommentSource):
    def __init__(self, comments: list[Comment]):
        self._comments = comments

    async def start(self, video_id: str) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def comments(self) -> AsyncIterator[Comment]:
        for c in self._comments:
            yield c

    @property
    def is_healthy(self) -> bool:
        return True


async def run_ingest(orch, comments):
    orch._source = FakeSource(comments)
    orch._running = True
    task = asyncio.create_task(orch._comment_ingest_loop())
    await asyncio.wait_for(task, timeout=10)


class CapturingLLM(StubLLM):
    """生成へ渡された system_prompt と messages を記録する StubLLM"""

    def __init__(self, raw: str):
        super().__init__(raw)
        self.prompts: list[str] = []
        self.message_sets: list[list] = []

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None):
        self.prompts.append(system_prompt)
        self.message_sets.append(messages)
        return await super().generate(system_prompt, messages, route=route,
                                      temperature=temperature)

    async def generate_stream(self, system_prompt, messages, *,
                              route="respond", temperature=None):
        self.prompts.append(system_prompt)
        self.message_sets.append(messages)
        async for chunk in super().generate_stream(
                system_prompt, messages, route=route, temperature=temperature):
            yield chunk


class TestNgReactionOrchestrator:
    async def test_ingest_enqueues_ng_with_flag_and_masks_panel(self):
        orch, hub = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._cfg.comment_filter.ng_words = [NG_WORD]
        await run_ingest(orch, [make_comment(NG_TEXT)])
        assert orch._comment_queue.qsize() == 1
        item = orch._comment_queue.get_nowait()
        assert item.ng_reaction is True
        # 発言表示欄へ送るペイロードでは本文がマスクされている
        sent = [c for kind, c in hub.events if kind == "comment"]
        assert sent and sent[0]["message"] == "（コメント）"
        assert NG_WORD not in json.dumps(sent, ensure_ascii=False)

    async def test_reaction_prompt_and_history_have_no_ng_text(self):
        llm = CapturingLLM(RAW)
        orch, _hub = make_orchestrator(llm, StubTTS())
        orch._cfg.comment_filter.ng_words = [NG_WORD]
        comment = make_comment(NG_TEXT, author="視聴者NG", channel="chNG")
        await orch._process_comment(comment, ng_reaction=True)

        assert llm.prompts, "生成が呼ばれていない"
        joined_prompts = "\n".join(llm.prompts)
        # 本文・NGワード・題材化しうる固有語はプロンプトに無い
        assert NG_WORD not in joined_prompts
        assert "株価" not in joined_prompts
        # 著者名と「内容に触れない」指示は入っている
        assert "視聴者NG" in joined_prompts
        assert "内容には触れない" in joined_prompts
        # どのキャラの会話履歴にもコメント本文が入っていない
        for agent in orch._agents:
            for msg in agent.log.get_messages():
                assert NG_WORD not in msg.content
                assert "株価" not in msg.content

    async def test_reaction_awards_no_points_beyond_visit(self):
        orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._cfg.comment_filter.ng_words = [NG_WORD]
        await orch._process_comment(
            make_comment(NG_TEXT, author="視聴者NG", channel="chNG"),
            ng_reaction=True)
        profile = orch._viewer_store.get_profile("視聴者NG")
        # 来訪10のみ（コメント2・拾われた3 は付かない）
        assert profile.points == 10
        assert profile.visit_count == 1

    async def test_ng_superchat_awards_no_superchat_points(self):
        orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._cfg.comment_filter.ng_words = [NG_WORD]
        await orch._process_comment(
            make_comment("禁止ワードだけど応援！", author="視聴者SC",
                         channel="chSC", is_superchat=True,
                         superchat_amount=5000),
            ng_reaction=True)
        profile = orch._viewer_store.get_profile("視聴者SC")
        # スパチャでも来訪10のみ（通常応答なら 10+2+15+3=30 になる）
        assert profile.points == 10


# ── TTL切れ指標 ─────────────────────────────────────────────

class TestTtlExpiredMetric:
    async def test_expired_comment_is_counted_and_unrecorded(self):
        orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._cfg.orchestrator.comment_ttl_sec = 120
        comment = make_comment("届かないコメント", author="視聴者T",
                               channel="chT")
        item = _QueueItem(priority=-2.0, seq=next(orch._queue_seq),
                          comment=comment,
                          enqueued_at=time.monotonic() - 1000.0)
        await orch._comment_queue.put(item)

        orch._running = True
        task = asyncio.create_task(orch._response_loop())
        try:
            for _ in range(50):
                await asyncio.sleep(0.1)
                if orch._comments_ttl_expired >= 1:
                    break
        finally:
            orch._running = False
            await asyncio.wait_for(task, timeout=5)

        assert orch._comments_ttl_expired == 1
        assert orch.status_snapshot()["comments_ttl_expired"] == 1
        assert orch._comment_queue.empty()
        # TTL切れは応答も記録もされない（来訪記録すら付かない現行仕様）
        assert orch._viewer_store.get_profile("視聴者T") is None

    async def test_fresh_comment_is_processed_not_counted(self):
        orch, _hub = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._cfg.orchestrator.comment_ttl_sec = 120
        comment = make_comment("こんばんは！", author="視聴者F", channel="chF")
        await orch.enqueue_comment(comment, 2.0)

        orch._running = True
        task = asyncio.create_task(orch._response_loop())
        try:
            for _ in range(50):
                await asyncio.sleep(0.1)
                if orch._viewer_store.get_profile("視聴者F") is not None:
                    break
        finally:
            orch._running = False
            await asyncio.wait_for(task, timeout=5)

        assert orch._comments_ttl_expired == 0
        profile = orch._viewer_store.get_profile("視聴者F")
        assert profile is not None and profile.points == 15  # 来訪+コメント+拾


# ── ハーネス忠実度（MockSource / factory） ──────────────────

class TestHarnessFidelity:
    async def test_mocksource_channel_id_stable_per_author(self, tmp_path):
        from backend.sources.mock_source import MockSource
        path = tmp_path / "scenario.jsonl"
        path.write_text(
            '{"author": "A", "message": "1件目", "at_sec": 0}\n'
            '{"author": "A", "message": "2件目", "at_sec": 0.05}\n'
            '{"author": "B", "message": "3件目", "at_sec": 0.1}\n',
            encoding="utf-8")
        src = MockSource(path, interval_sec=0.05, loop=False)
        await src.start("mock")
        try:
            got = []
            async for comment in src.comments():
                got.append(comment)
                if len(got) >= 3:
                    break
        finally:
            await src.stop()
        assert got[0].author_channel_id == got[1].author_channel_id
        assert got[0].author_channel_id != got[2].author_channel_id

    def test_factory_mock_scenario_env(self, monkeypatch, tmp_path):
        from backend import factory
        from backend.config import AppConfig
        from backend.sources.mock_source import MockSource
        path = tmp_path / "sc.jsonl"
        path.write_text('{"author": "A", "message": "x"}\n', encoding="utf-8")
        monkeypatch.setenv("AIVT_MOCK_SCENARIO", str(path))
        src, _ = factory.build_sources(AppConfig(), "mock")
        assert isinstance(src, MockSource)
        assert src._jsonl_path == path and src._loop is False
        monkeypatch.delenv("AIVT_MOCK_SCENARIO")
        src2, _ = factory.build_sources(AppConfig(), "mock")
        assert isinstance(src2, MockSource) and src2._jsonl_path is None
