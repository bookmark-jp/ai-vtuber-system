"""テーマ言及の変換率 第1段（2026-11-24 mention2）の回帰テスト

improvement-plan2 §1 の対策:
  - 案1: 帰属・配送の是正。pending の解決は「指示を載せた生成」が
    放送されたときにだけ行い、プリフェッチ破棄等で生成が落ちた場合は
    missed に数えず引き継ぐ（carries）。生成ごとの指示有無はログと
    gen_report に残る
  - 案2: 言及指示は system prompt 末尾ではなく、messages の最終尾
    （履歴の後ろ、生成直前）へ独立したメッセージとして足す

外部サービスには依存せず、スタブで検証する（実リクエストは行わない）。
"""
from __future__ import annotations

from backend.knowledge.topic_planner import Topic, TopicPlanner
from backend.models import LLMResponse
from helpers import RAW, StubLLM, StubTTS, make_orchestrator

THEME = "ブラックフライデー"


def make_planner(**kw) -> TopicPlanner:
    args = dict(
        news=None,
        search=None,
        keyword_provider=lambda: [],
        theme_provider=lambda: THEME,
        memory_provider=lambda: {
            "text": "先週の配信で視聴者と雑談した思い出の記録です"},
        state_path="",
    )
    args.update(kw)
    return TopicPlanner(**args)


def theme_topic(resumed: bool = False) -> Topic:
    return Topic(kind="theme", label="テーマ", query=THEME,
                 resumed=resumed)


def scheduling(planner: TopicPlanner) -> dict:
    return planner.status()["stream_theme"]["mention_scheduling"]


def speak(planner: TopicPlanner, text: str, kind: str = "",
          mention_id=None) -> None:
    planner.note_speech(idle=True, text=text, kind=kind,
                        mention_id=mention_id)


# ── 案1: 帰属（解決は指示を載せた生成の放送でのみ） ──────────

class TestMentionAttribution:
    def test_carrier_broadcast_fulfills(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        pid = planner.mention_pending_id
        assert pid > 0
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme",
              mention_id=pid)
        st = scheduling(planner)
        assert st["fulfilled"] == 1
        assert st["missed"] == 0
        assert st["pending"] is False

    def test_carrier_broadcast_without_theme_misses(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        speak(planner, "テーマに触れない話題発話です", kind="theme",
              mention_id=pid)
        st = scheduling(planner)
        assert st["missed"] == 1
        assert st["fulfilled"] == 0

    def test_non_carrier_speech_does_not_resolve_missed(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        # 指示を載せていない生成（mention_id=0）の話題発話では
        # missed に解決しない（最終ランの帰属の欠陥の再現防止）
        speak(planner, "テーマに触れないニュース発話です", kind="news",
              mention_id=0)
        st = scheduling(planner)
        assert st["missed"] == 0
        assert st["pending"] is True
        # その後、指示を載せた生成が放送されれば解決する
        speak(planner, "テーマに触れない話題発話です", kind="theme",
              mention_id=pid)
        assert scheduling(planner)["missed"] == 1

    def test_stale_id_does_not_resolve(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        speak(planner, "テーマに触れない話題発話です", kind="theme",
              mention_id=pid + 99)
        st = scheduling(planner)
        assert st["missed"] == 0
        assert st["pending"] is True

    def test_natural_mention_clears_pending_without_fulfilled(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        # 指示を載せていない生成が自然に言及した: 目的は達成された
        # ので pending は下りるが、変換には数えない
        speak(planner, f"そういえば{THEME}が近いね", kind="news",
              mention_id=0)
        st = scheduling(planner)
        assert st["fulfilled"] == 0
        assert st["missed"] == 0
        assert st["pending"] is False
        assert planner.status()["stream_theme"]["mentions"] == 1

    def test_reissue_keeps_same_id_and_new_schedule_increments(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid1 = planner.mention_pending_id
        planner.mention_directive(theme_topic(resumed=True))
        assert planner.mention_pending_id == pid1
        assert scheduling(planner)["scheduled"] == 1
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme",
              mention_id=pid1)
        # 間隔を空けて再スケジュールすると id が増える
        for _ in range(9):
            speak(planner, "テーマと関係ない発話です", kind="news",
                  mention_id=0)
        planner.mention_directive(theme_topic(resumed=True))
        assert planner.mention_pending_id > pid1


# ── 案1: 破棄は missed にせず引き継ぐ ────────────────────────

class TestMentionCarryOver:
    def test_discard_carries_without_missed(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        planner.note_mention_discarded(pid, "topic saturation")
        st = scheduling(planner)
        assert st["carries"] == 1
        assert st["missed"] == 0
        assert st["pending"] is True
        # 引き継がれた指示は次の生成の放送で解決できる
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme",
              mention_id=pid)
        assert scheduling(planner)["fulfilled"] == 1

    def test_discard_with_stale_id_is_ignored(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        planner.note_mention_discarded(pid + 99, "topic saturation")
        assert scheduling(planner)["carries"] == 0

    def test_discard_without_pending_is_ignored(self):
        planner = make_planner()
        planner.note_mention_discarded(1, "topic saturation")
        assert scheduling(planner)["carries"] == 0

    def test_status_shape_has_carries_and_pending_id(self):
        planner = make_planner()
        planner.mention_directive(theme_topic())
        st = scheduling(planner)
        assert st["carries"] == 0
        assert st["pending_id"] == planner.mention_pending_id


# ── 案2: 指示文の形（独立メッセージとして渡せること） ────────

class TestDirectiveTextShape:
    def test_directive_has_no_leading_blank_lines(self):
        planner = make_planner()
        directive = planner.mention_directive(theme_topic())
        assert directive is not None
        assert directive.startswith("## ")
        assert THEME in directive


# ── Orchestrator 配線（案1/案2） ─────────────────────────────

class CapturingLLM(StubLLM):
    """generate に渡された (system_prompt, messages) を記録する"""

    def __init__(self, raw: str):
        super().__init__(raw, streaming=False)
        self.seen: list = []

    async def generate(self, system_prompt, messages, *, route="respond",
                       temperature=None):
        self.seen.append((system_prompt, list(messages)))
        return await super().generate(system_prompt, messages,
                                      route=route, temperature=temperature)


class TestOrchestratorWiring:
    def test_take_directive_returns_text_and_id(self):
        orch, _ = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._planner = make_planner()
        text, mid = orch._take_mention_directive(theme_topic())
        assert text is not None and THEME in text
        assert mid == orch._planner.mention_pending_id > 0

    def test_take_directive_without_planner(self):
        orch, _ = make_orchestrator(StubLLM(RAW), StubTTS())
        orch._planner = None
        assert orch._take_mention_directive(theme_topic()) == (None, 0)

    async def test_directive_goes_to_messages_tail_not_system(self):
        llm = CapturingLLM(RAW)
        orch, _ = make_orchestrator(llm, StubTTS())
        orch._planner = make_planner()
        text, mid = orch._take_mention_directive(theme_topic())
        agent = orch._lead
        agent.log.add_partner("Character2", "さっきの相方の発話です")
        gen_report: dict = {}
        resp = await orch._generate_and_speak(
            "SYSTEM PROMPT", agent, route="idle",
            mention_directive=text, mention_id=mid,
            gen_report=gen_report)
        assert resp is not None
        system_arg, messages = llm.seen[-1]
        # 案2: system prompt には連結されず、履歴の後ろに独立した
        # メッセージとして付く
        assert "テーマへの言及" not in system_arg
        assert messages[-1].role == "user"
        assert "テーマへの言及" in messages[-1].content
        assert THEME in messages[-1].content
        # 履歴そのものは書き換わらない（指示は生成ぶんだけ）
        assert all("テーマへの言及" not in m.content
                   for m in agent.log.get_messages())
        # 生成ごとの指示有無が gen_report に残る（案1の計測）
        assert gen_report.get("mention_id") == mid

    async def test_no_directive_keeps_messages_unchanged(self):
        llm = CapturingLLM(RAW)
        orch, _ = make_orchestrator(llm, StubTTS())
        agent = orch._lead
        agent.log.add_partner("Character2", "さっきの相方の発話です")
        resp = await orch._generate_and_speak(
            "SYSTEM PROMPT", agent, route="idle")
        assert resp is not None
        _, messages = llm.seen[-1]
        assert messages == agent.log.get_messages()

    async def test_prefetch_generation_also_uses_messages_tail(self):
        llm = CapturingLLM(RAW)
        orch, _ = make_orchestrator(llm, StubTTS())
        orch._planner = make_planner()
        text, mid = orch._take_mention_directive(theme_topic())
        agent = orch._lead
        resp, _actions = await orch._generate_idle_response(
            "SYSTEM PROMPT", agent, gen_report={},
            mention_directive=text, mention_id=mid)
        assert resp is not None
        system_arg, messages = llm.seen[-1]
        assert "テーマへの言及" not in system_arg
        assert "テーマへの言及" in messages[-1].content

    def test_prefetch_discard_carries_mention(self):
        orch, _ = make_orchestrator(StubLLM(RAW), StubTTS())
        planner = make_planner()
        orch._planner = planner
        planner.mention_directive(theme_topic())
        pid = planner.mention_pending_id
        # 期限切れのプリフェッチとして仕込み、取り出しで破棄させる
        orch._prefetched = {
            "at": 0.0,
            "agent_key": orch._lead.key,
            "topic": theme_topic(),
            "response": LLMResponse(
                speech=f"{THEME}のセールが楽しみだね"),
            "actions": [],
            "premise_speech": "",
            "mention_id": pid,
        }
        assert orch._take_prefetched(orch._lead) is None
        st = scheduling(planner)
        # 破棄は missed に数えず、引き継ぎとして数える
        assert st["missed"] == 0
        assert st["carries"] == 1
        assert st["pending"] is True
