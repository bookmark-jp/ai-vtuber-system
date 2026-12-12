"""テーマ言語化の改修（2026-11-23 theme2）の回帰テスト

improvement-plan 第1章の推奨案への対策:
  - 案B: 言及スケジューリング（閉ループ化）。TopicPlanner が言及
    計数を見て、弧の開始時／前回言及から間隔が経った最初のテーマ弧
    ／隣接話題でのみ命名の強い指示を返す。直近の言及からは近接
    ブロック、連続 missed には再試行上限と抑制がかかる
  - 案A: テーマのお題分岐にも継続フレーミングを描画し、命名の
    フレーム例を両分岐に提示する
  - ファネル指標（クォータ選択→テーマコミット→テーマ弧発話→
    言及）を status の stream_theme に追加

外部サービスには依存せず、スタブで検証する（実リクエストは行わない）。
"""
from __future__ import annotations

import time

from backend.config import AppConfig
from backend.knowledge.models import WebDocument
from backend.knowledge.topic_planner import Topic, TopicPlanner
from backend.llm.prompt_builder import build_topic_prompt

THEME = "ブラックフライデー"

BF_DOC = WebDocument(title="ブラックフライデー特集", url="https://a.com/bf",
                     snippet="セール情報", source="google_news", site="テスト")


class FakeSearch:
    """WebSearchClient のスタブ（固定の資料を返し、呼び出しを記録）"""

    last_error = ""

    def __init__(self, docs=None):
        self._docs = docs or []
        self.calls: list[str] = []

    async def search(self, query, limit=None, use_cache=True):
        self.calls.append(query)
        return list(self._docs)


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


def news_topic(query: str = "天気の話題") -> Topic:
    return Topic(kind="news", label="ニュース", query=query)


def speak(planner: TopicPlanner, text: str, kind: str = "") -> None:
    planner.note_speech(idle=True, text=text, kind=kind)


def scheduling(planner: TopicPlanner) -> dict:
    return planner.status()["stream_theme"]["mention_scheduling"]


# ── 言及スケジューリングの発火条件 ───────────────────────────

class TestMentionSchedulingFire:
    def test_arc_start_fires(self):
        planner = make_planner()
        directive = planner.mention_directive(theme_topic())
        assert directive is not None
        assert THEME in directive
        st = scheduling(planner)
        assert st["scheduled"] == 1
        assert st["pending"] is True

    def test_no_theme_no_directive(self):
        planner = make_planner(theme_provider=lambda: "")
        assert planner.mention_directive(theme_topic()) is None

    def test_disabled_no_directive(self):
        planner = make_planner(theme_mention_enabled=False)
        assert planner.mention_directive(theme_topic()) is None

    def test_unrelated_topic_no_directive(self):
        planner = make_planner()
        assert planner.mention_directive(news_topic()) is None

    def test_pending_is_reissued_without_double_count(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        # pending の間は対象の発話に同じ指示が再提示されるが、
        # scheduled は二重に数えない
        assert planner.mention_directive(theme_topic(resumed=True)) \
            is not None
        assert scheduling(planner)["scheduled"] == 1

    def test_pending_reissued_to_unrelated_topic(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        # pending の間は対象外の話題発話にも再提示される
        # （プリフェッチ破棄・強制トピック切替を跨いで指示を
        # 生かすため。発火自体は対象発話でのみ行う）
        assert planner.mention_directive(news_topic()) is not None
        assert scheduling(planner)["pending"] is True
        assert scheduling(planner)["scheduled"] == 1

    def test_interval_fires_by_speeches(self):
        planner = make_planner()
        # 弧の開始で言及させる
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme")
        # 間隔（9発話）に届くまでは、継続のテーマ話題でも促さない
        for _ in range(8):
            speak(planner, "テーマと関係ない発話です", kind="news")
        assert planner.mention_directive(theme_topic(resumed=True)) is None
        speak(planner, "テーマと関係ない発話です", kind="news")
        assert planner.mention_directive(theme_topic(resumed=True)) \
            is not None

    def test_interval_fires_by_time(self):
        planner = make_planner(theme_mention_interval_speeches=999,
                               theme_mention_interval_sec=60.0)
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme")
        # 近接ブロック（4発話）を抜けた上で、時間条件だけで発火する
        for _ in range(4):
            speak(planner, "テーマと関係ない発話です", kind="news")
        planner._mention_last_at = time.time() - 120.0
        assert planner.mention_directive(theme_topic(resumed=True)) \
            is not None

    def test_adjacent_topic_fires_on_interval(self):
        planner = make_planner()
        adjacent = news_topic(query=f"{THEME} 家電")
        # 間隔が経つ前は、隣接話題でも促さない（弧の開始ではないため）
        assert planner.mention_directive(adjacent) is None
        for _ in range(9):
            speak(planner, "テーマと関係ない発話です", kind="news")
        assert planner.mention_directive(adjacent) is not None


# ── 近接ブロック（連呼の歯止め） ─────────────────────────────

class TestMentionProximity:
    def test_recent_mention_blocks_arc_start(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme")
        # 言及から2発話しか経っていない新しい弧の開始でも促さない
        speak(planner, "別の発話です", kind="news")
        speak(planner, "別の発話です", kind="news")
        assert planner.mention_directive(theme_topic()) is None
        # 4発話経てば近接ブロックは外れる（弧の開始で発火する）
        speak(planner, "別の発話です", kind="news")
        speak(planner, "別の発話です", kind="news")
        assert planner.mention_directive(theme_topic()) is not None


# ── 解決（fulfilled / missed）と再試行上限 ──────────────────

class TestMentionResolution:
    def test_fulfilled(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme")
        st = scheduling(planner)
        assert st["fulfilled"] == 1
        assert st["missed"] == 0
        assert st["pending"] is False

    def test_missed_only_judged_on_topic_speeches(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        # 話題発話でない発話（コメント応答など）では判定しない
        speak(planner, "コメントへの応答です", kind="")
        st = scheduling(planner)
        assert st["missed"] == 0
        assert st["pending"] is True
        # pending 中は再提示先の話題発話でも判定する
        speak(planner, "ニュースの発話です", kind="news")
        st = scheduling(planner)
        assert st["missed"] == 1
        assert st["pending"] is False
        # 解決済みの pending は二重に判定しない
        speak(planner, "テーマに触れない話題発話です", kind="theme")
        st = scheduling(planner)
        assert st["missed"] == 1
        assert st["missed_streak"] == 1
        assert st["pending"] is False

    def test_retry_cap_suppresses_until_next_interval(self):
        planner = make_planner()
        # 1回目の missed
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, "テーマに触れない発話です", kind="theme")
        # 2回目の missed（連続上限=2 に到達し、抑制がかかる）
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, "テーマに触れない発話です", kind="theme")
        st = scheduling(planner)
        assert st["missed"] == 2
        assert st["missed_streak"] == 2
        # 抑制期間中は弧の開始でも促さない
        assert planner.mention_directive(theme_topic()) is None
        # 次の間隔（9発話）が満了すれば再び促せる
        for _ in range(9):
            speak(planner, "テーマと関係ない発話です", kind="news")
        assert planner.mention_directive(theme_topic()) is not None

    def test_natural_mention_resets_streak(self):
        planner = make_planner()
        assert planner.mention_directive(theme_topic()) is not None
        speak(planner, "テーマに触れない発話です", kind="theme")
        assert scheduling(planner)["missed_streak"] == 1
        # 指示なしに自然に言及されれば streak はリセットされる
        speak(planner, f"そういえば{THEME}が近いね", kind="news")
        st = scheduling(planner)
        assert st["missed_streak"] == 0
        assert planner.status()["stream_theme"]["mentions"] == 1


# ── ファネル指標 ─────────────────────────────────────────────

class TestThemeFunnel:
    async def test_quota_and_commit_are_counted(self):
        planner = make_planner(search=FakeSearch([BF_DOC]))
        topic = await planner.plan()
        assert topic.kind == "theme"
        planner.commit(topic)
        funnel = planner.status()["stream_theme"]["funnel"]
        assert funnel["quota_selected"] == 1
        assert funnel["theme_committed"] == 1

    def test_arc_speeches_and_mentions_in_funnel(self):
        planner = make_planner()
        speak(planner, f"今日は{THEME}の話をしよう", kind="theme")
        speak(planner, "テーマ弧の継続発話です", kind="theme")
        speak(planner, "別の話題の発話です", kind="news")
        funnel = planner.status()["stream_theme"]["funnel"]
        assert funnel["theme_arc_speeches"] == 2
        assert funnel["mentions"] == 1

    def test_scheduling_status_shape(self):
        planner = make_planner()
        st = scheduling(planner)
        assert st["enabled"] is True
        assert st["interval_speeches"] == 9
        assert st["proximity_speeches"] == 4
        assert st["retry_max"] == 2
        assert st["speeches_since_mention"] == 0


# ── プロンプト（案A） ────────────────────────────────────────

class TestThemePromptFraming:
    def _cfg(self) -> AppConfig:
        cfg = AppConfig()
        cfg.character.stream_theme = THEME
        return cfg

    def _prompt_topic_docs(self):
        return [WebDocument(title=f"配信テーマ: {THEME}",
                            snippet="自分の感想を交えて話す",
                            source="theme", site="配信テーマ")]

    def test_prompt_topic_has_naming_frames(self):
        prompt = build_topic_prompt(
            self._cfg(), self._prompt_topic_docs(), kind="theme",
            query=THEME)
        assert "テーマ名の言い回しは毎回変えてください" in prompt

    def test_prompt_topic_has_continuation_framing(self):
        prompt = build_topic_prompt(
            self._cfg(), self._prompt_topic_docs(), kind="theme",
            query=THEME, resumed=True,
            prev_speech="さっきのテーマ発話です")
        assert "さっき自分が話した話題の続きです" in prompt
        assert "さっきのテーマ発話です" in prompt

    def test_prompt_topic_close_framing(self):
        prompt = build_topic_prompt(
            self._cfg(), self._prompt_topic_docs(), kind="theme",
            query=THEME, resumed=True, arc_stage="close")
        assert "いったん締めくくってください" in prompt

    def test_material_theme_has_naming_frames(self):
        docs = [WebDocument(title="セール特集", url="https://a.com/2",
                            snippet="詳細", source="google_news",
                            site="テスト")]
        prompt = build_topic_prompt(self._cfg(), docs, kind="theme",
                                    query=THEME)
        assert "配信テーマに沿って" in prompt
        assert "テーマ名の言い回しは毎回変えてください" in prompt

    def test_non_theme_prompt_has_no_naming_frames(self):
        docs = [WebDocument(title="猫が惑星発見", url="https://a.com/1",
                            snippet="詳細", site="ねこ新聞")]
        prompt = build_topic_prompt(self._cfg(), docs, kind="news")
        assert "テーマ名の言い回しは毎回変えてください" not in prompt


# ── config の既定値 ──────────────────────────────────────────

class TestMentionConfigDefaults:
    def test_autonomous_topic_defaults(self):
        cfg = AppConfig()
        at = cfg.knowledge.autonomous_topic
        assert at.theme_mention_enabled is True
        assert at.theme_mention_interval_speeches == 9
        assert at.theme_mention_interval_sec == 480.0
        assert at.theme_mention_proximity_speeches == 4
        assert at.theme_mention_retry_max == 2
