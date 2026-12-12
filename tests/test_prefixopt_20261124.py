"""2026-11-24 接頭辞安定化（prefixopt）のテスト

設計（prefixopt-20261124/REPORT.md §2）:
- llm.prompt_prefix_stable=True のとき、build_system_prompt は節を
  「安定群（L0a→L0b/L1→テーマ→共演者→モーション→アンカー→形式→
  エフェクト→内心→ガード群）→可変群（L2→視聴者→記憶→直近発話）」
  の順に並べる。文面・節集合は従来と同一、群内部の相対順序も従来どおり。
- False のときは従来順（＝フラグ導入前とバイト同一）に戻る。
- 適応 num_ctx の stretch guard: 連続生成区間（前回観測から
  context_stretch_gap_sec 以内）では「下げ」だけを保留し、区間が
  切れた最初の begin_turn で通常適用する。「上げ」（溢れ対策）は
  抑制しない。
"""
from __future__ import annotations

import pytest

from backend.config import AppConfig, LLMConfig
from backend.llm.adaptive_ctx import AdaptiveContextController
from backend.llm.ollama_backend import OllamaBackend
from backend.llm.prompt_builder import build_system_prompt
from backend.memory.mind_store import MindSnapshot

TIERS = [4096, 6144, 8192, 12288, 16384]

CHARACTER_YAML = """name: テスト狐
description: |
  名前： テスト狐
  種族： 電脳妖狐
  元気な配信者です。今日も配信を頑張ります。
personality: |
  -一人称： 「ボク」
rules: ''
"""


@pytest.fixture
def cfg(tmp_path):
    c = AppConfig()
    c.character.name = "テスト狐"
    path = tmp_path / "character.yaml"
    path.write_text(CHARACTER_YAML, encoding="utf-8")
    c.character.prompt_file = str(path)
    c.character.data_dir = str(tmp_path / "data")
    c.character.stream_theme = "自作PCの話"
    c.llm.protocol = "tag"
    return c


def _mind() -> MindSnapshot:
    return MindSnapshot(
        beliefs=["早寝は大事"],
        narrative="田舎から出てきて配信を始めた。",
        mood="ごきげん",
        energy=0.6,
        interests=["自作PC"],
        focus_topic="新型GPU",
        intentions=["視聴者とGPUの話をする"],
        opinions=["新型GPU: 価格が下がれば買い"],
    )


def _build(cfg, **kw):
    kw.setdefault("cast_note", "共演者はCharacter2。もう一人の配信者。")
    kw.setdefault("long_term_memory_text", "## 記憶\n- 昨日の配信でGPUの話をした")
    kw.setdefault("viewer_context", "## 視聴者\n常連のタロウさん")
    kw.setdefault("mind", _mind())
    kw.setdefault("recent_own_speeches", ["今日はGPUの話だよ"])
    return build_system_prompt(cfg, **kw)


class TestPromptPrefixStable:
    def test_flag_off_keeps_legacy_order(self, cfg):
        cfg.llm.prompt_prefix_stable = False
        out = _build(cfg)
        i_belief = out.index("## 育ってきた信条")
        i_l2 = out.index("## いまの自分")
        i_theme = out.index("## 今回の配信テーマ")
        i_memory = out.index("## 記憶")
        i_format = out.index("## 【必須】出力フォーマット")
        i_recent = out.index("## 繰り返しの回避")
        # 従来順: L0b → L2 → テーマ → 記憶 → 形式 → 直近発話
        assert i_belief < i_l2 < i_theme < i_memory < i_format < i_recent

    def test_flag_on_moves_variable_sections_behind_stable(self, cfg):
        cfg.llm.prompt_prefix_stable = True
        out = _build(cfg)
        i_belief = out.index("## 育ってきた信条")
        i_theme = out.index("## 今回の配信テーマ")
        i_format = out.index("## 【必須】出力フォーマット")
        i_l2 = out.index("## いまの自分")
        i_viewer = out.index("## 視聴者")
        i_memory = out.index("## 記憶")
        i_recent = out.index("## 繰り返しの回避")
        # 安定群 → 可変群（可変群内部の順序は従来どおり）
        assert i_belief < i_theme < i_format < i_l2 < i_viewer < i_memory < i_recent

    def test_flag_on_same_sections_same_text(self, cfg):
        cfg.llm.prompt_prefix_stable = False
        off = _build(cfg)
        cfg.llm.prompt_prefix_stable = True
        on = _build(cfg)
        # 節の集合（multiset）が一致する＝文面を変えていない
        assert sorted(off.split("\n\n")) == sorted(on.split("\n\n"))

    def test_no_variable_sections_flag_on_equals_off(self, cfg):
        cfg.llm.prompt_prefix_stable = False
        off = build_system_prompt(cfg)
        cfg.llm.prompt_prefix_stable = True
        on = build_system_prompt(cfg)
        assert off == on

    def test_slim_persona_also_reorders(self, cfg):
        cfg.llm.prompt_prefix_stable = True
        out = _build(cfg, slim_persona=True)
        assert out.index("## 【必須】出力フォーマット") < out.index("## いまの自分")

    def test_defaults_on(self):
        llm = LLMConfig()
        assert llm.prompt_prefix_stable is True
        assert llm.adaptive_ctx_stretch_guard is True
        assert llm.context_stretch_gap_sec == 120.0


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _controller(clock, **kw) -> AdaptiveContextController:
    kw.setdefault("cooldown_sec", 0.0)
    return AdaptiveContextController(TIERS, 8192, clock=clock, **kw)


def _low(c, pec=1000):
    c.observe({"prompt_eval_count": pec, "done_reason": "stop"})


class TestStretchGuard:
    def test_lower_deferred_during_stretch_then_applied(self):
        ck = FakeClock()
        c = _controller(ck, lower_turns=3, stretch_guard=True,
                        stretch_gap_sec=120.0)
        for i in range(3):
            ck.t = float(i * 10)
            _low(c)
        assert c.pending_num_ctx == 6144
        ck.t = 25.0  # 前回観測から5秒: 区間継続
        assert c.begin_turn() is None
        assert c.current_num_ctx == 8192
        assert c.deferred_lower_ctx == 6144
        ck.t = 200.0  # 区間が切れた
        change = c.begin_turn()
        assert change and change["to_num_ctx"] == 6144

    def test_raise_never_deferred(self):
        ck = FakeClock()
        c = _controller(ck, stretch_guard=True, stretch_gap_sec=120.0)
        ck.t = 0.0
        c.observe({"prompt_eval_count": 7500, "done_reason": "stop"})
        ck.t = 5.0
        change = c.begin_turn()
        assert change and change["to_num_ctx"] == 12288

    def test_length_raise_never_deferred(self):
        ck = FakeClock()
        c = _controller(ck, stretch_guard=True, stretch_gap_sec=120.0)
        ck.t = 0.0
        c.observe({"prompt_eval_count": 100, "done_reason": "length"})
        ck.t = 3.0
        change = c.begin_turn()
        assert change and change["to_num_ctx"] == 12288
        assert change["reason"] == "length_truncation"

    def test_guard_off_is_legacy(self):
        ck = FakeClock()
        c = _controller(ck, lower_turns=3, stretch_guard=False)
        for i in range(3):
            ck.t = float(i * 10)
            _low(c)
        ck.t = 25.0
        change = c.begin_turn()
        assert change and change["to_num_ctx"] == 6144

    def test_backend_wires_guard_from_config(self):
        from backend.config import LLMBackendConfig
        be = OllamaBackend(LLMBackendConfig(model="m"))
        llm = LLMConfig()
        llm.adaptive_ctx = True
        llm.adaptive_ctx_stretch_guard = True
        llm.context_stretch_gap_sec = 90.0
        be.configure_adaptive_ctx(llm)
        assert be._adaptive is not None
        assert be._adaptive._stretch_guard is True
        assert be._adaptive._stretch_gap_sec == 90.0
        assert be.context_status()["stretch_deferrals"] == 0
