"""故障注入スイート（2026-11-23 第3段）の設計前提を固定する回帰テスト

フィールド検証（tools/fault_suite.py）は実エンジン＋スタブLLMで回すが、
その成否を決める前提は単体で固定できる:
  (a) ストール注入の「文が完成する前に止まる」性質（先行チャンクに
      文末記号が無いこと）
  (b) 圧縮の境界算術（cap/keep/protect とシード件数 -> merged 件数と
      session_after が cap に一致すること）、シード投入の契約
      （source=web・未使用・created_at がセッション開始以降）
  (c) 部分放送シナリオの文面設計（1文目は単独では反復にならず、
      1文目+2文目の累積で初めて反復ブロックに触れること）
  シナリオ JSON がスタブで解釈でき、整理ルールが parse 可能な
  JSON を返すこと
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stub_mod = load_module("stub_llm", "tools/stub_llm.py")
suite_mod = load_module("fault_suite", "tools/fault_suite.py")


def load_scenario(name: str) -> dict:
    return json.loads(
        (ROOT / "tools" / "stub_scenarios" / name).read_text(
            encoding="utf-8"))


# ── シナリオ共通 ──────────────────────────────────────────

class TestScenarios:
    def test_models_cover_primary_and_fallback(self):
        for name in ("fault_stall.json", "fault_compact.json",
                     "fault_verbatim.json"):
            models = load_scenario(name)["models"]
            assert "Character1-persona-q4-v3tag" in models
            assert "Character2-persona-q4-v3tag" in models
            # フォールバック先 (LM Studio 既定モデル) も名乗れること
            assert "prism-ml/bonsai-27b" in models

    def test_stub_state_picks_default(self):
        for name in ("fault_stall.json", "fault_compact.json",
                     "fault_verbatim.json"):
            state = stub_mod.StubState(load_scenario(name))
            behavior, source = state.pick_behavior(
                "Character1-persona-q4-v3tag", "ふつうのプロンプト")
            assert isinstance(behavior, dict)
            assert behavior.get("text")


# ── (a) ストール注入の前提 ────────────────────────────────

class TestStallDesign:
    def test_prefix_has_no_sentence_boundary(self):
        b = suite_mod.STALL_BEHAVIOR
        prefix = b["text"][: b["chunk_chars"] * b["stall_after_chunks"]]
        body = re.sub(r"\[(emo|mot):[^\]]*\]", "", prefix)
        # 文末記号が先行分に含まれると、その文が放送されてしまい
        # 「1文も喋れず ReadTimeout」の分岐に入らない
        assert not re.search(r"[。！？!?]", body), body

    def test_stall_longer_than_read_timeout(self):
        # エンジン側のストリーム読み取りタイムアウトは 60 秒
        assert suite_mod.STALL_BEHAVIOR["stall_sec"] > 60


# ── (b) 圧縮の境界算術とシード契約 ────────────────────────

SUMMARY = "これは配信中のまとめ要約です。テスト用の十分な長さの文章になっています。"


class FakeLLM:
    supports_streaming = False

    def __init__(self, text=SUMMARY):
        self._text = text
        self.calls = 0

    async def generate(self, system_prompt, messages, route="idle"):
        self.calls += 1
        return SimpleNamespace(raw=None, speech=self._text)


def session_count(store, since):
    return len([e for e in store.all()
                if e.created_at >= since and e.source in ("web", "auto")
                and not e.pinned])


class TestCompactionArithmetic:
    async def test_b2_production_cap_boundary(self, tmp_path):
        from backend.memory.memory_store import MemoryStore
        from backend.memory.stream_digest import StreamDigest

        store = MemoryStore(db_path=str(tmp_path / "m.db"))
        keeper = StreamDigest(episode_cap=40, episode_keep_recent=15,
                              episode_protect_sec=600.0,
                              session_started_at=time.time())
        for i in range(42):
            store.add(f"配信中の記憶その{i}番目の内容です", source="web",
                      dedupe=False)
        result = await keeper.update(messages=[], llm=FakeLLM(),
                                     store=store, character_name="test")
        # 42件 -> 上限40: 要約1件が増える分まで含めて merged=3
        assert result["compacted"] == 3
        # セッション (web/auto) は 39 件に減り、要約1件が別途残る
        # （ログの session_after=40 は要約込みの件数）
        assert session_count(store, keeper._session_started_at) == 39
        digest = [e for e in store.all() if e.source == "stream_digest"]
        assert len(digest) == 1
        web = [e for e in store.all() if e.source == "web"]
        assert len(web) == 39  # 42 - 3
        # 残るのは新しい側: 最も古い3件 (0,1,2番) が消えていること
        texts = {e.text for e in web}
        for i in range(3):
            assert f"配信中の記憶その{i}番目の内容です" not in texts
        assert "配信中の記憶その41番目の内容です" in texts

    async def test_b1_shrunk_cap(self, tmp_path):
        from backend.memory.memory_store import MemoryStore
        from backend.memory.stream_digest import StreamDigest

        store = MemoryStore(db_path=str(tmp_path / "m.db"))
        keeper = StreamDigest(episode_cap=5, episode_keep_recent=2,
                              episode_protect_sec=0.0,
                              session_started_at=time.time())
        for i in range(12):
            store.add(f"配信中の記憶その{i}番目の内容です", source="web",
                      dedupe=False)
        result = await keeper.update(messages=[], llm=FakeLLM(),
                                     store=store, character_name="test")
        assert result["compacted"] == 8  # 12 - 5 + 1
        web = [e for e in store.all() if e.source == "web"]
        assert len(web) == 4  # 12 - 8 (直近2件 + 境界の2件が残る)
        digest = [e for e in store.all() if e.source == "stream_digest"]
        assert len(digest) == 1


class TestSeedContract:
    def test_seed_inserts_are_session_eligible(self, tmp_path):
        from backend.memory.memory_store import MemoryStore

        db = tmp_path / "seed.db"
        MemoryStore(db_path=str(db))  # スキーマ作成
        t0 = time.time()
        out = subprocess.run(
            [sys.executable, "-X", "utf8",
             str(ROOT / "tools" / "fault_seed_episodes.py"),
             "--db", str(db), "--count", "5", "--tag", "TEST"],
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert out.returncode == 0, out.stderr
        data = json.loads(out.stdout.strip().splitlines()[-1])
        ids = data["inserted_ids"]
        assert len(ids) == 5 and ids == sorted(ids)
        store = MemoryStore(db_path=str(db))
        seeds = [e for e in store.all() if e.id in ids]
        assert len(seeds) == 5
        for e in seeds:
            assert e.source == "web"
            assert e.pinned is False
            assert e.last_used_at is None  # 保護 (protect) に触れない
            assert e.created_at >= t0     # セッション内として数えられる
        created = [e.created_at for e in sorted(seeds, key=lambda x: x.id)]
        assert created == sorted(created)  # id 昇順 = created_at 昇順


class TestConsolidationRule:
    def test_consolidation_prompt_gets_parseable_json(self):
        state = stub_mod.StubState(load_scenario("fault_compact.json"))
        behavior, source = state.pick_behavior(
            "Character1-persona-q4-v3tag",
            "以下の会話記録から、長期記憶に追記すべき新しい事実を抽出してください。")
        assert source == "rule"
        data = json.loads(behavior["text"])
        assert data["new_memories"] == []


# ── (c) 部分放送シナリオの文面設計 ────────────────────────

class TestVerbatimDesign:
    def _orch(self, prev_texts):
        from backend.orchestrator import Orchestrator

        orch = Orchestrator.__new__(Orchestrator)
        orch._recent_speech_norms = [
            Orchestrator._normalize_speech(t) for t in prev_texts]
        orch._short_phrase_events = []
        return orch

    def test_first_sentence_alone_is_not_repeat(self):
        orch = self._orch([suite_mod.A_TEXT])
        assert orch._should_block_repeat(suite_mod.B1_TEXT) is False

    def test_cumulative_becomes_repeat_at_second_sentence(self):
        orch = self._orch([suite_mod.A_TEXT])
        joined = suite_mod.B1_TEXT + suite_mod.A_TEXT
        assert orch._should_block_repeat(joined) is True

    def test_seed_speech_itself_is_not_repeat(self):
        orch = self._orch(["全然関係ない前の発話だよ。別の話をしていたね。"])
        assert orch._should_block_repeat(suite_mod.A_TEXT) is False
