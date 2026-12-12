"""計測・ハーネス整備（2026-11-23）のテスト。

対象: tools/stub_llm.py（Ollama互換スタブ）、backend/sources/scenario.py
（MockSource シナリオローダ）、tools/genlog_report.py（生成ログ分解集計）、
backend/llm/ollama_backend.py の分解メタ（prompt_eval_duration_ms /
load_duration_ms）。
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stub_mod = _load_module("stub_llm", "tools/stub_llm.py")
genlog_mod = _load_module("genlog_report", "tools/genlog_report.py")
capture_mod = _load_module("run_capture", "tools/run_capture.py")

STUB_TEXT = ("[emo:happy][mot:wave]こんにちは、スタブだよ。今日はテスト中だよ。"
             "みんな、ゆっくりしていってね。")

# 実 Ollama 0.40.16 の最終チャンクが持つフィールド（突き合わせ済み）
_FINAL_FIELDS = {"done_reason", "total_duration", "load_duration",
                 "prompt_eval_count", "prompt_eval_cached_count",
                 "prompt_eval_duration", "eval_count", "eval_duration"}


@pytest.fixture()
def stub():
    scenario = {
        "models": ["Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag"],
        "default": {"text": STUB_TEXT},
    }
    server = stub_mod.create_server(0, scenario)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", server
    server.shutdown()
    server.server_close()


def _chat_body(text="こんにちは", stream=True, model="Character1-persona-q4-v3tag"):
    return {"model": model,
            "messages": [{"role": "user", "content": text}],
            "stream": stream,
            "options": {"num_predict": 64, "num_ctx": 8192}}


def _control(base: str, payload: dict) -> None:
    with httpx.Client(timeout=5.0) as c:
        r = c.post(f"{base}/__control", json=payload)
        assert r.status_code == 200


# ── スタブ: Ollama 形式 ─────────────────────────────────────

def test_stub_streaming_chat_shape(stub):
    base, _ = stub
    lines = []
    with httpx.Client(timeout=10.0) as c:
        with c.stream("POST", f"{base}/api/chat", json=_chat_body()) as r:
            assert r.status_code == 200
            for line in r.iter_lines():
                if line.strip():
                    lines.append(json.loads(line))
    assert len(lines) >= 3
    for chunk in lines[:-1]:
        assert chunk["done"] is False
        assert set(chunk) == {"model", "created_at", "message", "done"}
        assert chunk["message"]["role"] == "assistant"
    final = lines[-1]
    assert final["done"] is True
    assert _FINAL_FIELDS <= set(final)
    assert final["message"]["content"] == ""
    joined = "".join(c["message"]["content"] for c in lines)
    assert joined == STUB_TEXT
    assert final["eval_count"] == len(lines) - 1
    assert final["prompt_eval_count"] > 0


def test_stub_nonstreaming_chat(stub):
    base, _ = stub
    with httpx.Client(timeout=10.0) as c:
        r = c.post(f"{base}/api/chat", json=_chat_body(stream=False))
    assert r.status_code == 200
    data = r.json()
    assert data["done"] is True
    assert data["message"]["content"] == STUB_TEXT
    assert _FINAL_FIELDS <= set(data)


def test_stub_service_endpoints(stub):
    base, _ = stub
    with httpx.Client(timeout=10.0) as c:
        assert c.get(f"{base}/api/version").status_code == 200
        tags = c.get(f"{base}/api/tags").json()["models"]
        names = {m["name"] for m in tags}
        assert names == {"Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag"}
        assert tags[0]["details"]["format"] == "gguf"
        # プリロード（空プロンプトの /api/generate）
        r = c.post(f"{base}/api/generate",
                   json={"model": "Character1-persona-q4-v3tag", "keep_alive": "30m"})
        assert r.status_code == 200
        ps = c.get(f"{base}/api/ps").json()["models"]
        assert {m["name"] for m in ps} == {"Character1-persona-q4-v3tag"}
        assert ps[0]["size_vram"] > 0


@pytest.mark.asyncio
async def test_stub_satisfies_ollama_service(stub):
    """OllamaService（本番の起動・ロード管理）がスタブを本物とみなせること"""
    base, _ = stub
    from backend.llm import ollama_service
    svc = ollama_service.get_service(base)
    assert await svc.is_running()
    assert await svc.ensure_model("Character1-persona-q4-v3tag:latest")
    assert "Character1-persona-q4-v3tag:latest" in {
        ollama_service.normalize_model(m) for m in await svc.running_models()}


def test_stub_sequence_rules_override(stub):
    base, _ = stub
    _control(base, {
        "sequence": [{"text": "SEQ-A"}, {"text": "SEQ-B"}],
        "rules": [{"match": {"contains": "テーマ"}, "behavior": {"text": "RULE-X"}}],
    })
    with httpx.Client(timeout=10.0) as c:
        def say(text):
            r = c.post(f"{base}/api/chat",
                       json=_chat_body(text=text, stream=False))
            return r.json()["message"]["content"]
        assert say("ふつう") == "SEQ-A"
        assert say("テーマの話") == "RULE-X"     # ルールがシーケンスより先
        assert say("ふつう") == "SEQ-B"          # ルールはシーケンスを消費しない
        assert say("ふつう") == STUB_TEXT        # 尽きたら default
        _control(base, {"next": {"text": "ONESHOT"}})
        assert say("テーマの話") == "ONESHOT"    # 一回上書きが最優先
        assert say("テーマの話") == "RULE-X"


def test_stub_http_error(stub):
    base, _ = stub
    _control(base, {"next": {"http_error": 500}})
    with httpx.Client(timeout=10.0) as c:
        r = c.post(f"{base}/api/chat", json=_chat_body(stream=False))
    assert r.status_code == 500
    assert "error" in r.json()


def test_stub_drop_immediate(stub):
    base, _ = stub
    _control(base, {"next": {"drop": "immediate"}})
    with httpx.Client(timeout=10.0) as c:
        with pytest.raises(httpx.TransportError):
            c.post(f"{base}/api/chat", json=_chat_body(stream=False))


def test_stub_stall_then_complete(stub):
    base, _ = stub
    _control(base, {"next": {"text": "あ" * 30, "chunk_chars": 3,
                             "stall_after_chunks": 1, "stall_sec": 0.6}})
    started = time.monotonic()
    first_at = None
    contents = []
    done = False
    with httpx.Client(timeout=10.0) as c:
        with c.stream("POST", f"{base}/api/chat", json=_chat_body()) as r:
            for line in r.iter_lines():
                if not line.strip():
                    continue
                if first_at is None:
                    first_at = time.monotonic()
                chunk = json.loads(line)
                contents.append(chunk["message"]["content"])
                done = chunk["done"]
    elapsed = time.monotonic() - started
    assert first_at is not None and first_at - started < 0.4   # 初回は速い
    assert elapsed >= 0.55                                      # ストール分待つ
    assert done is True
    assert "".join(contents) == "あ" * 30


def test_stub_stall_then_drop(stub):
    base, _ = stub
    _control(base, {"next": {"text": "あ" * 30, "chunk_chars": 3,
                             "stall_after_chunks": 1, "stall_sec": 0.1,
                             "after_stall": "drop"}})
    contents = []
    with httpx.Client(timeout=10.0) as c:
        with pytest.raises(httpx.TransportError):
            with c.stream("POST", f"{base}/api/chat", json=_chat_body()) as r:
                for line in r.iter_lines():
                    if line.strip():
                        contents.append(json.loads(line)["message"]["content"])
    assert "".join(contents) == "あああ"     # 1チャンクだけ届いて切れる


def test_stub_delay_and_empty(stub):
    base, _ = stub
    _control(base, {"next": {"text": "x", "delay_sec": 0.5}})
    started = time.monotonic()
    with httpx.Client(timeout=10.0) as c:
        c.post(f"{base}/api/chat", json=_chat_body(stream=False))
    assert time.monotonic() - started >= 0.45
    _control(base, {"next": {"empty": True}})
    with httpx.Client(timeout=10.0) as c:
        r = c.post(f"{base}/api/chat", json=_chat_body(stream=False))
    data = r.json()
    assert data["done"] is True
    assert data["message"]["content"] == ""
    assert data["eval_count"] == 0


def test_stub_openai_compat(stub):
    base, _ = stub
    body = {"model": "Character1-persona-q4-v3tag",
            "messages": [{"role": "user", "content": "hi"}], "stream": False}
    with httpx.Client(timeout=10.0) as c:
        r = c.post(f"{base}/v1/chat/completions", json=body)
        assert r.status_code == 200
        data = r.json()
        assert data["choices"][0]["message"]["content"] == STUB_TEXT
        assert data["usage"]["completion_tokens"] > 0
        body["stream"] = True
        contents = []
        done_marker = False
        with c.stream("POST", f"{base}/v1/chat/completions", json=body) as r2:
            for line in r2.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done_marker = True
                    break
                chunk = json.loads(payload)
                delta = chunk["choices"][0].get("delta") or {}
                if delta.get("content"):
                    contents.append(delta["content"])
    assert "".join(contents) == STUB_TEXT
    assert done_marker


# ── OllamaBackend × スタブ（分解メタの伝搬） ────────────────

@pytest.mark.asyncio
async def test_backend_meta_against_stub(stub):
    base, _ = stub
    from backend.config import LLMBackendConfig
    from backend.llm.ollama_backend import OllamaBackend
    from backend.models import ChatMessage

    backend = OllamaBackend(LLMBackendConfig(
        base_url=base, model="Character1-persona-q4-v3tag", max_tokens=256))
    backend.protocol = "tag"
    try:
        text = ""
        async for delta in backend.generate_stream(
                "system", [ChatMessage(role="user", content="こんにちは")]):
            text += delta
        assert text == STUB_TEXT
        meta = backend.last_generation_meta()
        assert meta["prompt_eval_duration_ms"] is not None
        assert meta["prompt_eval_duration_ms"] > 0
        assert meta["load_duration_ms"] is not None
        assert meta["eval_count"] >= 16      # probe の合格条件を満たす形
        assert meta["done_reason"] == "stop"

        resp = await backend.generate(
            "system", [ChatMessage(role="user", content="やあ")])
        assert "スタブだよ" in resp.speech
        meta2 = backend.last_generation_meta()
        assert meta2["prompt_eval_duration_ms"] is not None
        assert meta2["load_duration_ms"] is not None
    finally:
        await backend.aclose()


# ── シナリオローダ / MockSource ─────────────────────────────

def _write_jsonl(tmp_path: Path, rows: list) -> Path:
    path = tmp_path / "scenario.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(row if isinstance(row, str) else json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return path


def test_scenario_loader_fields(tmp_path):
    from backend.sources.scenario import load_scenario
    path = _write_jsonl(tmp_path, [
        {"author": "A", "message": "こんにちは"},
        {"author": "B", "text": "スパチャです", "is_superchat": True,
         "amount": 5000, "at_sec": 12.5, "expect": "superchat"},
        {"author": "C", "message": "メンバー", "is_member": True,
         "superchat_amount": None},
    ])
    entries = load_scenario(path)
    assert len(entries) == 3
    assert entries[0].at_sec is None and entries[0].superchat_amount is None
    assert entries[1].message == "スパチャです"          # text エイリアス
    assert entries[1].superchat_amount == 5000           # amount エイリアス
    assert entries[1].at_sec == 12.5
    assert entries[1].expect == "superchat"
    assert entries[2].is_member is True


def test_scenario_loader_rejects_bad_json(tmp_path):
    from backend.sources.scenario import load_scenario
    path = _write_jsonl(tmp_path, [
        {"author": "A", "message": "ok"},
        "{not json",
    ])
    with pytest.raises(ValueError, match="line 2"):
        load_scenario(path)


def test_scenario_schedule_monotonic(tmp_path):
    from backend.sources.scenario import ScenarioEntry, schedule
    entries = [
        ScenarioEntry(at_sec=5.0, author="A", message="1"),
        ScenarioEntry(at_sec=None, author="B", message="2"),
        ScenarioEntry(at_sec=2.0, author="C", message="3"),
        ScenarioEntry(at_sec=None, author="D", message="4"),
    ]
    times = [at for at, _ in schedule(entries, interval_sec=3.0)]
    assert times == [5.0, 8.0, 8.0, 11.0]   # at_sec 2.0 は単調化で 8.0 に


@pytest.mark.asyncio
async def test_mocksource_scenario_timing_and_amount(tmp_path):
    from backend.sources.mock_source import MockSource
    path = _write_jsonl(tmp_path, [
        {"author": "A", "message": "1件目", "at_sec": 0},
        {"author": "B", "message": "スパチャ", "at_sec": 0.15,
         "is_superchat": True, "superchat_amount": 5000},
        {"author": "C", "message": "3件目", "at_sec": 0.3},
    ])
    src = MockSource(path, interval_sec=3.0, loop=False)
    await src.start("mock")
    try:
        got = []
        started = time.monotonic()
        async for comment in src.comments():
            got.append(comment)
            if len(got) >= 3:
                break
        elapsed = time.monotonic() - started
    finally:
        await src.stop()
    assert [c.message for c in got] == ["1件目", "スパチャ", "3件目"]
    assert got[1].is_superchat is True
    assert got[1].superchat_amount == 5000
    assert elapsed < 2.0        # interval 3秒ではなく at_sec で流れる


@pytest.mark.asyncio
async def test_mocksource_legacy_interval(tmp_path):
    from backend.sources.mock_source import MockSource
    path = _write_jsonl(tmp_path, [
        {"author": "A", "message": "旧形式1"},
        {"author": "B", "message": "旧形式2"},
    ])
    src = MockSource(path, interval_sec=0.1, loop=False)
    await src.start("mock")
    try:
        got = []
        async def collect():
            async for comment in src.comments():
                got.append(comment)
                if len(got) >= 2:
                    return
        await asyncio.wait_for(collect(), timeout=5.0)
    finally:
        await src.stop()
    assert [c.message for c in got] == ["旧形式1", "旧形式2"]
    assert got[0].superchat_amount is None


# ── genlog_report ───────────────────────────────────────────

_OLD_LINE = ("14:56:36 [info     ] Ollama generation (stream)     "
             "duration_ms=2031 eval_count=45 eval_duration_ms=554 "
             "model=Character1-persona-q4-v3tag prompt_eval_count=4371 "
             "route=respond total_duration_ms=1792")
_NEW_LINE = ("15:10:00 [info     ] Ollama generation (stream)     "
             "duration_ms=3000 eval_count=40 eval_duration_ms=800 "
             "load_duration_ms=10 model=Character1-persona-q4-v3tag "
             "prompt_eval_count=5000 prompt_eval_duration_ms=1500 "
             "route=idle total_duration_ms=2310")


def test_genlog_parse_and_decompose(tmp_path):
    path = tmp_path / "aivt.log"
    path.write_text(_OLD_LINE + "\n" + _NEW_LINE + "\nnoise line\n",
                    encoding="utf-8")
    records = genlog_mod.decompose(genlog_mod.parse_log(path))
    assert len(records) == 2
    old, new = records
    assert old["decomp"] == "estimated"
    assert old["prefill_ms"] == 1792 - 554            # total - eval の推定
    assert old["decode_tps"] == pytest.approx(45 / 0.554, rel=0.01)
    assert new["decomp"] == "exact"
    assert new["prefill_ms"] == 1500                  # 実測フィールドを採用
    assert new["prefill_tps"] == pytest.approx(5000 / 1.5, rel=0.01)
    assert new["load_ms"] == 10


def test_genlog_summarize_and_main(tmp_path, capsys):
    path = tmp_path / "aivt.log"
    path.write_text(_OLD_LINE + "\n" + _NEW_LINE + "\n", encoding="utf-8")
    summary = genlog_mod.summarize(
        genlog_mod.decompose(genlog_mod.parse_log(path)))
    assert summary["generations"] == 2
    assert summary["decomp_exact"] == 1
    assert summary["decomp_estimated"] == 1
    assert set(summary["correlations"]) == {
        "prefill_ms_vs_prompt_tokens", "decode_tps_vs_elapsed",
        "total_ms_vs_prompt_tokens", "total_ms_vs_concurrent"}
    csv_path = tmp_path / "out.csv"
    assert genlog_mod.main([str(path), "--csv", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "generations: 2" in out
    assert csv_path.exists()


# ── run_capture ─────────────────────────────────────────────

def test_server_log_mirror_increment_and_rotation(tmp_path):
    src = tmp_path / "server.log"
    dst = tmp_path / "mirror.log"
    src.write_bytes(b"line1\n")
    mirror = capture_mod.ServerLogMirror(src, dst)
    assert mirror.pump() == 0                    # 既存分は対象外
    with open(src, "ab") as f:
        f.write(b"line2\n")
    assert mirror.pump() == 6
    assert dst.read_bytes() == b"line2\n"
    src.write_bytes(b"new\n")                    # ローテーション（縮小）
    assert mirror.pump() == 4
    assert dst.read_bytes() == b"line2\nnew\n"
