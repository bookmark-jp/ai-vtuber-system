#!/usr/bin/env python3
"""StubLLM: スクリプト可能な Ollama 互換 (+OpenAI 互換) スタブサーバ。

検証ハーネス専用（本番ランタイムでは使わない）。エンジンの
config.llm.backends.ollama.base_url をこのサーバへ向けるだけで、
本物の Ollama の代わりに「狙った応答・狙った異常」を返せる。

再現している Ollama API（実物 0.40.16 の応答サンプルと突き合わせ済み）:
  GET  /api/version   -> {"version": "0.40.16"}
  GET  /api/tags      -> モデル一覧（scenario.models）
  GET  /api/ps        -> ロード済みモデル（chat/generate で触れたもの）
  POST /api/pull      -> {"status": "success"}
  POST /api/generate  -> 空プロンプトはモデルロード扱い。それ以外は chat と同じ振る舞い
  POST /api/chat      -> NDJSON ストリーミング / 非ストリーミング JSON
OpenAI 互換（フォールバック先 LM Studio の代用）:
  GET  /v1/models
  POST /v1/chat/completions  -> SSE / JSON

制御用（Ollama には無いスタブ専用）:
  GET  /__ping        -> スタブ識別
  GET  /__requests    -> これまでのリクエスト記録
  POST /__control     -> {"next": behavior} 次の1回だけ上書き /
                         {"sequence": [...]} / {"default": behavior} の差し替え
  POST /__reset       -> シーケンス位置・記録・ロード状態を初期化

シナリオ JSON の書式:
  {
    "models": ["Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag"],
    "default":  {behavior},
    "sequence": [{behavior}, ...],          // chat リクエストごとに先頭から消費
    "rules":    [{"match": {"contains": "文字列", "model": "任意",
                            "once": false},
                  "behavior": {behavior}}]  // sequence より先に評価
  }

behavior の項目:
  text               返す本文（タグ方式なら "[emo:happy][mot:wave]..." 形式）
  chunk_chars        ストリーミングの分割文字数（既定 3）
  chunk_delay_ms     チャンク間の待ち（既定 0）
  delay_sec          初回バイトまでの遅延（既定 0）
  stall_after_chunks N チャンク送った後で止まる（null=止まらない）
  stall_sec          ストールの長さ（秒）
  after_stall        "complete"（既定）= 続きを送って完了 / "drop" = 切断
  drop               "immediate" = 応答せず即切断（それ以外は無効）
  http_error         例 500。Ollama 形式の {"error": ...} を返す
  empty              true で本文なし・eval_count=0 で即 done
  prompt_eval_count  上書き（既定はリクエスト文字数 x 0.5 で推定）
  eval_count         上書き（既定はチャンク数）
  prefill_tok_s      申告する prompt_eval_duration の換算速度（既定 350）
  decode_tok_s       申告する eval_duration の換算速度（既定 45）
  load_duration_ms   申告する load_duration（既定: 初回 1200 / 以後 8）

使い方:
  py -3.10 tools/stub_llm.py --port 11499 --scenario tools/stub_scenarios/normal.json
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_TEXT = ("[emo:happy][mot:wave]やっほー！スタブからの応答だよ。"
                "今日も配信に来てくれてありがとう。のんびりしていってね。")

_JST = timezone(timedelta(hours=9))


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _split_chunks(text: str, size: int) -> list[str]:
    if not text:
        return []
    size = max(1, int(size))
    return [text[i:i + size] for i in range(0, len(text), size)]


class StubState:
    """シナリオと実行時状態（スレッド間で共有）"""

    def __init__(self, scenario: dict | None = None):
        scenario = scenario or {}
        self.models: list[str] = list(scenario.get("models") or ["stub-model"])
        self.default_behavior: dict = dict(scenario.get("default") or {})
        self.sequence: list[dict] = [dict(b) for b in scenario.get("sequence") or []]
        self.rules: list[dict] = [dict(r) for r in scenario.get("rules") or []]
        self.lock = threading.Lock()
        self.loaded: dict[str, dict] = {}   # model -> {context_length}
        self.requests: list[dict] = []
        self.next_override: dict | None = None
        self.chat_count = 0

    # ── 振る舞いの決定 ──────────────────────────────────────
    def pick_behavior(self, model: str, prompt_text: str) -> tuple[dict, str]:
        with self.lock:
            if self.next_override is not None:
                b, self.next_override = self.next_override, None
                return dict(b), "override"
            for rule in self.rules:
                match = rule.get("match") or {}
                if match.get("model") and match["model"] != model:
                    continue
                needle = match.get("contains")
                if needle and needle not in prompt_text:
                    continue
                if match.get("once"):
                    self.rules.remove(rule)
                return dict(rule.get("behavior") or {}), "rule"
            if self.sequence:
                return dict(self.sequence.pop(0)), "sequence"
            return dict(self.default_behavior), "default"

    def note_request(self, entry: dict) -> None:
        with self.lock:
            self.requests.append(entry)

    def mark_loaded(self, model: str, context_length: int | None) -> bool:
        """初回ロードなら True（load_duration を大きく申告するため）"""
        with self.lock:
            first = model not in self.loaded
            self.loaded[model] = {"context_length": context_length or 8192}
            return first

    def reset(self) -> None:
        with self.lock:
            self.loaded.clear()
            self.requests.clear()
            self.next_override = None
            self.chat_count = 0


def _behavior_plan(state: StubState, behavior: dict, model: str,
                   prompt_chars: int, num_ctx: int | None) -> dict:
    """behavior から、送出プラン（チャンク列と申告メタ）を組み立てる"""
    first_load = state.mark_loaded(model, num_ctx)
    text = "" if behavior.get("empty") else str(behavior.get("text") or DEFAULT_TEXT)
    chunks = _split_chunks(text, int(behavior.get("chunk_chars") or 3))
    prompt_eval_count = behavior.get("prompt_eval_count")
    if prompt_eval_count is None:
        prompt_eval_count = max(1, round(prompt_chars * 0.5))
    eval_count = behavior.get("eval_count")
    if eval_count is None:
        eval_count = len(chunks)
    prefill_tok_s = float(behavior.get("prefill_tok_s") or 350.0)
    decode_tok_s = float(behavior.get("decode_tok_s") or 45.0)
    load_ms = behavior.get("load_duration_ms")
    if load_ms is None:
        load_ms = 1200.0 if first_load else 8.0
    prompt_eval_ns = int(prompt_eval_count / prefill_tok_s * 1e9) if prompt_eval_count else 0
    eval_ns = int(eval_count / decode_tok_s * 1e9) if eval_count else 0
    load_ns = int(float(load_ms) * 1e6)
    return {
        "text": text,
        "chunks": chunks,
        "meta": {
            "total_duration": load_ns + prompt_eval_ns + eval_ns,
            "load_duration": load_ns,
            "prompt_eval_count": int(prompt_eval_count),
            "prompt_eval_cached_count": 0,
            "prompt_eval_duration": prompt_eval_ns,
            "eval_count": int(eval_count),
            "eval_duration": eval_ns,
        },
    }


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "StubLLM/1.0"
    state: StubState = StubState()          # create_server で差し替える
    request_log_path: Path | None = None
    verbose = False

    # ── 低レベル送信 ────────────────────────────────────────
    def log_message(self, fmt, *args):  # 標準のアクセスログは黙らせる
        if self.verbose:
            super().log_message(fmt, *args)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def _begin_chunked(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _end_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _drop_connection(self) -> None:
        """応答を完結させずに接続を切る（クライアント側でエラーになる）"""
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.connection.close()
        except OSError:
            pass
        self.close_connection = True

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    def _record(self, path: str, model: str, stream, source: str,
                behavior: dict, prompt_chars: int, status: str) -> None:
        entry = {
            "ts": datetime.now(_JST).strftime("%H:%M:%S"),
            "path": path, "model": model, "stream": stream,
            "behavior_source": source, "prompt_chars": prompt_chars,
            "behavior": {k: behavior.get(k) for k in
                         ("text", "http_error", "drop", "empty", "delay_sec",
                          "stall_after_chunks", "stall_sec", "after_stall")
                         if k in behavior},
            "status": status,
        }
        self.state.note_request(entry)
        if self.request_log_path is not None:
            try:
                with open(self.request_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError:
                pass

    # ── 振る舞いの実行（Ollama /api/chat 形式） ─────────────
    def _run_behavior(self, model: str, prompt_text: str, stream: bool,
                      num_ctx: int | None, path: str) -> None:
        behavior, source = self.state.pick_behavior(model, prompt_text)
        prompt_chars = len(prompt_text)
        if behavior.get("http_error"):
            self._record(path, model, stream, source, behavior, prompt_chars, "http_error")
            self._send_json({"error": f"stub injected error {behavior['http_error']}"},
                            status=int(behavior["http_error"]))
            return
        if behavior.get("drop") == "immediate":
            self._record(path, model, stream, source, behavior, prompt_chars, "dropped")
            self._drop_connection()
            return
        plan = _behavior_plan(self.state, behavior, model, prompt_chars, num_ctx)
        delay = float(behavior.get("delay_sec") or 0)
        status = "ok"

        def final_obj(content: str, done: bool) -> dict:
            obj = {"model": model, "created_at": _now_iso(),
                   "message": {"role": "assistant", "content": content},
                   "done": done}
            if done:
                obj["done_reason"] = "stop"
                obj.update(plan["meta"])
            return obj

        try:
            if delay > 0:
                time.sleep(delay)
            if not stream:
                self._send_json(final_obj(plan["text"], True))
            else:
                self._begin_chunked("application/x-ndjson")
                stall_after = behavior.get("stall_after_chunks")
                chunk_delay = float(behavior.get("chunk_delay_ms") or 0) / 1000.0
                sent = 0
                stalled = False
                for piece in plan["chunks"]:
                    line = json.dumps(final_obj(piece, False),
                                      ensure_ascii=False).encode("utf-8") + b"\n"
                    self._send_chunk(line)
                    sent += 1
                    if chunk_delay > 0:
                        time.sleep(chunk_delay)
                    if stall_after is not None and sent == int(stall_after) and not stalled:
                        stalled = True
                        time.sleep(float(behavior.get("stall_sec") or 0))
                        if (behavior.get("after_stall") or "complete") == "drop":
                            status = "dropped_mid"
                            self._drop_connection()
                            self._record(path, model, stream, source, behavior,
                                         prompt_chars, status)
                            return
                line = json.dumps(final_obj("", True),
                                  ensure_ascii=False).encode("utf-8") + b"\n"
                self._send_chunk(line)
                self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            status = "client_gone"
        self._record(path, model, stream, source, behavior, prompt_chars, status)

    # ── GET ─────────────────────────────────────────────────
    def do_GET(self):
        path = self.path.split("?")[0]
        state = self.state
        if path == "/api/version":
            self._send_json({"version": "0.40.16"})
        elif path == "/__ping":
            self._send_json({"stub": True, "chat_count": state.chat_count,
                             "models": state.models})
        elif path == "/__requests":
            self._send_json({"requests": state.requests})
        elif path == "/api/tags":
            models = [{
                "name": name, "model": name,
                "modified_at": "2026-11-23T00:00:00Z",
                "size": 7465096545,
                "digest": "0" * 64,
                "details": {"parent_model": "", "format": "gguf",
                            "family": "gemma4", "families": ["gemma4"],
                            "parameter_size": "12B",
                            "quantization_level": "Q4_K_M"},
            } for name in state.models]
            self._send_json({"models": models})
        elif path == "/api/ps":
            models = [{
                "name": name, "model": name,
                "size": 7465096545, "digest": "0" * 64,
                "details": {"parent_model": "", "format": "gguf",
                            "family": "gemma4", "families": ["gemma4"],
                            "parameter_size": "12B",
                            "quantization_level": "Q4_K_M"},
                "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=30)
                               ).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "size_vram": 7465096545,
                "context_length": info.get("context_length") or 8192,
            } for name, info in state.loaded.items()]
            self._send_json({"models": models})
        elif path == "/v1/models":
            self._send_json({"object": "list", "data": [
                {"id": name, "object": "model", "created": 0, "owned_by": "stub"}
                for name in state.models]})
        else:
            self._send_json({"error": f"stub: no such path {path}"}, status=404)

    # ── POST ────────────────────────────────────────────────
    def do_POST(self):
        path = self.path.split("?")[0]
        state = self.state
        if path == "/__control":
            body = self._read_body()
            with state.lock:
                if "next" in body:
                    state.next_override = dict(body["next"] or {})
                if "sequence" in body:
                    state.sequence = [dict(b) for b in body["sequence"] or []]
                if "default" in body:
                    state.default_behavior = dict(body["default"] or {})
                if "rules" in body:
                    state.rules = [dict(r) for r in body["rules"] or []]
            self._send_json({"ok": True})
            return
        if path == "/__reset":
            self._read_body()
            state.reset()
            self._send_json({"ok": True})
            return
        if path == "/api/pull":
            self._read_body()
            self._send_json({"status": "success"})
            return
        if path == "/api/chat":
            body = self._read_body()
            model = str(body.get("model") or state.models[0])
            messages = body.get("messages") or []
            prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
            options = body.get("options") or {}
            with state.lock:
                state.chat_count += 1
            self._run_behavior(model, prompt_text, bool(body.get("stream", True)),
                               options.get("num_ctx"), path)
            return
        if path == "/api/generate":
            body = self._read_body()
            model = str(body.get("model") or state.models[0])
            prompt = str(body.get("prompt") or "")
            options = body.get("options") or {}
            if not prompt:
                # モデルのプリロード（OllamaService.ensure_model の経路）
                state.mark_loaded(model, options.get("num_ctx"))
                obj = {"model": model, "created_at": _now_iso(), "response": "",
                       "done": True, "done_reason": "load",
                       "total_duration": 1200000000, "load_duration": 1200000000,
                       "prompt_eval_count": 0, "prompt_eval_duration": 0,
                       "eval_count": 0, "eval_duration": 0}
                if body.get("stream", True):
                    self._begin_chunked("application/x-ndjson")
                    self._send_chunk(json.dumps(obj).encode("utf-8") + b"\n")
                    self._end_chunked()
                else:
                    self._send_json(obj)
                self._record(path, model, bool(body.get("stream", True)),
                             "preload", {}, 0, "ok")
                return
            behavior, source = state.pick_behavior(model, prompt)
            if behavior.get("http_error"):
                self._send_json({"error": "stub injected error"},
                                status=int(behavior["http_error"]))
                return
            plan = _behavior_plan(state, behavior, model, len(prompt),
                                  options.get("num_ctx"))
            obj = {"model": model, "created_at": _now_iso(),
                   "response": plan["text"], "done": True, "done_reason": "stop"}
            obj.update(plan["meta"])
            if body.get("stream", True):
                self._begin_chunked("application/x-ndjson")
                self._send_chunk(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")
                self._end_chunked()
            else:
                self._send_json(obj)
            self._record(path, model, bool(body.get("stream", True)),
                         source, behavior, len(prompt), "ok")
            return
        if path == "/v1/chat/completions":
            body = self._read_body()
            model = str(body.get("model") or state.models[0])
            messages = body.get("messages") or []
            prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
            self._run_openai(model, prompt_text, bool(body.get("stream", False)))
            return
        self._send_json({"error": f"stub: no such path {path}"}, status=404)

    # ── OpenAI 互換の実行 ───────────────────────────────────
    def _run_openai(self, model: str, prompt_text: str, stream: bool) -> None:
        behavior, source = self.state.pick_behavior(model, prompt_text)
        prompt_chars = len(prompt_text)
        if behavior.get("http_error"):
            self._record("/v1/chat/completions", model, stream, source, behavior,
                         prompt_chars, "http_error")
            self._send_json({"error": {"message": "stub injected error",
                                       "type": "stub_error"}},
                            status=int(behavior["http_error"]))
            return
        if behavior.get("drop") == "immediate":
            self._record("/v1/chat/completions", model, stream, source, behavior,
                         prompt_chars, "dropped")
            self._drop_connection()
            return
        plan = _behavior_plan(self.state, behavior, model, prompt_chars, None)
        delay = float(behavior.get("delay_sec") or 0)
        created = int(time.time())
        cid = f"chatcmpl-stub-{self.state.chat_count}"
        status = "ok"
        try:
            if delay > 0:
                time.sleep(delay)
            if not stream:
                self._send_json({
                    "id": cid, "object": "chat.completion", "created": created,
                    "model": model,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant",
                                             "content": plan["text"]},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": plan["meta"]["prompt_eval_count"],
                              "completion_tokens": plan["meta"]["eval_count"],
                              "total_tokens": plan["meta"]["prompt_eval_count"]
                              + plan["meta"]["eval_count"]},
                })
            else:
                self._begin_chunked("text/event-stream")
                stall_after = behavior.get("stall_after_chunks")
                sent = 0
                stalled = False
                for piece in plan["chunks"]:
                    chunk = {"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": model,
                             "choices": [{"index": 0,
                                          "delta": {"content": piece},
                                          "finish_reason": None}]}
                    self._send_chunk(b"data: " + json.dumps(
                        chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
                    sent += 1
                    if stall_after is not None and sent == int(stall_after) and not stalled:
                        stalled = True
                        time.sleep(float(behavior.get("stall_sec") or 0))
                        if (behavior.get("after_stall") or "complete") == "drop":
                            status = "dropped_mid"
                            self._drop_connection()
                            self._record("/v1/chat/completions", model, stream,
                                         source, behavior, prompt_chars, status)
                            return
                final = {"id": cid, "object": "chat.completion.chunk",
                         "created": created, "model": model,
                         "choices": [{"index": 0, "delta": {},
                                      "finish_reason": "stop"}]}
                self._send_chunk(b"data: " + json.dumps(final).encode("utf-8") + b"\n\n")
                self._send_chunk(b"data: [DONE]\n\n")
                self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            status = "client_gone"
        self._record("/v1/chat/completions", model, stream, source, behavior,
                     prompt_chars, status)


def create_server(port: int, scenario: dict | None = None,
                  request_log: str | None = None,
                  verbose: bool = False) -> ThreadingHTTPServer:
    handler = type("BoundStubHandler", (StubHandler,), {
        "state": StubState(scenario),
        "request_log_path": Path(request_log) if request_log else None,
        "verbose": verbose,
    })
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StubLLM (Ollama互換スタブ)")
    ap.add_argument("--port", type=int, default=11499)
    ap.add_argument("--scenario", type=str, default="")
    ap.add_argument("--request-log", type=str, default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    scenario = {}
    if args.scenario:
        scenario = json.loads(Path(args.scenario).read_text(encoding="utf-8"))
    server = create_server(args.port, scenario,
                           args.request_log or None, args.verbose)
    print(f"StubLLM listening on http://127.0.0.1:{args.port} "
          f"(models={server.RequestHandlerClass.state.models})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
