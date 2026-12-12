"""LlamaCppBackend: llama-server（ベース共有＋LoRA切替）用のLLMバックエンド

OpenAI互換の共通実装（OpenAICompatBackend）を土台に、llama-server 固有の
振る舞いだけを足す（移行計画書 lora-migration-plan-20261129/PLAN.md 第2・3節）:

- LoRAアダプタ切替: 1台の llama-server に純ベース＋複数アダプタを載せ、
  発話者（=このインスタンスの cfg.model に書かれたアダプタキー）ごとに
  POST /lora-adapters で適用セットを切り替える。POST はサーバー全体の
  適用セット変更なので、生成は base_url 単位の共有ロックで全面直列化
  する（サーバーは -np 1 前提）。切替に失敗したら生成せず skip を返し、
  agent 側フォールバックに委ねる（素のベースで人格なし発話を流す経路は
  作らない）。
- probe(): failback 判定用の実生成プローブ。OllamaBackend.probe と同じ
  意味論（短いストリーミング生成が最後まで流れ、completion_tokens>=16
  を健全条件とする。短文一括プローブの誤判定事故 2026-11-21 の教訓）。
- preload(): モデル先読みではなく「自分のアダプタの先行適用」に
  読み替える。ロックが取れなければ（他話者が生成中）何もしない。
- last_generation_meta(): usage / timings を現行の観測キー
  （prompt_eval_count / eval_count / done_reason 等）へ写像する。
- 文脈溢れの事前切り詰め: サーバーの固定文脈長（/props の n_ctx、
  取れなければ既定 16384）を超える見込みのとき、usage 実測で較正した
  文字数→トークン数比で推定し、古い履歴から落とす（system は保持）。
- payload から model を落とす（cfg.model はアダプタキーであり、
  サーバー側のモデル名ではないため）。
- ストリーミングは思考フィールド（reasoning_content）を発話に混ぜない
  （思考オフが前提。content が空なら空応答として扱う）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import PureWindowsPath
from typing import AsyncIterator

import httpx

from backend.config import LLMBackendConfig
from backend.llm.openai_compat import OpenAICompatBackend
from backend.logger import get_logger
from backend.models import ChatMessage, LLMResponse

logger = get_logger(__name__)

# ストリーミング生成の読み取りタイムアウト（秒）。OllamaBackend と同じ
# 60秒（中途停滞の切り上げ。プリフィルと切替には十分な余裕がある）
_STREAM_READ_TIMEOUT_SEC = 60.0

# /props から文脈長が取れなかった場合の既定（起動パラメータ -c 16384）
_DEFAULT_CONTEXT_LIMIT = 16384

# probe のプロンプト（OllamaBackend.probe と同一文）
_PROBE_PROMPT = "今日の配信の見どころを、3文くらいで紹介してください。"


class LlamaCppBackend(OpenAICompatBackend):
    """llama-server 専用バックエンド（ベース共有＋LoRAアダプタ切替）"""

    backend_name = "llamacpp"
    default_base_url = "http://localhost:18180/v1"
    default_model = ""

    # サーバー（base_url のルート）単位の共有状態。キャラ別インスタンスが
    # 同じサーバーを向くため、ロックと「現在適用中のアダプタ」は
    # インスタンスではなくサーバー側に持つ
    _locks: dict[str, asyncio.Lock] = {}
    _applied_adapter: dict[str, str | None] = {}

    def __init__(self, cfg: LLMBackendConfig):
        super().__init__(cfg)
        # cfg.model はサーバーのモデル名ではなくアダプタキー（"Character1" 等）。
        # 空なら「アダプタなし（素のベース）」として切替を行わない
        self._adapter_key: str = (cfg.model or "").strip()
        self._adapter_id: int | None = None
        self._last_gen_meta: dict = {}
        self._context_limit: int = _DEFAULT_CONTEXT_LIMIT
        self._props_fetched: bool = False
        # プロンプトの文字数→トークン数の較正（事前切り詰めの推定用。
        # usage.prompt_tokens の実測で逐次較正する。OllamaBackend と同じ方式）
        self._tokens_per_char: float | None = None

    # ── サーバー共有の状態 ────────────────────────────────────

    @property
    def _server_root(self) -> str:
        base = (self._cfg.base_url or self.default_base_url).rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base

    def _lock(self) -> asyncio.Lock:
        root = self._server_root
        lock = LlamaCppBackend._locks.get(root)
        if lock is None:
            lock = asyncio.Lock()
            LlamaCppBackend._locks[root] = lock
        return lock

    @classmethod
    def _reset_shared_state(cls) -> None:
        """テスト用: サーバー共有状態（ロック・適用中アダプタ）を初期化する"""
        cls._locks.clear()
        cls._applied_adapter.clear()

    # ── アダプタ解決・切替 ────────────────────────────────────

    @staticmethod
    def _adapter_key_from_path(path: str) -> str:
        stem = PureWindowsPath(str(path)).stem
        if stem.endswith("-lora"):
            stem = stem[:-len("-lora")]
        return stem

    async def _resolve_adapter(self, client: httpx.AsyncClient) -> bool:
        """GET /lora-adapters から自分のアダプタ id を解決し、
        あわせてサーバーの現在適用状態と /props の文脈長を取り込む。"""
        try:
            resp = await client.get(f"{self._server_root}/lora-adapters",
                                    timeout=httpx.Timeout(10.0, connect=5.0))
            resp.raise_for_status()
            adapters = resp.json()
        except Exception as e:
            logger.warning("llamacpp: GET /lora-adapters failed",
                           error_type=type(e).__name__, error=repr(e)[:200])
            return False
        applied: list[str] = []
        for entry in adapters or []:
            key = self._adapter_key_from_path(entry.get("path", ""))
            if float(entry.get("scale") or 0) > 0:
                applied.append(key)
            if key == self._adapter_key:
                self._adapter_id = int(entry.get("id"))
        # 適用中がちょうど1つなら、それがサーバーの現在状態。
        # 0個・複数は「不明」として初回生成で必ず POST させる
        LlamaCppBackend._applied_adapter[self._server_root] = (
            applied[0] if len(applied) == 1 else None)
        if not self._props_fetched:
            self._props_fetched = True
            await self._fetch_context_limit(client)
        if self._adapter_id is None:
            logger.error("llamacpp: adapter key not found on server",
                         adapter_key=self._adapter_key,
                         known=[self._adapter_key_from_path(a.get("path", ""))
                                for a in adapters or []])
            return False
        return True

    async def _fetch_context_limit(self, client: httpx.AsyncClient) -> None:
        try:
            resp = await client.get(f"{self._server_root}/props",
                                    timeout=httpx.Timeout(10.0, connect=5.0))
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return
        n_ctx = data.get("n_ctx")
        if n_ctx is None:
            n_ctx = (data.get("default_generation_settings") or {}).get("n_ctx")
        if isinstance(n_ctx, int) and n_ctx > 0:
            self._context_limit = n_ctx
            logger.info("llamacpp: context limit from /props", n_ctx=n_ctx)

    async def _ensure_adapter(self, client: httpx.AsyncClient) -> bool:
        """自分のアダプタが適用済みであることを保証する（ロック保持中に呼ぶ）。

        失敗したら False。呼び出し側は生成せず skip を返すこと
        （間違ったアダプタ・素のベースで喋る事故を構造的に防ぐ）。
        """
        if not self._adapter_key:
            return True
        if self._adapter_id is None:
            if not await self._resolve_adapter(client):
                self._healthy = False
                return False
        root = self._server_root
        if LlamaCppBackend._applied_adapter.get(root) == self._adapter_key:
            return True
        started = time.monotonic()
        try:
            resp = await client.post(
                f"{root}/lora-adapters",
                json=[{"id": self._adapter_id, "scale": 1.0}],
                timeout=httpx.Timeout(15.0, connect=5.0))
            resp.raise_for_status()
        except Exception as e:
            logger.warning("llamacpp: POST /lora-adapters failed",
                           adapter_key=self._adapter_key,
                           error_type=type(e).__name__, error=repr(e)[:200])
            self._healthy = False
            return False
        LlamaCppBackend._applied_adapter[root] = self._adapter_key
        logger.info("llamacpp: adapter switched", adapter_key=self._adapter_key,
                    adapter_id=self._adapter_id,
                    duration_ms=int((time.monotonic() - started) * 1000))
        return True

    # ── リクエスト組み立て ────────────────────────────────────

    def _build_payload(self, system_prompt: str, messages: list[ChatMessage],
                       stream: bool, temperature: float | None = None,
                       max_tokens: int | None = None) -> dict:
        msgs = self._truncate_messages(system_prompt, list(messages),
                                       max_tokens)
        payload = super()._build_payload(system_prompt, msgs, stream,
                                         temperature=temperature,
                                         max_tokens=max_tokens)
        # cfg.model はアダプタキーなので、サーバーへは送らない
        payload.pop("model", None)
        return payload

    def _truncate_messages(self, system_prompt: str,
                           messages: list[ChatMessage],
                           max_tokens: int | None) -> list[ChatMessage]:
        """固定文脈長を超える見込みのとき、古い履歴から落とす。

        推定は usage 実測で較正した文字数→トークン数比（未較正なら 1.0）。
        直近2件は必ず残す。呼び出し側の履歴そのものは変えない。
        """
        limit = self._context_limit
        mt = self._cfg.max_tokens if max_tokens is None else max_tokens
        budget = limit - int(mt) - 256
        if budget <= 0:
            return messages
        ratio = self._tokens_per_char or 1.0

        def est(msgs: list[ChatMessage]) -> float:
            return (len(system_prompt)
                    + sum(len(m.content or "") for m in msgs)) * ratio

        dropped = 0
        while len(messages) > 2 and est(messages) > budget:
            messages.pop(0)
            dropped += 1
        if dropped:
            logger.warning(
                "llamacpp: pre-truncating history for fixed context",
                adapter_key=self._adapter_key, context_limit=limit,
                dropped=dropped, kept=len(messages),
                est_prompt_tokens=int(est(messages)), budget=budget)
        return messages

    # ── 生成メタ ──────────────────────────────────────────────

    def _capture_meta(self, usage: dict | None, timings: dict | None,
                      finish_reason: str | None) -> None:
        usage = usage or {}
        timings = timings or {}
        self._last_gen_meta = {
            "done_reason": finish_reason,
            "eval_count": usage.get("completion_tokens"),
            "prompt_eval_count": usage.get("prompt_tokens"),
            "thinking_chars": 0,
            "total_duration_ms": None,
            "eval_duration_ms": (int(timings["predicted_ms"])
                                 if timings.get("predicted_ms") is not None
                                 else None),
            "prompt_eval_duration_ms": (int(timings["prompt_ms"])
                                        if timings.get("prompt_ms") is not None
                                        else None),
            "load_duration_ms": None,
        }
        pec = usage.get("prompt_tokens")
        if pec and self._last_prompt_chars > 0:
            ratio = pec / self._last_prompt_chars
            self._tokens_per_char = min(2.5, max(0.2, ratio))

    def _extract_text(self, data: dict) -> str:
        choices = data.get("choices") or []
        finish = choices[0].get("finish_reason") if choices else None
        self._capture_meta(data.get("usage"), data.get("timings"), finish)
        return super()._extract_text(data)

    def last_generation_meta(self) -> dict:
        return dict(self._last_gen_meta)

    def context_status(self) -> dict:
        return {
            "adaptive": False,
            "num_ctx": self._context_limit,
            "last_prompt_eval_count": (
                self._last_gen_meta.get("prompt_eval_count")),
            "last_done_reason": self._last_gen_meta.get("done_reason"),
            "model": self._adapter_key or self._cfg.model,
            "backend": "llamacpp",
        }

    # ── 一括生成 ──────────────────────────────────────────────

    async def generate(self, system_prompt: str, messages: list[ChatMessage],
                       *, route: str = "respond",
                       temperature: float | None = None,
                       max_tokens: int | None = None) -> LLMResponse:
        async with self._lock():
            if not await self._ensure_adapter(self._get_client()):
                return LLMResponse(speech="", skip=True)
            return await super().generate(
                system_prompt, messages, route=route,
                temperature=temperature, max_tokens=max_tokens)

    # ── ストリーミング生成 ────────────────────────────────────
    # 親実装（iter_openai_sse）は usage / timings / finish_reason を捨て、
    # reasoning_content へのフォールバックも持つため、メタ保持と
    # 「思考を発話に混ぜない」を両立させるためここで読み直す。

    async def generate_stream(self, system_prompt: str,
                              messages: list[ChatMessage],
                              *, route: str = "respond",
                              temperature: float | None = None,
                              max_tokens: int | None = None) -> AsyncIterator[str]:
        async with self._lock():
            if not await self._ensure_adapter(self._get_client()):
                return
            async for delta in self._stream_locked(
                    system_prompt, messages, route=route,
                    temperature=temperature, max_tokens=max_tokens):
                yield delta

    async def _stream_locked(self, system_prompt: str,
                             messages: list[ChatMessage],
                             *, route: str = "respond",
                             temperature: float | None = None,
                             max_tokens: int | None = None) -> AsyncIterator[str]:
        if self.requires_api_key and not self._api_key():
            logger.error(f"{self.name}: API key not set", env=self.api_key_env)
            return
        payload = self._build_payload(system_prompt, messages, stream=True,
                                      temperature=temperature,
                                      max_tokens=max_tokens)
        started = time.monotonic()
        usage: dict | None = None
        timings: dict | None = None
        finish_reason: str | None = None
        token_deltas = 0
        try:
            async with self._get_client().stream(
                    "POST", self._url, json=payload, headers=self._headers(),
                    timeout=httpx.Timeout(120.0, connect=10.0,
                                          read=_STREAM_READ_TIMEOUT_SEC)) as resp:
                resp.raise_for_status()
                self._healthy = True
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("timings"):
                        timings = chunk["timings"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        token_deltas += 1
                        yield content
            if usage is None:
                usage = {"completion_tokens": token_deltas}
            self._capture_meta(usage, timings, finish_reason)
            logger.info(
                "llamacpp generation (stream)", adapter_key=self._adapter_key,
                route=route,
                duration_ms=int((time.monotonic() - started) * 1000),
                eval_count=self._last_gen_meta.get("eval_count"),
                prompt_eval_count=self._last_gen_meta.get("prompt_eval_count"),
                prompt_eval_duration_ms=self._last_gen_meta.get(
                    "prompt_eval_duration_ms"),
                eval_duration_ms=self._last_gen_meta.get("eval_duration_ms"))
        except httpx.ConnectError:
            logger.warning(
                "llamacpp stream: connection refused"
                " — is llama-server running?", url=self._url)
            self._healthy = False
            self._last_gen_meta = {**self._last_gen_meta,
                                   "stream_error": "ConnectError"}
        except Exception as e:
            logger.warning("llamacpp stream error",
                           error_type=type(e).__name__, error=repr(e)[:300],
                           duration_ms=int((time.monotonic() - started) * 1000))
            self._healthy = False
            self._last_gen_meta = {**self._last_gen_meta,
                                   "stream_error": type(e).__name__}

    # ── probe / preload / warmup ──────────────────────────────

    async def probe(self) -> bool:
        """回復確認用の実生成プローブ（failback 判定用）。

        OllamaBackend.probe と同じ意味論: 実生成に近い条件で、短い
        ストリーミング生成が最後まで流れることをもって健全とする。
        自分のアダプタを適用した状態で判定する（素のベースの応答で
        「人格経路が健全」と誤判定しないため）。
        """
        client = self._get_client()
        async with self._lock():
            if not await self._ensure_adapter(client):
                self._healthy = False
                return False
            payload: dict = {
                "messages": [{"role": "user", "content": _PROBE_PROMPT}],
                "temperature": 0.0,
                "max_tokens": 48,
                "stream": True,
            }
            for key, value in (self._cfg.extra_payload or {}).items():
                payload[key] = value
            started = time.monotonic()
            usage_tokens: int | None = None
            delta_count = 0
            done = False
            try:
                async with client.stream(
                        "POST", self._url, json=payload,
                        headers=self._headers(),
                        timeout=httpx.Timeout(45.0, connect=5.0)) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            done = True
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("usage"):
                            usage_tokens = int(chunk["usage"].get(
                                "completion_tokens") or 0)
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if delta.get("content"):
                                delta_count += 1
                            if choices[0].get("finish_reason"):
                                done = True
            except Exception as e:
                logger.debug("llamacpp probe failed",
                             error_type=type(e).__name__, error=str(e))
            eval_count = (usage_tokens if usage_tokens is not None
                          else delta_count)
            ok = done and eval_count >= 16
            logger.info("llamacpp probe", adapter_key=self._adapter_key, ok=ok,
                        eval_count=eval_count,
                        duration_ms=int((time.monotonic() - started) * 1000))
            self._healthy = ok
            return ok

    async def preload(self) -> bool:
        """自分のアダプタを先に適用しておく（対策Cの読み替え）。

        他話者の生成が進行中（ロックが取れない）なら何もしない。
        生成中のサーバーへ POST を割り込ませないための措置。
        """
        if not self._adapter_key:
            return False
        lock = self._lock()
        try:
            await asyncio.wait_for(lock.acquire(), timeout=1.0)
        except asyncio.TimeoutError:
            return False
        try:
            return await self._ensure_adapter(self._get_client())
        finally:
            lock.release()

    async def warmup(self) -> bool:
        """llama-server の /health を確認する（モデルは常駐が前提）"""
        try:
            resp = await self._get_client().get(
                f"{self._server_root}/health",
                timeout=httpx.Timeout(5.0, connect=3.0))
            return resp.status_code == 200
        except Exception:
            return False
