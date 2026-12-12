"""LlamaCppBackend のテスト（llama-server は httpx.MockTransport で模す）

検証する振る舞い（移行計画書 第2・3節）:
- 発話者ごとの LoRA アダプタ切替（POST /lora-adapters、全面直列化の前提）
- payload から model を落とす（cfg.model はアダプタキー）
- アダプタ解決失敗時は生成せず skip（素のベースで喋らない）
- 実生成プローブの意味論（ストリーム完走＋completion_tokens>=16）
- 生成メタの写像（usage / timings → prompt_eval_count 等）
- 固定文脈長に対する事前切り詰め
"""
import json

import httpx
import pytest

from backend.config import LLMBackendConfig
from backend.factory import LLM_BACKENDS
from backend.llm.llamacpp_backend import LlamaCppBackend
from backend.models import ChatMessage

ADAPTERS = [
    {"id": 0, "path": "<YOUR_PATH>/lora-test/Character1-lora.gguf", "scale": 0.0},
    {"id": 1, "path": "<YOUR_PATH>/lora-test/Character2-lora.gguf", "scale": 0.0},
]

MSGS = [ChatMessage(role="user", content="テスト")]


class FakeServer:
    """llama-server の必要エンドポイントだけを模す"""

    def __init__(self, n_ctx=16384, stream_tokens=20, adapters=None):
        self.posts: list = []
        self.payloads: list = []
        self.n_ctx = n_ctx
        self.stream_tokens = stream_tokens
        self.adapters = ADAPTERS if adapters is None else adapters
        self.fail_post = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/lora-adapters" and request.method == "GET":
            return httpx.Response(200, json=self.adapters)
        if path == "/lora-adapters" and request.method == "POST":
            if self.fail_post:
                return httpx.Response(500, text="boom")
            self.posts.append(json.loads(request.content))
            return httpx.Response(200, json={})
        if path == "/props":
            return httpx.Response(200, json={"n_ctx": self.n_ctx,
                                             "total_slots": 1})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/v1/chat/completions":
            payload = json.loads(request.content)
            self.payloads.append(payload)
            if payload.get("stream"):
                lines = []
                for _ in range(self.stream_tokens):
                    chunk = {"choices": [{"delta": {"content": "あ"},
                                          "finish_reason": None}]}
                    lines.append("data: " + json.dumps(chunk,
                                                       ensure_ascii=False))
                final = {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1234,
                              "completion_tokens": self.stream_tokens},
                    "timings": {"prompt_ms": 100.0, "predicted_ms": 50.0},
                }
                lines.append("data: " + json.dumps(final))
                lines.append("data: [DONE]")
                body = "\n".join(lines) + "\n"
                return httpx.Response(
                    200, content=body.encode("utf-8"),
                    headers={"content-type": "text/event-stream"})
            data = {
                "choices": [{
                    "message": {"content": "[emo:happy][mot:nod]やあ"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1234, "completion_tokens": 7},
                "timings": {"prompt_ms": 100.0, "predicted_ms": 50.0},
            }
            return httpx.Response(200, json=data)
        return httpx.Response(404, text="not found")


def make_backend(server: FakeServer, model: str = "Character1",
                 max_tokens: int = 500) -> LlamaCppBackend:
    cfg = LLMBackendConfig(
        base_url="http://localhost:18180/v1", model=model,
        temperature=0.8, max_tokens=max_tokens,
        extra_payload={"chat_template_kwargs": {"enable_thinking": False},
                       "stream_options": {"include_usage": True}})
    backend = LlamaCppBackend(cfg)
    backend.protocol = "tag"
    backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(server.handler))
    return backend


@pytest.fixture(autouse=True)
def reset_shared():
    LlamaCppBackend._reset_shared_state()
    yield
    LlamaCppBackend._reset_shared_state()


def test_adapter_key_from_path_windows_backslash():
    path = chr(92).join(["C:", "your-dir", "lora-test", "Character2-lora.gguf"])
    assert LlamaCppBackend._adapter_key_from_path(path) == "Character2"
    assert LlamaCppBackend._adapter_key_from_path(
        "C:/x/Character1-lora.gguf") == "Character1"


@pytest.mark.asyncio
async def test_generate_switches_adapter_and_omits_model():
    server = FakeServer()
    backend = make_backend(server)
    result = await backend.generate("sys", MSGS)
    assert not result.skip
    assert result.speech == "やあ"
    assert server.posts == [[{"id": 0, "scale": 1.0}]]
    assert "model" not in server.payloads[0]
    meta = backend.last_generation_meta()
    assert meta["prompt_eval_count"] == 1234
    assert meta["eval_count"] == 7
    assert meta["done_reason"] == "stop"
    assert meta["prompt_eval_duration_ms"] == 100
    # 同じ話者の2回目は切替 POST を省略する
    await backend.generate("sys", MSGS)
    assert len(server.posts) == 1


@pytest.mark.asyncio
async def test_two_instances_alternate_adapters():
    server = FakeServer()
    Character1 = make_backend(server, "Character1")
    Character2 = make_backend(server, "Character2")
    await Character1.generate("sys", MSGS)
    await Character2.generate("sys", MSGS)
    await Character1.generate("sys", MSGS)
    assert server.posts == [[{"id": 0, "scale": 1.0}],
                            [{"id": 1, "scale": 1.0}],
                            [{"id": 0, "scale": 1.0}]]


@pytest.mark.asyncio
async def test_unknown_adapter_key_skips_without_generating():
    server = FakeServer()
    backend = make_backend(server, "nobody")
    result = await backend.generate("sys", MSGS)
    assert result.skip
    assert backend.is_healthy is False
    assert server.payloads == []


@pytest.mark.asyncio
async def test_adapter_post_failure_skips():
    server = FakeServer()
    server.fail_post = True
    backend = make_backend(server)
    result = await backend.generate("sys", MSGS)
    assert result.skip
    assert backend.is_healthy is False
    assert server.payloads == []


@pytest.mark.asyncio
async def test_stream_yields_content_and_captures_meta():
    server = FakeServer(stream_tokens=20)
    backend = make_backend(server)
    chunks = [d async for d in backend.generate_stream("sys", MSGS)]
    assert "".join(chunks) == "あ" * 20
    meta = backend.last_generation_meta()
    assert meta["eval_count"] == 20
    assert meta["prompt_eval_count"] == 1234
    assert meta["done_reason"] == "stop"
    assert meta["eval_duration_ms"] == 50


@pytest.mark.asyncio
async def test_probe_ok_with_enough_tokens():
    server = FakeServer(stream_tokens=20)
    backend = make_backend(server)
    assert await backend.probe() is True
    assert backend.is_healthy is True


@pytest.mark.asyncio
async def test_probe_fails_on_short_stream():
    server = FakeServer(stream_tokens=3)
    backend = make_backend(server)
    assert await backend.probe() is False
    assert backend.is_healthy is False


@pytest.mark.asyncio
async def test_preload_applies_adapter_without_generation():
    server = FakeServer()
    Character2 = make_backend(server, "Character2")
    assert await Character2.preload() is True
    assert server.posts == [[{"id": 1, "scale": 1.0}]]
    assert server.payloads == []
    # 適用済みなら生成時の POST は省略される
    await Character2.generate("sys", MSGS)
    assert len(server.posts) == 1


@pytest.mark.asyncio
async def test_truncation_with_small_context():
    server = FakeServer(n_ctx=1000)
    backend = make_backend(server, max_tokens=100)
    msgs = [ChatMessage(role="user", content="x" * 200) for _ in range(10)]
    await backend.generate("s" * 100, msgs)
    sent = server.payloads[-1]["messages"]
    # system + 直近2件まで切り詰められる（予算 1000-100-256=644）
    assert len(sent) == 3
    assert sent[0]["role"] == "system"
    # 呼び出し側の履歴は壊さない
    assert len(msgs) == 10


@pytest.mark.asyncio
async def test_context_status_reports_fixed_limit():
    server = FakeServer(n_ctx=16384)
    backend = make_backend(server)
    await backend.generate("sys", MSGS)
    status = backend.context_status()
    assert status["num_ctx"] == 16384
    assert status["adaptive"] is False
    assert status["last_prompt_eval_count"] == 1234


def test_factory_llamacpp_builds_subclass():
    cfg = LLMBackendConfig(base_url="http://localhost:18180/v1",
                           model="Character1")
    backend = LLM_BACKENDS["llamacpp"](cfg)
    assert isinstance(backend, LlamaCppBackend)
    assert backend.name == "llamacpp"
