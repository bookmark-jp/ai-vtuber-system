"""/api/start の冪等化と再起動時の残タスク処理のテスト（start-fix）

2026-11-21 の検証配信で、/api/start の二重投入を契機に再起動経路の
ループキャンセルがタイムアウトし（remaining=['idle']）、残タスクを
引き継いだ新セッションが発話生成を一切回さないまま沈黙した事象への
対策を検証する:
- /api/start はセッション開始済みなら再起動せず already_running を
  返す（video_id が異なる場合も現行セッションを維持する）。
- _cancel_tasks は1回のキャンセルを吸収するタスクへ、追加ラウンドで
  キャンセルを送り直す。
- start は残タスクが止め切れない場合、開始成功を装わず
  PreviousLoopsStuckError で中止する。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import backend.orchestrator as orchestrator_module
from backend.api import http_routes
from backend.orchestrator import Orchestrator, PreviousLoopsStuckError


# ── /api/start の冪等化 ──────────────────────────────────────

class _FakeStatus:
    def __init__(self, video_id: str):
        self.video_id = video_id


class _FakeOrchestrator:
    """開始状態と start 呼び出しを記録するフェイク"""

    def __init__(self, running: bool, video_id: str = ""):
        self.is_running = running
        self._status = _FakeStatus(video_id)
        self.start_calls: list[str] = []

    async def start(self, video_id: str | None = None):
        self.start_calls.append(video_id or "")
        self.is_running = True
        self._status.video_id = video_id or ""


def _patch_start_route(monkeypatch, fake: _FakeOrchestrator) -> list[str]:
    """http_routes の依存をフェイクへ差し替え、状態書き込みを記録する"""
    writes: list[str] = []
    monkeypatch.setattr(http_routes, "orchestrator", fake)
    monkeypatch.setattr(http_routes, "write_stream_state",
                        lambda video_id: writes.append(video_id))
    return writes


async def test_api_start_returns_already_running_without_restart(
        monkeypatch):
    fake = _FakeOrchestrator(running=True, video_id="abc123")
    writes = _patch_start_route(monkeypatch, fake)
    resp = await http_routes.api_start({"video_id": "abc123"})
    assert resp == {"ok": True, "already_running": True,
                    "video_id": "abc123"}
    assert fake.start_calls == []      # 再起動していない
    assert writes == []                # 状態ファイルも書き直さない


async def test_api_start_keeps_current_session_when_video_id_differs(
        monkeypatch):
    fake = _FakeOrchestrator(running=True, video_id="abc123")
    writes = _patch_start_route(monkeypatch, fake)
    resp = await http_routes.api_start({"video_id": "xyz999"})
    # 黙って差し替えず、現行セッションの video_id を返す
    assert resp == {"ok": True, "already_running": True,
                    "video_id": "abc123"}
    assert fake.start_calls == []
    assert writes == []


async def test_api_start_starts_normally_when_not_running(monkeypatch):
    # ウォッチドッグ復旧（新プロセスへの /api/start 再発行）と同じ形:
    # セッション未開始なら通常どおり開始し、状態ファイルを作る
    fake = _FakeOrchestrator(running=False)
    writes = _patch_start_route(monkeypatch, fake)
    resp = await http_routes.api_start({"video_id": "abc123"})
    assert resp == {"ok": True, "video_id": "abc123"}
    assert fake.start_calls == ["abc123"]
    assert writes == ["abc123"]


async def test_api_start_serializes_concurrent_calls(monkeypatch):
    # 開始処理の途中に2回目が来ても、開始完了後に判定されて
    # already_running になる（開始途中の状態で再起動経路へ入らない）
    fake = _FakeOrchestrator(running=False)
    gate = asyncio.Event()
    real_start = fake.start

    async def _slow_start(video_id=None):
        await gate.wait()
        await real_start(video_id)

    fake.start = _slow_start
    _patch_start_route(monkeypatch, fake)
    first = asyncio.create_task(
        http_routes.api_start({"video_id": "abc123"}))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(
        http_routes.api_start({"video_id": "abc123"}))
    await asyncio.sleep(0.1)
    gate.set()
    resp1, resp2 = await asyncio.gather(first, second)
    assert resp1 == {"ok": True, "video_id": "abc123"}
    assert resp2 == {"ok": True, "already_running": True,
                     "video_id": "abc123"}
    assert fake.start_calls == ["abc123"]


async def test_api_start_returns_409_when_previous_loops_stuck(
        monkeypatch):
    fake = _FakeOrchestrator(running=False)

    async def _stuck_start(video_id=None):
        raise PreviousLoopsStuckError("previous loops did not stop: idle")

    fake.start = _stuck_start
    _patch_start_route(monkeypatch, fake)
    with pytest.raises(HTTPException) as excinfo:
        await http_routes.api_start({"video_id": "abc123"})
    assert excinfo.value.status_code == 409


# ── _cancel_tasks のエスカレーション ─────────────────────────

def _fast_cancel_timeouts(monkeypatch):
    monkeypatch.setattr(orchestrator_module,
                        "STOP_LOOPS_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(orchestrator_module,
                        "STOP_CANCEL_ESCALATE_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(orchestrator_module,
                        "STOP_CANCEL_ESCALATE_ROUNDS", 2)


def _bare_orchestrator() -> Orchestrator:
    """__init__ を経ずに最低限の属性だけ持つ個体を作る"""
    orch = Orchestrator.__new__(Orchestrator)
    orch._tasks = []
    orch._running = False
    return orch


async def test_cancel_tasks_escalates_and_kills_swallowing_task(
        monkeypatch):
    # 1回目の CancelledError を吸収して次の await へ進むタスク
    # （生成パイプラインのフォールバック層の再現）でも、追加
    # ラウンドのキャンセルで終了できる
    _fast_cancel_timeouts(monkeypatch)
    orch = _bare_orchestrator()

    async def _swallow_once():
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            pass
        await asyncio.Event().wait()  # 2回目のキャンセルで終了する

    task = asyncio.create_task(_swallow_once(), name="idle")
    orch._tasks = [task]
    await asyncio.sleep(0.05)
    await orch._cancel_tasks()
    assert orch._tasks == []
    assert task.done()


# ── start の中止と続行 ───────────────────────────────────────

def _startable_orchestrator() -> Orchestrator:
    """再起動分岐を通れる最小限の属性を持つ個体を作る"""
    orch = _bare_orchestrator()
    orch._running = True
    orch._post_stop_task = None
    orch._prefetch_task = None
    orch._prefetched = None
    orch._source = None
    orch._status = SimpleNamespace(video_id="")
    orch._cfg = SimpleNamespace(
        youtube=SimpleNamespace(primary_source="youtube", video_id=""))
    orch._recent_speech_norms = {}
    orch._short_phrase_events = {}
    orch._archiver = None
    orch._agents = []
    return orch


async def test_start_aborts_when_previous_loops_stuck(monkeypatch):
    _fast_cancel_timeouts(monkeypatch)
    orch = _startable_orchestrator()
    release = asyncio.Event()

    async def _stuck():
        # キャンセルを何度送られても終わらないタスク
        while not release.is_set():
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                pass

    task = asyncio.create_task(_stuck(), name="idle")
    orch._tasks = [task]
    await asyncio.sleep(0.05)
    with pytest.raises(PreviousLoopsStuckError):
        await orch.start("abc123")
    # 開始成功を装わない: 新しいループは作られず、残タスクは
    # 追跡したまま（次回の start/stop で再度畳む対象になる）
    assert orch._running is False
    assert orch._tasks == [task]
    release.set()
    await asyncio.gather(task, return_exceptions=True)


async def test_start_proceeds_when_leftover_dies_on_escalation(
        monkeypatch):
    _fast_cancel_timeouts(monkeypatch)
    orch = _startable_orchestrator()

    async def _swallow_once():
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            pass
        await asyncio.Event().wait()

    task = asyncio.create_task(_swallow_once(), name="idle")
    orch._tasks = [task]
    await asyncio.sleep(0.05)

    class _Sentinel(Exception):
        pass

    def _build_sources(video_id):
        raise _Sentinel()

    orch._build_sources = _build_sources
    # 再起動分岐を抜けて _build_sources まで到達すれば続行できた証拠
    with pytest.raises(_Sentinel):
        await orch.start("abc123")
    assert orch._tasks == []
    assert task.done()
