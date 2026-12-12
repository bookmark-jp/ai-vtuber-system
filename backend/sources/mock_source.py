"""MockSource: 開発・テスト用コメントソース。JSONLファイルまたはハードコードリストから再生。"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator

from backend.logger import get_logger
from backend.models import Comment
from backend.sources.base import CommentSource
from backend.sources.scenario import ScenarioEntry, load_scenario, schedule

logger = get_logger(__name__)

# デフォルトのサンプルコメント
_SAMPLE_COMMENTS = [
    {"author": "ユーザーA", "message": "こんにちは！配信みてるよ！"},
    {"author": "ユーザーB", "message": "今日も元気そうで良かった"},
    {"author": "ユーザーC", "message": "最近どんなゲームやってるの？"},
    {"author": "ユーザーD", "message": "プログラミングって難しいですか？"},
    {"author": "ユーザーE", "message": "Character2ちゃん大好きー！"},
    {"author": "ユーザーF", "message": "このシステムどうやって作ったの？"},
    {"author": "ユーザーG", "message": "配信いつも楽しみにしてます"},
    {"author": "ユーザーH", "message": "今日の天気どう思う？"},
    {"author": "ユーザーI", "message": "AIってすごいね！"},
    {"author": "ユーザーJ", "message": "次はどんな話する？"},
]


class MockSource(CommentSource):
    """
    開発用モックソース。
    - jsonl_path を指定すると、JSONLファイルからコメントを再生
      （シナリオ形式: backend/sources/scenario.py。行に at_sec があれば
      開始からのオフセットで投稿され、superchat_amount も Comment へ渡る。
      at_sec の無い従来形式は interval_sec 間隔の再生で従来どおり）
    - 未指定ならサンプルコメントをループ
    - interval_sec で投稿間隔を調整（デフォルト3秒）
    """

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        interval_sec: float = 3.0,
        loop: bool = True,
    ):
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._interval_sec = interval_sec
        self._loop = loop
        self._running = False
        self._queue: asyncio.Queue[Comment] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._schedule: list[tuple[float, ScenarioEntry]] = []

    async def start(self, video_id: str) -> None:
        self._running = True
        if self._jsonl_path and self._jsonl_path.exists():
            entries = load_scenario(self._jsonl_path)
        else:
            entries = [ScenarioEntry(at_sec=None,
                                     author=str(raw.get("author", "名無し")),
                                     message=str(raw.get("message", "")))
                       for raw in _SAMPLE_COMMENTS]
        self._schedule = schedule(entries, self._interval_sec)

        logger.info("MockSource started", count=len(self._schedule), video_id=video_id)
        self._task = asyncio.create_task(self._feed())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
        logger.info("MockSource stopped")

    async def _feed(self) -> None:
        idx = 0
        started = time.monotonic()
        while self._running:
            if idx >= len(self._schedule):
                if self._loop and self._schedule:
                    idx = 0
                    started = time.monotonic()
                else:
                    break
            at, entry = self._schedule[idx]
            wait = started + at - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            if not self._running:
                break
            comment = Comment(
                id=f"mock_{idx:04d}",
                author=entry.author,
                # チャンネルIDは著者ごとに安定させる。トリアージの重複・
                # 初コメ判定はチャンネルIDをキーにするため、行番号で変えると
                # 同一著者の再送が「別人の初コメ」に化けて選別検証が
                # 成立しない（2026-11-23 負荷試験のハーネス忠実度として是正）
                author_channel_id=f"mock_ch_{entry.author}",
                message=entry.message,
                timestamp=datetime.now(),
                is_superchat=entry.is_superchat,
                superchat_amount=entry.superchat_amount,
                is_member=entry.is_member,
                is_moderator=entry.is_moderator,
            )
            await self._queue.put(comment)
            idx += 1

    async def comments(self) -> AsyncIterator[Comment]:  # type: ignore[override]
        while self._running or not self._queue.empty():
            try:
                comment = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield comment
            except asyncio.TimeoutError:
                continue

    @property
    def is_healthy(self) -> bool:
        return self._running
