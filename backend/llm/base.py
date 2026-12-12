"""LLMBackend インターフェース"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import AsyncIterator

from backend.llm.parser import render_tag_output
from backend.models import ChatMessage, LLMResponse


class LLMBackend(ABC):
    """
    route: 応答の種別（"respond"=即応が要る応答 / "idle"=待機系）。
    ハイブリッド振り分け（HybridRouter）だけが使う。他のバックエンドは無視してよい。
    """

    # 出力プロトコル（"json" | "tag"）。factory が config.llm.protocol を
    # スタンプする。バックエンド側のパーサ選択と、Ollama の format:json
    # 抑制に使う（Phase 5 Stage D）
    protocol: str = "json"

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        route: str = "respond",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """応答生成。必ずLLMResponseを返す。失敗時はskip=Trueで返す。

        temperature: 生成温度の呼び出し単位の上書き（None＝バックエンド設定値
        のまま）。反復ブロック回復リトライなど、条件を変えて再生成したい
        場面だけが渡す（Phase 4）。

        max_tokens: 生成上限の呼び出し単位の上書き（None＝バックエンド設定値
        のまま）。フォールバック中は相手のコンテキスト上限に合わせて
        下げるために使う（2026-11-24 failback2 案B）。temperature と同じく、
        呼び出し側は指定があるときだけ渡す。
        """

    async def generate_stream(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        *,
        route: str = "respond",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """
        生成中のテキスト断片を順にyieldする。
        SpeechStreamParser に食わせることで、全文完成を待たずに発話を始められる。

        ストリーミング非対応のバックエンドはこのデフォルト実装が使われ、
        generate() の結果を一括で1回だけyieldする（呼び出し側は同じコードで動く）。
        """
        result = await self.generate(system_prompt, messages, route=route,
                                     temperature=temperature,
                                     max_tokens=max_tokens)
        if result.raw:
            if isinstance(result.raw, dict) \
                    and result.raw.get("protocol") == "tag":
                # タグ方式では下流の TagSpeechStreamParser が読める形で流す
                yield render_tag_output(result)
            else:
                yield json.dumps(result.raw, ensure_ascii=False)
        elif result.speech:
            yield json.dumps({
                "speech": result.speech,
                "emotion": result.emotion.value,
                "motion": result.motion.value,
                "skip": False,
            }, ensure_ascii=False)

    async def preload(self) -> bool:
        """次の生成に備えてモデルだけを先に読み込んでおく（任意）。

        対応するバックエンド（Ollama）だけが上書きする。既定は何も
        しない（False）。失敗しても通常の生成経路が読み直すので、
        呼び出し側は戻り値を成否の目安に使うだけにする。
        """
        return False

    def begin_turn(self) -> None:
        """ターン境界の通知。既定は無動作。

        段の適用をターン境界に限定する仕組み（適応 num_ctx など）が、
        次の発話ターンの開始前に保留中の変更を反映するために使う。
        対応するバックエンド（Ollama）だけが上書きする。
        """

    def context_status(self) -> dict:
        """コンテキスト枠の状態（適応 num_ctx の現在段・直近の
        prompt_eval_count など）。対応するバックエンドだけが値を返し、
        それ以外は空 dict。knowledge_status がキャラ別に集める。
        """
        return {}

    def last_generation_meta(self) -> dict:
        """直近の生成メタ（done_reason / eval_count / thinking 文字数など）。

        保持しているバックエンド（Ollama）だけが値を返し、それ以外は
        空 dict。no-speech 失敗の切り分け（思考が生成予算を食ったか、
        ヘッダ直後で EOS したか）に使う。
        """
        return dict(getattr(self, "_last_gen_meta", {}) or {})

    async def aclose(self) -> None:
        """保持している接続を閉じる（バックエンドを作り直す前に呼ばれる）"""

    @property
    def supports_streaming(self) -> bool:
        """True を返すバックエンドは generate_stream() が本物のストリームを返す"""
        return False

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def is_healthy(self) -> bool: ...
