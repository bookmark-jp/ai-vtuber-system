"""MockSource 用シナリオ JSONL のローダ（検証ハーネス基盤）。

1行1コメントの JSONL を、負荷試験・選別検証で使える形に正規化する。
従来の MockSource 形式（author / message / is_superchat / is_member /
is_moderator）と後方互換を保ちつつ、次を足す:

  at_sec            開始からの投稿オフセット秒。無い行は従来どおり
                    interval_sec 間隔で前行の後ろに置かれる
  superchat_amount  スパチャ金額（エイリアス: amount）
  text              message のエイリアス
  expect            期待カテゴリ等のメタ情報。Comment には載せず、
                    シナリオ側の照合用に保持する

書式エラーは行番号付きで ValueError にする（シナリオの書き間違いを
試験の失敗と取り違えないため、黙って読み飛ばさない）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScenarioEntry:
    at_sec: float | None
    author: str
    message: str
    is_superchat: bool = False
    superchat_amount: int | None = None
    is_member: bool = False
    is_moderator: bool = False
    expect: str | None = None

    def scheduled_at(self, prev_at: float, interval_sec: float) -> float:
        """この行の投稿時刻（開始からの秒）。at_sec があればそれ、
        無ければ前行の時刻 + interval_sec"""
        if self.at_sec is not None:
            return float(self.at_sec)
        return prev_at + interval_sec


def _parse_entry(raw: dict, lineno: int) -> ScenarioEntry:
    if not isinstance(raw, dict):
        raise ValueError(f"scenario line {lineno}: not a JSON object")
    message = raw.get("message", raw.get("text", ""))
    amount = raw.get("superchat_amount", raw.get("amount"))
    at_sec = raw.get("at_sec")
    try:
        at_sec = float(at_sec) if at_sec is not None else None
        amount = int(amount) if amount is not None else None
    except (TypeError, ValueError) as e:
        raise ValueError(f"scenario line {lineno}: bad numeric field: {e}") from e
    return ScenarioEntry(
        at_sec=at_sec,
        author=str(raw.get("author", "名無し")),
        message=str(message),
        is_superchat=bool(raw.get("is_superchat", False)),
        superchat_amount=amount,
        is_member=bool(raw.get("is_member", False)),
        is_moderator=bool(raw.get("is_moderator", False)),
        expect=(str(raw["expect"]) if raw.get("expect") is not None else None),
    )


def load_scenario(path: str | Path) -> list[ScenarioEntry]:
    entries: list[ScenarioEntry] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"scenario line {lineno}: invalid JSON: {e}") from e
            entries.append(_parse_entry(raw, lineno))
    return entries


def schedule(entries: list[ScenarioEntry],
             interval_sec: float) -> list[tuple[float, ScenarioEntry]]:
    """(投稿時刻, エントリ) の列に直す。時刻は単調非減少にそろえる"""
    out: list[tuple[float, ScenarioEntry]] = []
    prev = -interval_sec    # 先頭の無指定行は t=0 に置く
    for entry in entries:
        at = entry.scheduled_at(prev, interval_sec)
        at = max(at, prev if out else 0.0, 0.0)
        out.append((at, entry))
        prev = at
    return out
