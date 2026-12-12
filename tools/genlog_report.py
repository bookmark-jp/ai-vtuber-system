#!/usr/bin/env python3
"""genlog_report: エンジンログの `Ollama generation` 行を分解集計する。

生成レイテンシをプリフィル（prompt_eval）とデコード（eval）に分解し、
経過時間・プロンプト長・同時生成数との関係を見られるようにする
（improvement-plan 4章の計測設計）。

後方互換:
- 新形式の行（prompt_eval_duration_ms / load_duration_ms を含む）は
  完全な分解ができる（decomp=exact）。
- 旧形式の行は total_duration_ms - eval_duration_ms を
  「プリフィル+ロード」の推定として扱う（decomp=estimated）。

使い方:
  py -3.10 tools/genlog_report.py LOG [LOG...] [--csv OUT.csv] [--json OUT.json]

No speech 集計（2026-11-28 fbcircuit）:
  オーケストレータの集約行 `no speech event`（経路情報つき）を
  パースし、バックエンド別・primary/fallback 別・num_ctx 段別・
  プリフェッチ別・生成種別（route）別の内訳を出す。旧形式の行
  （フィールドのない "Streaming produced no speech" 等）と
  バックエンド層の "No speech in tag output"（診断用プレビュー）は
  二重計数を避けるため数えない。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ])?(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?\s+"
    r"\[\w+\s*\]\s+Ollama generation(?: \(stream\))?\s+(.*)$")
_KV_RE = re.compile(r"(\w+)=(\S+)")


def _num(value: str):
    if value in ("None", "null", ""):
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return None


def parse_log(path: str | Path) -> list[dict]:
    """ログファイルから生成レコードを取り出す（時刻はラン内経過秒に直す）"""
    records: list[dict] = []
    day_offset = 0
    prev_sec: int | None = None
    first_sec: int | None = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LINE_RE.match(line.rstrip("\n"))
            if not m:
                continue
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if prev_sec is not None and sec < prev_sec - 3600:
                day_offset += 86400          # 日付跨ぎ
            prev_sec = sec
            abs_sec = sec + day_offset
            if first_sec is None:
                first_sec = abs_sec
            kv = {k: _num(v) for k, v in _KV_RE.findall(m.group(4))}
            # model / route は文字列値なので別途拾う
            kv_str = dict(_KV_RE.findall(m.group(4)))
            rec = {
                "elapsed_sec": abs_sec - first_sec,
                "clock": f"{m.group(1)}:{m.group(2)}:{m.group(3)}",
                "model": kv_str.get("model"),
                "route": kv_str.get("route"),
                "wall_ms": kv.get("duration_ms"),
                "total_ms": kv.get("total_duration_ms"),
                "eval_count": kv.get("eval_count"),
                "eval_ms": kv.get("eval_duration_ms"),
                "prompt_eval_count": kv.get("prompt_eval_count"),
                "prompt_eval_ms": kv.get("prompt_eval_duration_ms"),
                "load_ms": kv.get("load_duration_ms"),
            }
            records.append(rec)
    return records


def decompose(records: list[dict]) -> list[dict]:
    """プリフィル/デコードへの分解と派生指標を付ける"""
    out = []
    for r in records:
        if r["total_ms"] is None or r["eval_ms"] is None:
            continue
        r = dict(r)
        if r["prompt_eval_ms"] is not None:
            r["prefill_ms"] = r["prompt_eval_ms"]
            r["decomp"] = "exact"
        else:
            r["prefill_ms"] = r["total_ms"] - r["eval_ms"] - (r["load_ms"] or 0)
            r["decomp"] = "estimated"   # ロード時間を含む推定
        r["decode_ms"] = r["eval_ms"]
        r["prefill_tps"] = (r["prompt_eval_count"] / (r["prefill_ms"] / 1000.0)
                            if r["prompt_eval_count"] and r["prefill_ms"] > 0 else None)
        r["decode_tps"] = (r["eval_count"] / (r["eval_ms"] / 1000.0)
                           if r["eval_count"] and r["eval_ms"] > 0 else None)
        r["overhead_ms"] = (r["wall_ms"] - r["total_ms"]
                            if r["wall_ms"] is not None else None)
        out.append(r)
    # 同時生成数: 区間 [終了時刻-所要, 終了時刻] の重なりを数える
    intervals = []
    for r in out:
        end = r["elapsed_sec"]
        start = end - (r["wall_ms"] or 0) / 1000.0
        intervals.append((start, end))
    for i, r in enumerate(out):
        s, e = intervals[i]
        r["concurrent"] = sum(
            1 for j, (s2, e2) in enumerate(intervals)
            if j != i and s2 < e and s < e2)
    return out


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    idx = min(len(vs) - 1, max(0, math.ceil(pct / 100.0 * len(vs)) - 1))
    return vs[idx]


def _stats(values: list) -> dict:
    vs = [v for v in values if v is not None]
    if not vs:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None}
    return {"n": len(vs), "mean": round(sum(vs) / len(vs), 1),
            "p50": _percentile(vs, 50), "p90": _percentile(vs, 90),
            "max": max(vs)}


def _pearson(xs: list, ys: list) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    return round(sxy / math.sqrt(sxx * syy), 3)


_NOSPEECH_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ])?(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?\s+"
    r"\[\w+\s*\]\s+no speech event\s+(.*)$")


def _bool(value):
    if value == "True":
        return True
    if value == "False":
        return False
    return None


def parse_no_speech(path: str | Path) -> list[dict]:
    """`no speech event` 行を取り出す（経路別の内訳用）"""
    records: list[dict] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _NOSPEECH_RE.match(line.rstrip("\n"))
            if not m:
                continue
            kv = dict(_KV_RE.findall(m.group(4)))
            records.append({
                "clock": f"{m.group(1)}:{m.group(2)}:{m.group(3)}",
                "character": kv.get("character"),
                "backend": kv.get("backend"),
                "served": kv.get("served"),
                "on_fallback": _bool(kv.get("on_fallback")),
                "source": kv.get("source"),
                "route": kv.get("route"),
                "topic_kind": kv.get("topic_kind"),
                "mention_id": _num(kv.get("mention_id", "")),
                "prefetch": _bool(kv.get("prefetch")),
                "num_ctx": _num(kv.get("num_ctx", "")),
                "tag_outcome": kv.get("tag_outcome"),
                "stream_error": kv.get("stream_error"),
                "done_reason": kv.get("done_reason"),
                "eval_count": _num(kv.get("eval_count", "")),
                "prompt_eval_count": _num(kv.get("prompt_eval_count", "")),
            })
    return records


def _count_by(records: list[dict], key: str) -> dict:
    out: dict = {}
    for r in records:
        v = r.get(key)
        label = "-" if v is None else str(v)
        out[label] = out.get(label, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def summarize_no_speech(records: list[dict]) -> dict:
    return {
        "total": len(records),
        "by_character": _count_by(records, "character"),
        "by_backend": _count_by(records, "backend"),
        "by_served": _count_by(records, "served"),
        "by_on_fallback": {
            "fallback" if k == "True" else "primary" if k == "False" else k: v
            for k, v in _count_by(records, "on_fallback").items()},
        "by_source": _count_by(records, "source"),
        "by_route": _count_by(records, "route"),
        "by_prefetch": {
            "prefetch" if k == "True" else "main" if k == "False" else k: v
            for k, v in _count_by(records, "prefetch").items()},
        "by_num_ctx": _count_by(records, "num_ctx"),
        "by_tag_outcome": _count_by(records, "tag_outcome"),
    }


def render_no_speech(summary: dict) -> str:
    lines = [f"no speech events: {summary['total']}"]
    for key, label in (("by_character", "character"),
                       ("by_backend", "backend"),
                       ("by_served", "served"),
                       ("by_on_fallback", "primary/fallback"),
                       ("by_source", "source"),
                       ("by_route", "route"),
                       ("by_prefetch", "prefetch"),
                       ("by_num_ctx", "num_ctx"),
                       ("by_tag_outcome", "tag_outcome")):
        items = summary.get(key) or {}
        body = ", ".join(f"{k}={v}" for k, v in items.items()) or "-"
        lines.append(f"  {label:<16} {body}")
    return "\n".join(lines)


def summarize(records: list[dict]) -> dict:
    keys = ["wall_ms", "total_ms", "prefill_ms", "decode_ms",
            "prefill_tps", "decode_tps", "prompt_eval_count", "eval_count",
            "overhead_ms"]
    overall = {k: _stats([r.get(k) for r in records]) for k in keys}
    hourly = {}
    for r in records:
        hour = int(r["elapsed_sec"] // 3600)
        hourly.setdefault(hour, []).append(r)
    hourly_stats = {}
    for hour, rows in sorted(hourly.items()):
        hourly_stats[f"H{hour + 1}"] = {
            "n": len(rows),
            "total_p50": _stats([r["total_ms"] for r in rows])["p50"],
            "total_p90": _stats([r["total_ms"] for r in rows])["p90"],
            "prefill_tps_p50": _stats([r["prefill_tps"] for r in rows])["p50"],
            "decode_tps_p50": _stats([r["decode_tps"] for r in rows])["p50"],
            "prompt_eval_count_p50": _stats(
                [r["prompt_eval_count"] for r in rows])["p50"],
        }
    correlations = {
        "prefill_ms_vs_prompt_tokens": _pearson(
            [r["prefill_ms"] for r in records],
            [r["prompt_eval_count"] for r in records]),
        "decode_tps_vs_elapsed": _pearson(
            [r["decode_tps"] for r in records],
            [r["elapsed_sec"] for r in records]),
        "total_ms_vs_prompt_tokens": _pearson(
            [r["total_ms"] for r in records],
            [r["prompt_eval_count"] for r in records]),
        "total_ms_vs_concurrent": _pearson(
            [r["total_ms"] for r in records],
            [r["concurrent"] for r in records]),
    }
    return {
        "generations": len(records),
        "decomp_exact": sum(1 for r in records if r["decomp"] == "exact"),
        "decomp_estimated": sum(1 for r in records if r["decomp"] == "estimated"),
        "span_sec": (records[-1]["elapsed_sec"] if records else 0),
        "overall": overall,
        "hourly": hourly_stats,
        "correlations": correlations,
        "concurrent_max": max((r["concurrent"] for r in records), default=0),
    }


def _fmt(value, suffix="") -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.0f}{suffix}"
    return f"{value:,}{suffix}"


def render_text(summary: dict) -> str:
    lines = []
    lines.append(f"generations: {summary['generations']}  "
                 f"(exact {summary['decomp_exact']} / estimated {summary['decomp_estimated']})  "
                 f"span: {summary['span_sec'] / 3600:.2f}h  "
                 f"max concurrent overlap: {summary['concurrent_max']}")
    lines.append("")
    lines.append(f"{'metric':<20}{'p50':>12}{'p90':>12}{'max':>12}{'mean':>12}")
    labels = {"wall_ms": "wall (client)", "total_ms": "total (server)",
              "prefill_ms": "prefill", "decode_ms": "decode",
              "prefill_tps": "prefill tok/s", "decode_tps": "decode tok/s",
              "prompt_eval_count": "prompt tokens", "eval_count": "eval tokens",
              "overhead_ms": "overhead"}
    for key, label in labels.items():
        s = summary["overall"][key]
        lines.append(f"{label:<20}{_fmt(s['p50']):>12}{_fmt(s['p90']):>12}"
                     f"{_fmt(s['max']):>12}{_fmt(s['mean']):>12}")
    lines.append("")
    lines.append(f"{'hour':<6}{'n':>6}{'total p50':>12}{'total p90':>12}"
                 f"{'prefill t/s':>13}{'decode t/s':>12}{'prompt tok':>12}")
    for hour, s in summary["hourly"].items():
        lines.append(f"{hour:<6}{s['n']:>6}{_fmt(s['total_p50']):>12}"
                     f"{_fmt(s['total_p90']):>12}{_fmt(s['prefill_tps_p50']):>13}"
                     f"{_fmt(s['decode_tps_p50']):>12}"
                     f"{_fmt(s['prompt_eval_count_p50']):>12}")
    lines.append("")
    lines.append("correlations (Pearson):")
    for k, v in summary["correlations"].items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ollama generation ログの分解集計")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    records: list[dict] = []
    ns_records: list[dict] = []
    for path in args.logs:
        records.extend(parse_log(path))
        ns_records.extend(parse_no_speech(path))
    records = decompose(records)
    if not records and not ns_records:
        print("no Ollama generation records found")
        return 1
    summary = summarize(records) if records else {}
    if ns_records:
        summary["no_speech"] = summarize_no_speech(ns_records)
    if records:
        records.sort(key=lambda r: r["elapsed_sec"])
        print(render_text(summary))
    if ns_records:
        print(render_no_speech(summary["no_speech"]))
    if args.csv:
        fields = ["elapsed_sec", "clock", "model", "route", "wall_ms",
                  "total_ms", "prefill_ms", "decode_ms", "load_ms",
                  "prompt_eval_count", "eval_count", "prefill_tps",
                  "decode_tps", "overhead_ms", "concurrent", "decomp"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        print(f"csv: {args.csv}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
