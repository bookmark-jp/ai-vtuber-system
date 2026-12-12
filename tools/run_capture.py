#!/usr/bin/env python3
"""run_capture: 検証ラン中の GPU 指標と Ollama サーバ側状態を保全する。

improvement-plan 4章 案A の標準装備。テストラン開始時に起動しておくと、
ラン記録ディレクトリに次を残す:
  gpu.csv            nvidia-smi の定期サンプル（温度・SMクロック・VRAM・
                     利用率・電力）
  ollama_ps.jsonl    /api/ps の定期スナップショット（常駐モデルと VRAM）
  ollama_server.log  Ollama アプリのサーバログの増分ミラー
                     （%LOCALAPPDATA%\\Ollama\\server.log の新規分だけを複写）
  capture_meta.json  開始時刻・間隔・対象などのメタ情報

使い方（メインPC、ラン記録フォルダで）:
  py -3.10 tools/run_capture.py --out <ラン記録dir> [--interval 30]
  終了は Ctrl+C（またはプロセス終了）。サーバログは間隔ごとに増分複写
  するので、強制終了しても直前のサンプルまでは残る。

Ollama を手順として `ollama serve` で起動する場合は、その標準出力を
直接ファイルへ逃がす方が確実（本スクリプトのミラーはアプリ常駐型の
サーバに対する保全策）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

_JST = timezone(timedelta(hours=9))

_GPU_FIELDS = ["timestamp", "temperature.gpu", "clocks.sm",
               "utilization.gpu", "memory.used", "memory.total",
               "power.draw"]


def _now() -> datetime:
    return datetime.now(_JST)


def sample_gpu() -> dict | None:
    query = ",".join(_GPU_FIELDS)
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        row = {"ts": _now().strftime("%Y-%m-%d %H:%M:%S")}
        for key, value in zip(_GPU_FIELDS, parts):
            if key == "timestamp":
                continue    # 時刻は自前の ts (JST) を使う
            row[key.replace(".", "_")] = value
        return row
    except Exception:
        return None


def sample_ps(ollama_url: str) -> dict:
    entry: dict = {"ts": _now().strftime("%Y-%m-%d %H:%M:%S"), "models": []}
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/ps", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        for m in data.get("models", []):
            entry["models"].append({
                "name": m.get("name"),
                "size_vram": m.get("size_vram"),
                "context_length": m.get("context_length"),
                "expires_at": m.get("expires_at"),
            })
    except Exception as e:
        entry["error"] = f"{type(e).__name__}: {e}"
    return entry


class ServerLogMirror:
    """Ollama サーバログの増分ミラー（ローテーション/切詰めにも耐える）"""

    def __init__(self, src: Path, dst: Path):
        self.src = src
        self.dst = dst
        self.offset = src.stat().st_size if src.exists() else 0

    def pump(self) -> int:
        if not self.src.exists():
            return 0
        size = self.src.stat().st_size
        if size < self.offset:      # ローテーションされたら先頭から
            self.offset = 0
        if size == self.offset:
            return 0
        with open(self.src, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        with open(self.dst, "ab") as f:
            f.write(data)
        return len(data)


def default_server_log() -> Path:
    local = os.environ.get("LOCALAPPDATA", "")
    return Path(local) / "Ollama" / "server.log"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ラン中の GPU / Ollama 状態の保全")
    ap.add_argument("--out", required=True, help="ラン記録ディレクトリ")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=0.0,
                    help="秒（0=無制限。Ctrl+C かプロセス終了まで）")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--server-log", default="",
                    help="Ollama サーバログのパス（既定: %LOCALAPPDATA%\\Ollama\\server.log）")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = Path(args.server_log) if args.server_log else default_server_log()
    mirror = ServerLogMirror(server_log, out_dir / "ollama_server.log")
    meta = {
        "started_at": _now().isoformat(),
        "interval_sec": args.interval,
        "ollama_url": args.ollama_url,
        "server_log_src": str(server_log),
        "server_log_exists": server_log.exists(),
        "server_log_initial_size": mirror.offset,
    }
    (out_dir / "capture_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run_capture: out={out_dir} interval={args.interval}s "
          f"server_log={server_log} (exists={server_log.exists()})", flush=True)

    gpu_path = out_dir / "gpu.csv"
    gpu_fields = ["ts", "temperature_gpu", "clocks_sm", "utilization_gpu",
                  "memory_used", "memory_total", "power_draw"]
    gpu_new = not gpu_path.exists()
    started = time.monotonic()
    samples = 0
    try:
        while True:
            row = sample_gpu()
            if row is not None:
                with open(gpu_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=gpu_fields)
                    if gpu_new:
                        w.writeheader()
                        gpu_new = False
                    w.writerow(row)
            ps = sample_ps(args.ollama_url)
            with open(out_dir / "ollama_ps.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ps, ensure_ascii=False) + "\n")
            copied = mirror.pump()
            samples += 1
            print(f"[{ps['ts']}] sample {samples}: gpu={'ok' if row else 'n/a'} "
                  f"models={len(ps['models'])} server_log+={copied}B", flush=True)
            if args.duration and time.monotonic() - started >= args.duration:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    print(f"run_capture: done ({samples} samples)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
