#!/usr/bin/env python3
"""llama-server 死活監視（QLoRA移行 計画§7）。

GET /health を30秒間隔で確認し、異常が継続（3回連続）したら
schtasks llama-server を再起動する単機能ウォッチドッグ。
再起動は1時間に4回まで（RestartLimiter 相当）。起動直後のモデル
ロード（/health が 503 を返す間）は失敗に数えないよう、起動・
再起動のあと120秒は猶予する。

ログ: <YOUR_PATH>\\logs\\llama-watchdog.log
"""
import subprocess
import time
import urllib.request
from datetime import datetime

HEALTH_URL = "http://127.0.0.1:18180/health"
LOG = r"<YOUR_PATH>\logs\llama-watchdog.log"
TASK = "llama-server"
INTERVAL_SEC = 30
FAIL_THRESHOLD = 3
STARTUP_GRACE_SEC = 120
RESTART_LIMIT_PER_HOUR = 4


def log(msg):
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


def healthy():
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def restart_server():
    subprocess.run(["schtasks", "/End", "/TN", TASK],
                   capture_output=True)
    subprocess.run(["taskkill", "/IM", "llama-server.exe", "/F"],
                   capture_output=True)
    time.sleep(3)
    subprocess.run(["schtasks", "/Run", "/TN", TASK],
                   capture_output=True)
    log("llama-server restart issued")


def main():
    log("llama watchdog started")
    failures = 0
    grace_until = time.time() + STARTUP_GRACE_SEC
    restart_times = []
    while True:
        time.sleep(INTERVAL_SEC)
        now = time.time()
        if healthy():
            if failures:
                log(f"llama-server recovered (failures were {failures})")
            failures = 0
            continue
        if now < grace_until:
            continue
        failures += 1
        log(f"llama-server health check failed ({failures}/{FAIL_THRESHOLD})")
        if failures < FAIL_THRESHOLD:
            continue
        failures = 0
        restart_times = [t for t in restart_times if now - t < 3600]
        if len(restart_times) >= RESTART_LIMIT_PER_HOUR:
            log("restart limit reached (4/hour); not restarting")
            grace_until = now + 600
            continue
        restart_times.append(now)
        restart_server()
        grace_until = time.time() + STARTUP_GRACE_SEC


if __name__ == "__main__":
    main()
