"""mention2 状態凍結スモーク: 実 Ollama + idle-only（空シナリオ）で実エンジン
を起動し、テーマ言及スケジューリングの変換率（fulfilled / scheduled）を測る。

設計（improvement-plan2 §1.4）:
- 状態ファイル4件は凍結スナップショット（<YOUR_PATH>\mention2-smoke\frozen、
  tools/freeze_state.py で作成）から開始前に復元し、終了後も同じ凍結状態へ
  戻す（対策前後・複数回で同一条件にするため）
- config.yaml は一時的に編集する（stream_theme を両キャラとも設定し、
  言及間隔を検証用に詰める）。原文バイト列を退避し、終了時に復元して
  MD5 一致を確認する
- スモークロック <YOUR_PATH>\aivt-smoke.lock で直列化
- 終了条件: scheduled が目標件数に達するか、観察上限（cap）に達するか
- 結果は <YOUR_PATH>\mention2-smoke\<label>\ に残る（engine.log /
  metrics.json / speeches.json）

使い方（メインPC）:
  py -3.10 tools/mention_smoke.py --label before1 [--target-scheduled 9]
      [--cap-sec 2700]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = "http://127.0.0.1:9000"
ROOT = r""
LOCK = r"<YOUR_PATH>\aivt-smoke.lock"
CONFIG = os.path.join(ROOT, "config.yaml")
OUTBASE = r"<YOUR_PATH>\mention2-smoke"
FROZEN = os.path.join(OUTBASE, "frozen")
THEME = "ブラックフライデー"
MODELS = ["Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag"]

SPOKE_RE = re.compile(r"Spoke( \(streaming\))?\s+character=(\S+).*?speech=(.*)$")
SCHED_RE = re.compile(r"theme mention scheduled")
FULFILLED_RE = re.compile(r"theme mention fulfilled")
MISSED_RE = re.compile(r"theme mention missed")
CARRIED_RE = re.compile(r"theme mention carried over")


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def http_json(method, path, body=None, timeout=15):
    req = urllib.request.Request(BASE + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def find_scheduling(obj):
    if isinstance(obj, dict):
        if "mention_scheduling" in obj and isinstance(
                obj["mention_scheduling"], dict):
            return obj["mention_scheduling"]
        for v in obj.values():
            found = find_scheduling(v)
            if found is not None:
                return found
    return None


class Smoke:
    def __init__(self, label, target_scheduled, cap_sec):
        self.label = label
        self.target_scheduled = target_scheduled
        self.cap_sec = cap_sec
        self.outdir = os.path.join(OUTBASE, label)
        self.engine_log = os.path.join(self.outdir, "engine.log")
        self.results = []
        self.cfg_orig = None
        self.cfg_md5 = ""
        self.engine = None

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name
              + (f" :: {detail}" if detail else ""), flush=True)

    def note(self, msg):
        print("INFO " + msg, flush=True)

    # ── 状態の凍結復元 ────────────────────────────────────
    def restore_frozen(self):
        with open(os.path.join(FROZEN, "manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        for item in manifest:
            target = item["path"]
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)
            shutil.copyfile(os.path.join(FROZEN, item["file"]), target)
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)

    # ── config の一時編集 ─────────────────────────────────
    def patch_config(self):
        with open(CONFIG, "rb") as f:
            self.cfg_orig = f.read()
        self.cfg_md5 = md5_bytes(self.cfg_orig)
        text = self.cfg_orig.decode("utf-8")
        n = text.count("stream_theme: ''")
        assert n == 2, f"stream_theme occurrences={n}"
        text = text.replace("stream_theme: ''",
                            f"stream_theme: '{THEME}'")
        for old, new in (
                ("theme_mention_interval_speeches: 9",
                 "theme_mention_interval_speeches: 2"),
                ("theme_mention_interval_sec: 480.0",
                 "theme_mention_interval_sec: 45.0"),
                ("theme_mention_proximity_speeches: 4",
                 "theme_mention_proximity_speeches: 1")):
            assert text.count(old) == 1, f"config key not unique: {old}"
            text = text.replace(old, new)
        with open(CONFIG, "wb") as f:
            f.write(text.encode("utf-8"))
        self.note("config patched (theme + tightened mention intervals)")

    def restore_config(self):
        if self.cfg_orig is not None:
            with open(CONFIG, "wb") as f:
                f.write(self.cfg_orig)
        with open(CONFIG, "rb") as f:
            now = md5_bytes(f.read())
        self.check("config restored (md5)", now == self.cfg_md5)

    # ── エンジン操作 ──────────────────────────────────────
    def start_engine(self):
        logf = open(self.engine_log, "ab")
        env = dict(os.environ)
        scenario = os.path.join(OUTBASE, "empty_scenario.jsonl")
        if not os.path.exists(scenario):
            with open(scenario, "w", encoding="utf-8") as f:
                f.write("")
        env["AIVT_MOCK_SCENARIO"] = scenario
        self.engine = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8", "run.py"], cwd=ROOT, env=env,
            stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(150):
            time.sleep(2)
            try:
                http_json("GET", "/api/status", timeout=3)
                return True
            except Exception:
                if self.engine.poll() is not None:
                    return False
        return False

    def stop_engine(self):
        try:
            http_json("POST", "/api/stop", {}, timeout=30)
        except Exception:
            pass
        time.sleep(3)
        if self.engine is not None and self.engine.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.engine.pid)], capture_output=True)
            time.sleep(3)

    def unload_models(self):
        for model in MODELS:
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate", method="POST",
                    data=json.dumps({"model": model, "keep_alive": 0}
                                    ).encode("utf-8"))
                req.add_header("Content-Type", "application/json")
                urllib.request.urlopen(req, timeout=30).read()
            except Exception as e:
                self.note(f"unload {model} failed: {e}")
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/ps", method="GET")
            ps = json.loads(urllib.request.urlopen(req, timeout=10
                                                   ).read().decode("utf-8"))
            self.check("ollama models unloaded", not ps.get("models"),
                       f"ps={ps.get('models')}")
        except Exception as e:
            self.note(f"ollama ps check failed: {e}")

    def log_text(self):
        try:
            with open(self.engine_log, encoding="utf-8",
                      errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def scheduling_now(self):
        try:
            data = http_json("GET", "/api/knowledge", timeout=10)
            return find_scheduling(data) or {}
        except Exception:
            return {}

    def run(self):
        if os.path.exists(LOCK):
            print("LOCKED: another smoke/engine is running")
            return 2
        try:
            http_json("GET", "/api/status", timeout=3)
            print("ABORT: port 9000 already responding")
            return 2
        except Exception:
            pass
        if not os.path.exists(os.path.join(FROZEN, "manifest.json")):
            print("ABORT: frozen snapshot missing (run freeze_state.py)")
            return 2
        os.makedirs(self.outdir, exist_ok=True)
        with open(LOCK, "w") as f:
            f.write(str(os.getpid()))
        started = time.time()
        final_sched = {}
        try:
            self.restore_frozen()
            self.patch_config()
            up = self.start_engine()
            self.check("engine up", up)
            if not up:
                print(self.log_text()[-3000:])
                return 1
            http_json("POST", "/api/start", {"video_id": "mock"},
                      timeout=300)
            self.note("stream started; observing")
            deadline = time.time() + self.cap_sec
            while time.time() < deadline:
                time.sleep(15)
                final_sched = self.scheduling_now()
                if final_sched.get("scheduled", 0) >= self.target_scheduled:
                    self.note(f"target scheduled reached: "
                              f"{final_sched.get('scheduled')}")
                    # 最後の pending が解決するまで少し待つ
                    settle = time.time() + 180
                    while time.time() < settle:
                        time.sleep(15)
                        s = self.scheduling_now()
                        if s:
                            final_sched = s
                        if not final_sched.get("pending"):
                            break
                    break
                if self.engine.poll() is not None:
                    self.note("engine exited during observation")
                    break
            elapsed = time.time() - started
            text = self.log_text()
            speeches = []
            for line in text.splitlines():
                m = SPOKE_RE.search(line)
                if m:
                    speeches.append({"character": m.group(2),
                                     "speech": m.group(3).strip()})
            mention_speeches = [s for s in speeches
                                if THEME in s["speech"]]
            metrics = {
                "label": self.label,
                "elapsed_sec": round(elapsed),
                "scheduling_api": final_sched,
                "log_counts": {
                    "scheduled": len(SCHED_RE.findall(text)),
                    "fulfilled": len(FULFILLED_RE.findall(text)),
                    "missed": len(MISSED_RE.findall(text)),
                    "carried": len(CARRIED_RE.findall(text)),
                },
                "speeches": len(speeches),
                "mention_speeches": len(mention_speeches),
                "errors": text.count("[error]"),
                "tracebacks": text.count("Traceback"),
            }
            with open(os.path.join(self.outdir, "metrics.json"), "w",
                      encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            with open(os.path.join(self.outdir, "speeches.json"), "w",
                      encoding="utf-8") as f:
                json.dump({"all": speeches,
                           "mentions": mention_speeches},
                          f, ensure_ascii=False, indent=2)
            self.note(f"metrics: {json.dumps(metrics, ensure_ascii=False)}")
            self.check("no errors in engine log",
                       metrics["errors"] == 0
                       and metrics["tracebacks"] == 0)
            return 0
        finally:
            self.stop_engine()
            self.engine = None
            self.unload_models()
            self.restore_config()
            self.restore_frozen()
            port_free = True
            try:
                http_json("GET", "/api/status", timeout=3)
                port_free = False
            except Exception:
                pass
            self.check("port 9000 free", port_free)
            if os.path.exists(LOCK):
                os.remove(LOCK)
            self.check("lock removed", not os.path.exists(LOCK))
            failed = [n for n, ok in self.results if not ok]
            result = {"label": self.label, "ok": not failed,
                      "failed": failed,
                      "checks": {n: ok for n, ok in self.results}}
            with open(os.path.join(self.outdir, "result.json"), "w",
                      encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print("SMOKE RESULT: "
                  + ("ALL PASS" if not failed else f"FAILED: {failed}"),
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--target-scheduled", type=int, default=9)
    ap.add_argument("--cap-sec", type=int, default=2700)
    args = ap.parse_args()
    return Smoke(args.label, args.target_scheduled, args.cap_sec).run()


if __name__ == "__main__":
    sys.exit(main())
