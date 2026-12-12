"""ollamafix before/after スモーク: 実 Ollama + MockSource で実エンジンを
起動し、run_capture を併走させて生成内訳（ロード／プリフィル／デコード）と
発話間隔の比較材料を取る。

- config.yaml は変更しない（MD5 が前後で一致することを確認するだけ。
  対策A の config 変更は本スクリプトの外で恒常的に入る）
- 状態ファイル4件（planner_state.json／両キャラ memories.db／
  viewer_profiles.db）は退避・復元（-wal／-shm サイドカー除去セット、
  loadtest_suite と同じ手順）
- スモークロック <YOUR_PATH>\aivt-smoke.lock で直列化
- 終了条件: Spoke 件数が目標に達するか、観察上限（cap）に達するか

使い方（メインPC）:
  py -3.10 tools/ollamafix_smoke.py --label before [--target-spokes 14]
      [--cap-sec 1500]
結果は <YOUR_PATH>\ollamafix-smoke\<label>\ に残る（engine.log /
capture\ / result.json）。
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
OUTBASE = r"<YOUR_PATH>\ollamafix-smoke"

STATE_FILES = [
    os.path.join(ROOT, "data", "planner_state.json"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters",
                 "Character1", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters",
                 "Character2", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "viewer_profiles.db"),
]

SPOKE_RE = re.compile(r"Spoke( \(streaming\))?\s+character=")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def http_json(method, path, body=None, timeout=15):
    req = urllib.request.Request(BASE + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Smoke:
    def __init__(self, label, target_spokes, cap_sec, idle_only=False):
        self.label = label
        self.target_spokes = target_spokes
        self.cap_sec = cap_sec
        self.idle_only = idle_only
        self.outdir = os.path.join(OUTBASE, label)
        self.backup_dir = os.path.join(self.outdir, "backup")
        self.capture_dir = os.path.join(self.outdir, "capture")
        self.engine_log = os.path.join(self.outdir, "engine.log")
        self.results = []
        self.cfg_md5_before = ""
        self.engine = None
        self.capture = None

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name
              + (f" :: {detail}" if detail else ""), flush=True)

    def note(self, msg):
        print("INFO " + msg, flush=True)

    # ── 退避・復元（loadtest_suite と同じ手順） ──────────────
    def backup_all(self):
        os.makedirs(self.backup_dir, exist_ok=True)
        self.cfg_md5_before = md5(CONFIG)
        shutil.copyfile(CONFIG, os.path.join(self.backup_dir, "config.yaml"))
        manifest = []
        for i, path in enumerate(STATE_FILES):
            name = f"state{i}"
            if os.path.exists(path):
                shutil.copyfile(path, os.path.join(self.backup_dir, name))
                manifest.append({"file": name, "path": path})
        with open(os.path.join(self.backup_dir, "manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)

    def restore_state_files(self):
        with open(os.path.join(self.backup_dir, "manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        for item in manifest:
            target = item["path"]
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)
            shutil.copyfile(os.path.join(self.backup_dir, item["file"]),
                            target)
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)

    # ── エンジン操作 ────────────────────────────────────────
    def start_engine(self):
        logf = open(self.engine_log, "ab")
        env = dict(os.environ)
        if self.idle_only:
            # コメントを止めて自律発話（idle/掛け合い）だけの流れにする。
            # 既定の MockSource はコメント応答が Gemini 経由になり、
            # Ollama 側の生成内訳を測れないため、空シナリオを差し込む
            scenario = os.path.join(OUTBASE, "empty_scenario.jsonl")
            os.makedirs(OUTBASE, exist_ok=True)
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

    def log_text(self):
        try:
            with open(self.engine_log, encoding="utf-8",
                      errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def run(self):
        if os.path.exists(LOCK):
            print("LOCKED: another smoke/engine is running")
            return 2
        # 既にエンジンが上がっていたら手を付けない
        try:
            http_json("GET", "/api/status", timeout=3)
            print("ABORT: port 9000 already responding")
            return 2
        except Exception:
            pass
        os.makedirs(self.outdir, exist_ok=True)
        with open(LOCK, "w") as f:
            f.write(str(os.getpid()))
        started = time.time()
        try:
            self.backup_all()
            # run_capture 併走（観察上限＋エンジン停止までの余裕つき）
            cap_dur = int(self.cap_sec + 300)
            self.capture = subprocess.Popen(
                ["py", "-3.10", "-X", "utf8", "tools/run_capture.py",
                 "--out", self.capture_dir, "--interval", "15",
                 "--duration", str(cap_dur)],
                cwd=ROOT,
                stdout=open(os.path.join(self.outdir, "capture.log"),
                            "wb"),
                stderr=subprocess.STDOUT)
            up = self.start_engine()
            self.check("engine up", up)
            if not up:
                print(self.log_text()[-3000:])
                return 1
            http_json("POST", "/api/start", {"video_id": "mock"},
                      timeout=300)
            self.note("stream started; observing")
            spokes = 0
            deadline = time.time() + self.cap_sec
            while time.time() < deadline:
                time.sleep(10)
                spokes = len(SPOKE_RE.findall(self.log_text()))
                if spokes >= self.target_spokes:
                    break
                if self.engine.poll() is not None:
                    self.note("engine exited during observation")
                    break
            elapsed = time.time() - started
            text = self.log_text()
            spokes = len(SPOKE_RE.findall(text))
            self.check("speeches observed", spokes >= 6,
                       f"spoke={spokes} elapsed={elapsed:.0f}s")
            self.check("no errors in engine log",
                       "[error]" not in text and "Traceback" not in text)
            self.note(f"spoke={spokes} elapsed={elapsed:.0f}s")
            return 0
        finally:
            self.stop_engine()
            self.engine = None
            if self.capture is not None and self.capture.poll() is None:
                self.capture.terminate()
                try:
                    self.capture.wait(timeout=20)
                except Exception:
                    self.capture.kill()
            self.capture = None
            self.restore_state_files()
            self.check("config unchanged (md5)",
                       md5(CONFIG) == self.cfg_md5_before)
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
            result = {
                "label": self.label,
                "ok": not failed,
                "failed": failed,
                "checks": {n: ok for n, ok in self.results},
            }
            with open(os.path.join(self.outdir, "result.json"), "w",
                      encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print("SMOKE RESULT: "
                  + ("ALL PASS" if not failed else f"FAILED: {failed}"),
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--target-spokes", type=int, default=14)
    ap.add_argument("--cap-sec", type=int, default=1500)
    ap.add_argument("--idle-only", action="store_true",
                    help="空シナリオでコメントを止め、自律発話だけにする")
    args = ap.parse_args()
    return Smoke(args.label, args.target_spokes, args.cap_sec,
                 idle_only=args.idle_only).run()


if __name__ == "__main__":
    sys.exit(main())
