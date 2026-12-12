"""measureab (round2 stage4): controlled A/B smoke for measure-A prompt budgets.

Design (improvement-plan2 section 4.2):
- State frozen: restore the mention2 frozen snapshot (4 state files) before
  every run; restore it again at teardown. Same snapshot for all arms.
- Arms differ ONLY in config budget knobs:
    A = current production (post measure-A): history 16 / core 900 /
        episodic 6 / digest 650
    B = pre measure-A (config.yaml.bak-20261123-ollama): 20 / 1200 / 8 / 900
- Both arms also set loop_escalation.enabled=false during measurement
  (stage-3 mechanism awaits threshold recalibration; its L2 would fire at
  normal block metabolism and perturb prompts). The whole config file is
  restored byte-for-byte at teardown and verified by MD5.
- idle-only smoke (empty scenario, real Ollama), stop at N speeches.
- All "Ollama generation" records are saved to gens.json for the
  prompt_eval_count comparison.

Usage (main PC):
  py -3.10 tools/ab_smoke.py --arm A --label A1 [--target-spokes 16]
      [--cap-sec 1800]
Results land in <YOUR_PATH>\\measureab-smoke\\<label>\\.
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
OUTBASE = r"<YOUR_PATH>\measureab-smoke"
FROZEN = r"<YOUR_PATH>\mention2-smoke\frozen"
MODELS = ["Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag"]

SPOKE_RE = re.compile(r"Spoke( \(streaming\))?\s+character=")
GEN_RE = re.compile(r"Ollama generation")
KV_RE = re.compile(r"(\w+)=([0-9.]+)")

KNOBS_A = {
    "response_history_turns": "16",
    "idle_core_memory_chars": "900",
    "idle_episodic_entries": "6",
    "stream_digest_max_chars": "650",
}
KNOBS_B = {
    "response_history_turns": "20",
    "idle_core_memory_chars": "1200",
    "idle_episodic_entries": "8",
    "stream_digest_max_chars": "900",
}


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


class Smoke:
    def __init__(self, arm, label, target_spokes, cap_sec):
        self.arm = arm
        self.label = label
        self.target_spokes = target_spokes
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

    # -- frozen state -------------------------------------------------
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

    # -- config patching ----------------------------------------------
    def patch_config(self):
        with open(CONFIG, "rb") as f:
            self.cfg_orig = f.read()
        self.cfg_md5 = md5_bytes(self.cfg_orig)
        text = self.cfg_orig.decode("utf-8")
        # loop_escalation.enabled -> false (first 'enabled:' after the
        # 'loop_escalation:' section header)
        sec = text.index("loop_escalation:")
        en = text.index("enabled:", sec)
        line_end = text.index("\n", en)
        old_line = text[en:line_end]
        assert "true" in old_line, f"loop_escalation line unexpected: {old_line}"
        text = text[:en] + old_line.replace("true", "false") + text[line_end:]
        # budget knobs per arm (assert A-values present exactly once)
        target = KNOBS_A if self.arm == "A" else KNOBS_B
        for key, aval in KNOBS_A.items():
            old = f"{key}: {aval}"
            assert text.count(old) == 1, f"knob not unique/present: {old}"
            if self.arm == "B":
                text = text.replace(old, f"{key}: {target[key]}")
        with open(CONFIG, "wb") as f:
            f.write(text.encode("utf-8"))
        self.note(f"config patched (arm={self.arm}, "
                  f"loop_escalation disabled)")

    def restore_config(self):
        if self.cfg_orig is not None:
            with open(CONFIG, "wb") as f:
                f.write(self.cfg_orig)
        with open(CONFIG, "rb") as f:
            now = md5_bytes(f.read())
        self.check("config restored (md5)", now == self.cfg_md5)

    # -- engine ---------------------------------------------------------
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

    def count_spokes(self):
        return len(SPOKE_RE.findall(self.log_text()))

    # -- main -----------------------------------------------------------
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
            print("ABORT: frozen snapshot missing")
            return 2
        os.makedirs(self.outdir, exist_ok=True)
        with open(LOCK, "w") as f:
            f.write(str(os.getpid()))
        started = time.time()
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
            spokes = 0
            while time.time() < deadline:
                time.sleep(10)
                spokes = self.count_spokes()
                if spokes >= self.target_spokes:
                    self.note(f"target spokes reached: {spokes}")
                    break
                if self.engine.poll() is not None:
                    self.note("engine exited during observation")
                    break
            elapsed = time.time() - started
            text = self.log_text()
            gens = []
            for line in text.splitlines():
                if GEN_RE.search(line) and "[info" in line:
                    d = dict(KV_RE.findall(line))
                    mm = re.search(r"model=(\S+)", line)
                    rr = re.search(r"route=(\S+)", line)
                    tm = re.match(r"^(\d{2}:\d{2}:\d{2})", line)
                    if "prompt_eval_count" in d:
                        gens.append({
                            "time": tm.group(1) if tm else "",
                            "model": mm.group(1) if mm else "?",
                            "route": rr.group(1) if rr else "?",
                            "pec": float(d["prompt_eval_count"]),
                            "ped_ms": float(d.get(
                                "prompt_eval_duration_ms", 0)),
                            "load_ms": float(d.get("load_duration_ms", 0)),
                            "eval_count": float(d.get("eval_count", 0)),
                            "eval_ms": float(d.get("eval_duration_ms", 0)),
                            "total_ms": float(d.get("total_duration_ms", 0)),
                        })
            with open(os.path.join(self.outdir, "gens.json"), "w",
                      encoding="utf-8") as f:
                json.dump(gens, f, ensure_ascii=False, indent=2)
            metrics = {
                "label": self.label, "arm": self.arm,
                "elapsed_sec": round(elapsed),
                "speeches": spokes,
                "generations": len(gens),
                "errors": text.count("[error]"),
                "tracebacks": text.count("Traceback"),
            }
            with open(os.path.join(self.outdir, "metrics.json"), "w",
                      encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            self.note(f"metrics: {json.dumps(metrics, ensure_ascii=False)}")
            self.check("no errors in engine log",
                       metrics["errors"] == 0 and metrics["tracebacks"] == 0)
            self.check("speeches observed", spokes >= self.target_spokes - 2,
                       f"spokes={spokes}")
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
            result = {"label": self.label, "arm": self.arm,
                      "ok": not failed, "failed": failed,
                      "checks": {n: ok for n, ok in self.results}}
            with open(os.path.join(self.outdir, "result.json"), "w",
                      encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print("SMOKE RESULT: "
                  + ("ALL PASS" if not failed else f"FAILED: {failed}"),
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--target-spokes", type=int, default=16)
    ap.add_argument("--cap-sec", type=int, default=1800)
    args = ap.parse_args()
    return Smoke(args.arm, args.label, args.target_spokes,
                 args.cap_sec).run()


if __name__ == "__main__":
    sys.exit(main())
