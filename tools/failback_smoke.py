#!/usr/bin/env python3
"""failback2 実バックエンド・スモーク: Ollama 接続先のみスタブへ差し替え、
LM Studio は実物のままにしてフェイルオーバー→フォールバック運用→
フェイルバックを1セッションで観測する。

設計（failback2-20261124/REPORT.md「実バックエンド・スモーク」節）:
- config.yaml は一時的に編集する（ollama base_url をスタブ :11499 へ、
  streaming_tts を false へ）。原文バイト列を退避し、終了時に復元して
  MD5 一致を確認する
- 状態ファイル4件（凍結 manifest と同じ対象）は開始前に退避し、終了時に
  -wal/-shm サイドカー除去とセットで復元、MD5 と全テーブル行数で
  混入0件を検証する
- スモークロック <YOUR_PATH>\\aivt-smoke.lock で直列化
- フェーズA: スタブ正常で発話が流れることを確認
- フェーズB: スタブ制御APIで {http_error: 500} を注入し primary を落とす。
  フェイルオーバー発火と実 LM Studio での発話開始を確認
- フェーズC: フォールバック運用を約10分継続し、prompt_tokens と
  HTTP 400 を集計。見積もり (est_tokens) と実測の比で換算係数を較正
- フェーズD: スタブを正常へ戻し、failback probe forced の発火と
  フェイルバック完了までの時間を観測

使い方（メインPC）:
  py -3.10 tools/failback_smoke.py
結果は <YOUR_PATH>\\failback2-smoke\\ に残る（engine.log / metrics.json /
result.json / stub_requests.jsonl）。
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = "http://127.0.0.1:9000"
STUB = "http://127.0.0.1:11499"
ROOT = r""
LOCK = r"<YOUR_PATH>\aivt-smoke.lock"
CONFIG = os.path.join(ROOT, "config.yaml")
OUTBASE = r"<YOUR_PATH>\failback2-smoke"
SCENARIO_TEXT = ("[emo:happy][mot:wave]やっほー！スタブからの応答だよ。"
                 "今日も配信に来てくれてありがとう。のんびりしていってね。")
STATE_FILES = [
    r"data\planner_state.json",
    r"backend\llm\prompts\characters\Character1\memories.db",
    r"backend\llm\prompts\characters\Character2\memories.db",
    r"backend\llm\prompts\viewer_profiles.db",
]

SPOKE_RE = re.compile(r"Spoke(?: \(streaming\))?\s+character=(\S+).*?speech=(.*)")
SWITCH_FB_RE = re.compile(r"LLM primary unhealthy, switching to fallback")
SWITCH_BACK_RE = re.compile(r"LLM primary recovered, switching back")
LMS_RESP_RE = re.compile(r"lmstudio response\b.*?prompt_tokens=(\d+)")
LMS_ERR_RE = re.compile(r"lmstudio HTTP error\b.*?status=(\d+)")
ESTIMATE_RE = re.compile(r"fallback prompt estimate\b.*?est_tokens=(\d+)")
FORCED_RE = re.compile(r"failback probe forced\b.*?reason=(\w+)")
DEFERRED_RE = re.compile(r"failback probe deferred \(busy\)")
PROBE_OK_RE = re.compile(r"failback probe succeeded")


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def md5_file(path):
    with open(path, "rb") as f:
        return md5_bytes(f.read())


def db_counts(path):
    counts = {}
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for t in tables:
            counts[t] = con.execute(f"SELECT COUNT(*) FROM \"{t}\"").fetchone()[0]
    finally:
        con.close()
    return counts


def http_json(method, url, body=None, timeout=15):
    req = urllib.request.Request(url, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Smoke:
    def __init__(self):
        self.results = []
        self.metrics = {}
        self.cfg_orig = None
        self.cfg_md5 = ""
        self.engine = None
        self.stub = None
        self.engine_log = os.path.join(OUTBASE, "engine.log")
        self.log_offset = 0
        self.log_text_cache = ""

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name
              + (f" :: {detail}" if detail else ""), flush=True)

    def note(self, msg):
        print("INFO " + time.strftime("%H:%M:%S") + " " + msg, flush=True)

    # ── 状態ファイルの退避・復元 ──────────────────────────
    def backup_state(self):
        bdir = os.path.join(OUTBASE, "backup")
        os.makedirs(bdir, exist_ok=True)
        meta = []
        for i, path in enumerate(STATE_FILES):
            dst = os.path.join(bdir, f"state{i}")
            shutil.copyfile(path, dst)
            item = {"path": path, "file": f"state{i}", "md5": md5_file(dst)}
            if path.endswith(".db"):
                item["counts"] = db_counts(dst)
            meta.append(item)
        with open(os.path.join(bdir, "manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        self.note(f"state backed up: {len(meta)} files")

    def restore_state(self):
        bdir = os.path.join(OUTBASE, "backup")
        with open(os.path.join(bdir, "manifest.json"),
                  encoding="utf-8") as f:
            meta = json.load(f)
        all_ok = True
        for item in meta:
            target = item["path"]
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)
            shutil.copyfile(os.path.join(bdir, item["file"]), target)
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)
            ok = md5_file(target) == item["md5"]
            if ok and target.endswith(".db"):
                ok = db_counts(target) == item["counts"]
            all_ok = all_ok and ok
        self.check("state restored (md5+counts, no contamination)", all_ok)

    # ── config の一時編集 ─────────────────────────────────
    def patch_config(self):
        with open(CONFIG, "rb") as f:
            self.cfg_orig = f.read()
        self.cfg_md5 = md5_bytes(self.cfg_orig)
        text = self.cfg_orig.decode("utf-8")
        n = text.count("http://localhost:11434")
        assert n == 1, f"ollama url occurrences={n}"
        text = text.replace("http://localhost:11434",
                            "http://localhost:11499")
        n = text.count("streaming_tts: true")
        assert n == 1, f"streaming_tts occurrences={n}"
        text = text.replace("streaming_tts: true", "streaming_tts: false")
        with open(CONFIG, "wb") as f:
            f.write(text.encode("utf-8"))
        self.note("config patched (ollama->stub, streaming_tts=false)")

    def restore_config(self):
        if self.cfg_orig is not None:
            with open(CONFIG, "wb") as f:
                f.write(self.cfg_orig)
        self.check("config restored (md5)", md5_file(CONFIG) == self.cfg_md5)

    # ── スタブ操作 ────────────────────────────────────────
    def start_stub(self):
        scenario = {
            "models": ["Character1-persona-q4-v3tag", "Character2-persona-q4-v3tag",
                       "llama3.1:8b"],
            "default": {"text": SCENARIO_TEXT},
        }
        spath = os.path.join(OUTBASE, "scenario.json")
        with open(spath, "w", encoding="utf-8") as f:
            json.dump(scenario, f, ensure_ascii=False)
        logf = open(os.path.join(OUTBASE, "stub.log"), "ab")
        self.stub = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8",
             os.path.join(ROOT, "tools", "stub_llm.py"),
             "--port", "11499", "--scenario", spath,
             "--request-log", os.path.join(OUTBASE, "stub_requests.jsonl")],
            cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(30):
            time.sleep(1)
            try:
                http_json("GET", STUB + "/__ping", timeout=3)
                return True
            except Exception:
                if self.stub.poll() is not None:
                    return False
        return False

    def stub_control(self, body):
        return http_json("POST", STUB + "/__control", body, timeout=10)

    def stop_stub(self):
        if self.stub is not None and self.stub.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.stub.pid)], capture_output=True)
            time.sleep(2)
        self.stub = None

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
                http_json("GET", BASE + "/api/status", timeout=3)
                return True
            except Exception:
                if self.engine.poll() is not None:
                    return False
        return False

    def stop_engine(self):
        try:
            http_json("POST", BASE + "/api/stop", {}, timeout=30)
        except Exception:
            pass
        time.sleep(3)
        if self.engine is not None and self.engine.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.engine.pid)], capture_output=True)
            time.sleep(3)
        self.engine = None

    # ── ログ読み取り ──────────────────────────────────────
    def poll_log(self):
        try:
            with open(self.engine_log, encoding="utf-8",
                      errors="replace") as f:
                f.seek(self.log_offset)
                chunk = f.read()
                self.log_offset = f.tell()
        except OSError:
            chunk = ""
        self.log_text_cache += chunk
        return chunk

    def full_log(self):
        self.poll_log()
        return self.log_text_cache

    def wait_for(self, pattern, timeout_sec, desc):
        """pattern (compiled re) がログに現れるまで待つ。(found, elapsed)"""
        started = time.time()
        while time.time() - started < timeout_sec:
            self.poll_log()
            if pattern.search(self.log_text_cache):
                return True, time.time() - started
            if self.engine is not None and self.engine.poll() is not None:
                self.note(f"engine exited while waiting for {desc}")
                return False, time.time() - started
            time.sleep(10)
        return bool(pattern.search(self.log_text_cache)), timeout_sec

    # ── メイン ────────────────────────────────────────────
    def run(self):
        if os.path.exists(LOCK):
            print("LOCKED: another smoke/engine is running")
            return 2
        try:
            http_json("GET", BASE + "/api/status", timeout=3)
            print("ABORT: port 9000 already responding")
            return 2
        except Exception:
            pass
        os.makedirs(OUTBASE, exist_ok=True)
        with open(LOCK, "w") as f:
            f.write(str(os.getpid()))
        m = self.metrics
        try:
            self.backup_state()
            self.patch_config()
            ok = self.start_stub()
            self.check("stub up", ok)
            if not ok:
                return 1
            ok = self.start_engine()
            self.check("engine up", ok)
            if not ok:
                return 1
            http_json("POST", BASE + "/api/start", {"video_id": "mock"},
                      timeout=300)
            self.note("stream started")

            # ── フェーズA: スタブ正常で発話が流れること ──
            t_a = time.time()
            while time.time() - t_a < 180:
                time.sleep(10)
                self.poll_log()
                spokes = len(SPOKE_RE.findall(self.log_text_cache))
                if spokes >= 3:
                    break
            text = self.log_text_cache
            a_spokes = len(SPOKE_RE.findall(text))
            a_switch = len(SWITCH_FB_RE.findall(text))
            m["phase_a"] = {"speeches": a_spokes, "fallback_switches": a_switch}
            self.check("phase A: speeches flow on stub primary",
                       a_spokes >= 2 and a_switch == 0,
                       f"speeches={a_spokes} switches={a_switch}")

            # ── フェーズB: primary を落としてフェイルオーバー ──
            flip_at = time.time()
            self.stub_control({"default": {"http_error": 500}})
            self.note("stub default -> http_error 500 (primary down)")
            found, _ = self.wait_for(SWITCH_FB_RE, 900, "failover switch")
            m["phase_b"] = {"failover_switch_found": found,
                            "failover_detect_sec": round(time.time() - flip_at)}
            self.check("phase B: failover fired", found,
                       f"detect={m['phase_b']['failover_detect_sec']}s")
            if found:
                # 切替後に実 LM Studio の応答と発話が出ること
                base_spokes = len(SPOKE_RE.findall(self.log_text_cache))
                ok2, _ = self.wait_for(LMS_RESP_RE, 900,
                                       "first lmstudio response")
                spokes_now = len(SPOKE_RE.findall(self.log_text_cache))
                m["phase_b"]["lmstudio_response_found"] = ok2
                m["phase_b"]["speeches_after_switch"] = spokes_now - base_spokes
                self.check("phase B: lmstudio responding + speaking",
                           ok2 and spokes_now > base_spokes,
                           f"resp={ok2} new_speeches={spokes_now - base_spokes}")

            # ── フェーズC: フォールバック運用 約10分 ──
            if found:
                self.note("phase C: 600s of fallback operation")
                t_c = time.time()
                while time.time() - t_c < 600:
                    time.sleep(15)
                    self.poll_log()
                    if self.engine.poll() is not None:
                        self.note("engine exited during phase C")
                        break
                m["phase_c_sec"] = round(time.time() - t_c)

            # ── 集計（フォールバック窓） ──
            text = self.full_log()
            sw = SWITCH_FB_RE.search(text)
            window = text[sw.start():] if sw else ""
            pts = [int(x) for x in LMS_RESP_RE.findall(window)]
            errs = LMS_ERR_RE.findall(window)
            ests = [int(x) for x in ESTIMATE_RE.findall(window)]
            # 見積もりと実測の順序ペアリング（推定→直後の実測）
            events = []
            for mm in re.finditer(
                    r"fallback prompt estimate\b.*?est_tokens=(\d+)"
                    r"|lmstudio response\b.*?prompt_tokens=(\d+)", window):
                if mm.group(1) is not None:
                    events.append(("est", int(mm.group(1))))
                else:
                    events.append(("resp", int(mm.group(2))))
            ratios = []
            last_est = None
            for kind, val in events:
                if kind == "est":
                    last_est = val
                elif last_est:
                    ratios.append(val / last_est)
                    last_est = None
            ratios.sort()
            med_ratio = ratios[len(ratios) // 2] if ratios else None
            m["fallback_window"] = {
                "prompt_tokens_count": len(pts),
                "prompt_tokens_max": max(pts) if pts else None,
                "prompt_tokens_mean": round(sum(pts) / len(pts), 1) if pts else None,
                "http_errors_total": len(errs),
                "http_400_count": errs.count("400"),
                "http_error_statuses": errs,
                "estimates_count": len(ests),
                "paired_ratios_n": len(ratios),
                "measured_over_est_median": med_ratio,
                "implied_factor": (round(1.5 * med_ratio, 3)
                                   if med_ratio else None),
            }
            fw = m["fallback_window"]
            self.check("prompt_tokens <= 6000",
                       fw["prompt_tokens_max"] is not None
                       and fw["prompt_tokens_max"] <= 6000,
                       f"max={fw['prompt_tokens_max']} n={fw['prompt_tokens_count']}")
            self.check("HTTP 400 count == 0", fw["http_400_count"] == 0,
                       f"400={fw['http_400_count']} all={errs}")

            # ── フェーズD: primary 復帰後のフェイルバック観測 ──
            restore_at = time.time()
            self.stub_control({"default": {"text": SCENARIO_TEXT}})
            self.note("stub restored to normal (primary back)")
            found_back, waited = self.wait_for(SWITCH_BACK_RE, 1500,
                                               "failback completion")
            text = self.full_log()
            sw2 = SWITCH_FB_RE.search(text)
            window2 = text[sw2.start():] if sw2 else text
            forced = FORCED_RE.findall(window2)
            m["phase_d"] = {
                "failback_completed": found_back,
                "failback_sec": round(time.time() - restore_at),
                "forced_probes_total": len(forced),
                "forced_reasons": forced,
                "deferred_total": len(DEFERRED_RE.findall(window2)),
                "probe_success_total": len(PROBE_OK_RE.findall(window2)),
            }
            self.check("phase D: failback completed", found_back,
                       f"sec={m['phase_d']['failback_sec']} "
                       f"forced={len(forced)} reasons={forced}")
            self.check("no errors in engine log",
                       text.count("[error]") == 0
                       and text.count("Traceback") == 0,
                       f"errors={text.count('[error]')} "
                       f"tracebacks={text.count('Traceback')}")
            m["speeches_total"] = len(SPOKE_RE.findall(text))
            with open(os.path.join(OUTBASE, "metrics.json"), "w",
                      encoding="utf-8") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            self.note(f"metrics: {json.dumps(m, ensure_ascii=False)}")
            return 0
        finally:
            self.stop_engine()
            self.stop_stub()
            self.restore_config()
            self.restore_state()
            port_free = True
            try:
                http_json("GET", BASE + "/api/status", timeout=3)
                port_free = False
            except Exception:
                pass
            self.check("port 9000 free", port_free)
            stub_free = True
            try:
                http_json("GET", STUB + "/__ping", timeout=3)
                stub_free = False
            except Exception:
                pass
            self.check("port 11499 free (stub stopped)", stub_free)
            if os.path.exists(LOCK):
                os.remove(LOCK)
            self.check("lock removed", not os.path.exists(LOCK))
            failed = [n for n, ok in self.results if not ok]
            result = {"ok": not failed, "failed": failed,
                      "checks": {n: ok for n, ok in self.results}}
            with open(os.path.join(OUTBASE, "result.json"), "w",
                      encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print("SMOKE RESULT: "
                  + ("ALL PASS" if not failed else f"FAILED: {failed}"),
                  flush=True)


def main():
    return Smoke().run()


if __name__ == "__main__":
    sys.exit(main())
