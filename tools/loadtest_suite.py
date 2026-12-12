r"""負荷試験スイート（改修ロードマップ第4段、2026-11-23）

MockSource シナリオを実エンジン（本番コード・実モデル）へ流し、
コメント選別・キュー・TTL・視聴者台帳の挙動を実地で測る。

使い方: py -3.10 tools/loadtest_suite.py --case normal|superchat|burst|sustained

- スモークロック（<YOUR_PATH>\aivt-smoke.lock）で直列化する
- config.yaml は comment_filter.ng_words だけを一時変更し、
  バックアップから復元して MD5 で照合する
- planner_state.json と両キャラの memories.db、viewer_profiles.db を
  退避・復元する（復元時は -wal/-shm サイドカー除去をセットにし、
  復元後にシナリオ著者が台帳へ残っていないことを検証する）
- シナリオは環境変数 AIVT_MOCK_SCENARIO で MockSource へ差し込む
  （factory の mock 分岐。未指定時は従来動作）
- 成果物は <YOUR_PATH>\loadtest\<case>\ に置く（engine.log /
  archive.jsonl / viewer_profiles.db（復元前の写し）/
  status_curve.jsonl / result.json / meta.json）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:9000"
ROOT = r""
LOCK = r"<YOUR_PATH>\aivt-smoke.lock"
CONFIG = os.path.join(ROOT, "config.yaml")
OUTBASE = r"<YOUR_PATH>\loadtest"
NG_WORD = "禁句テスト"

STATE_FILES = [
    os.path.join(ROOT, "data", "planner_state.json"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters",
                 "Character1", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters",
                 "Character2", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "viewer_profiles.db"),
]
VIEWER_DB = STATE_FILES[-1]

CASES = {
    # grace: 最終コメント投入後、キューが空になるまで待つ最低秒数
    # cap:   強制終了までの上限秒数
    "normal":    {"grace": 170, "cap": 700},
    "superchat": {"grace": 200, "cap": 540},
    "burst":     {"grace": 220, "cap": 480},
    "sustained": {"grace": 260, "cap": 2400},
}


def md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def http_json(method: str, path: str, body=None, timeout=15):
    req = urllib.request.Request(BASE + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_ok(url: str, timeout=3) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class Suite:
    def __init__(self, case: str):
        self.case = case
        self.results: list[tuple[str, bool, str]] = []
        self.engine: subprocess.Popen | None = None
        self.outdir = os.path.join(OUTBASE, case)
        self.backup_dir = os.path.join(self.outdir, "backup")
        self.engine_log = os.path.join(self.outdir, "engine.log")
        self.scenario_src = os.path.join(
            ROOT, "tools", "loadtest_scenarios", f"{case}.jsonl")
        self.cfg_md5_before = ""
        self.run_started = 0.0
        self.run_ended = 0.0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name
              + (f" :: {detail}" if detail else ""), flush=True)

    def note(self, msg: str) -> None:
        print("INFO " + msg, flush=True)

    # ── 退避・復元 ────────────────────────────────────────
    def backup_all(self) -> None:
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

    def restore_config(self) -> None:
        shutil.copyfile(os.path.join(self.backup_dir, "config.yaml"), CONFIG)

    def restore_state_files(self) -> None:
        with open(os.path.join(self.backup_dir, "manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        for item in manifest:
            target = item["path"]
            # WAL サイドカーを先に消してから本体を戻し、戻した後も
            # サイドカーが残っていないことを保証する（第3段の教訓）
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)
            shutil.copyfile(os.path.join(self.backup_dir, item["file"]), target)
            for suffix in ("-wal", "-shm"):
                side = target + suffix
                if os.path.exists(side):
                    os.remove(side)

    # ── config 一時変更 ───────────────────────────────────
    def patch_config(self) -> None:
        with open(CONFIG, encoding="utf-8") as f:
            text = f.read()
        old = "comment_filter:\n  enabled: true\n  ng_words: []"
        new = ("comment_filter:\n  enabled: true\n"
               f"  ng_words: [\"{NG_WORD}\"]")
        assert text.count(old) == 1, f"ng_words anchor count={text.count(old)}"
        with open(CONFIG, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new))

    # ── 実行 ──────────────────────────────────────────────
    def run(self) -> int:
        if os.path.exists(LOCK):
            print("LOCKED: another smoke/engine is running")
            return 2
        os.makedirs(self.outdir, exist_ok=True)
        with open(LOCK, "w") as f:
            f.write(str(os.getpid()))
        try:
            return self._run_locked()
        finally:
            self._cleanup()

    def _run_locked(self) -> int:
        case_cfg = CASES[self.case]
        self.check("infra ollama up", http_ok("http://127.0.0.1:11434/api/tags"))
        self.check("infra irodori up", http_ok("http://127.0.0.1:8088/v1/models"))
        self.backup_all()
        self.patch_config()
        self.check("config patched (ng_words)",
                   md5(CONFIG) != self.cfg_md5_before)

        scenario_rows = [json.loads(l) for l in
                         open(self.scenario_src, encoding="utf-8")
                         if l.strip()]
        last_at = max(float(r.get("at_sec") or 0) for r in scenario_rows)
        shutil.copyfile(self.scenario_src,
                        os.path.join(self.outdir, "scenario.jsonl"))

        env = dict(os.environ)
        env["AIVT_MOCK_SCENARIO"] = self.scenario_src
        logf = open(self.engine_log, "wb")
        self.engine = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8", "run.py"], cwd=ROOT,
            stdout=logf, stderr=subprocess.STDOUT, env=env)
        up = False
        for _ in range(150):
            time.sleep(2)
            if http_ok(BASE + "/api/status", timeout=3):
                up = True
                break
            if self.engine.poll() is not None:
                break
        self.check("engine up", up)
        if not up:
            return 1

        self.run_started = time.time()
        http_json("POST", "/api/start", {"video_id": "mock"}, timeout=300)
        self.check("api start ok", True)
        t0 = time.monotonic()
        curve_path = os.path.join(self.outdir, "status_curve.jsonl")
        # セレクタ落ち（200字超など）はトリアージにも記録にも現れない
        total_comments = len(scenario_rows) - sum(
            1 for r in scenario_rows if r.get("expect") == "selector_drop")
        # ドレイン判定は /api/status ではなくログとアーカイブで行う
        # （/api/status は要約 dict で queue_size を含まないため）。
        # 処理済みレコード数 = 全コメントレコード数 - 落選数。
        final_status = {}
        drained = False
        with open(curve_path, "w", encoding="utf-8") as curve:
            while True:
                elapsed = time.monotonic() - t0
                try:
                    final_status = http_json("GET", "/api/status", timeout=5)
                except Exception:
                    pass
                obs = self._observe(total_comments)
                curve.write(json.dumps(
                    {"t": round(elapsed, 1), **obs}) + "\n")
                curve.flush()
                if elapsed > last_at + 45 \
                        and obs["triage"] >= total_comments \
                        and obs["processed"] + obs["expired"] >= obs["picked"] \
                        and obs["picked"] > 0 \
                        and time.time() - obs["last_speech_ts"] > 25:
                    drained = True
                    break
                if elapsed > last_at + case_cfg["grace"] \
                        and obs["triage"] >= total_comments \
                        and obs["processed"] + obs["expired"] >= obs["picked"]:
                    drained = True
                    break
                if elapsed > case_cfg["cap"]:
                    self.note(f"cap reached ({case_cfg['cap']}s), stopping")
                    break
                time.sleep(10)
        self.run_ended = time.time()
        last_obs = self._observe(total_comments)
        final_status = {**final_status,
                        "queue_size": 0 if drained else None,
                        "comments_ttl_expired": last_obs["expired"]}
        self.check("queue drained", drained,
                   f"processed={last_obs['processed']} "
                   f"expired={last_obs['expired']} picked={last_obs['picked']}")
        self.note(f"final: ttl_expired={last_obs['expired']}")

        try:
            http_json("POST", "/api/stop", {}, timeout=120)
            self.check("api stop ok", True)
        except Exception as e:
            self.check("api stop ok", False, str(e))
        time.sleep(8)

        # 成果物の収集（状態復元の前に台帳の写しを取る）
        streams_dir = os.path.join(ROOT, "data", "streams")
        journals = [os.path.join(streams_dir, n) for n in
                    os.listdir(streams_dir) if n.endswith(".jsonl")]
        journals.sort(key=lambda p: os.path.getmtime(p))
        if journals:
            shutil.copyfile(journals[-1],
                            os.path.join(self.outdir, "archive.jsonl"))
        if os.path.exists(VIEWER_DB):
            shutil.copyfile(VIEWER_DB, os.path.join(
                self.outdir, "viewer_profiles.db"))
        with open(os.path.join(self.outdir, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"case": self.case, "started": self.run_started,
                       "ended": self.run_ended,
                       "last_at_sec": last_at,
                       "final_status": final_status},
                      f, ensure_ascii=False, indent=1)
        return 0

    def _observe(self, total_comments: int) -> dict:
        """エンジンログと当該ランのアーカイブから進捗を観測する。"""
        triage = picked = expired = 0
        try:
            with open(self.engine_log, encoding="utf-8",
                      errors="replace") as f:
                for line in f:
                    if "Comment triage" in line:
                        triage += 1
                        if "picked=True" in line:
                            picked += 1
                    elif "Comment expired in queue" in line:
                        expired += 1
        except Exception:
            pass
        records = speeches = 0
        last_speech_ts = 0.0
        try:
            streams_dir = os.path.join(ROOT, "data", "streams")
            journals = [os.path.join(streams_dir, n) for n in
                        os.listdir(streams_dir) if n.endswith(".jsonl")]
            journals.sort(key=lambda p: os.path.getmtime(p))
            if journals:
                with open(journals[-1], encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if rec.get("type") == "comment":
                            records += 1
                        elif rec.get("type") == "speech":
                            speeches += 1
                            last_speech_ts = max(last_speech_ts,
                                                 float(rec.get("ts") or 0))
        except Exception:
            pass
        dropped = triage - picked
        processed = max(records - dropped, 0)
        return {"triage": triage, "picked": picked, "expired": expired,
                "records": records, "processed": processed,
                "speeches": speeches, "last_speech_ts": last_speech_ts}

    def _cleanup(self) -> None:
        if self.engine is not None and self.engine.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.engine.pid)], capture_output=True)
            time.sleep(3)
        self.restore_config()
        self.check("config restored (md5)", md5(CONFIG) == self.cfg_md5_before)
        self.restore_state_files()
        # 復元後にシナリオ著者が台帳へ残っていないこと（混入0件）
        authors = set()
        try:
            rows = [json.loads(l) for l in
                    open(self.scenario_src, encoding="utf-8") if l.strip()]
            authors = {r["author"] for r in rows}
        except Exception:
            pass
        leftover = -1
        try:
            conn = sqlite3.connect(VIEWER_DB)
            try:
                q = ("SELECT COUNT(*) FROM viewer_profiles "
                     "WHERE viewer_id IN (%s)" % ",".join("?" * len(authors)))
                leftover = conn.execute(q, tuple(authors)).fetchone()[0]
            finally:
                conn.close()
        except Exception as e:
            self.note(f"contamination check failed to run: {e}")
        self.check("no scenario viewers left in ledger", leftover == 0,
                   f"leftover={leftover}")
        self.check("port 9000 free", not http_ok(BASE + "/api/status"))
        self.check("stream state file gone",
                   not os.path.exists(os.path.join(
                       ROOT, "data", "stream_state.json")))
        if os.path.exists(LOCK):
            os.remove(LOCK)
        self.check("lock removed", not os.path.exists(LOCK))
        failed = [n for n, ok, _ in self.results if not ok]
        result = {"case": self.case,
                  "checks": [{"name": n, "ok": ok, "detail": d}
                             for n, ok, d in self.results],
                  "all_pass": not failed}
        with open(os.path.join(self.outdir, "result.json"), "w",
                  encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print("SUITE RESULT: " + ("ALL PASS" if not failed
                                   else f"FAILED: {failed}"), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    args = ap.parse_args()
    return Suite(args.case).run()


if __name__ == "__main__":
    sys.exit(main())
