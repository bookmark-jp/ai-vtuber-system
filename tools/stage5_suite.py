"""第5段 未発動パス検証スイート（改修ラウンド第2次 第5段、2026-11-24）

設計の正本: improvement-plan2-20261124/REPORT.md §6。
合成試験では合格済みだが実地発動のなかった3パスを、現行本番コードで
狙って発火させて検証する。

  tenure : スタブLLM + 任期短縮（topic_tenure_speeches 6->3、弧上限を
           引き上げ）+ テーマ固定で、締め発話を伴う tenure 完遂
           （topic tenure reached -> topic arc closing speech
           tenure=True -> topic tenure transition completed ->
           topic tenure exclusion registered）を駆動する
  compact: MemoryStore API 経由で web エピソード45件（ピン留め3 /
           使用直後3 / 旧24 / 直近15）をシードし、配信中に
           stream episodes compacted が発動することと、保護条件
           （ピン留め・使用直後・直近15件の除外）を確認する
  ngttl  : MockSource シナリオ注入（合成）。NGワードコメントへの
           ng_reaction 反応・題材リークなし・ポイントなしと、
           comment_ttl_sec を 20 秒へ短縮したバーストでの
           comments_ttl_expired の計上を確認する

使い方: py -3.10 tools/stage5_suite.py --case tenure|compact|ngttl|all
- スモークロック（<YOUR_PATH>\\aivt-smoke.lock）で直列化する（全ケース
  通しで保持し、ケース間の競合窓を作らない）
- 開始前に状態ファイル4件を凍結スナップショット
  （<YOUR_PATH>\\mention2-smoke\\frozen）へ復元し、ケースごとに
  退避・復元する。終了時は凍結状態へ戻し、MD5 とテーブル行数で
  純度を検証する
- config.yaml は一時変更後にバックアップから復元し MD5 で照合する
- 配信ウォッチドッグは開始前に停止し、全ケース終了後に再起動する
- 結果は <YOUR_PATH>\\stage5-suite\\<case>-result.json に書く
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fault_suite  # noqa: E402

fault_suite.OUTDIR = r"<YOUR_PATH>\stage5-suite"
from fault_suite import (BASE, BASE_PATCHES, CONFIG, CHARACTER1_DB, LOCK,  # noqa: E402
                         ROOT, STATE_FILES, Suite, http_json, md5)

MIND_OFF = [("mind:\n  enabled: true", "mind:\n  enabled: false", 1)]

OUTDIR = fault_suite.OUTDIR
FROZEN = r"<YOUR_PATH>\mention2-smoke\frozen"
NG_WORD = "禁句テスト"
LEAK_TOKENS = ["マル秘ワードXYZ", "マル秘ワードABC"]
LOOP_OFF = [("  loop_escalation:\n    enabled: true",
             "  loop_escalation:\n    enabled: false", 1)]
CHARACTER2_DB = os.path.join(
    ROOT, "backend", "llm", "prompts", "characters", "Character2", "memories.db")
VIEWER_DB = STATE_FILES[-1]
SCENARIO = os.path.join(ROOT, "tools", "stage5_scenarios", "ngttl.jsonl")
TENURE_SCENARIO = os.path.join(ROOT, "tools", "stage5_scenarios", "tenure.jsonl")


# ── 凍結スナップショット ──────────────────────────────────────

def frozen_manifest() -> list[dict]:
    with open(os.path.join(FROZEN, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def restore_frozen() -> None:
    for item in frozen_manifest():
        dst = item["path"]
        for suffix in ("-wal", "-shm"):
            side = dst + suffix
            if os.path.exists(side):
                os.remove(side)
        shutil.copyfile(os.path.join(FROZEN, item["file"]), dst)
        for suffix in ("-wal", "-shm"):
            side = dst + suffix
            if os.path.exists(side):
                os.remove(side)


def table_counts(path: str) -> dict:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=20)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: conn.execute(
            f"SELECT COUNT(*) FROM \"{t}\"").fetchone()[0] for t in tables}
    finally:
        conn.close()


def frozen_purity(s: Suite, label: str) -> None:
    """凍結 manifest の MD5・行数と現行状態ファイルの一致を検証する"""
    for item in frozen_manifest():
        live = item["path"]
        s.check(f"{label}: md5 {os.path.basename(live)}",
                md5(live) == item["md5"])
        if "counts" in item:
            got = table_counts(live)
            want = item["counts"]
            s.check(f"{label}: row counts {os.path.basename(live)}",
                    all(got.get(k) == v for k, v in want.items()),
                    f"got={ {k: got.get(k) for k in want} }")


# ── ウォッチドッグ ────────────────────────────────────────────

def watchdog_pids() -> list[int]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
         "| Where-Object {$_.CommandLine -like '*aivt_watchdog*'} "
         "| Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True, timeout=60)
    pids = []
    for ln in (out.stdout or "").splitlines():
        ln = ln.strip()
        if ln.isdigit():
            pids.append(int(ln))
    return pids


def watchdog_end() -> None:
    subprocess.run(["schtasks", "/End", "/TN", "aivt-watchdog"],
                   capture_output=True, timeout=60)
    time.sleep(2)
    for pid in watchdog_pids():
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       capture_output=True, timeout=30)
    time.sleep(1)


def watchdog_run() -> None:
    subprocess.run(["schtasks", "/Run", "/TN", "aivt-watchdog"],
                   capture_output=True, timeout=60)
    time.sleep(6)


# ── 共通ヘルパ ────────────────────────────────────────────────

def preflight_anchors(patches) -> list[str]:
    """全パッチのアンカーが現在の config に想定回数だけあるか事前確認"""
    with open(CONFIG, encoding="utf-8") as f:
        text = f.read()
    bad = []
    for old, _new, count in patches:
        got = text.count(old)
        if got != count:
            bad.append(f"{old!r}: count={got} (expected {count})")
    return bad


def teardown(s: Suite) -> None:
    """ケース終了処理（ロックは保持したまま）"""
    s.stop_engine()
    s.stop_stub()
    s.restore_config()
    s.check("config restored (md5)", md5(CONFIG) == s.cfg_md5_before)
    s.restore_state_files()
    port_free = True
    try:
        http_json(BASE, "GET", "/api/status", timeout=3)
        port_free = False
    except Exception:
        pass
    s.check("port 9000 free", port_free)
    stub_free = True
    try:
        with urllib.request.urlopen("http://127.0.0.1:11499/__ping",
                                    timeout=3):
            stub_free = False
    except Exception:
        pass
    s.check("stub port free", stub_free)
    s.check("stream state file gone",
            not os.path.exists(os.path.join(ROOT, "data",
                                            "stream_state.json")))


class S5Suite(Suite):
    def start_engine_env(self, tag: str, env_extra: dict | None = None) -> bool:
        self.engine_log = os.path.join(
            OUTDIR, f"{self.case}-{tag}-engine.log")
        logf = open(self.engine_log, "wb")
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        self.engine = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8", "run.py"], cwd=ROOT,
            stdout=logf, stderr=subprocess.STDOUT, env=env)
        for _ in range(150):
            time.sleep(2)
            try:
                http_json(BASE, "GET", "/api/status", timeout=3)
                return True
            except Exception:
                if self.engine.poll() is not None:
                    return False
        return False


# ═══════════ ケース tenure: 締め発話を伴う任期完遂 ═══════════

TENURE_PATCHES = [
    ("stream_theme: ''", "stream_theme: '大谷翔平'", 2),
    ("theme_share_target: 0.34", "theme_share_target: 1.0", 1),
    ("topic_tenure_speeches: 6", "topic_tenure_speeches: 3", 1),
    ("arc_max_speeches: 4", "arc_max_speeches: 12", 1),
    ("arc_max_continuations: 2", "arc_max_continuations: 12", 1),
]


def tenure_evidence(text: str) -> dict:
    lines = text.splitlines()
    ev = {"reached": None, "closing": None, "transition": None,
          "exclusion": None, "closing_false": None, "spoke": None}
    for i, ln in enumerate(lines):
        if "topic tenure reached" in ln and ev["reached"] is None:
            ev["reached"] = i
        if "closing_speech=False" in ln and ev["closing_false"] is None:
            ev["closing_false"] = i
    if ev["reached"] is not None:
        for i in range(ev["reached"], len(lines)):
            ln = lines[i]
            if ("topic arc closing speech" in ln and "tenure=True" in ln
                    and ev["closing"] is None):
                ev["closing"] = i
            if ("topic tenure transition completed" in ln
                    and ev["transition"] is None):
                ev["transition"] = i
            if ("topic tenure exclusion registered" in ln
                    and ev["exclusion"] is None):
                ev["exclusion"] = i
    if ev["closing"] is not None:
        for j in range(ev["closing"] - 1, max(ev["reached"] - 1, -1), -1):
            if "Spoke" in lines[j]:
                ev["spoke"] = j
                break
    ev["lines"] = lines
    return ev


def case_tenure(s: S5Suite) -> None:
    s.backup_all()
    s.patch_config(BASE_PATCHES + MIND_OFF + LOOP_OFF + TENURE_PATCHES)
    s.check("stub up", s.start_stub("tools/stub_scenarios/stage5_tenure.json"))
    s.check("engine up", s.start_engine("tenure"))
    s.api_start()
    s.note("tenure: waiting for tenure sequence (timeout 1800s)")

    def probe():
        ev = tenure_evidence(s.log_text())
        if ev["closing"] is not None and ev["transition"] is not None:
            return ("closed", ev)
        if ev["closing_false"] is not None:
            return ("no_closing", ev)
        return None

    # テーマ弧の形成を確実にするため、force_topic API でテーマ話題を
    # 定期的に種まきする（v4: ファネル任せでは弧が育たないランがあった。
    # 種まきは本番の force_topic 経路そのもので、投入・消費ともログに残る）
    seed_state = {"last": 0.0, "n": 0}

    def probe_seeding():
        now = time.time()
        if now - seed_state["last"] >= 40 and seed_state["n"] < 30:
            seed_state["last"] = now
            seed_state["n"] += 1
            try:
                http_json(BASE, "POST", "/api/knowledge/topic",
                          {"kind": "theme", "query": ""}, timeout=15)
                s.note("tenure: seeded forced theme topic "
                       f"#{seed_state['n']}")
            except Exception as e:  # noqa: BLE001
                s.note(f"tenure: seed failed: {e}")
        return probe()

    outcome = s.wait_until(probe_seeding, timeout=1800, interval=5)
    if outcome is None:
        ev = tenure_evidence(s.log_text())
        s.check("tenure: sequence completed", False,
                f"timeout; reached={ev['reached']} "
                f"closing_false={ev['closing_false']}")
    else:
        kind, ev = outcome
        lines = ev["lines"]
        s.note("tenure reached: " + (
            lines[ev["reached"]].strip() if ev["reached"] is not None else ""))
        if kind == "closed":
            s.note("closing speech log: " + lines[ev["closing"]].strip())
            s.note("transition log: " + lines[ev["transition"]].strip())
            if ev["exclusion"] is not None:
                s.note("exclusion log: " + lines[ev["exclusion"]].strip())
            if ev["spoke"] is not None:
                s.note("closing spoke: " + lines[ev["spoke"]].strip())
        s.check("tenure: topic tenure reached fired",
                ev["reached"] is not None)
        s.check("tenure: closing speech log (tenure=True)",
                ev["closing"] is not None)
        s.check("tenure: closing speech broadcast (Spoke before log)",
                ev["spoke"] is not None and ev["reached"] is not None
                and ev["spoke"] > ev["reached"])
        s.check("tenure: transition completed (reason=topic_tenure)",
                ev["transition"] is not None)
        s.check("tenure: exclusion registered (cooldown)",
                ev["exclusion"] is not None)
    s.check("tenure: no traceback in engine log",
            "Traceback" not in s.log_text())
    teardown(s)


# ═══════════ ケース compact: エピソード圧縮の配信中発動 ═══════

def db_rows(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path, timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, text, source, created_at, pinned FROM memories")]
    finally:
        conn.close()


def case_compact(s: S5Suite) -> None:
    from fault_suite import TRIGGER_PATCH
    s.backup_all()
    s.patch_config(BASE_PATCHES + MIND_OFF + LOOP_OFF + [TRIGGER_PATCH])
    s.check("stub up",
            s.start_stub("tools/stub_scenarios/stage5_compact.json"))
    s.check("engine up", s.start_engine("compact"))
    old_rows = {r["id"]: r for r in db_rows(CHARACTER1_DB)}
    out = subprocess.run(
        ["py", "-3.10", "-X", "utf8", "tools/stage5_seed_episodes.py",
         "--db", CHARACTER1_DB, "--tag", "S5C"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        timeout=180)
    seed = json.loads(out.stdout.strip().splitlines()[-1])
    groups = seed["groups"]
    s.note(f"compact: seeded groups="
           + json.dumps({k: len(v) for k, v in groups.items()})
           + f" total={seed['total']}")
    s.check("compact: seed total = old + 45",
            seed["total"] == len(old_rows) + 45,
            f"total={seed['total']} old={len(old_rows)}")
    s.api_start()

    def find_compacted():
        m = re.search(r"stream episodes compacted", s.log_text())
        return m.group(0) if m else None

    found = s.wait_until(find_compacted, timeout=600, interval=5)
    s.check("compact: 'stream episodes compacted' fired mid-stream",
            found is not None)
    fields = {}
    if found:
        line = next(ln for ln in s.log_text().splitlines()
                    if "stream episodes compacted" in ln)
        s.note("compact log: " + line.strip())
        for key in ("merged", "session_before", "session_after", "total"):
            m = re.search(key + r"=(\d+)", line)
            if m:
                fields[key] = int(m.group(1))
        s.check("compact: session_before == 42",
                fields.get("session_before") == 42, f"fields={fields}")
        s.check("compact: merged == 3", fields.get("merged") == 3,
                f"fields={fields}")
        s.check("compact: session_after == 40",
                fields.get("session_after") == 40, f"fields={fields}")
    s.check("compact: no traceback in engine log",
            "Traceback" not in s.log_text())
    s.stop_engine()
    s.stop_stub()

    rows = {r["id"]: r for r in db_rows(CHARACTER1_DB)}
    old3 = groups["old"][:3]
    deleted = [i for i in old3 if i not in rows]
    s.check("compact: oldest 3 plain seeds deleted", deleted == old3,
            f"deleted={deleted} expected={old3}")
    survived = {
        "old_rest": [i for i in groups["old"][3:] if i in rows],
        "used": [i for i in groups["used"] if i in rows],
        "recent": [i for i in groups["recent"] if i in rows],
        "pinned": [i for i in groups["pinned"] if i in rows],
    }
    s.check("compact: remaining plain seeds survived (21)",
            len(survived["old_rest"]) == 21, f"n={len(survived['old_rest'])}")
    s.check("compact: used-protected seeds survived (3)",
            len(survived["used"]) == 3, f"n={len(survived['used'])}")
    s.check("compact: recent seeds survived (15)",
            len(survived["recent"]) == 15, f"n={len(survived['recent'])}")
    s.check("compact: pinned seeds survived (3)",
            len(survived["pinned"]) == 3, f"n={len(survived['pinned'])}")
    missing_old = [i for i in old_rows if i not in rows]
    s.check("compact: pre-existing episodes intact", not missing_old,
            f"missing={len(missing_old)}")
    digest_rows = [r for r in rows.values()
                   if r["source"] == "stream_digest"
                   and r["id"] not in old_rows]
    s.check("compact: exactly 1 summary entry (stream_digest)",
            len(digest_rows) == 1
            and digest_rows[0]["text"].startswith("（配信中のまとめ）"),
            f"digest_entries={len(digest_rows)}")
    teardown(s)


# ═══════════ ケース ngttl: NG反応 / TTL指標（合成） ═══════════

NGTTL_PATCHES = [
    ("comment_filter:\n  enabled: true\n  ng_words: []",
     "comment_filter:\n  enabled: true\n  ng_words: [\"" + NG_WORD + "\"]", 1),
    ("comment_ttl_sec: 120", "comment_ttl_sec: 100", 1),
]


def ws_metric_capture(stop_evt: threading.Event, sink: dict) -> None:
    """status_snapshot の comments_ttl_expired を WS で拾う（任意・補助）。

    拾えなくても合否はログ側の expired_total（同一カウンタの出力）で
    判定する。失敗は sink に記録するだけ。
    """
    try:
        from websockets.sync.client import connect
    except Exception as e:
        sink["error"] = f"websockets import failed: {e!r}"
        return

    def dig(obj):
        if isinstance(obj, dict):
            if "comments_ttl_expired" in obj:
                return obj["comments_ttl_expired"]
            for v in obj.values():
                r = dig(v)
                if r is not None:
                    return r
        if isinstance(obj, list):
            for v in obj:
                r = dig(v)
                if r is not None:
                    return r
        return None

    for channel in ("status", "dashboard", "video"):
        if stop_evt.is_set():
            return
        try:
            with connect(f"ws://127.0.0.1:9000/ws/{channel}",
                         open_timeout=8) as ws:
                sink["channel"] = channel
                while not stop_evt.is_set():
                    try:
                        msg = ws.recv(timeout=5)
                    except TimeoutError:
                        continue
                    try:
                        val = dig(json.loads(msg))
                    except Exception:
                        val = None
                    if isinstance(val, int):
                        sink["max"] = max(sink.get("max", 0), val)
            return
        except Exception as e:
            sink.setdefault("errors", []).append(f"{channel}: {e!r}")
    sink["error"] = "no channel yielded the metric"


def latest_archive() -> str | None:
    streams_dir = os.path.join(ROOT, "data", "streams")
    try:
        journals = [os.path.join(streams_dir, n) for n in
                    os.listdir(streams_dir) if n.endswith(".jsonl")]
    except OSError:
        return None
    if not journals:
        return None
    journals.sort(key=lambda p: os.path.getmtime(p))
    return journals[-1]


def observe_ngttl(s: S5Suite) -> dict:
    triage = picked = expired = ng_react = 0
    last_expired_total = 0
    try:
        text = s.log_text()
    except Exception:
        text = ""
    for ln in text.splitlines():
        if "Comment triage" in ln:
            triage += 1
            if "picked=True" in ln:
                picked += 1
        if "NG comment reaction" in ln:
            ng_react += 1
        if "Comment expired in queue" in ln:
            expired += 1
            m = re.search(r"expired_total=(\d+)", ln)
            if m:
                last_expired_total = int(m.group(1))
    records = speeches = 0
    last_speech_ts = 0.0
    arc = latest_archive()
    if arc:
        try:
            with open(arc, encoding="utf-8") as f:
                for ln in f:
                    try:
                        rec = json.loads(ln)
                    except Exception:
                        continue
                    if rec.get("type") == "comment":
                        records += 1
                    elif rec.get("type") == "speech":
                        speeches += 1
                        last_speech_ts = max(last_speech_ts,
                                             float(rec.get("ts") or 0))
        except OSError:
            pass
    return {"triage": triage, "picked": picked, "expired": expired,
            "expired_total": last_expired_total, "ng_react": ng_react,
            "records": records, "speeches": speeches,
            "last_speech_ts": last_speech_ts}


def case_ngttl(s: S5Suite) -> None:
    s.backup_all()
    s.patch_config(BASE_PATCHES + MIND_OFF + LOOP_OFF + NGTTL_PATCHES)
    s.check("stub up", s.start_stub("tools/stub_scenarios/stage5_ngttl.json"))
    s.check("engine up", s.start_engine_env(
        "ngttl", {"AIVT_MOCK_SCENARIO": SCENARIO}))
    s.api_start()
    total_comments = sum(1 for ln in open(SCENARIO, encoding="utf-8")
                         if ln.strip())
    stop_evt = threading.Event()
    sink: dict = {}
    ws_thread = threading.Thread(target=ws_metric_capture,
                                 args=(stop_evt, sink), daemon=True)
    ws_thread.start()
    t0 = time.monotonic()
    drained = False
    while True:
        elapsed = time.monotonic() - t0
        obs = observe_ngttl(s)
        if (elapsed > 260 and obs["triage"] >= total_comments
                and obs["records"] + obs["expired"] >= obs["picked"]
                and obs["picked"] > 0
                and time.time() - obs["last_speech_ts"] > 25):
            drained = True
            break
        if elapsed > 700:
            s.note(f"ngttl: cap reached; obs={obs}")
            break
        time.sleep(8)
    stop_evt.set()
    obs = observe_ngttl(s)
    s.note(f"ngttl final obs={obs} ws_sink={sink}")
    s.check("ngttl: queue drained", drained, f"obs={obs}")
    s.check("ngttl: triage count == scenario comments",
            obs["triage"] == total_comments,
            f"triage={obs['triage']} total={total_comments}")

    text = s.log_text()
    triage_lines = [ln for ln in text.splitlines() if "Comment triage" in ln]
    ng_lines = [ln for ln in triage_lines if "ng_reaction" in ln]
    s.check("ngttl: NG comments triaged as ng_reaction (2)",
            len(ng_lines) == 2, f"ng_triage={len(ng_lines)}")
    s.check("ngttl: 'NG comment reaction' logs (2)",
            obs["ng_react"] == 2, f"ng_react={obs['ng_react']}")
    s.check("ngttl: TTL expiries logged (>=1)", obs["expired"] >= 1,
            f"expired={obs['expired']}")
    s.check("ngttl: expired_total consistent (== expiry lines)",
            obs["expired_total"] == obs["expired"],
            f"total={obs['expired_total']} lines={obs['expired']}")
    if "max" in sink:
        s.check("ngttl: WS status metric comments_ttl_expired matches",
                sink["max"] == obs["expired_total"],
                f"ws_max={sink['max']} log_total={obs['expired_total']}")
    else:
        s.note("ngttl: WS metric not captured "
               f"({sink.get('error', sink.get('errors'))}); "
               "log expired_total is the same counter's output")
    s.check("ngttl: processed + expired == picked",
            obs["records"] + obs["expired"] == obs["picked"],
            f"records={obs['records']} expired={obs['expired']} "
            f"picked={obs['picked']}")

    # リーク検査: NG本文の固有語が生成リクエスト・発話のどこにも出ない
    reqlog = ""
    try:
        with open(s.stub_reqlog, encoding="utf-8", errors="replace") as f:
            reqlog = f.read()
    except OSError:
        pass
    spoke_lines = [ln for ln in text.splitlines() if "Spoke" in ln]
    for token in LEAK_TOKENS:
        s.check(f"ngttl: leak token absent from LLM requests ({token})",
                token not in reqlog)
        s.check(f"ngttl: leak token absent from speeches ({token})",
                not any(token in ln for ln in spoke_lines))
    s.check("ngttl: no traceback in engine log", "Traceback" not in text)

    # 成果物の写し（エンジン停止後・状態復元前に取る）
    s.stop_engine()
    s.stop_stub()
    arc = latest_archive()
    if arc:
        shutil.copyfile(arc, os.path.join(OUTDIR, "ngttl-archive.jsonl"))
    if os.path.exists(VIEWER_DB):
        shutil.copyfile(VIEWER_DB, os.path.join(OUTDIR, "ngttl-viewers.db"))
    teardown(s)

    # 台帳の検証（復元前の写しに対して）
    copy_db = os.path.join(OUTDIR, "ngttl-viewers.db")
    if os.path.exists(copy_db):
        conn = sqlite3.connect(copy_db, timeout=20)
        conn.row_factory = sqlite3.Row
        try:
            cols = [r[1] for r in conn.execute(
                "PRAGMA table_info(viewer_profiles)")]
            s.note(f"ngttl: viewer_profiles cols={cols}")
            rows = conn.execute(
                "SELECT * FROM viewer_profiles").fetchall()
            by_name = {}
            for r in rows:
                d = dict(r)
                name = d.get("display_name") or d.get("name") or ""
                by_name[name] = d
            for author, want in (("検証ハナコ", 10), ("検証ジロウ", 10)):
                d = by_name.get(author)
                pts = None
                if d:
                    for key in ("total_points", "points"):
                        if key in d:
                            pts = d[key]
                s.check(f"ngttl: NG author points == visit only ({author})",
                        pts == want, f"points={pts}")
            d = by_name.get("検証タロウ")
            pts = None
            if d:
                for key in ("total_points", "points"):
                    if key in d:
                        pts = d[key]
            s.check("ngttl: normal author earned comment points (タロウ)",
                    pts is not None and pts > 10, f"points={pts}")
        finally:
            conn.close()


# ═══════════ メイン ═══════════

def main() -> int:
    ap = argparse.ArgumentParser(description="第5段 未発動パス検証スイート")
    ap.add_argument("--case", required=True,
                    choices=["tenure", "compact", "ngttl", "all"])
    args = ap.parse_args()
    cases = (["tenure", "compact", "ngttl"] if args.case == "all"
             else [args.case])
    if os.path.exists(LOCK):
        print("LOCKED: another smoke/engine is running")
        return 2
    os.makedirs(OUTDIR, exist_ok=True)
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))

    # プリフライト: パッチアンカーの検証（config へ触れる前に落とす）
    from fault_suite import TRIGGER_PATCH
    anchor_sets = {
        "tenure": BASE_PATCHES + MIND_OFF + LOOP_OFF + TENURE_PATCHES,
        "compact": BASE_PATCHES + MIND_OFF + LOOP_OFF + [TRIGGER_PATCH],
        "ngttl": BASE_PATCHES + MIND_OFF + LOOP_OFF + NGTTL_PATCHES,
    }
    bad = []
    for c in cases:
        bad += [f"[{c}] {b}" for b in preflight_anchors(anchor_sets[c])]
    if bad:
        print("ANCHOR MISMATCH:\n" + "\n".join(bad))
        os.remove(LOCK)
        return 3

    wd_before = watchdog_pids()
    print(f"INFO watchdog pids before: {wd_before}", flush=True)
    watchdog_end()
    print(f"INFO watchdog pids after end: {watchdog_pids()}", flush=True)

    runners = {"tenure": case_tenure, "compact": case_compact,
               "ngttl": case_ngttl}
    failed_cases = []
    try:
        restore_frozen()
        boot = S5Suite("boot")
        frozen_purity(boot, "start")
        boot.write_result()
        if any(not ok for _n, ok, _d in boot.results):
            print("FROZEN PURITY FAILED AT START - aborting")
            return 4
        for c in cases:
            s = S5Suite(c)
            try:
                runners[c](s)
            except Exception as e:
                s.check("case completed without exception", False, repr(e))
                try:
                    teardown(s)
                except Exception as e2:
                    print(f"TEARDOWN ERROR [{c}]: {e2!r}", flush=True)
            s.write_result()
            if any(not ok for _n, ok, _d in s.results):
                failed_cases.append(c)
    finally:
        try:
            restore_frozen()
            tail = S5Suite("final")
            frozen_purity(tail, "final")
            tail.write_result()
            if any(not ok for _n, ok, _d in tail.results):
                failed_cases.append("final-purity")
        except Exception as e:
            print(f"FINAL PURITY ERROR: {e!r}", flush=True)
            failed_cases.append("final-purity")
        watchdog_run()
        print(f"INFO watchdog pids after run: {watchdog_pids()}",
              flush=True)
        if os.path.exists(LOCK):
            os.remove(LOCK)
        print("INFO lock removed", flush=True)
    print("SUITE RESULT: " + ("ALL PASS" if not failed_cases
                              else f"FAILED: {failed_cases}"), flush=True)
    return 0 if not failed_cases else 1


if __name__ == "__main__":
    sys.exit(main())
