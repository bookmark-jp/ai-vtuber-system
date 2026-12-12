r"""故障注入スイート（改修ロードマップ第3段、2026-11-23）

自然発生を待っていた未検証パスを、スタブLLM（tools/stub_llm.py）で
狙って発火させて検証する。ケースは3つ:

  a: 中途ストール型の即フォールバック
     スタブに「文が完成する前に止まる」ストリームを注入し、60秒の
     読み取りタイムアウト -> 同一バックエンド再試行なしの即時
     フェイルオーバー -> フォールバック先での発話再開（無音の上限）
     -> プローブ連続成功でのフェイルバック、までを確認する。
  b: エピソード圧縮の配信中発動
     b1: cap を 5 に縮小 + シード12件 / b2: 本番 cap 40 + シード42件
     の2相で、記憶整理に相乗りする圧縮が配信中に発動し、古い記憶を
     壊さず要約1件へ置換されることを確認する。
  c: 部分放送時の計数（テーマ設定あり、smallfix の実地版）
     テーマを設定し、「1文目=テーマ語、2文目=直前発話の verbatim」
     の応答で分割配信ブロック（部分放送 -> ブロック）を起こし、
     言及計数とアーカイブに部分放送分が残ることを確認する。

使い方: py -3.10 tools/fault_suite.py --case a|b|c
- スモークロック（<YOUR_PATH>\aivt-smoke.lock）で直列化する
- config.yaml は一時変更後にバックアップから復元し MD5 で照合する
- planner_state.json と両キャラの memories.db、viewer_profiles.db も
  退避・復元する（スモークの副作用を本番状態に残さない）
- 待機発話を確実にストリーミング経路へ通すため、検証中だけ
  prefetch_idle を無効化する（検証対象の分岐は共有経路にある）
- 結果は <YOUR_PATH>\fault-suite\<case>-result.json に書く
"""
from __future__ import annotations

import argparse
import hashlib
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

BASE = "http://127.0.0.1:9000"
ROOT = r""
LOCK = r"<YOUR_PATH>\aivt-smoke.lock"
CONFIG = os.path.join(ROOT, "config.yaml")
OUTDIR = r"<YOUR_PATH>\fault-suite"
STUB_PORT = 11499
STUB_BASE = f"http://127.0.0.1:{STUB_PORT}"
CHAR_MODEL = {"Character1": "Character1-persona-q4-v3tag",
              "Character2": "Character2-persona-q4-v3tag"}
CHARACTER1_DB = os.path.join(
    ROOT, "backend", "llm", "prompts", "characters", "Character1", "memories.db")
STATE_FILES = [
    os.path.join(ROOT, "data", "planner_state.json"),
    CHARACTER1_DB,
    os.path.join(ROOT, "backend", "llm", "prompts", "characters",
                 "Character2", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "viewer_profiles.db"),
]
BASE_PATCHES = [
    ("http://localhost:11434", STUB_BASE, 1),
    ("http://localhost:1234/v1", STUB_BASE + "/v1", 1),
    ("prefetch_idle: true", "prefetch_idle: false", 1),
]


def md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def http_json(base: str, method: str, path: str, body=None, timeout=15):
    req = urllib.request.Request(base + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def line_ts(line: str) -> float | None:
    """エンジンログ行頭の HH:MM:SS を秒（当日通算）に変換する"""
    m = re.match(r"^(\d{2}):(\d{2}):(\d{2}) ", line)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def stub_ts(entry: dict) -> float | None:
    m = re.match(r"^(\d{2}):(\d{2}):(\d{2})$", str(entry.get("ts") or ""))
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


class Suite:
    def __init__(self, case: str):
        self.case = case
        self.results: list[tuple[str, bool, str]] = []
        self.notes: list[str] = []
        self.engine: subprocess.Popen | None = None
        self.stub: subprocess.Popen | None = None
        self.engine_log = os.path.join(OUTDIR, f"{case}-engine.log")
        self.stub_reqlog = os.path.join(OUTDIR, f"{case}-stub-requests.jsonl")
        self.backup_dir = os.path.join(OUTDIR, f"backup-{case}")
        self.cfg_md5_before = ""
        self.rotator_stop: threading.Event | None = None

    # ── 記録 ──────────────────────────────────────────────
    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name
              + (f" :: {detail}" if detail else ""), flush=True)

    def note(self, msg: str) -> None:
        self.notes.append(msg)
        print("INFO " + msg, flush=True)

    # ── 退避・復元 ────────────────────────────────────────
    def backup_all(self) -> None:
        os.makedirs(self.backup_dir, exist_ok=True)
        self.cfg_md5_before = md5(CONFIG)
        shutil.copyfile(CONFIG, os.path.join(self.backup_dir, "config.yaml"))
        manifest = []
        for i, path in enumerate(STATE_FILES):
            if os.path.exists(path):
                dst = os.path.join(self.backup_dir, f"state{i}")
                shutil.copyfile(path, dst)
                manifest.append({"path": path, "file": f"state{i}"})
        with open(os.path.join(self.backup_dir, "manifest.json"),
                  "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)

    def restore_config(self) -> None:
        shutil.copyfile(os.path.join(self.backup_dir, "config.yaml"), CONFIG)

    def restore_state_files(self) -> None:
        with open(os.path.join(self.backup_dir, "manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        for item in manifest:
            shutil.copyfile(os.path.join(self.backup_dir, item["file"]),
                            item["path"])
            if item["path"].endswith(".db"):
                # SQLite の -wal／-shm が残っていると、復元した .db を
                # 次に開いたときスモーク中の書き込みが WAL から再生され、
                # 復元したはずの行が蘇ってしまう。本体だけ戻して
                # サイドカーを消すのが正しい復元手順（2026-11-23、
                # faultsuite 初回実施の申し送りで組み込み）
                for suffix in ("-wal", "-shm"):
                    sidecar = item["path"] + suffix
                    if os.path.exists(sidecar):
                        os.remove(sidecar)

    # ── config 一時変更 ───────────────────────────────────
    def patch_config(self, patches) -> None:
        with open(CONFIG, encoding="utf-8") as f:
            text = f.read()
        for old, new, count in patches:
            assert text.count(old) == count, \
                f"config patch target {old!r}: count={text.count(old)} (expected {count})"
            text = text.replace(old, new)
        with open(CONFIG, "w", encoding="utf-8") as f:
            f.write(text)

    # ── スタブ ────────────────────────────────────────────
    def start_stub(self, scenario_rel: str) -> bool:
        if os.path.exists(self.stub_reqlog):
            os.remove(self.stub_reqlog)
        logf = open(os.path.join(OUTDIR, f"{self.case}-stub.log"), "wb")
        self.stub = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8", "tools/stub_llm.py",
             "--port", str(STUB_PORT), "--scenario", scenario_rel,
             "--request-log", self.stub_reqlog],
            cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(30):
            time.sleep(1)
            try:
                with urllib.request.urlopen(STUB_BASE + "/__ping",
                                            timeout=3) as r:
                    if json.loads(r.read().decode("utf-8")).get("stub"):
                        return True
            except Exception:
                continue
        return False

    def stop_stub(self) -> None:
        if self.stub is not None and self.stub.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.stub.pid)], capture_output=True)
            time.sleep(2)
        self.stub = None
        # py ランチャ経由だと子 python がツリー外に残ることがある
        # (ケースB 実測)。リスナー PID を直接落として ping で確認する
        for _ in range(5):
            pid = _listener_pid(STUB_PORT)
            if pid is None:
                return
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                           capture_output=True)
            time.sleep(2)


    def stub_control(self, payload: dict) -> None:
        http_json(STUB_BASE, "POST", "/__control", payload, timeout=10)

    def stub_requests(self) -> list[dict]:
        try:
            with open(self.stub_reqlog, encoding="utf-8") as f:
                return [json.loads(ln) for ln in f if ln.strip()]
        except OSError:
            return []

    # ── エンジン ──────────────────────────────────────────
    def start_engine(self, tag: str) -> bool:
        self.engine_log = os.path.join(OUTDIR, f"{self.case}-{tag}-engine.log")
        logf = open(self.engine_log, "wb")
        self.engine = subprocess.Popen(
            ["py", "-3.10", "-X", "utf8", "run.py"], cwd=ROOT,
            stdout=logf, stderr=subprocess.STDOUT)
        for _ in range(150):
            time.sleep(2)
            try:
                http_json(BASE, "GET", "/api/status", timeout=3)
                return True
            except Exception:
                if self.engine.poll() is not None:
                    return False
        return False

    def api_start(self) -> None:
        http_json(BASE, "POST", "/api/start", {"video_id": "mock"},
                  timeout=300)

    def stop_engine(self) -> None:
        if self.engine is None:
            return
        try:
            http_json(BASE, "POST", "/api/stop", {}, timeout=60)
        except Exception:
            pass
        time.sleep(3)
        if self.engine.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID",
                            str(self.engine.pid)], capture_output=True)
            time.sleep(3)
        self.engine = None

    def log_text(self) -> str:
        try:
            with open(self.engine_log, encoding="utf-8",
                      errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def wait_until(self, fn, timeout: float, interval: float = 4.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            value = fn()
            if value:
                return value
            time.sleep(interval)
        return None

    def knowledge_theme(self) -> dict:
        try:
            data = http_json(BASE, "GET", "/api/knowledge", timeout=10)
            return (data.get("planner") or {}).get("stream_theme") or {}
        except Exception:
            return {}

    # ── 後片付け（全ケース共通） ──────────────────────────
    def cleanup(self) -> None:
        if self.rotator_stop is not None:
            self.rotator_stop.set()
        self.stop_engine()
        self.stop_stub()
        self.restore_config()
        self.restore_state_files()
        self.check("config restored (md5)",
                   md5(CONFIG) == self.cfg_md5_before)
        port_free = True
        try:
            http_json(BASE, "GET", "/api/status", timeout=3)
            port_free = False
        except Exception:
            pass
        self.check("port 9000 free", port_free)
        stub_free = True
        try:
            with urllib.request.urlopen(STUB_BASE + "/__ping", timeout=3):
                stub_free = False
        except Exception:
            pass
        self.check("stub port free", stub_free)
        if os.path.exists(LOCK):
            os.remove(LOCK)
        self.check("lock removed", not os.path.exists(LOCK))

    def write_result(self) -> None:
        failed = [n for n, ok, _ in self.results if not ok]
        payload = {
            "case": self.case,
            "all_pass": not failed,
            "checks": [{"name": n, "ok": ok, "detail": d}
                       for n, ok, d in self.results],
            "notes": self.notes,
        }
        path = os.path.join(OUTDIR, f"{self.case}-result.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("SUITE RESULT: "
              + ("ALL PASS" if not failed else f"FAILED: {failed}"),
              flush=True)




def _listener_pid(port: int):
    """netstat -ano から LISTENING な PID を引く (見つからなければ None)"""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"],
                             capture_output=True, timeout=30).stdout             .decode("cp932", errors="replace")
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3].upper() == "LISTENING" \
                and parts[1].endswith(f":{port}"):
            try:
                return int(parts[4])
            except ValueError:
                return None
    return None


# ═══════════ ケースA: 中途ストール型の即フォールバック ═══════════

STALL_BEHAVIOR = {
    # 3チャンク (=30字: タグ22字 + 本文8字) で止まる。本文の断片が
    # パーサのバッファに残った状態でストールする (BF ラン型)
    "text": "[emo:neutral][mot:nod]この応答は途中で止まってしまいます、まだ話の途中です",
    "chunk_chars": 10,
    "stall_after_chunks": 3,
    "stall_sec": 75,
    "after_stall": "complete",
    "eval_count": 48,
}
STALL_HEADER_BEHAVIOR = {
    # 2チャンク (=22字: タグのみ) で止まる。本文が1字も届かないため
    # パーサのバッファは空で、1文も生まれない側の分岐を踏む
    "text": STALL_BEHAVIOR["text"],
    "chunk_chars": 11,
    "stall_after_chunks": 2,
    "stall_sec": 75,
    "after_stall": "complete",
    "eval_count": 48,
}


def _find_line(lines, needle, start=0):
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    return None


def case_a(s: Suite) -> None:
    s.patch_config(BASE_PATCHES)
    s.check("stub up", s.start_stub("tools/stub_scenarios/fault_stall.json"))
    s.check("engine up", s.start_engine("a"))
    s.api_start()

    base = s.wait_until(
        lambda: (lambda t: t if t.count("Spoke") >= 3 else None)(
            s.log_text()),
        timeout=300)
    s.check("baseline speeches flowing", base is not None,
            f"spoke={s.log_text().count('Spoke')}")

    # ── A1: 断片がバッファに残る型 (BF ラン型) ──
    run_stall_phase(s, "a1", STALL_BEHAVIOR, expect_immediate=False)
    # ── A2: 本文が届かない型 (即時フォールバック分岐) ──
    run_stall_phase(s, "a2", STALL_HEADER_BEHAVIOR, expect_immediate=True)

    text = s.log_text()
    s.check("no traceback in engine log", "Traceback" not in text)
    s.check("exactly 2 stream errors (one per injection)",
            text.count("Ollama stream error") == 2,
            f"stream_errors={text.count('Ollama stream error')}")


def run_stall_phase(s: Suite, tag: str, behavior: dict,
                    expect_immediate: bool) -> None:
    """ストール注入1回分: 注入 -> タイムアウト -> フェイルオーバー ->
    退避先での発話 -> フェイルバック、までを新鮮なログで追う"""
    log_mark = len(s.log_text())

    def fresh_lines():
        return s.log_text()[log_mark:].splitlines()

    # ── 注入（非ストリーム生成に消費されたら再注入する） ──
    err_idx = None
    for attempt in range(4):
        n_req = len(s.stub_requests())
        s.stub_control({"next": behavior})
        s.note(f"{tag}: stall injected (attempt {attempt + 1})")
        t0 = time.time()
        wasted = False
        while time.time() - t0 < 170:
            lines = fresh_lines()
            err_idx = _find_line(lines, "Ollama stream error")
            if err_idx is not None:
                break
            new_reqs = s.stub_requests()[n_req:]
            ovr = [r for r in new_reqs
                   if r.get("behavior_source") == "override"]
            if ovr and not ovr[0].get("stream"):
                wasted = True
                s.note(f"{tag}: override consumed by a non-streaming "
                       "request; re-injecting")
                break
            time.sleep(3)
        if err_idx is not None or not wasted:
            break
    lines = fresh_lines()
    err_idx = _find_line(lines, "Ollama stream error")
    s.check(f"{tag}: stream ReadTimeout surfaced (60s cap)",
            err_idx is not None and "ReadTimeout" in lines[err_idx],
            lines[err_idx].strip()[:120] if err_idx is not None else "")
    if err_idx is None:
        return
    err_ts = line_ts(lines[err_idx])

    body = re.sub(r"\[(emo|mot):[^\]]*\]", "", behavior["text"])

    # ── フェイルオーバーを待つ ──
    def find_failover():
        ls = fresh_lines()
        i = _find_line(ls, "LLM primary unhealthy, switching to fallback")
        return (ls, i) if i is not None else None

    fo = s.wait_until(find_failover, timeout=180)
    s.check(f"{tag}: failover fired", fo is not None)
    if fo is None:
        return
    lines, fo_idx = fo
    m = re.search(r"character=(\S+)", lines[fo_idx])
    affected = m.group(1) if m else ""
    fo_ts = line_ts(lines[fo_idx])
    skip = _find_line(lines, "Streaming timed out; skipping "
                             "non-streaming retry") is not None
    gap = (fo_ts - err_ts) if (fo_ts is not None and err_ts is not None)         else None
    if expect_immediate:
        s.check(f"{tag}: immediate failover branch (skip-retry log)",
                skip)
        s.check(f"{tag}: failover within 30s of the timeout",
                gap is not None and gap <= 30, f"gap={gap}s")
    else:
        s.note(f"{tag}: skip-retry log present={skip}, "
               f"failover gap after timeout={gap}s")

    # ── 発話再開（無音の上限） ──
    # 劣化チェーンの指標は「配信全体の無音」で測る。当該キャラ単独の
    # 再開は、スタブの既定文が全キャラ同一のため反復ブロッカーに
    # 吸収されてノイズになる (実測: 退避先生成が verbatim 反復で
    # ブロックされ続け、テンプレ発話まで 191s かかった回がある)
    def find_resume():
        ls = fresh_lines()
        i = _find_line(ls, "Ollama stream error")
        if i is None:
            return None
        for ln in ls[i + 1:]:
            if "Spoke" not in ln or "speech=" not in ln:
                continue
            spoken = ln.split("speech=", 1)[1].strip()
            if spoken and body.startswith(spoken):
                continue  # ストール断片そのものは「再開」に数えない
            return line_ts(ln)
        return None

    resume_ts = s.wait_until(find_resume, timeout=170)
    if err_ts is not None and resume_ts is not None:
        silence = resume_ts - (err_ts - 60)
        s.check(f"{tag}: stream speech resumed within bound (<=130s)",
                silence <= 130,
                f"silence={silence:.0f}s (stall start -> next normal "
                "speech by any character)")
    else:
        s.check(f"{tag}: stream speech resumed within bound (<=130s)",
                False, f"err_ts={err_ts} resume_ts={resume_ts}")
    # 断片の放送は所見として記録する (相の終わりに新鮮なログで判定)
    for ln in fresh_lines():
        if "Spoke" in ln and "speech=" in ln:
            spoken = ln.split("speech=", 1)[1].strip()
            if spoken and body.startswith(spoken):
                s.note(f"{tag}: partial fragment broadcast: {spoken!r}")
                break
    v1_hits = [r for r in s.stub_requests()
               if r.get("path") == "/v1/chat/completions"]
    s.check(f"{tag}: fallback backend used (stub /v1 hits)",
            len(v1_hits) >= 1, f"v1={len(v1_hits)}")

    # ── フェイルバック ──
    fb = s.wait_until(
        lambda: (lambda t: t if "LLM primary recovered, switching back"
                 in t[log_mark:] else None)(s.log_text()),
        timeout=330)
    text = s.log_text()
    s.check(f"{tag}: failback probe succeeded (x2)",
            "failback probe succeeded" in text[log_mark:]
            and "consecutive=2" in text[log_mark:])
    s.check(f"{tag}: failback to primary", fb is not None)
    if fb is not None and affected in CHAR_MODEL:
        model = CHAR_MODEL[affected]
        n0 = len(s.stub_requests())
        resumed = s.wait_until(
            lambda: (lambda rs: rs if any(
                r.get("path") == "/api/chat" and r.get("model") == model
                for r in rs) else None)(s.stub_requests()[n0:]),
            timeout=150)
        s.check(f"{tag}: primary generation resumed after failback",
                resumed is not None, f"model={model}")


# ═══════════ ケースB: エピソード圧縮の配信中発動 ═══════════

TRIGGER_PATCH = ("consolidation_trigger_turns: 50",
                 "consolidation_trigger_turns: 3", 1)
POOL = [
    "[emo:happy][mot:wave]今日はのんびりした一日になりそうだね。温かいお茶でも飲みたい気分だよ。",
    "[emo:think][mot:nod]そういえば、最近読んだ本の話なんだけど、続きが気になって仕方ないんだ。",
    "[emo:happy][mot:wave]窓の外を見たら、雲ひとつない青空だったよ。お散歩に行きたいなあ。",
    "[emo:surprised][mot:nod]あ、そうだ。冷蔵庫にプリンが残ってたんだった。あとで食べようっと。",
    "[emo:happy][mot:wave]最近のお気に入りの曲、エンドレスで聴いちゃってるんだよね。",
    "[emo:think][mot:nod]明日の予定、どうしようかな。やることリストを作らないとね。",
    "[emo:happy][mot:nod]部屋の模様替えをしたくなってきたな。家具の配置を変えるだけでも新鮮だよね。",
    "[emo:happy][mot:wave]近所の公園の紅葉、そろそろ見頃かもしれないね。",
    "[emo:surprised][mot:wave]そういえば昨日、虹を見たんだ！すごく綺麗だったよ。",
    "[emo:happy][mot:nod]たまには早起きして、朝の散歩をするのもいいかもしれないね。",
]


def db_rows(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, text, source, created_at FROM memories")]
    finally:
        conn.close()


def seed_episodes(db_path: str, count: int, tag: str) -> list[int]:
    out = subprocess.run(
        ["py", "-3.10", "-X", "utf8", "tools/fault_seed_episodes.py",
         "--db", db_path, "--count", str(count), "--tag", tag],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        timeout=120)
    data = json.loads(out.stdout.strip().splitlines()[-1])
    return [int(i) for i in data["inserted_ids"]]


def start_rotator(s: Suite) -> None:
    stop = threading.Event()
    s.rotator_stop = stop

    def run() -> None:
        i = 0
        while not stop.wait(15):
            i += 1
            try:
                s.stub_control({"default": {
                    "text": POOL[i % len(POOL)], "eval_count": 48}})
            except Exception:
                pass

    threading.Thread(target=run, daemon=True).start()


def run_b_phase(s: Suite, tag: str, extra_patches, seed_count: int,
                expect_after: int) -> None:
    s.restore_state_files()
    s.restore_config()
    s.patch_config(BASE_PATCHES + [TRIGGER_PATCH] + extra_patches)
    s.check(f"{tag}: stub up",
            s.start_stub("tools/stub_scenarios/fault_compact.json"))
    s.check(f"{tag}: engine up", s.start_engine(tag))
    old_ids = {r["id"] for r in db_rows(CHARACTER1_DB)}
    seed_ids = seed_episodes(CHARACTER1_DB, seed_count, tag.upper())
    s.note(f"{tag}: seeded {len(seed_ids)} episodes "
           f"(ids {seed_ids[0]}..{seed_ids[-1]})")
    s.api_start()
    start_rotator(s)

    def find_compacted():
        m = re.search(r"stream episodes compacted\s+merged=(\d+)"
                      r"\s+session_after=(\d+)\s+session_before=(\d+)",
                      s.log_text())
        return m.groups() if m else None

    found = s.wait_until(find_compacted, timeout=420)
    if s.rotator_stop is not None:
        s.rotator_stop.set()
        s.rotator_stop = None
    s.check(f"{tag}: compaction fired mid-stream", found is not None)
    if found:
        merged, after, before = (int(x) for x in found)
        s.note(f"{tag}: merged={merged} session {before} -> {after}")
        s.check(f"{tag}: session_after == cap ({expect_after})",
                after == expect_after, f"session_after={after}")
        s.check(f"{tag}: merged >= 1", merged >= 1, f"merged={merged}")
    s.check(f"{tag}: no traceback in engine log",
            "Traceback" not in s.log_text())
    s.stop_engine()

    rows = db_rows(CHARACTER1_DB)
    cur_ids = {r["id"] for r in rows}
    missing_old = old_ids - cur_ids
    s.check(f"{tag}: pre-existing episodes intact", not missing_old,
            f"missing={len(missing_old)}")
    digest_rows = [r for r in rows if r["source"] == "stream_digest"
                   and r["id"] not in old_ids]
    s.check(f"{tag}: summary entry added (stream_digest)",
            len(digest_rows) >= 1
            and digest_rows[0]["text"].startswith("（配信中のまとめ）"),
            f"digest_entries={len(digest_rows)}")
    deleted_seeds = [i for i in seed_ids if i not in cur_ids]
    s.note(f"{tag}: seeds deleted={len(deleted_seeds)} "
           f"survived={len(seed_ids) - len(deleted_seeds)}")
    if tag == "b1":
        s.check("b1: deleted seeds are the oldest prefix",
                deleted_seeds == seed_ids[:len(deleted_seeds)],
                f"deleted={deleted_seeds[:5]}...")


def case_b(s: Suite) -> None:
    run_b_phase(s, "b1",
                [("stream_episode_cap: 40", "stream_episode_cap: 5", 1),
                 ("stream_episode_keep_recent: 15",
                  "stream_episode_keep_recent: 2", 1),
                 ("stream_episode_protect_sec: 600.0",
                  "stream_episode_protect_sec: 0.0", 1)],
                seed_count=12, expect_after=5)
    run_b_phase(s, "b2", [], seed_count=42, expect_after=40)


# ═══════════ ケースC: 部分放送時の計数（テーマ設定あり） ═══════════

A_TEXT = "今日はいい天気でお散歩日和だよ。"
B1_TEXT = "ブラックフライデーのセール情報がたっぷり見つかったよ！"
B_BEHAVIOR = {"text": "[emo:happy][mot:wave]" + B1_TEXT + A_TEXT,
              "eval_count": 48}


def case_c(s: Suite) -> None:
    s.patch_config(BASE_PATCHES + [
        ("stream_theme: ''", "stream_theme: 'ブラックフライデー'", 2)])
    s.check("stub up", s.start_stub("tools/stub_scenarios/fault_verbatim.json"))
    s.check("engine up", s.start_engine("c"))
    s.api_start()

    p1 = s.wait_until(
        lambda: (lambda t: t if any(
            "Spoke" in ln and A_TEXT in ln for ln in t.splitlines())
            else None)(s.log_text()),
        timeout=300)
    s.check("phase1: seed speech A broadcast", p1 is not None)

    phase2_at = time.time()
    s.stub_control({"default": B_BEHAVIOR})
    base_len = len(s.log_text())
    snap0 = s.knowledge_theme()
    speeches0 = int(snap0.get("speeches") or 0)
    s.note(f"phase2 start: stream_theme speeches={speeches0}")

    def find_sequence():
        tail = s.log_text()[base_len:]
        i1 = tail.find("Streaming speech blocked (repeat, split delivery)")
        if i1 < 0:
            return None
        i2 = tail.find("Spoke (streaming)", i1)
        if i2 < 0 or B1_TEXT not in tail[i2:i2 + 500]:
            return None
        i3 = tail.find("stream theme mentioned", i2)
        if i3 < 0:
            return None
        return tail, i1, i2, i3

    seq = s.wait_until(find_sequence, timeout=360)
    s.check("phase2: split-delivery block fired", seq is not None)
    if seq:
        tail, i1, i2, i3 = seq
        s.check("phase2: partial speech logged after block",
                B1_TEXT in tail[i2:i2 + 500])
        m = re.search(r"mentions=(\d+)", tail[i3:i3 + 300])
        s.check("phase2: mention counted after partial speech",
                bool(m) and int(m.group(1)) >= 1,
                f"mentions={m.group(1) if m else '?'}")
        spoke_lines = tail[:i3].count("Spoke")
        snap1 = s.knowledge_theme()
        delta = int(snap1.get("speeches") or 0) - speeches0
        s.check("phase2: speeches counter covers broadcasts incl. partial",
                delta >= spoke_lines,
                f"delta={delta} spoke_lines={spoke_lines}")
    s.check("no traceback in engine log",
            "Traceback" not in s.log_text())
    s.stop_engine()

    # アーカイブに部分放送（B1 のみ）が1件の発話として残ること
    streams_dir = os.path.join(ROOT, "data", "streams")
    archived = False
    try:
        for name in os.listdir(streams_dir):
            if not name.endswith(".jsonl"):
                continue
            path = os.path.join(streams_dir, name)
            if os.path.getmtime(path) < phase2_at - 60:
                continue
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    try:
                        rec = json.loads(ln)
                    except ValueError:
                        continue
                    if rec.get("type") == "speech" \
                            and rec.get("text") == B1_TEXT:
                        archived = True
    except OSError:
        pass
    s.check("archive holds the partial speech as its own record", archived)


# ═══════════ エントリポイント ═══════════

def main() -> int:
    ap = argparse.ArgumentParser(description="故障注入スイート")
    ap.add_argument("--case", choices=["a", "b", "c"], required=True)
    args = ap.parse_args()
    if os.path.exists(LOCK):
        print("LOCKED: another smoke/engine is running")
        return 2
    os.makedirs(OUTDIR, exist_ok=True)
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))
    s = Suite(args.case)
    try:
        s.backup_all()
        {"a": case_a, "b": case_b, "c": case_c}[args.case](s)
    except Exception as e:
        s.check("suite completed without exception", False, repr(e))
    finally:
        try:
            s.cleanup()
        except Exception as e:
            print("CLEANUP ERROR: " + repr(e), flush=True)
        s.write_result()
    failed = [n for n, ok, _ in s.results if not ok]
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
