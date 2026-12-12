#!/usr/bin/env python3
"""loopfix 再較正 (2026-11-24) 故障注入スイート v3 (低速スタブ)。

tools/fault_suite.py の Suite 機構を再利用し、反復ループの段階
エスカレーション（再較正後: 時間軸 AND 必須）を実エンジン＋スタブ
LLM で検証する。

v2 の設計変更（初回実行の失敗分析に基づく）:
- スタブの同一文は文分割＋挨拶テンプレート除去で「今日も元気に
  いくよ！」が反復単位になるため、ベースライン判定はこの文で行う。
- MockSource 既定シナリオのコメント応答（Gemini 実経路）と
  フォールバック定型文（両キャラ各8本）は新規発話として時計を
  リセットする。これらが枯渇するまで途絶は形成されないため、
  L2 の待ち時間を 2100秒まで広げ、途中経過を stats で記録する。
- mind（自律思考）の自発発話も時計をリセットし得るため、検出系
  ケースでは config パッチで mind.enabled=false を加える。

ケース:
  loopdetect : L2/L3 の発火ログと発火時の no_novel_sec /
               blocks_since_novel を確認する。
  looprecover: L2 発火直後にスタブ既定文を正常文へ切り替え、
               無音 (L2 時点の途絶 + 切替後の再開遅延) が
               180秒以内であること。
  loopnormal : 多様な文で約8分回し、誤発動 0件 (v1 で合格済み)。
  loopdetectfast: 高速スタブ版の検出。ブロックがバーストで届き
               BSN が評価間隔内に跳ぶ条件で、F-1 是正後の順序保証
               （最初の発火が L2 で、その後に L3 が続く）を固定する。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fault_suite import (BASE, BASE_PATCHES, LOCK, OUTDIR, ROOT,  # noqa: E402
                         STATE_FILES, Suite, http_json, line_ts, md5)

LOOP_UNIT = "元気にいくよ"
RECOVERY_TEXT = ("[emo:neutral][mot:nod]さっきの繰り返しは置いといて、"
                 "今日のお天気の話をしよう。雲の流れが速い日だね。")
RECOVERY_KEY = "雲の流れが速い日だね"
MIND_OFF = [("mind:\n  enabled: true", "mind:\n  enabled: false", 1)]


def find_fire(text: str, level: int):
    """'loop escalation L<n> fired' の最初の行の (秒, 行) を返す"""
    needle = f"loop escalation L{level} fired"
    for ln in text.splitlines():
        if needle in ln:
            return line_ts(ln), ln
    return None


def find_spoke_ts(text: str, body: str, start: int = 0):
    """body と "Spoke" を同じ行に含む最初の行の ts (秒) を返す"""
    pos = start
    while True:
        idx = text.find(body, pos)
        if idx < 0:
            return None
        line_start = text.rfind("\n", 0, idx) + 1
        line_end = text.find("\n", idx)
        line = text[line_start:line_end if line_end >= 0 else len(text)]
        if "Spoke" in line:
            return line_ts(line)
        pos = idx + len(body)


def fire_fields(line: str) -> dict:
    out = {}
    for key in ("no_novel_sec", "blocks_since_novel", "blocks_in_window"):
        m = re.search(key + r"=([\d.]+)", line)
        if m:
            out[key] = float(m.group(1))
    return out


def find_any_fire(text: str):
    """最初に現れた発火行の (level, 秒, 行) を返す (L2/L3/L4)"""
    best = None
    for lv in (2, 3, 4):
        hit = find_fire(text, lv)
        if hit is not None and (best is None or hit[0] < best[1]):
            best = (lv, hit[0], hit[1])
    return best


def wait_any_fire(s: Suite, timeout: float):
    """いずれかの段の発火を待つ (途中経過を約300秒ごとに記録)"""
    t0 = time.time()
    last_note = 0.0
    while time.time() - t0 < timeout:
        hit = find_any_fire(s.log_text())
        if hit is not None:
            return hit
        if time.time() - last_note >= 300:
            last_note = time.time()
            s.note(f"waiting any fire: elapsed={time.time() - t0:.0f}s")
        time.sleep(10)
    return find_any_fire(s.log_text())


def loop_stats(s: Suite) -> dict:
    try:
        status = http_json(BASE, "GET", "/api/status", timeout=5)
    except Exception as e:
        s.note(f"status fetch failed: {e!r}")
        return {}

    def dig(obj):
        if isinstance(obj, dict):
            if "loop_escalation" in obj and isinstance(
                    obj["loop_escalation"], dict):
                return obj["loop_escalation"]
            for v in obj.values():
                r = dig(v)
                if r is not None:
                    return r
        return None

    return dig(status) or {}


def wait_fire(s: Suite, level: int, timeout: float):
    """発火を待ちつつ、約300秒ごとに tracker stats を記録する"""
    t0 = time.time()
    last_note = 0.0
    while time.time() - t0 < timeout:
        hit = find_fire(s.log_text(), level)
        if hit is not None:
            return hit
        if time.time() - last_note >= 300:
            last_note = time.time()
            st = loop_stats(s)
            s.note(f"waiting L{level}: elapsed={time.time() - t0:.0f}s "
                   f"stats={json.dumps(st, ensure_ascii=False)}")
        time.sleep(10)
    return find_fire(s.log_text(), level)


def start_loop_run(s: Suite, scenario: str) -> None:
    s.patch_config(BASE_PATCHES + MIND_OFF)
    s.check("stub up", s.start_stub(scenario))
    s.check("engine up", s.start_engine(s.case))
    s.api_start()
    base = s.wait_until(
        lambda: find_spoke_ts(s.log_text(), LOOP_UNIT), timeout=600)
    s.note(f"loop unit first broadcast ts: {base}")
    s.check("loop unit broadcast at least once", base is not None)


def case_detect(s: Suite) -> None:
    start_loop_run(s, "tools/stub_scenarios/loop_repeat_slow.json")
    first = wait_any_fire(s, timeout=1500)
    s.check("escalation intervened (any level)", first is not None,
            f"level={first[0]} at={first[1]} "
            f"fields={fire_fields(first[2])}" if first else "")
    if first:
        s.note(f"first fire line: {first[2].strip()[:200]}")
        s.check("first fire is L2 (no level skip, F-1)", first[0] == 2,
                f"first=L{first[0]}")
        if first[0] == 2:
            l3 = wait_fire(s, 3, timeout=900)
            s.note(f"L3 after L2: "
                   f"{'fired at ' + str(l3[0]) + ' ' + str(fire_fields(l3[1])) if l3 else 'not fired'}")
            s.check("L3 fired after L2", l3 is not None)
        else:
            s.note(f"L2 was skipped (first intervention is L{first[0]})")
    s.check("no traceback in engine log", "Traceback" not in s.log_text())


def case_detect_fast(s: Suite) -> None:
    # F-1 是正の検証: 高速スタブでは応答が即時に返り、ブロックが
    # バーストで届いて BSN が評価間隔（約10秒）内に 9->12 へ跳ぶ。
    # 是正前は L2 を飛ばして L3 経路B が先に発火した（§9.7）。
    start_loop_run(s, "tools/stub_scenarios/loop_repeat.json")
    first = wait_any_fire(s, timeout=2100)
    s.check("escalation intervened (any level)", first is not None,
            f"level={first[0]} at={first[1]} "
            f"fields={fire_fields(first[2])}" if first else "")
    if first:
        s.note(f"first fire line: {first[2].strip()[:200]}")
        s.check("first fire is L2 (no level skip, F-1)", first[0] == 2,
                f"first=L{first[0]}")
        if first[0] == 2:
            l3 = wait_fire(s, 3, timeout=900)
            s.note(f"L3 after L2: "
                   f"{'fired at ' + str(l3[0]) + ' ' + str(fire_fields(l3[1])) if l3 else 'not fired'}")
            s.check("L3 fired after L2", l3 is not None)
    s.check("no traceback in engine log", "Traceback" not in s.log_text())


def case_recover(s: Suite) -> None:
    start_loop_run(s, "tools/stub_scenarios/loop_repeat_slow.json")
    first = wait_any_fire(s, timeout=1500)
    s.check("escalation intervened (any level)", first is not None,
            f"level={first[0]} at={first[1]} "
            f"fields={fire_fields(first[2])}" if first else "")
    if not first:
        return
    level, fire_ts, fire_line = first
    fields = fire_fields(fire_line)
    s.note(f"trigger: L{level} line: {fire_line.strip()[:200]}")
    mark = len(s.log_text())
    s.stub_control({"default": {"text": RECOVERY_TEXT, "eval_count": 48}})
    s.note("stub default switched to recovery text at first fire")
    ts_res = s.wait_until(
        lambda: find_spoke_ts(s.log_text(), RECOVERY_KEY, mark),
        timeout=300)
    s.check("speech resumed after switch", ts_res is not None,
            f"at={ts_res}" if ts_res is not None else "")
    if ts_res is not None and fire_ts is not None:
        silence = fields.get("no_novel_sec", 0.0) + (ts_res - fire_ts)
        s.note(f"silence = no_novel_at_fire({fields.get('no_novel_sec')}) "
               f"+ resume delay({ts_res - fire_ts:.0f}s) = {silence:.0f}s")
        s.check("silence <= 180s", silence <= 180, f"silence={silence:.0f}s")
    s.check("no traceback in engine log", "Traceback" not in s.log_text())


def case_normal(s: Suite) -> None:
    s.patch_config(BASE_PATCHES)
    s.check("stub up", s.start_stub("tools/stub_scenarios/loop_normal.json"))
    s.check("engine up", s.start_engine(s.case))
    s.api_start()
    t_start = time.time()
    flow = s.wait_until(
        lambda: (lambda t: t if t.count("Spoke") >= 6 else None)(
            s.log_text()),
        timeout=420)
    s.check("speeches flowing (>=6)", flow is not None,
            f"spoke={s.log_text().count('Spoke')}")
    while time.time() - t_start < 480:
        time.sleep(10)
    text = s.log_text()
    fires = {lv: text.count(f"loop escalation L{lv} fired")
             for lv in (2, 3, 4)}
    s.note(f"fires in log: {fires}, spoke={text.count('Spoke')}")
    s.check("no L2/L3/L4 false fires in normal run",
            all(v == 0 for v in fires.values()), f"fires={fires}")
    st = loop_stats(s)
    s.note(f"loop_escalation stats: {json.dumps(st, ensure_ascii=False)}")
    s.check("no traceback in engine log", "Traceback" not in text)


def purity_restore(s: Suite) -> None:
    """cleanup 後の純度確認: DB の -wal/-shm を除去してバックアップを
    再コピーし、全テーブルの行数がバックアップと一致することを確認"""
    manifest_path = os.path.join(s.backup_dir, "manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except OSError as e:
        s.check("state purity (manifest readable)", False, repr(e))
        return

    def table_counts(path: str) -> dict:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            return {t: con.execute(
                f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                for t in tables}
        finally:
            con.close()

    for item in manifest:
        live = item["path"]
        bak = os.path.join(s.backup_dir, item["file"])
        if live.endswith(".db"):
            for suffix in ("-wal", "-shm"):
                p = live + suffix
                if os.path.exists(p):
                    os.remove(p)
            shutil.copyfile(bak, live)
            try:
                cb, cl = table_counts(bak), table_counts(live)
                s.check(f"state purity {os.path.basename(live)}",
                        cb == cl, f"tables={len(cb)}")
            except Exception as e:
                s.check(f"state purity {os.path.basename(live)}",
                        False, repr(e))
        else:
            s.check(f"state purity {os.path.basename(live)}",
                    md5(live) == md5(bak))


def main() -> int:
    ap = argparse.ArgumentParser(description="loopfix recal fault suite v2")
    ap.add_argument("--case",
                    choices=["loopdetect", "loopdetectfast", "looprecover",
                     "loopnormal"],
                    required=True)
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
        {"loopdetect": case_detect,
         "loopdetectfast": case_detect_fast,
         "looprecover": case_recover,
         "loopnormal": case_normal}[args.case](s)
    except Exception as e:
        s.check("suite completed without exception", False, repr(e))
    finally:
        try:
            s.cleanup()
        except Exception as e:
            print("CLEANUP ERROR: " + repr(e), flush=True)
        try:
            purity_restore(s)
        except Exception as e:
            print("PURITY ERROR: " + repr(e), flush=True)
        s.write_result()
        try:
            os.remove(LOCK)
        except OSError:
            pass
    failed = [n for n, ok, _ in s.results if not ok]
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
