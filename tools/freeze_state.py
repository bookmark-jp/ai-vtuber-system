# mention2: frozen state snapshot (PC-side, run via py -3.10).
# Copies the 4 state files + records row counts for later contamination checks.
import hashlib, json, os, shutil, sqlite3, sys

ROOT = r""
OUT = r"<YOUR_PATH>\mention2-smoke\frozen"
STATE_FILES = [
    os.path.join(ROOT, "data", "planner_state.json"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters", "Character1", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "characters", "Character2", "memories.db"),
    os.path.join(ROOT, "backend", "llm", "prompts", "viewer_profiles.db"),
]

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def db_counts(path):
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        rows = {}
        for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            try:
                rows[name] = con.execute(f"SELECT COUNT(*) FROM \"{name}\"").fetchone()[0]
            except Exception:
                pass
        con.close()
        return rows
    except Exception as e:
        return {"error": str(e)}

def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    for i, path in enumerate(STATE_FILES):
        name = f"state{i}"
        if not os.path.exists(path):
            print("MISSING", path); continue
        shutil.copyfile(path, os.path.join(OUT, name))
        entry = {"file": name, "path": path, "md5": md5(path)}
        if path.endswith(".db"):
            entry["counts"] = db_counts(path)
        manifest.append(entry)
        print("frozen", name, path, entry["md5"][:12])
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("FROZEN OK", OUT)

if __name__ == "__main__":
    main()
