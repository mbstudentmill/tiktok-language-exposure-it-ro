"""
TikTok Terms deletion (T-13, D-030, D-043): remove pilot videos that are no longer available,
in EVERY copy under restricted_data/, while keeping a compliance record.

RUN BY THE STUDENT ONLY, in their own terminal, inside Docker with no network access.
Default is a DRY RUN (nothing changed). Add --apply to delete.

Which videos: the pilot videos not seen in a later collection run AND not returned when looked up by ID
in the probe run named in PROBE_REPORT. The script recomputes that set and STOPS if any window count
differs from the probe report. Videos in windows the probe did not test are kept.

What is kept (compliance record):
  open zone   docs/compliance/deletion_<RUN_ID>.md   counts per window x region, per file, SHA-256
                                                       before/after, method, terms reference. No IDs.
  restricted  restricted_data/deletions/deleted_ids_hmac_<RUN_ID>.csv   HMAC-SHA256 of each deleted ID
              + window, region, date, evidence run. No captions, usernames or engagement counts.
              restricted_data/deletions/hmac_key.txt  (created once; without it the hashes cannot be
              checked). If Q5 is answered "no", delete both and keep only the open-zone counts.

What is changed with --apply:
  .csv / .parquet with an `id` or `video_id` column: matching rows removed (file rewritten atomically).
  .ipynb (notebooks with saved outputs): outputs of cells that contain a deleted ID are cleared
          (code kept). Only with --apply-notebooks as well.
  Other files (.json, .txt, .png): scanned for deleted IDs as text and REPORTED only, never changed.
"""
import argparse
import glob
import hashlib
import hmac
import json
import os
import re
import secrets
from collections import Counter, defaultdict
from datetime import datetime, timezone

import pandas as pd

from config_vault import TIME_WINDOWS  # study windows only; no credentials are loaded

RESTRICTED = "/app/restricted"                     # restricted_data/ (read-write)
PILOT_RAW = os.path.join(RESTRICTED, "raw/2025_pilot")
RAW_2026 = os.path.join(RESTRICTED, "raw/2026")
DELETIONS = os.path.join(RESTRICTED, "deletions")
PROBE_REPORT = os.getenv("PROBE_REPORT", "/app/logs/api_probe_report.json")
COMPLIANCE = "/app/compliance"                     # docs/compliance/ (open zone)
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
WINDOWS = {w["name"] for w in TIME_WINDOWS}
ID_COLS = ("id", "video_id")
TEXT_SCAN_EXT = (".json", ".txt", ".md")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(series):
    return series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()


def load_cells(root, pattern):
    """{(window, region): set(ids)} from file names <Window>_<Region>...csv (id column only)."""
    cells = defaultdict(set)
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        m = re.match(pattern, os.path.basename(path))
        if not m or m.group(1) not in WINDOWS:
            continue
        df = pd.read_csv(path, usecols=["id"], dtype=str, keep_default_na=False)
        cells[(m.group(1), m.group(2))].update(norm(df["id"]))
    return cells


def deletion_set():
    probe = json.load(open(PROBE_REPORT))["tests"]["missing_pilot"]["per_window"]
    confirmed = {w: v["asked"] for w, v in probe.items() if v.get("found") == 0 and v.get("http_status") == 200}
    runs_2026 = sorted(glob.glob(os.path.join(RAW_2026, "run_*")))
    seen = set().union(*load_cells(runs_2026[-1], r"^(.+?_\d{4}_[A-Za-z0-9]+)_([A-Z]{2})_").values())
    pilot = load_cells(PILOT_RAW, r"^(.+?_\d{4}_[A-Za-z0-9]+)_([A-Z]{2})")
    missing = defaultdict(set)
    cell_of = {}
    for (w, r), ids in pilot.items():
        for i in ids - seen:
            missing[w].add(i)
            cell_of[i] = (w, r)
    for w, asked in confirmed.items():
        if len(missing[w]) != asked:
            raise SystemExit(f"STOP: {w}: recomputed {len(missing[w])} missing, probe asked {asked}. Nothing changed.")
    ids = set().union(*(missing[w] for w in confirmed))
    kept = {w: len(v) for w, v in missing.items() if w not in confirmed}
    return ids, cell_of, confirmed, kept


def id_column(columns):
    return next((c for c in ID_COLS if c in columns), None)


def process_table(path, ids, apply):
    ext = os.path.splitext(path)[1]
    if ext == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        df = pd.read_parquet(path)
    col = id_column(df.columns)
    if col is None:
        return {"rows": len(df), "id_column": None, "removed": 0}
    hit = norm(df[col]).isin(ids)
    out = {"rows": len(df), "id_column": col, "removed": int(hit.sum())}
    if apply and out["removed"]:
        tmp = path + ".tmp_delete"
        kept = df.loc[~hit]
        if ext == ".csv":
            kept.to_csv(tmp, index=False)
        else:
            kept.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return out


def process_notebook(path, ids, apply):
    nb = json.load(open(path, encoding="utf-8"))
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, ids)) + r")\b")
    cells_hit = 0
    for cell in nb.get("cells", []):
        if cell.get("outputs") and pattern.search(json.dumps(cell["outputs"])):
            cells_hit += 1
            if apply:
                cell["outputs"] = []
                cell["execution_count"] = None
    if apply and cells_hit:
        tmp = path + ".tmp_delete"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
    return {"cells_with_deleted_ids": cells_hit, "outputs_cleared": cells_hit if apply else 0}


def scan_text(path, ids):
    try:
        text = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return 0
    found = set(re.findall(r"\b\d{15,20}\b", text))
    return len(found & ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="delete rows in CSV/parquet (default: dry run)")
    ap.add_argument("--apply-notebooks", action="store_true", help="also clear notebook outputs containing deleted IDs")
    args = ap.parse_args()
    apply = args.apply
    mode = "APPLY" if apply else "DRY RUN"
    print(f"== {mode} {RUN_ID}")

    ids, cell_of, confirmed, kept_untested = deletion_set()
    per_cell = Counter(cell_of[i] for i in ids)
    print(f"videos to delete: {len(ids)} (windows confirmed: {len(confirmed)}); kept untested: {kept_untested}")

    files = []
    for path in sorted(glob.glob(os.path.join(RESTRICTED, "**", "*"), recursive=True)):
        if not os.path.isfile(path) or path.startswith(DELETIONS) or path.endswith(".tmp_delete"):
            continue
        rel = os.path.relpath(path, RESTRICTED)
        ext = os.path.splitext(path)[1].lower()
        before = sha256(path)
        if ext in (".csv", ".parquet"):
            res = process_table(path, ids, apply)
            kind = "table"
        elif ext == ".ipynb":
            res = process_notebook(path, ids, apply and args.apply_notebooks)
            kind = "notebook"
        elif ext in TEXT_SCAN_EXT:
            res = {"deleted_ids_mentioned": scan_text(path, ids)}
            kind = "text (report only)"
        else:
            continue
        after = sha256(path)
        affected = res.get("removed") or res.get("cells_with_deleted_ids") or res.get("deleted_ids_mentioned")
        if affected or (kind == "table" and res.get("id_column") is None):
            files.append({"file": rel, "kind": kind, **res, "sha256_before": before, "sha256_after": after})
            print(f"  {kind:<18} {rel}: {res}")

    removed_rows = sum(f.get("removed", 0) for f in files)
    print(f"rows {'removed' if apply else 'that would be removed'}: {removed_rows} in "
          f"{sum(1 for f in files if f.get('removed'))} files")

    if not apply:
        print("DRY RUN: nothing was changed. Review the list, then rerun with --apply.")
        return

    os.makedirs(DELETIONS, exist_ok=True)
    key_path = os.path.join(DELETIONS, "hmac_key.txt")
    if not os.path.exists(key_path):
        with open(key_path, "w") as f:
            f.write(secrets.token_hex(32))
    key = open(key_path).read().strip().encode()
    today = datetime.now(timezone.utc).date().isoformat()
    pd.DataFrame([{
        "id_hmac_sha256": hmac.new(key, i.encode(), hashlib.sha256).hexdigest(),
        "window": cell_of[i][0], "region": cell_of[i][1], "deleted_on": today,
        "evidence": "not returned by video_id lookup, the probe run in PROBE_REPORT",
    } for i in sorted(ids)]).to_csv(os.path.join(DELETIONS, f"deleted_ids_hmac_{RUN_ID}.csv"), index=False)

    os.makedirs(COMPLIANCE, exist_ok=True)
    lines = [f"# Deletion of unavailable videos – {RUN_ID}", "",
             "TikTok Research API Terms (updated 22 Jan 2026): records of videos no longer available must be",
             "deleted, including copies and derived datasets (see `docs/tiktok_api/`, D-030, D-043).", "",
             f"- **Videos deleted:** {len(ids)}",
             "- **Evidence:** not returned when looked up by `video_id` in their own window "
             "(the probe run in PROBE_REPORT).",
             f"- **Kept (not yet tested):** {kept_untested}",
             f"- **Rows removed:** {removed_rows}; notebooks cleared: "
             f"{'yes' if args.apply_notebooks else 'no (reported only)'}",
             "- **Record kept:** keyed hashes (HMAC-SHA256) of the deleted IDs with window/region/date, in the",
             "  restricted zone only (Q5 pending). No captions, usernames or engagement counts are kept.", "",
             "## Deleted videos per window × region", "", "| Window | Region | Videos |", "|---|---|---:|"]
    lines += [f"| {w} | {r} | {n} |" for (w, r), n in sorted(per_cell.items())]
    lines += ["", "## Files", "", "| File (in restricted_data/) | Kind | Result | SHA-256 before | SHA-256 after |",
              "|---|---|---|---|---|"]
    for f in files:
        result = {k: v for k, v in f.items() if k not in ("file", "kind", "sha256_before", "sha256_after")}
        lines.append(f"| `{f['file']}` | {f['kind']} | {json.dumps(result)} | `{f['sha256_before'][:16]}…` | `{f['sha256_after'][:16]}…` |")
    with open(os.path.join(COMPLIANCE, f"deletion_{RUN_ID}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"done. Compliance log: docs/compliance/deletion_{RUN_ID}.md")


if __name__ == "__main__":
    main()
