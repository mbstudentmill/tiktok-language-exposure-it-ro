"""Snapshot totals behind the dissertation's dataset sentence (counts only; no rows, IDs or text leave the container).
Same steps as explore_features.build(): read all snapshot CSVs, drop PRETEST blocks, de-duplicate on (market, query day, video ID)
keeping the earliest measurement, then split September (S4) from Christmas/Easter.
Run:  docker compose run --rm snapshot-counts   → analysis/2026/outputs/snapshot_counts_<UTC>.md
"""
import glob
import os
from datetime import datetime, timezone

import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "/data")
OUT_DIR = os.getenv("OUT_DIR", "/out")
COLS = ["measured_at_utc", "block", "query_region", "query_day", "id"]


def counts(s):
    c = {"files read": None, "rows read": len(s)}
    pre = s["block"].str.startswith("PRETEST")
    c["PRETEST rows"] = int(pre.sum())
    s = s[~pre].sort_values("measured_at_utc").drop_duplicates(["query_region", "query_day", "id"])
    c["duplicate rows removed"] = c["rows read"] - c["PRETEST rows"] - len(s)
    c["unique snapshot videos"] = len(s)
    s4 = s["block"].str.startswith("S4")
    c["September 2026 (S4)"] = int(s4.sum())
    c["Christmas and Easter"] = int((~s4).sum())
    return c


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "snapshots", "*", "run_*", "*.csv")))
    s = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in COLS) for p in files], ignore_index=True)
    c = counts(s)
    c["files read"] = len(files)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [f"# Snapshot totals ({ts})", "", "| Step | Count |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in c.items()]
    with open(os.path.join(OUT_DIR, f"snapshot_counts_{ts}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    t = pd.DataFrame({"measured_at_utc": ["2", "1", "3", "4", "5"], "block": ["XMAS2025_x", "XMAS2025_x", "PRETEST_a", "S4_y", "S4_y"],
                      "query_region": ["IT"] * 5, "query_day": ["d"] * 5, "id": ["a", "a", "b", "c", "d"]})
    assert {k: v for k, v in counts(t).items() if v is not None} == {"rows read": 5, "PRETEST rows": 1, "duplicate rows removed": 1,
        "unique snapshot videos": 3, "September 2026 (S4)": 2, "Christmas and Easter": 1}
    main()
