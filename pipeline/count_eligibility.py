"""Counts-only bracket / eligibility check for the S1 panel (T-43, D-086; rules D-072 R1/R2, D-084 reading B).

Reads panel/registry.csv and daily/run_*/{tracking,discovery}.csv (columns id, create_time, measured_at_utc,
view_count only - never captions or usernames) and writes counts per posting day x market. No engagement value
is printed or joined with language; view_count is only checked for being present.

Rules (ANALYSIS_SCENARIOS v3):
  bracket at age X  = a measurement at age <= X days and the next one > X days, at most 72 h apart
  cell eligible (B) = cell found by the run on d + (X - 1) and >= 50% of its in-time videos have a bracket
                      (videos first seen after d + (X - 1) = late top-ups, excluded and counted, R4)
  R2                = >= 80% of window cells eligible at 14 -> 14; else 21; else 28; else S1 descriptive
Two windows are reported because the freeze moved from the 16 Nov run to the 18 Oct runs (D-086):
  pinned = the v3 denominators (age 14: 20 Sep-1 Nov, 21: 20 Sep-25 Oct, 28: 20 Sep-18 Oct)
  cut    = posting days whose age-X bracket could be complete at the last run (d + X + 1 <= last run day)

Output: logs/eligibility_<UTC>.md and .json (aggregates only).
Run (student): docker compose build && docker compose run --rm validator python count_eligibility.py
"""
import glob
import json
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")
AGES = (14, 21, 28)
MAX_GAP_H = 72
START = date(2026, 9, 20)
PINNED_END = {14: date(2026, 11, 1), 21: date(2026, 10, 25), 28: date(2026, 10, 18)}
MEAS_COLS = ["id", "create_time", "measured_at_utc", "view_count"]


def day(s):
    return datetime.strptime(s[:8], "%Y%m%d").date()


def load():
    reg = pd.read_csv(os.path.join(DATA_DIR, "panel", "registry.csv"), dtype=str, keep_default_na=False,
                      usecols=["id", "region", "create_date", "source", "first_seen_run"])
    reg = reg[reg["source"] == "discovery"].copy()
    reg["posting_day"] = reg["create_date"].map(day)
    reg["first_seen_day"] = reg["first_seen_run"].map(day)
    reg = reg[reg["posting_day"] >= START]
    parts = []
    for path in glob.glob(os.path.join(DATA_DIR, "daily", "run_*", "*.csv")):
        if os.path.basename(path) in ("tracking.csv", "discovery.csv"):
            parts.append(pd.read_csv(path, dtype=str, keep_default_na=False, usecols=MEAS_COLS))
    m = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=MEAS_COLS)
    m = m[(m["view_count"] != "") & (m["create_time"] != "") & m["id"].isin(reg["id"])]
    # stdlib time parsing: pandas 3 stores datetimes in us, not ns, so astype("int64") changed units (18 Nov bug)
    meas = [datetime.fromisoformat(s) for s in m["measured_at_utc"]]
    created = [float(c) for c in m["create_time"]]
    m = pd.DataFrame({"id": m["id"].values, "age_h": [(t.timestamp() - c) / 3600 for t, c in zip(meas, created)],
                      "measured_day": [t.astimezone(timezone.utc).date() for t in meas]})
    return reg, m


def brackets(m, age_days):
    """Set of video IDs with a measurement <= age and the next one > age, at most 72 h apart."""
    a = age_days * 24
    m = m.sort_values(["id", "age_h"])
    nxt = m.groupby("id")["age_h"].shift(-1)
    ok = (m["age_h"] <= a) & (nxt > a) & (nxt - m["age_h"] <= MAX_GAP_H)
    return set(m.loc[ok, "id"])


def cells(reg, m):
    out = {}
    for x in AGES:
        br = brackets(m, x)
        r = reg.assign(in_time=[f <= p + timedelta(days=x - 1)
                                for f, p in zip(reg["first_seen_day"], reg["posting_day"])])
        r["bracketed"] = r["id"].isin(br) & r["in_time"]
        g = r.groupby(["posting_day", "region"]).agg(videos=("id", "size"), in_time=("in_time", "sum"),
                                                     bracketed=("bracketed", "sum")).reset_index()
        g["eligible"] = (g["in_time"] > 0) & (g["bracketed"] >= 0.5 * g["in_time"])
        out[x] = g
    return out


def window(g, end, regions):
    days = [START + timedelta(days=i) for i in range((end - START).days + 1)]
    full = pd.MultiIndex.from_product([days, regions], names=["posting_day", "region"])
    g = g.set_index(["posting_day", "region"]).reindex(full)      # never-arriving cells count as failed (R4)
    return int(len(g)), int(g["eligible"].eq(True).sum())


def main():
    reg, m = load()
    regions = sorted(reg["region"].unique())
    last_run = max(m["measured_day"]) if len(m) else START
    by_age = cells(reg, m)
    res = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "last_measurement_day": str(last_run),
           "panel_videos": int(len(reg)), "regions": regions, "ages": {},
           "measurement_age_days": {q: round(float(m["age_h"].quantile(v)) / 24, 1) if len(m) else None
                                    for q, v in (("min", 0), ("median", 0.5), ("max", 1))}}
    for x, g in by_age.items():
        cut_end = last_run - timedelta(days=x + 1)
        w = {}
        for name, end in (("pinned", PINNED_END[x]), ("cut", cut_end)):
            if end < START:
                w[name] = {"end": str(end), "cells": 0, "eligible": 0, "share": None}
                continue
            n, e = window(g, end, regions)
            w[name] = {"end": str(end), "cells": n, "eligible": e, "share": round(e / n, 3) if n else None}
        res["ages"][x] = {"windows": w, "late_topups": int((g["videos"] - g["in_time"]).sum())}
    for name in ("pinned", "cut"):
        res[f"r2_{name}"] = next((f"age {x}" for x in AGES
                                  if (res["ages"][x]["windows"][name]["share"] or 0) >= 0.80), "S1 descriptive")
    res["cells_by_day"] = {x: g.assign(posting_day=g["posting_day"].astype(str)).to_dict("records")
                           for x, g in by_age.items()}
    write(res)
    return res


def write(res):
    os.makedirs(LOG_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with open(os.path.join(LOG_DIR, f"eligibility_{stamp}.json"), "w") as f:
        json.dump(res, f, indent=1, default=int)
    lines = [f"# S1 eligibility counts ({res['generated_utc']}) - counts only, no engagement values",
             f"Panel videos (discovery, posting day >= {START}): {res['panel_videos']} · last measurement day: "
             f"{res['last_measurement_day']}",
             f"Measurement ages in days (sanity check, expect ~9 to ~31): {res['measurement_age_days']}", "",
             "| Age | Window | Posting days | Cells | Eligible | Share | Late top-ups |", "|---|---|---|---|---|---|---|"]
    for x, a in res["ages"].items():
        for name, w in a["windows"].items():
            share = f"{w['share']:.1%}" if w["share"] is not None else "-"
            lines.append(f"| {x} | {name} | {START}–{w['end']} | {w['cells']} | {w['eligible']} | {share} | {a['late_topups']} |")
    lines += ["", f"**R2 verdict, pinned window:** {res['r2_pinned']} · **cut window:** {res['r2_cut']}", "",
              "## Cells by posting day (videos / in time / bracketed; * = eligible)", "",
              "| Posting day | Region | " + " | ".join(f"age {x}" for x in AGES) + " |",
              "|---|---|" + "---|" * len(AGES)]
    rows = {}
    for x, recs in res["cells_by_day"].items():
        for r in recs:
            rows.setdefault((r["posting_day"], r["region"]), {})[x] = r
    for (d, reg), v in sorted(rows.items()):
        cols = [f"{v[x]['videos']}/{v[x]['in_time']}/{v[x]['bracketed']}{'*' if v[x]['eligible'] else ''}" for x in AGES]
        lines.append(f"| {d} | {reg} | " + " | ".join(cols) + " |")
    with open(os.path.join(LOG_DIR, f"eligibility_{stamp}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:5 + 2 * len(AGES) + 2]))


if __name__ == "__main__":
    main()
