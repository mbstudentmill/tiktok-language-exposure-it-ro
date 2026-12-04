"""
Independent audit of the daily panel and snapshot runs (2026). No network; aggregates only.

validate_extraction.py audits the 28 Sep batch format. This script audits the other run types by comparing
the files on disk with the run summaries and request logs that daily_pull.py and snapshot_pull.py wrote:

  snapshot run  snapshots/<plan>/run_<RUN_ID>/<block>.csv vs summary_snapshot_<RUN_ID>.json
                (rows = videos returned, unique IDs, region, posting day, run_id, draw numbers, progress.json)
  daily run     daily/run_<RUN_ID>/tracking.csv + discovery.csv vs summary_daily_<RUN_ID>.json,
                and panel/registry.csv (every video of the run is in the registry; latest run: totals and status)
  backtrack run backtrack/run_<RUN_ID>/tracking.csv (+ attempted.csv from 7 Oct) vs summary_backtrack_<RUN_ID>.json and
                requests_backtrack_<RUN_ID>.jsonl (D-070; review 7 Oct finding 9)

Writes per run, to LOG_DIR:  validation_<RUN_ID>.json and validation_<RUN_ID>.md, plus validation_runs_<NOW>.md
(one line per run). Never prints or writes video IDs, usernames or captions – only counts.

Usage (inside Docker, data mounted read-only):
  python validate_runs.py            # every daily/snapshot run in LOG_DIR
  python validate_runs.py <RUN_ID>   # one run
Exit code: 0 = PASS or WARN only, 1 = at least one FAIL.
"""
import glob
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")
SNAP_COLS = ["measured_at_utc", "run_id", "block", "query_region", "query_day", "draw_no"]
DAILY_COLS = ["measured_at_utc", "run_id", "mode", "query_region", "query_day"]
NOT_SAVED_BLOCKS = {"LAGMON"}          # lag monitor: counted in the summary, rows deliberately not saved


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def bad_ids(ids):
    """IDs that are not plain digits (e.g. float/scientific format = corrupted)."""
    return int((~ids.str.fullmatch(r"\d+")).sum())


def utc_day(create_time):
    t = pd.to_numeric(create_time, errors="coerce")
    return pd.to_datetime(t, unit="s", utc=True).dt.strftime("%Y%m%d")


class Report:
    def __init__(self, run_id, kind):
        self.run_id, self.kind, self.checks, self.cells, self.info = run_id, kind, [], [], {}

    def check(self, level, name, detail):
        self.checks.append({"level": level, "check": name, "detail": detail})

    @property
    def verdict(self):
        levels = {c["level"] for c in self.checks}
        return "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"

    def write(self):
        fails = sum(c["level"] == "FAIL" for c in self.checks)
        warns = sum(c["level"] == "WARN" for c in self.checks)
        out = {"run_id": self.run_id, "kind": self.kind, "validator": "validate_runs.py",
               "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "verdict": self.verdict, "fails": fails, "warnings": warns, "info": self.info,
               "checks": self.checks, "cells": self.cells}
        with open(os.path.join(LOG_DIR, f"validation_{self.run_id}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        L = [f"# Validation report – {self.kind} run {self.run_id}", "",
             f"**Verdict: {self.verdict}** ({fails} fail, {warns} warning) – validated {out['validated_at']} "
             "by `validate_runs.py` (no network, counts only)", ""]
        L += [f"- {k}: {v}" for k, v in self.info.items()]
        if self.cells:
            cols = list(self.cells[0])
            L += ["", "## Per cell", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            L += ["| " + " | ".join(str(c.get(k, "")) for k in cols) + " |" for c in self.cells]
        L += ["", "## Checks", ""]
        L += [f"- **{c['level']}** {c['check']}: {c['detail']}" for c in self.checks] or ["- All checks passed"]
        with open(os.path.join(LOG_DIR, f"validation_{self.run_id}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
        return fails, warns


# ---------------------------------------------------------------- snapshot runs
def validate_snapshot(run_id):
    s = json.load(open(os.path.join(LOG_DIR, f"summary_snapshot_{run_id}.json")))
    plan = s["plan"]
    rep = Report(run_id, f"snapshot ({plan})")
    run_dir = os.path.join(DATA_DIR, "snapshots", plan, f"run_{run_id}")
    rep.info.update({"plan": plan, "status": s["status"], "tasks": f"{s.get('tasks_done_before', 0)} before + "
                     f"{sum(x['draws_ok'] for b in s['blocks'].values() for x in b.values())} this run / {s['tasks_total']}",
                     "requests used": s.get("requests_used")})
    if s["status"] != "finished":
        rep.check("WARN", "run status", s["status"])
    if not os.path.isdir(run_dir):
        rep.check("FAIL", "run folder", f"snapshots/{plan}/run_{run_id}/ not found")
        return rep
    total_rows = total_unique = 0
    for block, regions in sorted(s["blocks"].items()):
        path = os.path.join(run_dir, f"{block}.csv")
        returned = sum(x["returned"] for x in regions.values())
        if block in NOT_SAVED_BLOCKS:
            if os.path.exists(path):
                rep.check("WARN", f"{block}", "file exists although this block is not meant to be saved")
            continue
        if not os.path.exists(path):
            rep.check("FAIL" if returned else "WARN", f"{block}: file missing",
                      f"summary says {returned} videos returned, no {block}.csv")
            continue
        df = read_csv(path)
        missing_cols = [c for c in SNAP_COLS + ["id", "create_time", "region_code"] if c not in df.columns]
        if missing_cols:
            rep.check("FAIL", f"{block}: columns", f"missing {missing_cols}")
            continue
        if (df["block"] != block).any():
            rep.check("FAIL", f"{block}: block column", f"{int((df['block'] != block).sum())} rows of another block")
        if (df["run_id"] != run_id).any():
            rep.check("FAIL", f"{block}: run_id column", f"{int((df['run_id'] != run_id).sum())} rows of another run")
        if n := bad_ids(df["id"]):
            rep.check("FAIL", f"{block}: corrupted IDs", f"{n} IDs are not plain digits")
        for region, x in sorted(regions.items()):
            d = df[df["query_region"] == region]
            cell = {"block": block, "region": region, "rows": len(d), "api_returned": x["returned"],
                    "unique": int(d["id"].nunique()), "summary_unique": x["unique"],
                    "draws": int(d[["query_day", "draw_no"]].drop_duplicates().shape[0]), "draws_ok": x["draws_ok"],
                    "wrong_region": int((d["region_code"].str.upper() != region).sum()),
                    "outside_day": int((utc_day(d["create_time"]) != d["query_day"]).sum())}
            rep.cells.append(cell)
            total_rows += cell["rows"]; total_unique += cell["unique"]
            if cell["rows"] != cell["api_returned"]:
                rep.check("FAIL", f"{block} {region}: rows", f"file {cell['rows']} rows, API returned {cell['api_returned']}")
            if cell["unique"] != cell["summary_unique"]:
                rep.check("FAIL", f"{block} {region}: unique", f"file {cell['unique']}, summary {cell['summary_unique']}")
            if cell["draws"] > cell["draws_ok"]:
                rep.check("FAIL", f"{block} {region}: draws", f"file has {cell['draws']} draws, summary {cell['draws_ok']} ok")
            elif cell["draws"] < cell["draws_ok"]:
                rep.check("WARN", f"{block} {region}: draws",
                          f"{cell['draws_ok'] - cell['draws']} ok draws returned 0 videos (no rows to save)")
            if cell["wrong_region"]:
                rep.check("WARN", f"{block} {region}: region_code", f"{cell['wrong_region']} rows with another region_code")
            if cell["outside_day"] != x.get("outside_target_day", 0):
                rep.check("WARN", f"{block} {region}: posting day",
                          f"{cell['outside_day']} rows outside the query day, summary {x.get('outside_target_day')}")
        extra = set(df["query_region"]) - set(regions)
        if extra:
            rep.check("FAIL", f"{block}: regions", f"rows for regions not in the summary: {sorted(extra)}")
    unexpected = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(run_dir, "*.csv"))} - set(s["blocks"])
    if unexpected:
        rep.check("FAIL", "unexpected files", f"block files not in the summary: {sorted(unexpected)}")
    progress = os.path.join(DATA_DIR, "snapshots", plan, "progress.json")
    if os.path.exists(progress):
        keys = json.load(open(progress))
        rep.info["progress.json"] = f"{len(keys)} finished tasks recorded for plan {plan}"
        if s["status"] == "finished" and len(keys) < s["tasks_total"]:
            rep.check("WARN", "progress.json", f"{len(keys)} finished tasks < {s['tasks_total']} planned "
                      "(a later rerun of the plan may change the dates of LAGMON tasks)")
    else:
        rep.check("FAIL", "progress.json", f"snapshots/{plan}/progress.json not found")
    rep.info["rows on disk"] = f"{total_rows:,} rows, {total_unique:,} unique per block × region (excl. {', '.join(NOT_SAVED_BLOCKS)})"
    return rep


# ---------------------------------------------------------------- daily runs
def validate_daily(run_id, latest):
    s = json.load(open(os.path.join(LOG_DIR, f"summary_daily_{run_id}.json")))
    rep = Report(run_id, "daily panel")
    run_dir = os.path.join(DATA_DIR, "daily", f"run_{run_id}")
    reg_path = os.path.join(DATA_DIR, "panel", "registry.csv")
    rep.info.update({"status": s["status"], "requests used": s.get("budget", {}).get("used"),
                     "latest daily run": latest})
    if s["status"] != "finished":
        rep.check("WARN", "run status", s["status"])
    if not os.path.isdir(run_dir):
        rep.check("FAIL", "run folder", f"daily/run_{run_id}/ not found")
        return rep
    reg = read_csv(reg_path) if os.path.exists(reg_path) else None
    if reg is None:
        rep.check("FAIL", "registry", "panel/registry.csv not found")
    reg_ids = set(reg["id"]) if reg is not None else set()

    # tracking
    t = s.get("tracking") or {}
    tpath = os.path.join(run_dir, "tracking.csv")
    expected = t.get("returned", 0)
    if os.path.exists(tpath):
        df = read_csv(tpath)
        cell = {"part": "tracking", "region": "all", "rows": len(df), "unique": int(df["id"].nunique()),
                "summary": expected, "not_in_registry": len(set(df["id"]) - reg_ids) if reg is not None else ""}
        rep.cells.append(cell)
        if cell["rows"] != expected:
            rep.check("FAIL", "tracking rows", f"file {cell['rows']}, summary returned {expected}")
        if cell["unique"] != cell["rows"]:
            rep.check("WARN", "tracking duplicates", f"{cell['rows'] - cell['unique']} repeated IDs in tracking.csv")
        if cell["not_in_registry"]:
            rep.check("FAIL", "tracking vs registry", f"{cell['not_in_registry']} tracked videos not in the registry")
        if n := bad_ids(df["id"]):
            rep.check("FAIL", "tracking IDs", f"{n} IDs are not plain digits")
        rep.info["tracking"] = (f"{t.get('due_videos', 0)} due, {expected} returned "
                                f"({t.get('recovered_by_retry', 0)} by retry), {t.get('not_returned', 0)} not returned")
    elif expected:
        rep.check("FAIL", "tracking file", f"summary says {expected} returned, no tracking.csv")

    # discovery
    new = Counter()
    for day, ds in (s.get("discovery") or {}).items():
        for r, x in ds["regions"].items():
            new[(day, r)] += x.get("new", 0)
    dpath = os.path.join(run_dir, "discovery.csv")
    if os.path.exists(dpath):
        df = read_csv(dpath)
        if n := bad_ids(df["id"]):
            rep.check("FAIL", "discovery IDs", f"{n} IDs are not plain digits")
        if df["id"].nunique() != len(df):
            rep.check("FAIL", "discovery duplicates", f"{len(df) - df['id'].nunique()} repeated IDs in discovery.csv")
        for (day, r), n_new in sorted(new.items()):
            d = df[(df["query_day"] == day) & (df["query_region"] == r)]
            cell = {"part": f"discovery {day}", "region": r, "rows": len(d), "unique": int(d["id"].nunique()),
                    "summary": n_new, "not_in_registry": len(set(d["id"]) - reg_ids) if reg is not None else ""}
            rep.cells.append(cell)
            if cell["rows"] != n_new:
                rep.check("FAIL", f"discovery {day} {r}: rows", f"file {cell['rows']}, summary new {n_new}")
            if cell["not_in_registry"]:
                rep.check("FAIL", f"discovery {day} {r}: registry", f"{cell['not_in_registry']} new videos not in the registry")
        extra = len(df) - sum(len(df[(df["query_day"] == d) & (df["query_region"] == r)]) for d, r in new)
        if extra:
            rep.check("FAIL", "discovery rows", f"{extra} rows for a day/region not in the summary")
    elif sum(new.values()):
        rep.check("FAIL", "discovery file", f"summary says {sum(new.values())} new videos, no discovery.csv")

    # registry totals: only the latest run's summary describes the current registry
    if reg is not None and latest:
        want = s.get("registry", {})
        got = {"videos": len(reg), **{k: int((reg["status"] == k).sum()) for k in ("active", "suspect", "missing")}}
        rep.info["registry now"] = got
        if got != {k: want.get(k) for k in got}:
            rep.check("FAIL", "registry totals", f"registry.csv {got}, latest summary {want}")
        if reg["id"].nunique() != len(reg):
            rep.check("FAIL", "registry duplicates", f"{len(reg) - reg['id'].nunique()} repeated IDs in registry.csv")
        if n := bad_ids(reg["id"]):
            rep.check("FAIL", "registry IDs", f"{n} IDs are not plain digits")
    return rep


# ---------------------------------------------------------------- backtrack runs (D-070)
def validate_backtrack(run_id):
    s = json.load(open(os.path.join(LOG_DIR, f"summary_backtrack_{run_id}.json")))
    rep = Report(run_id, "backtrack")
    run_dir = os.path.join(DATA_DIR, "backtrack", f"run_{run_id}")
    trk = os.path.join(run_dir, "tracking.csv")
    rep.info.update({"status": s.get("status"), "due videos": s.get("due_videos"), "returned": s.get("returned"),
                     "not returned": s.get("not_returned"), "requests used": s.get("requests_used"), "gate": s.get("gate")})
    if not s.get("status", "").startswith("finished"):
        rep.check("WARN", "run status", s.get("status"))
    if s.get("chunks_skipped_error"):
        rep.check("WARN", "chunks skipped after errors", s["chunks_skipped_error"])
    if s.get("outage_suspected"):
        rep.check("WARN", "outage suspected", f"not-returned share {s.get('not_returned_share')}")
    if s.get("status") == "finished" and s.get("chunks", 0) >= 6 and not (s.get("gate") or {}).get("passed"):
        rep.check("FAIL", "gate", "finished without a passed gate")
    rows = 0
    if os.path.exists(trk):
        d = read_csv(trk); rows = len(d)
        if d["id"].duplicated().any():
            rep.check("FAIL", "repeated IDs in tracking.csv", int(d["id"].duplicated().sum()))
        if bad_ids(d["id"]):
            rep.check("FAIL", "corrupted IDs in tracking.csv", bad_ids(d["id"]))
        if set(d["run_id"]) - {run_id}:
            rep.check("FAIL", "run_id column", "rows from another run")
        if set(d["mode"]) - {"backtrack", "backtrack_retry"}:
            rep.check("FAIL", "mode column", sorted(set(d["mode"])))
        att_path = os.path.join(run_dir, "attempted.csv")
        if os.path.exists(att_path):
            a = read_csv(att_path)
            n_exp = s.get("returned", 0) + s.get("not_returned", 0)
            if a["id"].duplicated().any() or len(a) != n_exp:
                rep.check("FAIL", "attempted.csv", f"{len(a)} rows vs returned + not returned {n_exp}")
            if int(a["returned"].astype(int).sum()) != s.get("returned"):
                rep.check("FAIL", "attempted.csv returned flags", f"{int(a['returned'].astype(int).sum())} vs summary {s.get('returned')}")
            if set(d["id"]) - set(a["id"]):
                rep.check("FAIL", "tracking IDs not in attempted.csv", len(set(d["id"]) - set(a["id"])))
        else:
            rep.check("WARN", "attempted.csv", "not saved (runs before 7 Oct 2026)")
    elif s.get("returned"):
        rep.check("FAIL", "tracking.csv", "missing although the summary has returned videos")
    if rows != s.get("returned") or rows != s.get("rows_written"):
        rep.check("FAIL", "rows", f"file {rows}, summary returned {s.get('returned')}, rows_written {s.get('rows_written')}")
    req = os.path.join(LOG_DIR, f"requests_backtrack_{run_id}.jsonl")
    lines = [json.loads(x) for x in open(req, encoding="utf-8")] if os.path.exists(req) else []
    if len(lines) != s.get("requests_used"):
        rep.check("FAIL", "request log", f"{len(lines)} lines vs requests_used {s.get('requests_used')}")
    if any(not x.get("ts_utc", "").startswith(s.get("utc_day", "?")) for x in lines):
        rep.check("FAIL", "request log day", "requests outside the run's UTC day")
    rep.cells = [{"region|posting day": k, **v} for k, v in sorted((s.get("by_region_day") or {}).items())]
    return rep


# ---------------------------------------------------------------- main
def run_ids(prefix):
    return sorted(os.path.basename(p)[len(prefix):-5] for p in glob.glob(os.path.join(LOG_DIR, f"{prefix}*.json")))


def main():
    daily, snaps, backs = run_ids("summary_daily_"), run_ids("summary_snapshot_"), run_ids("summary_backtrack_")
    wanted = sys.argv[1:] or daily + snaps + backs
    unknown = [r for r in wanted if r not in daily + snaps + backs]
    if unknown:
        sys.exit(f"No summary_daily_/summary_snapshot_/summary_backtrack_ file for {unknown}")
    lines, total_fails = [], 0
    for rid in wanted:
        rep = (validate_daily(rid, rid == daily[-1]) if rid in daily else
               validate_backtrack(rid) if rid in backs else validate_snapshot(rid))
        fails, warns = rep.write()
        total_fails += fails
        lines.append(f"| {rid} | {rep.kind} | **{rep.verdict}** | {fails} | {warns} | `validation_{rid}.md` |")
        print(f"{rid}  {rep.kind:20} {rep.verdict}  ({fails} fail, {warns} warning)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with open(os.path.join(LOG_DIR, f"validation_runs_{stamp}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Validation of daily and snapshot runs – {stamp}\n\n| Run | Kind | Verdict | Fails | Warnings | Report |\n"
                "|---|---|---|---:|---:|---|\n" + "\n".join(lines) + "\n")
    sys.exit(1 if total_fails else 0)


if __name__ == "__main__":
    main()
