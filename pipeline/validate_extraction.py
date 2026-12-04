"""
Independent audit of one extraction run (2026).

Checks the CSVs on disk against the request log and run summary written by
fetch_videos.py, so any loss between "TikTok returned it" and "it is in the file"
shows up. Reads the data mounted read-only; writes only aggregate numbers (no video
content, no usernames) to LOG_DIR:
    validation_<RUN_ID>.json  - machine-readable
    validation_<RUN_ID>.md    - human-readable report

Usage (inside Docker):  python validate_extraction.py [RUN_ID]
Exit code: 0 = PASS or WARN only, 1 = at least one FAIL.
"""
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd

from config_vault import OUTPUT_DIR, LOG_DIR, REGIONS, TIME_WINDOWS, VIDEO_FIELDS

REQUIRED_FIELDS = ["id", "create_time", "region_code", "view_count", "like_count",
                   "comment_count", "share_count"]
BALANCE_WARN_RATIO = 0.5   # smallest cell below half of largest cell -> WARN


def latest_run_id():
    summaries = sorted(glob.glob(os.path.join(LOG_DIR, "run_summary_*.json")))
    if not summaries:
        sys.exit(f"No run_summary_*.json found in {LOG_DIR}")
    return os.path.basename(summaries[-1])[len("run_summary_"):-len(".json")]


def window_bounds(window):
    start = datetime.strptime(window["start_date"], "%Y%m%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(window["end_date"], "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
    return int(start.timestamp()), int(end.timestamp())


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else latest_run_id()
    run_dir = os.path.join(OUTPUT_DIR, f"run_{run_id}")
    with open(os.path.join(LOG_DIR, f"run_summary_{run_id}.json"), encoding="utf-8") as f:
        summary = json.load(f)
    summary_by_key = {f"{q['window']}_{q['region']}": q for q in summary["queries"]}

    # Videos TikTok returned per query, according to the request log
    logged_videos = defaultdict(int)
    outcomes = defaultdict(int)
    request_lines = 0
    request_log = os.path.join(LOG_DIR, f"requests_{run_id}.jsonl")
    with open(request_log, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            request_lines += 1
            outcomes[record.get("outcome", "unknown")] += 1
            if record.get("outcome") == "ok":
                logged_videos[record["query"]] += record.get("n_videos") or 0

    checks = []

    def check(level, name, detail):
        checks.append({"level": level, "check": name, "detail": detail})

    cells = []
    for window in TIME_WINDOWS:
        lo, hi = window_bounds(window)
        for region in REGIONS:
            key = f"{window['name']}_{region}"
            path = os.path.join(run_dir, f"{key}_all_videos.csv")
            s = summary_by_key.get(key, {})
            cell = {"query": key, "window": window["name"], "region": region,
                    "stop_reason": s.get("stop_reason"), "requests": s.get("requests", 0),
                    "pages": s.get("pages", 0), "has_more_remaining": s.get("has_more_remaining"),
                    "api_videos_logged": logged_videos.get(key, 0)}

            if not os.path.exists(path):
                cell.update({"rows": 0, "unique_ids": 0})
                if cell["api_videos_logged"] > 0:
                    check("FAIL", f"{key}: file missing",
                          f"request log shows {cell['api_videos_logged']} videos but no CSV exists")
                else:
                    check("WARN", f"{key}: no data", f"no CSV (stop reason: {cell['stop_reason']})")
                cells.append(cell)
                continue

            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            ids = df["id"]
            create_time = pd.to_numeric(df["create_time"], errors="coerce")
            cell.update({
                "rows": len(df),
                "unique_ids": int(ids.nunique()),
                "duplicate_rows": int(len(df) - ids.nunique()),
                "columns_ok": list(df.columns) == VIDEO_FIELDS,
                "wrong_region_rows": int((df["region_code"].str.upper() != region).sum()),
                "outside_window_rows": int(((create_time < lo) | (create_time >= hi)).sum()),
                "missing_required": {c: int((df[c] == "").sum()) for c in REQUIRED_FIELDS if (df[c] == "").any()},
                "ids_in_float_format": int(ids.str.contains(r"e\+|\.", regex=True).sum()),
            })

            # Loss / integrity checks
            if cell["rows"] != cell["api_videos_logged"]:
                check("FAIL", f"{key}: row count mismatch",
                      f"CSV has {cell['rows']} rows, TikTok returned {cell['api_videos_logged']} (request log)")
            if cell["rows"] != s.get("videos_written"):
                check("FAIL", f"{key}: summary mismatch",
                      f"CSV has {cell['rows']} rows, run summary says {s.get('videos_written')}")
            if not cell["columns_ok"]:
                check("FAIL", f"{key}: column layout", "columns differ from VIDEO_FIELDS")
            if cell["ids_in_float_format"]:
                check("FAIL", f"{key}: corrupted IDs", f"{cell['ids_in_float_format']} ids look like floats")
            if cell["missing_required"].get("id"):
                check("FAIL", f"{key}: missing ids", f"{cell['missing_required']['id']} rows without id")
            # Quality warnings
            if cell["duplicate_rows"]:
                check("WARN", f"{key}: duplicates", f"{cell['duplicate_rows']} duplicate video ids (dedupe in ETL)")
            if cell["wrong_region_rows"]:
                check("WARN", f"{key}: region", f"{cell['wrong_region_rows']} rows with region_code != {region}")
            if cell["outside_window_rows"]:
                check("WARN", f"{key}: dates", f"{cell['outside_window_rows']} rows created outside the window (UTC)")
            if cell["missing_required"]:
                check("WARN", f"{key}: empty fields", f"{cell['missing_required']}")
            if s.get("stop_reason", "").startswith(("error", "not finished")):
                check("WARN", f"{key}: incomplete", f"stop reason: {s.get('stop_reason')}")
            cells.append(cell)

    # Whole-run checks
    total_requests = sum(c["requests"] for c in cells)
    if total_requests != request_lines:
        check("FAIL", "request accounting",
              f"summary counts {total_requests} requests, request log has {request_lines} lines")
    unique = [c["unique_ids"] for c in cells]
    capped = [c["unique_ids"] for c in cells if c.get("has_more_remaining")]
    if capped and min(capped) < BALANCE_WARN_RATIO * max(capped):
        check("WARN", "balance", f"cells that hit the page cap range {min(capped)}-{max(capped)} unique videos")
    if summary["status"] != "finished" and not summary["status"].startswith("stopped: daily quota"):
        check("WARN", "run status", summary["status"])

    fails = sum(c["level"] == "FAIL" for c in checks)
    warns = sum(c["level"] == "WARN" for c in checks)
    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")

    report = {
        "run_id": run_id, "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": verdict, "fails": fails, "warnings": warns,
        "run_status": summary["status"], "budget": summary["budget"],
        "request_outcomes": dict(outcomes),
        "totals": {"rows": sum(c["rows"] for c in cells), "unique_ids": sum(unique),
                   "api_videos_logged": sum(logged_videos.values())},
        "checks": checks, "cells": cells,
    }
    with open(os.path.join(LOG_DIR, f"validation_{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"# Validation report - run {run_id}",
        "",
        f"**Verdict: {verdict}** ({fails} fail, {warns} warning) - validated {report['validated_at']}",
        "",
        f"- Run status: {summary['status']}",
        f"- Requests used: {summary['budget']['used']} of {summary['budget']['daily_limit']} "
        f"(outcomes: {dict(outcomes)})",
        f"- Rows on disk: {report['totals']['rows']:,} | unique videos: {report['totals']['unique_ids']:,} | "
        f"returned by API: {report['totals']['api_videos_logged']:,}",
        "",
        "## Per cell",
        "",
        "| Query | Rows | Unique | API returned | Requests | Stop reason |",
        "|---|---:|---:|---:|---:|---|",
    ]
    lines += [f"| {c['query']} | {c['rows']} | {c['unique_ids']} | {c['api_videos_logged']} | "
              f"{c['requests']} | {c['stop_reason']} |" for c in cells]
    lines += ["", "## 3x3 grid (unique videos, summed over events and periods)", "",
              "| Window group | " + " | ".join(REGIONS) + " |", "|---|" + "---:|" * len(REGIONS)]
    for event in sorted({w["name"].rsplit("_", 1)[0] for w in TIME_WINDOWS}):
        row = [sum(c["unique_ids"] for c in cells if c["window"].startswith(event + "_") and c["region"] == r)
               for r in REGIONS]
        lines.append(f"| {event} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## Checks", ""]
    lines += [f"- **{c['level']}** {c['check']}: {c['detail']}" for c in checks] or ["- All checks passed"]
    with open(os.path.join(LOG_DIR, f"validation_{run_id}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
