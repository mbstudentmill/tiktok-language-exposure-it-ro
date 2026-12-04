"""
Backtracking by ID (D-070, extends T-37): re-measure the S4 snapshot videos (older posting days) once per UTC day, by
`video_id IN`, exactly like the daily panel's tracking. RUN BY THE STUDENT ONLY, after the daily pull, before the random fill.

- IDs come from the S4 snapshot files already on disk (snapshots/*/run_*/S4_SEP2026*.csv; only id, query_region, query_day
  are read), de-duplicated, posting days BT_FROM..BT_TO, and only while the video is at most TRACK_DAYS old.
- Reuses daily_pull's request code (pack_chunks, request_ids, call): same chunks of ≤95 IDs, window = posting days ±1,
  `has_more` followed, one retry for IDs not returned, same request log format → every script counts today's requests.
- Gate: after the first GATE_CHUNKS chunks, stop if fewer than GATE_MIN of the requested IDs came back.
- Budget: today's quota minus everything already logged today, minus SAFETY_MARGIN and RESERVE, capped at MAX_REQUESTS.
- Writes NEW files only: backtrack/run_<RUN_ID>/tracking.csv (rows returned) and attempted.csv (id, region, create_date, returned 0/1
  for every ID asked for – the cohort record, review 6 Oct finding 3). Never touches the panel registry, the snapshot files or any
  other file; deletes nothing. No missing/suspect marking: counts by region × posting day and an outage flag in the summary.
Logs (aggregates only): backtrack_<RUN_ID>.log, requests_backtrack_<RUN_ID>.jsonl, summary_backtrack_<RUN_ID>.json
"""
import glob
import json
import logging
import os
import sys
import time
from datetime import timedelta

import pandas as pd

import daily_pull as dp
from config_vault import load_vault_secrets

BT_FROM = os.getenv("BT_FROM", "20260906")
BT_TO = os.getenv("BT_TO", "20260919")
RESERVE = int(os.getenv("RESERVE", "20"))
MAX_REQUESTS = int(os.getenv("MAX_REQUESTS", "250"))
GATE_CHUNKS = int(os.getenv("GATE_CHUNKS", "6"))
GATE_MIN = float(os.getenv("GATE_MIN", "0.9"))

RUN_ID, TODAY = dp.RUN_ID, dp.TODAY
BT_DIR = os.path.join(dp.DATA_DIR, "backtrack")
RUN_DIR = os.path.join(BT_DIR, f"run_{RUN_ID}")
SUMMARY = os.path.join(dp.LOG_DIR, f"summary_backtrack_{RUN_ID}.json")
dp.REQUEST_LOG = os.path.join(dp.LOG_DIR, f"requests_backtrack_{RUN_ID}.jsonl")
log = dp.log


def load_ids():
    """De-duplicated S4 IDs with posting day and market, still within TRACK_DAYS of age today."""
    parts = []
    for p in sorted(glob.glob(os.path.join(dp.DATA_DIR, "snapshots", "*", "run_*", "S4_SEP2026*.csv"))):
        parts.append(pd.read_csv(p, usecols=["id", "query_region", "query_day"], dtype=str))
    if not parts:
        return pd.DataFrame(columns=["id", "region", "create_date"]), 0
    df = pd.concat(parts).rename(columns={"query_region": "region", "query_day": "create_date"})
    rows = len(df)
    df = df.drop_duplicates("id")
    last_ok = dp.ymd(TODAY - timedelta(days=dp.TRACK_DAYS))         # older posting days are past the age range
    df = df[(df["create_date"] >= max(BT_FROM, last_ok)) & (df["create_date"] <= BT_TO)]
    return df.sort_values("create_date", ascending=False), rows


def already_ran_today():
    for p in glob.glob(os.path.join(dp.LOG_DIR, "summary_backtrack_*.json")):
        s = json.load(open(p))
        if s.get("utc_day") == str(TODAY) and s.get("status") == "finished":
            return os.path.basename(p)
    return None


def main():
    os.makedirs(dp.LOG_DIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s UTC | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fmt.converter = time.gmtime
    for h in (logging.FileHandler(os.path.join(dp.LOG_DIR, f"backtrack_{RUN_ID}.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); log.addHandler(h)
    log.setLevel(logging.INFO)
    if dp.NOW.hour >= dp.LATEST_START_HOUR and not dp.FORCE_LATE:
        log.error(f"STOP: {dp.NOW:%H:%M} UTC – a run must not cross 00:00 UTC"); return 3
    done = already_ran_today()
    if done:
        log.error(f"STOP: backtracking already finished today ({done}) – once per UTC day"); return 4

    already = dp.requests_already_used_today()
    budget = dp.Budget(already)
    budget.limit = min(budget.limit - RESERVE, MAX_REQUESTS)
    ids, rows_read = load_ids()
    chunks = dp.pack_chunks(ids)
    st = {"run_id": RUN_ID, "utc_day": str(TODAY), "status": "running", "started_at": dp.utc_now(),
          "settings": {"BT_FROM": BT_FROM, "BT_TO": BT_TO, "TRACK_DAYS": dp.TRACK_DAYS, "RESERVE": RESERVE,
                       "MAX_REQUESTS": MAX_REQUESTS, "GATE_CHUNKS": GATE_CHUNKS, "GATE_MIN": GATE_MIN},
          "s4_rows_read": rows_read, "due_videos": int(len(ids)), "chunks": len(chunks),
          "due_by_region": ids["region"].value_counts().to_dict(),
          "already_used_today": already, "budget_for_run": budget.limit,
          "returned": 0, "recovered_by_retry": 0, "not_returned": 0, "rows_written": 0, "chunks_done": 0,
          "chunks_skipped_error": 0, "gate": None, "requests_used": 0}

    def save():
        st["requests_used"] = budget.used
        st["updated_at"] = dp.utc_now()
        dp.write_json_atomic(SUMMARY, st)

    log.info("=" * 70)
    log.info(f"Backtrack by ID | run {RUN_ID} | {len(ids)} videos (from {rows_read} S4 rows), {len(chunks)} chunks | "
             f"used today {already} | budget for this run {budget.limit} (reserve {RESERVE}, cap {MAX_REQUESTS})")
    save()
    if budget.limit < GATE_CHUNKS:
        st["status"] = "stopped: budget smaller than the gate"; save(); log.warning(st["status"]); return 0
    ctx = {"budget": budget, "token": None, "request_no": 0}
    path = os.path.join(RUN_DIR, "tracking.csv")
    returned, attempted, missed = {}, set(), set()
    code = 0
    try:
        os.makedirs(RUN_DIR, exist_ok=True)
        k, sec = load_vault_secrets()
        ctx["token"] = dp.Token(k, sec)
        ctx["token"].get()
        for n, (cids, start, end) in enumerate(chunks):
            if budget.remaining < 1:
                st["status"] = "stopped: budget used up"; break
            vids, pages, more = dp.request_ids(cids, start, end, ctx, f"backtrack {start}-{end} #{n}", None)
            if vids is None:
                st["chunks_skipped_error"] += 1; continue
            got = {str(v.get("id")): v for v in vids if str(v.get("id")) in set(cids)}
            st["rows_written"] += dp.save_rows(path, list(got.values()), "backtrack", "", f"{start}-{end}")
            returned.update(got); attempted.update(cids); missed.update(set(cids) - set(got))
            st["chunks_done"] = n + 1
            if n + 1 == GATE_CHUNKS:
                share = len(returned) / max(1, len(attempted))
                st["gate"] = {"chunks": GATE_CHUNKS, "ids": len(attempted), "returned": len(returned),
                              "share": round(share, 4), "passed": share >= GATE_MIN}
                log.info(f"   gate: {len(returned)}/{len(attempted)} returned ({share:.1%}) – "
                         f"{'PASSED' if share >= GATE_MIN else 'FAILED, stopping'}")
                if share < GATE_MIN:
                    st["status"] = "stopped: gate failed"; break
            if (n + 1) % 25 == 0:
                log.info(f"   {n + 1}/{len(chunks)} chunks | requests used {budget.used}/{budget.limit}"); save()
        else:
            st["status"] = "finished"
        if missed and st["status"] == "finished":
            retry = ids[ids["id"].isin(missed)]
            for n, (cids, start, end) in enumerate(dp.pack_chunks(retry)):
                if budget.remaining < 1:
                    break
                vids, pages, more = dp.request_ids(cids, start, end, ctx, f"backtrack retry {start}-{end} #{n}", None)
                if vids is None:
                    continue
                got = {str(v.get("id")): v for v in vids if str(v.get("id")) in set(cids)}
                st["rows_written"] += dp.save_rows(path, list(got.values()), "backtrack_retry", "", f"{start}-{end}")
                returned.update(got); st["recovered_by_retry"] += len(got); missed -= set(got)
    except dp.QuotaExhausted as e:
        st["status"] = f"stopped: budget used up ({e})"
    except dp.FatalAPIError as e:
        st["status"] = f"stopped: fatal API error ({e})"; code = 2
    except KeyboardInterrupt:
        st["status"] = "stopped: interrupted"; code = 130
    finally:
        st["returned"], st["not_returned"] = len(returned), len(missed)
        st["not_returned_share"] = round(len(missed) / max(1, len(attempted)), 4)
        st["outage_suspected"] = len(attempted) >= 200 and st["not_returned_share"] > dp.OUTAGE_SHARE   # same rule as the panel
        if attempted:
            att = ids[ids["id"].isin(attempted)].assign(returned=lambda d: d["id"].isin(returned.keys()).astype(int))
            os.makedirs(RUN_DIR, exist_ok=True)
            att[["id", "region", "create_date", "returned"]].to_csv(os.path.join(RUN_DIR, "attempted.csv"), index=False)
            g = att.groupby(["region", "create_date"])["returned"].agg(["size", "sum"])
            st["by_region_day"] = {f"{r}|{d}": {"due": int(n), "returned": int(k), "not_returned": int(n - k)}
                                   for (r, d), (n, k) in g.iterrows()}
        st["finished_at"] = dp.utc_now()
        save()
        log.info(f"Done: {st['status']} | {st['returned']} returned ({st['recovered_by_retry']} on retry), "
                 f"{st['not_returned']} not returned | rows written {st['rows_written']} | requests used {budget.used}")
    return code


if __name__ == "__main__":
    sys.exit(main())
