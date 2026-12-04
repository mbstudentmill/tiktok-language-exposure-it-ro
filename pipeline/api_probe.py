"""
API probe (T-03): answers the open technical questions before the daily pull is designed.
RUN BY THE STUDENT ONLY, by hand, in their own terminal.
Keys come from Vault exactly like fetch_videos.py. Hard cap of PROBE_MAX_REQUESTS requests.
Prints and saves AGGREGATES ONLY (counts, hours, true/false): never captions, usernames or video IDs.

  1. favorites_count spelling (D-024)                  -> test_favorites      1-2 requests
  2. delay before new videos appear (D-029)           -> test_delay           4 requests
  3. is_random spreads videos across the day (D-026)  -> test_random          3 requests
  4. how many video IDs fit in one request (D-028)    -> test_id_lookup       3 requests
  5. are the missing pilot videos gone (D-022)    -> test_missing_pilot   what is left

Output: logs/api_probe_<RUN_ID>.md + .json (aggregates), logs/requests_probe_<RUN_ID>.jsonl (local only)
"""
import glob
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from config_vault import TIME_WINDOWS, load_vault_secrets

MAX_REQUESTS = int(os.getenv("PROBE_MAX_REQUESTS", "20"))
QUERY_URL = "https://open.tiktokapis.com/v2/research/video/query/"
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
DATA_2026 = "/app/data"          # restricted_data/raw/2026 (read-only)
DATA_PILOT = "/app/pilot"        # restricted_data/raw/2025_pilot (read-only)
LOG_DIR = "/app/logs"
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
REQ_LOG = os.path.join(LOG_DIR, f"requests_probe_{RUN_ID}.jsonl")
WINDOWS = {w["name"]: w for w in TIME_WINDOWS}

used = 0
quota_hit = False  # set on the first "daily quota exceeded": no further request is ever sent
token = None
results = {"run_id": RUN_ID, "max_requests": MAX_REQUESTS, "tests": {}}


class OutOfBudget(Exception):
    pass


def get_token():
    key, secret = load_vault_secrets()
    r = requests.post(TOKEN_URL, data={"client_key": key, "client_secret": secret,
                                       "grant_type": "client_credentials"}, timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


def call(test, body, fields):
    """One API request. Returns (http_status, error_code, error_message, data). Logged and capped."""
    global used, quota_hit
    if quota_hit:
        raise OutOfBudget("TikTok daily quota exhausted")
    if used >= MAX_REQUESTS:
        raise OutOfBudget()
    used += 1
    time.sleep(0.5)
    t0 = time.monotonic()
    r = requests.post(f"{QUERY_URL}?fields={','.join(fields)}", json=body, timeout=180,
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        payload = r.json()
    except ValueError:
        payload = {}
    err = payload.get("error") or {}
    data = payload.get("data") or {}
    rec = {"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request_no": used,
           "test": test, "http_status": r.status_code, "api_error_code": err.get("code"),
           "api_error_message": (err.get("message") or "")[:300], "api_log_id": err.get("log_id"),
           "n_videos": len(data.get("videos") or []), "has_more": data.get("has_more"),
           "duration_s": round(time.monotonic() - t0, 2)}
    with open(REQ_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  req {used:>2}/{MAX_REQUESTS} {test}: HTTP {r.status_code} {err.get('code')} "
          f"videos={rec['n_videos']} has_more={rec['has_more']}")
    if r.status_code == 429 and err.get("code") != "rate_limit_exceeded":
        quota_hit = True
        raise OutOfBudget("TikTok daily quota exhausted")
    return r.status_code, err.get("code"), rec["api_error_message"], data


def region_body(region, day, extra=None):
    body = {"query": {"and": [{"operation": "IN", "field_name": "region_code", "field_values": [region]}]},
            "start_date": day, "end_date": day, "max_count": 100}
    body.update(extra or {})
    return body


def hour_hist(videos):
    hours = Counter(datetime.fromtimestamp(v["create_time"], timezone.utc).hour
                    for v in videos if v.get("create_time"))
    return {h: hours.get(h, 0) for h in range(24)}


# ---------------------------------------------------------------- 1. saves field spelling
def test_favorites():
    out = {}
    for spelling in ("favorites_count", "favourites_count"):
        status, code, msg, data = call("favorites", region_body("GB", "20260920", {"max_count": 20}),
                                       ["id", "create_time", spelling])
        vids = data.get("videos") or []
        out[spelling] = {"http_status": status, "error_code": code, "error_message": msg,
                         "videos": len(vids), "videos_with_field": sum(spelling in v for v in vids)}
        if status == 200 and out[spelling]["videos_with_field"]:
            break
    return out


# ---------------------------------------------------------------- 2. delay before videos appear
def test_delay():
    out = {}
    for day in ("20260928", "20260927", "20260926", "20260925"):
        status, code, msg, data = call("delay", region_body("GB", day), ["id", "create_time"])
        out[day] = {"http_status": status, "error_code": code, "videos_page1": len(data.get("videos") or []),
                    "has_more": data.get("has_more")}
    return out


# ---------------------------------------------------------------- 3. is_random
def test_random():
    day = "20260920"
    _, _, _, d_default = call("random", region_body("GB", day), ["id", "create_time"])
    _, _, msg1, d_r1 = call("random", region_body("GB", day, {"is_random": True}), ["id", "create_time"])
    _, _, msg2, d_r2 = call("random", region_body("GB", day, {"is_random": True}), ["id", "create_time"])
    ids = [set(v["id"] for v in (d.get("videos") or [])) for d in (d_default, d_r1, d_r2)]
    return {
        "day": day,
        "videos": {"default": len(ids[0]), "random_1": len(ids[1]), "random_2": len(ids[2])},
        "hours_with_videos": {"default": sum(1 for c in hour_hist(d_default.get("videos") or []).values() if c),
                              "random_1": sum(1 for c in hour_hist(d_r1.get("videos") or []).values() if c)},
        "hour_histogram_default": hour_hist(d_default.get("videos") or []),
        "hour_histogram_random_1": hour_hist(d_r1.get("videos") or []),
        "overlap_default_vs_random_1": len(ids[0] & ids[1]),
        "overlap_random_1_vs_random_2": len(ids[1] & ids[2]),
        "random_error_messages": [m for m in (msg1, msg2) if m],
    }


# ---------------------------------------------------------------- 4. IDs per request
def id_body(ids, window):
    return {"query": {"and": [{"operation": "IN", "field_name": "video_id",
                               "field_values": [str(i) for i in ids]}]},
            "start_date": window["start_date"], "end_date": window["end_date"], "max_count": 100}


def load_ids(root, pattern):
    """{(window, region): set(ids)} from CSV file names like <Window>_<Region>_....csv. Reads the id column only."""
    cells, unparsed = {}, 0
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        m = re.match(pattern, os.path.basename(path))
        if not m or m.group(1) not in WINDOWS:
            unparsed += 1
            continue
        try:
            ids = pd.read_csv(path, usecols=["id"], dtype={"id": str})["id"].dropna()
        except (ValueError, KeyError):
            unparsed += 1
            continue
        cells.setdefault((m.group(1), m.group(2)), set()).update(ids.str.replace(r"\.0$", "", regex=True))
    return cells, unparsed


def latest_2026():
    runs = sorted(glob.glob(os.path.join(DATA_2026, "run_*")))
    return runs[-1] if runs else DATA_2026


def test_id_lookup(cells_2026):
    """Known-present IDs from 28 Sep: ask for 100, then 500, then 1000 in one request."""
    window = "Christmas_2024_Pre60"
    pool = sorted(set().union(*(ids for (w, _), ids in cells_2026.items() if w == window)))
    out = {"window": window, "pool": len(pool)}
    for n in (100, 500, 1000):
        if n > len(pool):
            break
        ask = pool[:n]
        status, code, msg, data = call("id_lookup", id_body(ask, WINDOWS[window]), ["id", "create_time"])
        got = set(str(v["id"]) for v in (data.get("videos") or []))
        out[str(n)] = {"http_status": status, "error_code": code, "error_message": msg,
                       "returned_page1": len(got), "matched": len(got & set(ask)),
                       "has_more": data.get("has_more")}
        if status != 200:
            break
    return out


# ---------------------------------------------------------------- 5. missing pilot videos
def test_missing_pilot(cells_2026, cells_pilot):
    """Pilot IDs not seen on 28 Sep: look them up by ID, one request per window, until the cap."""
    seen = set().union(*cells_2026.values()) if cells_2026 else set()
    missing = {}
    for (w, _), ids in cells_pilot.items():
        missing.setdefault(w, set()).update(ids - seen)
    out = {"pilot_unique": len(set().union(*cells_pilot.values())) if cells_pilot else 0,
           "missing_total": sum(len(v) for v in missing.values()), "per_window": {}}
    for w in sorted(missing, key=lambda k: -len(missing[k])):
        ids = sorted(missing[w])
        if not ids:
            continue
        try:
            status, code, msg, data = call("missing_pilot", id_body(ids, WINDOWS[w]), ["id", "create_time"])
        except OutOfBudget as e:
            out["per_window"][w] = {"asked": len(ids), "not_tested": str(e) or "request cap"}
            continue
        got = set(str(v["id"]) for v in (data.get("videos") or []))
        out["per_window"][w] = {"asked": len(ids), "found": len(got & set(ids)),
                                "has_more": data.get("has_more"), "http_status": status, "error_code": code}
    tested = [v for v in out["per_window"].values() if "found" in v]
    out["tested_asked"] = sum(v["asked"] for v in tested)
    out["tested_found"] = sum(v["found"] for v in tested)
    return out


# ---------------------------------------------------------------- lag mode (PROBE_MODE=lag, Q14 / D-042)
LAG_WINDOWS_UNTESTED = ["Christmas_2023_Post30", "Christmas_2023_Pre60", "Easter_2023_Pre30"]


def test_lag():
    """Videos returned per posting day and region (page 1 of 100). A day that is still filling returns
    fewer videos / has_more false; the first fully populated day back from today gives the lag."""
    today = datetime.now(timezone.utc).date()
    out = {}
    for back in range(1, 10):
        day = (today - timedelta(days=back)).strftime("%Y%m%d")
        out[day] = {"days_back": back}
        for region in ("GB", "IT", "RO"):
            status, code, msg, data = call("lag", region_body(region, day), ["id", "create_time"])
            vids = data.get("videos") or []
            out[day][region] = {"http_status": status, "videos_page1": len(vids), "has_more": data.get("has_more"),
                                "hours_covered": sum(1 for c in hour_hist(vids).values() if c)}
    return out


# ---------------------------------------------------------------- stall mode (PROBE_MODE=stall, D-078)
STALL_DAYS = ["20260922", "20260923", "20260929"]   # 22 Sep = positive control (in the panel); 23 + 29 Sep = stalled days


def test_stall():
    """Non-random query (no is_random), GB, one page per day: does the stall also hit non-random queries? 3 requests."""
    out = {}
    for day in STALL_DAYS:
        status, code, msg, data = call("stall", region_body("GB", day), ["id", "create_time"])
        vids = data.get("videos") or []
        out[day] = {"http_status": status, "error_code": code, "videos_page1": len(vids), "has_more": data.get("has_more"),
                    "hours_covered": sum(1 for c in hour_hist(vids).values() if c)}
    return out


def write_reports():
    results["requests_used"] = used
    with open(os.path.join(LOG_DIR, f"api_probe_{RUN_ID}.json"), "w") as f:
        json.dump(results, f, indent=2)
    lines = [f"# API probe {RUN_ID}", "", f"Requests used: {used} of cap {MAX_REQUESTS}", ""]
    for name, res in results["tests"].items():
        lines += [f"## {name}", "```json", json.dumps(res, indent=2), "```", ""]
    with open(os.path.join(LOG_DIR, f"api_probe_{RUN_ID}.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    global token
    token = get_token()
    if os.getenv("PROBE_MODE", "full") == "stall":   # D-078: 3 requests, nothing read from restricted_data
        global MAX_REQUESTS
        MAX_REQUESTS = min(MAX_REQUESTS, len(STALL_DAYS)); results["max_requests"] = MAX_REQUESTS
        try:
            results["tests"]["stall_non_random"] = test_stall()
        except OutOfBudget as e:
            results["tests"]["stall_non_random"] = {"stopped": str(e) or "request cap reached"}
        write_reports()
        print(f"done: {used} requests; report logs/api_probe_{RUN_ID}.md")
        return
    cells_2026, u26 = load_ids(latest_2026(), r"^(.+?_\d{4}_[A-Za-z0-9]+)_([A-Z]{2})_")
    cells_pilot, upi = load_ids(DATA_PILOT, r"^(.+?_\d{4}_[A-Za-z0-9]+)_([A-Z]{2})")
    results["inputs"] = {"cells_2026": len(cells_2026), "unparsed_2026_files": u26,
                         "cells_pilot": len(cells_pilot), "unparsed_pilot_files": upi}
    print("inputs:", results["inputs"])
    if os.getenv("PROBE_MODE", "full") == "lag":
        only = {k: v for k, v in cells_pilot.items() if k[0] in LAG_WINDOWS_UNTESTED}
        tests = [("lag_by_posting_day", test_lag),
                 ("missing_pilot_remaining", lambda: test_missing_pilot(cells_2026, only))]
    else:
        tests = [("1_favorites", test_favorites), ("2_delay", test_delay), ("3_is_random", test_random),
                 ("4_id_lookup", lambda: test_id_lookup(cells_2026)),
                 ("5_missing_pilot", lambda: test_missing_pilot(cells_2026, cells_pilot))]
    for name, fn in tests:
        print(f"== {name}")
        try:
            results["tests"][name] = fn()
        except OutOfBudget as e:
            results["tests"][name] = {"stopped": str(e) or "request cap reached"}
        except Exception as e:  # keep going; record the failure type only
            results["tests"][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        write_reports()
    print(f"done: {used} requests; report logs/api_probe_{RUN_ID}.md")


if __name__ == "__main__":
    main()
