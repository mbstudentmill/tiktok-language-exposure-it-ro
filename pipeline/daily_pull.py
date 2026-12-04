"""
Daily panel pull (T-05 / T-11), version 2 after the independent methods review (2026-09-29).
RUN BY THE STUDENT ONLY, by hand, once per day after the 00:00 UTC quota reset (D-010, D-044).
Keys come from Vault exactly like fetch_videos.py.

One run (decisions D-011, D-013–D-016, D-019, D-020, D-023, D-024, D-026, D-028, D-039–D-042):
  0. Guards: refuse to start after LATEST_START_HOUR UTC (a run must not cross midnight); the starting budget
     subtracts every request already logged today in LOG_DIR (probe, reruns); a discovery budget is reserved
     before tracking starts.
  1. TRACKING: every active or suspect panel video is attempted once per UTC day by `video_id IN`. IDs are packed
     in chunks of up to CHUNK_SIZE spanning at most 28 posting days, queried with a window of posting days ±1
     (the API needs a date window of ≤ 30 days, in UTC). `has_more` is followed. IDs not returned get one retry
     in the same run. Youngest posting days first; old-panel videos after new ones.
  2. Missing videos: a video not returned on a day becomes `suspect` after SUSPECT_AFTER days and is still tracked;
     it becomes `missing` only after MISSING_AFTER consecutive days. first_miss_date / last_seen_date are kept
     (D-020). On a day when more than OUTAGE_SHARE of due videos are not returned, no miss is counted (outage guard).
     Deleting missing videos under the TikTok Terms is a separate logged step (T-13), not done here.
  3. DISCOVERY: `is_random = true` (D-026, D-040) for the posting day TODAY − LAG_DAYS (API lag > 3 days, D-042),
     round-robin GB/IT/RO. A rerun tops up to NEW_PER_REGION instead of adding another batch. Then CATCHUP:
     posting days since DISCOVERY_START that are below target (missed runs) are filled, oldest first, within
     budget, at most CATCHUP_DAYS per run. Errors do not count as empty draws; duplicates are removed within a
     response. Discovery stops for a posting day after DISCOVERY_END (D-053: to 3 Dec).
  4. Leftover quota is not used to add extra tracked videos (D-016).
Every saved row carries measured_at_utc, run_id, mode, query_day and favorites_count (D-023, D-024, D-039).

Files under DATA_DIR = restricted_data/raw/2026:
  panel/registry.csv            one row per tracked video (see REG_COLS)
  panel/old_panel_ids.csv       OPTIONAL: id, region, create_date of 2023/24 panel videos (D-018; D-021 open)
  daily/run_<RUN_ID>/tracking.csv, discovery.csv
Logs under LOG_DIR (aggregates only): daily_<RUN_ID>.log, requests_daily_<RUN_ID>.jsonl, summary_daily_<RUN_ID>.json
Analysis notes: compute exact video age from create_time and measured_at_utc (posting hour differs); de-duplicate
tracking rows by (id, UTC day) keeping the first (a hard kill between saving rows and the registry can repeat a row).
"""
import glob
import json
import logging
import math
import os
import signal
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from config_vault import REGIONS, VIDEO_FIELDS, load_vault_secrets


def _env(name, default, cast=int):
    return cast(os.getenv(name, default))


# ---------------------------------------------------------------- settings (override in docker-compose.yml)
DAILY_REQUEST_LIMIT = _env("DAILY_REQUEST_LIMIT", 1000)
SAFETY_MARGIN = _env("SAFETY_MARGIN", 10)
LAG_DAYS = _env("LAG_DAYS", 7)                     # D-042; set from the lag test (Q14)
NEW_PER_REGION = _env("NEW_PER_REGION", 800)
TRACK_DAYS = _env("TRACK_DAYS", 31)                # D-015; 31 so that age 30 days is bracketed
PANEL_END = _env("PANEL_END", "20261203", str)     # last tracking day (D-053)
DISCOVERY_START = _env("DISCOVERY_START", "20260924", str)   # first posting day to discover (for catch-up)
DISCOVERY_END = _env("DISCOVERY_END", "20261203", str)       # last RUN day with discovery (D-053)
CATCHUP_DAYS = _env("CATCHUP_DAYS", 2)
SUSPECT_AFTER = _env("SUSPECT_AFTER", 2)
MISSING_AFTER = _env("MISSING_AFTER", 6)
OUTAGE_SHARE = _env("OUTAGE_SHARE", 0.05, float)
CHUNK_SIZE = _env("CHUNK_SIZE", 95)
MAX_PAGES = 5
LATEST_START_HOUR = _env("LATEST_START_HOUR", 22)
FORCE_LATE = _env("FORCE_LATE", 0)
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = [5, 15, 30]
SLEEP_BETWEEN = 0.25
DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")

FIELDS = list(dict.fromkeys(VIDEO_FIELDS + ["favorites_count"]))
API = "https://open.tiktokapis.com/v2"
TOKEN_URL = f"{API}/oauth/token/"
QUERY_URL = f"{API}/research/video/query/"

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
NOW = datetime.now(timezone.utc)
TODAY = NOW.date()
PANEL_DIR = os.path.join(DATA_DIR, "panel")
REGISTRY = os.path.join(PANEL_DIR, "registry.csv")
OLD_PANEL = os.path.join(PANEL_DIR, "old_panel_ids.csv")
RUN_DIR = os.path.join(DATA_DIR, "daily", f"run_{RUN_ID}")
REQUEST_LOG = os.path.join(LOG_DIR, f"requests_daily_{RUN_ID}.jsonl")
SUMMARY = os.path.join(LOG_DIR, f"summary_daily_{RUN_ID}.json")
REG_COLS = ["id", "region", "create_date", "query_day", "source", "first_seen_run", "track_until",
            "last_seen_date", "last_attempted_date", "missing_streak", "first_miss_date", "status",
            "missing_since", "last_views", "last_likes", "last_saves"]

log = logging.getLogger("daily")


class QuotaExhausted(Exception):
    pass


class FatalAPIError(Exception):
    pass


# ---------------------------------------------------------------- small helpers
def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ymd(d):
    return d.strftime("%Y%m%d")


def pday(s):
    return datetime.strptime(s, "%Y%m%d").date()


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s UTC | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fmt.converter = time.gmtime
    for h in (logging.FileHandler(os.path.join(LOG_DIR, f"daily_{RUN_ID}.log"), encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def requests_already_used_today():
    """Every request line logged today in LOG_DIR (daily runs, probes, extractor) counts against today's quota."""
    today, n = TODAY.isoformat(), 0
    for path in glob.glob(os.path.join(LOG_DIR, "requests_*.jsonl")):
        if path == REQUEST_LOG:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if f'"ts_utc": "{today}' in line:
                    n += 1
    return n


class Budget:
    def __init__(self, already_used=0):
        self.limit = DAILY_REQUEST_LIMIT - SAFETY_MARGIN - already_used
        self.used = 0

    @property
    def remaining(self):
        return self.limit - self.used


class Token:
    def __init__(self, key, secret):
        self.key, self.secret, self.value, self.expires_at = key, secret, None, 0

    def get(self, force=False):
        if force or self.value is None or time.time() > self.expires_at - 300:
            r = requests.post(TOKEN_URL, data={"client_key": self.key, "client_secret": self.secret,
                                               "grant_type": "client_credentials"}, timeout=60)
            if r.status_code != 200 or "access_token" not in r.text:
                raise FatalAPIError(f"token request failed: HTTP {r.status_code} {r.text[:300]}")
            p = r.json()
            self.value, self.expires_at = p["access_token"], time.time() + int(p.get("expires_in", 7200))
        return self.value


def _log_req(rec):
    with open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call(body, ctx, mode, label, limit=None):
    """One logical request with retries. Returns data dict, or None (client error / gave up).
    `limit`: stop before exceeding this many used requests (used to keep the discovery reserve)."""
    budget, token = ctx["budget"], ctx["token"]
    for attempt in range(1, MAX_RETRIES + 2):
        if budget.remaining <= 0:
            raise QuotaExhausted("local budget used up (safety margin reached)")
        if limit is not None and budget.used >= limit:
            return "RESERVED"
        budget.used += 1
        ctx["request_no"] += 1
        rec = {"ts_utc": utc_now(), "run_id": RUN_ID, "request_no": ctx["request_no"], "mode": mode,
               "label": label, "attempt": attempt}
        t0 = time.monotonic()
        try:
            r = requests.post(f"{QUERY_URL}?fields={','.join(FIELDS)}", json=body, timeout=180,
                              headers={"Authorization": f"Bearer {token.get()}", "Content-Type": "application/json"})
        except requests.RequestException as e:
            rec.update({"outcome": "network_error", "error": str(e)[:300], "budget_remaining": budget.remaining})
            _log_req(rec)
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
            continue
        try:
            payload = r.json()
        except ValueError:
            payload = {}
        err, data = payload.get("error") or {}, payload.get("data") or {}
        rec.update({"http_status": r.status_code, "api_error_code": err.get("code"),
                    "api_error_message": (err.get("message") or "")[:300], "api_log_id": err.get("log_id"),
                    "n_videos": len(data.get("videos") or []), "has_more": data.get("has_more"),
                    "duration_s": round(time.monotonic() - t0, 2), "budget_remaining": budget.remaining})
        code = err.get("code")
        if r.status_code == 200 and code in (None, "ok"):
            rec["outcome"] = "ok"; _log_req(rec); time.sleep(SLEEP_BETWEEN); return data
        if r.status_code == 429 and code == "rate_limit_exceeded":
            rec["outcome"] = "rate_limited_retry"; _log_req(rec); time.sleep(60); continue
        if r.status_code == 429:
            rec["outcome"] = "quota_exhausted"; _log_req(rec); raise QuotaExhausted(f"HTTP 429 {code}")
        if r.status_code == 401:
            rec["outcome"] = "token_refresh_retry"; _log_req(rec)
            if attempt > MAX_RETRIES:
                raise FatalAPIError(f"HTTP 401 {code}")
            token.get(force=True); continue
        if r.status_code == 403:
            rec["outcome"] = "fatal_permission"; _log_req(rec); raise FatalAPIError(f"HTTP 403 {code}")
        if r.status_code >= 500:
            rec["outcome"] = "server_error_retry" if attempt <= MAX_RETRIES else "server_error_gave_up"
            _log_req(rec)
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
            continue
        rec["outcome"] = "client_error_skipped"; _log_req(rec)
        log.error(f"   ❌ {label}: HTTP {r.status_code} {code} {rec['api_error_message']} (skipped)")
        return None
    return None


def save_rows(path, videos, mode, region, day):
    if not videos:
        return 0
    df = pd.DataFrame(videos, dtype=object)          # dtype=object keeps 19-digit IDs exact
    for c in FIELDS:
        if c not in df.columns:
            df[c] = None
    df = df[FIELDS]
    for name, val in (("query_day", day), ("query_region", region), ("mode", mode), ("run_id", RUN_ID),
                      ("measured_at_utc", utc_now())):
        df.insert(0, name, val)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return len(df)


def create_day(video):
    t = video.get("create_time")
    return ymd(datetime.fromtimestamp(int(t), timezone.utc).date()) if t else None


# ---------------------------------------------------------------- registry
def validate_old_panel(old):
    bad = (~old["id"].astype(str).str.fullmatch(r"\d{15,20}")) | (~old["create_date"].astype(str).str.fullmatch(r"\d{8}"))
    if "region" in old.columns:
        bad |= ~old["region"].isin(REGIONS)
    if bad.any():
        raise SystemExit(f"STOP: old_panel_ids.csv has {int(bad.sum())} invalid rows (id must be digits, create_date "
                         f"YYYYMMDD, region in {REGIONS}). Nothing was requested.")


def load_registry():
    reg = pd.read_csv(REGISTRY, dtype=str, keep_default_na=False) if os.path.exists(REGISTRY) \
        else pd.DataFrame(columns=REG_COLS)
    for c in REG_COLS:
        if c not in reg.columns:
            reg[c] = ""
    if os.path.exists(OLD_PANEL):
        old = pd.read_csv(OLD_PANEL, dtype=str, keep_default_na=False)
        validate_old_panel(old)
        new = old[~old["id"].isin(reg["id"])]
        if len(new):
            add = pd.DataFrame({c: "" for c in REG_COLS}, index=range(len(new)))
            add["id"], add["create_date"] = new["id"].values, new["create_date"].values
            add["region"] = new["region"].values if "region" in new.columns else ""
            add["source"], add["first_seen_run"], add["track_until"] = "old_panel", RUN_ID, PANEL_END
            add["missing_streak"], add["status"] = "0", "active"
            reg = pd.concat([reg, add], ignore_index=True)
    return reg[REG_COLS]


def save_registry(reg):
    os.makedirs(PANEL_DIR, exist_ok=True)
    tmp = REGISTRY + ".tmp"
    reg[REG_COLS].to_csv(tmp, index=False)
    os.replace(tmp, REGISTRY)


def due_for_tracking(reg):
    today = ymd(TODAY)
    d = reg[reg["status"].isin(["active", "suspect"]) & (reg["track_until"] >= today)
            & (reg["last_attempted_date"] != today) & (reg["create_date"] < today)]
    # new videos first (youngest posting day first), old panel last
    return d.assign(_old=(d["source"] == "old_panel").astype(int)).sort_values(["_old", "create_date"],
                                                                                ascending=[True, False])


def pack_chunks(due):
    """Chunks of ≤CHUNK_SIZE IDs spanning ≤28 posting days; window = posting days ±1 (≤30 days, UTC)."""
    chunks, cur = [], []
    for vid, day in zip(due["id"], due["create_date"]):
        if cur and (len(cur) >= CHUNK_SIZE or abs((pday(cur[0][1]) - pday(day)).days) > 27):
            chunks.append(cur); cur = []
        cur.append((vid, day))
    if cur:
        chunks.append(cur)
    out = []
    for c in chunks:
        days = [pday(d) for _, d in c]
        out.append(([v for v, _ in c], ymd(min(days) - timedelta(days=1)), ymd(max(days) + timedelta(days=1))))
    return out


def request_ids(ids, start, end, ctx, label, limit):
    """All pages for one ID chunk. Returns (videos, pages, has_more_left) or ('RESERVED', ...)."""
    body = {"query": {"and": [{"operation": "IN", "field_name": "video_id", "field_values": ids}]},
            "start_date": start, "end_date": end, "max_count": 100}
    videos, pages = [], 0
    while pages < MAX_PAGES:
        data = call(body, ctx, "tracking", label, limit)
        if data == "RESERVED":
            return "RESERVED", pages, True
        if data is None:
            return None, pages, True
        pages += 1
        videos += data.get("videos") or []
        if not data.get("has_more"):
            return videos, pages, False
        body["cursor"], body["search_id"] = data.get("cursor"), data.get("search_id")
    return videos, pages, True


# ---------------------------------------------------------------- phase 1: tracking
def phase_tracking(ctx):
    reg, budget, state = ctx["reg"], ctx["budget"], ctx["state"]
    due = due_for_tracking(reg)
    chunks = pack_chunks(due)
    limit = budget.used + max(0, budget.remaining - ctx["discovery_reserve"])
    s = state["tracking"] = {"due_videos": int(len(due)), "chunks": len(chunks), "requests_used": 0, "returned": 0,
                             "recovered_by_retry": 0, "not_returned": 0, "chunks_skipped_error": 0,
                             "chunks_left_for_reserve": 0, "outage_guard": False, "chunk_log": [],
                             "changed_counts_share": {}}
    log.info(f"=== TRACKING: {len(due)} due, {len(chunks)} chunks, tracking budget {limit - budget.used} "
             f"(discovery reserve {ctx['discovery_reserve']}) ===")
    path = os.path.join(RUN_DIR, "tracking.csv")
    today = ymd(TODAY)
    returned, attempted, missed = {}, set(), set()
    for n, (ids, start, end) in enumerate(chunks):
        used0 = budget.used
        vids, pages, more = request_ids(ids, start, end, ctx, f"track {start}-{end} #{n}", limit)
        s["requests_used"] += budget.used - used0
        if vids == "RESERVED":
            s["chunks_left_for_reserve"] = len(chunks) - n
            log.warning(f"   ⚠️ tracking stopped to keep the discovery reserve: {len(chunks) - n} chunks wait")
            break
        if vids is None:
            s["chunks_skipped_error"] += 1
            continue
        got = {str(v.get("id")): v for v in vids if str(v.get("id")) in set(ids)}
        save_rows(path, list(got.values()), "tracking", "", f"{start}-{end}")
        returned.update(got)
        attempted.update(ids)
        missed.update(set(ids) - set(got))
        s["chunk_log"].append({"window": f"{start}-{end}", "ids": len(ids), "returned": len(got), "pages": pages,
                               "has_more_left": more})
    # one retry for IDs not returned, packed again
    if missed:
        retry = due[due["id"].isin(missed)]
        for n, (ids, start, end) in enumerate(pack_chunks(retry)):
            used0 = budget.used
            vids, pages, more = request_ids(ids, start, end, ctx, f"retry {start}-{end} #{n}", limit)
            s["requests_used"] += budget.used - used0
            if vids in ("RESERVED", None):
                break
            got = {str(v.get("id")): v for v in vids if str(v.get("id")) in set(ids)}
            save_rows(path, list(got.values()), "tracking_retry", "", f"{start}-{end}")
            returned.update(got)
            s["recovered_by_retry"] += len(got)
            missed -= set(got)
    s["returned"], s["not_returned"] = len(returned), len(missed)
    # outage guard: too many misses today -> do not count misses
    share = len(missed) / max(1, len(attempted))
    s["not_returned_share"] = round(share, 4)
    count_misses = not (len(attempted) >= 200 and share > OUTAGE_SHARE)
    if not count_misses:
        s["outage_guard"] = True
        log.warning(f"   ⚠️ {share:.1%} of tracked videos not returned today: outage suspected, misses NOT counted")
    # update registry
    idx = reg["id"].isin(attempted)
    reg.loc[idx, "last_attempted_date"] = today
    hit = reg["id"].isin(returned.keys())
    changed = Counter(); total = Counter()
    for i in reg.index[hit]:
        v = returned[reg.at[i, "id"]]
        new = (str(v.get("view_count", "")), str(v.get("like_count", "")), str(v.get("favorites_count", "")))
        old = (reg.at[i, "last_views"], reg.at[i, "last_likes"], reg.at[i, "last_saves"])
        region = reg.at[i, "region"] or "?"
        if old != ("", "", ""):
            total[region] += 1
            changed[region] += int(new != old)
        reg.at[i, "last_views"], reg.at[i, "last_likes"], reg.at[i, "last_saves"] = new
    reg.loc[hit, ["last_seen_date", "missing_streak", "first_miss_date"]] = [today, "0", ""]
    reg.loc[hit & (reg["status"] == "suspect"), "status"] = "active"
    s["changed_counts_share"] = {r: round(changed[r] / total[r], 3) for r in total}   # archive-lag check (D-029)
    if count_misses:
        miss = reg["id"].isin(missed)
        streak = reg.loc[miss, "missing_streak"].replace("", "0").astype(int) + 1
        reg.loc[miss, "missing_streak"] = streak.astype(str)
        reg.loc[miss & (reg["first_miss_date"] == ""), "first_miss_date"] = today
        st = reg["missing_streak"].replace("", "0").astype(int)
        reg.loc[miss & (st >= SUSPECT_AFTER) & (reg["status"] == "active"), "status"] = "suspect"
        newly = miss & (st >= MISSING_AFTER) & (reg["status"] != "missing")
        reg.loc[newly, "status"] = "missing"
        reg.loc[newly, "missing_since"] = reg.loc[newly, "first_miss_date"]
        s["marked_missing"] = int(newly.sum())
        s["suspect_now"] = int((reg["status"] == "suspect").sum())
    save_registry(reg)
    write_summary(ctx)
    log.info(f"   ✅ tracking: {s['returned']} returned ({s['recovered_by_retry']} on retry), {s['not_returned']} "
             f"not returned ({share:.1%}), {s.get('marked_missing', 0)} marked missing, {s['requests_used']} requests")


# ---------------------------------------------------------------- phase 2: discovery
def discover_day(ctx, day, label):
    reg, budget, state = ctx["reg"], ctx["budget"], ctx["state"]
    cap = max(5, math.ceil(NEW_PER_REGION / 30) + 5)
    already = reg[(reg["source"] == "discovery") & (reg["query_day"] == day)].groupby("region").size().to_dict()
    ds = state["discovery"].setdefault(day, {"kind": label, "per_region_target": NEW_PER_REGION,
                                             "request_cap": cap, "regions": {}})
    for r in REGIONS:
        ds["regions"].setdefault(r, {"already_registered": int(already.get(r, 0)), "requests": 0, "draws_ok": 0,
                                     "errors": 0, "returned": 0, "dup_registry": 0, "dup_within_response": 0,
                                     "new": 0, "outside_target_day": 0, "hours": [0] * 24, "empty_streak": 0,
                                     "stop": ""})
    known = set(reg["id"])
    path = os.path.join(RUN_DIR, "discovery.csv")
    open_regions = [r for r in REGIONS]
    while open_regions:
        for r in list(open_regions):
            rs = ds["regions"][r]
            have = rs["already_registered"] + rs["new"]
            stop = ("target reached" if have >= NEW_PER_REGION else "request cap" if rs["requests"] >= cap
                    else "3 draws without new videos" if rs["empty_streak"] >= 3
                    else "too many errors" if rs["errors"] >= 5 else "")
            if stop:
                rs["stop"] = stop; open_regions.remove(r); continue
            body = {"query": {"and": [{"operation": "IN", "field_name": "region_code", "field_values": [r]}]},
                    "start_date": day, "end_date": day, "max_count": 100, "is_random": True}
            used0 = budget.used
            data = call(body, ctx, "discovery", f"discover {r} {day}")
            rs["requests"] += budget.used - used0
            if data is None:
                rs["errors"] += 1                  # errors are not empty draws
                continue
            vids = data.get("videos") or []
            rs["draws_ok"] += 1
            rs["returned"] += len(vids)
            seen_here, fresh = set(), []
            for v in vids:
                vid = str(v.get("id"))
                if vid in seen_here:
                    rs["dup_within_response"] += 1; continue
                seen_here.add(vid)
                if vid in known:
                    rs["dup_registry"] += 1; continue
                fresh.append(v)
            fresh = fresh[:max(0, NEW_PER_REGION - have)]
            rs["empty_streak"] = 0 if fresh else rs["empty_streak"] + 1
            if not fresh:
                continue
            save_rows(path, fresh, "discovery", r, day)
            rows = []
            for v in fresh:
                cd = create_day(v) or day
                if cd != day:
                    rs["outside_target_day"] += 1
                if v.get("create_time"):
                    rs["hours"][datetime.fromtimestamp(int(v["create_time"]), timezone.utc).hour] += 1
                row = {c: "" for c in REG_COLS}
                row.update({"id": str(v.get("id")), "region": v.get("region_code") or r, "create_date": cd,
                            "query_day": day, "source": "discovery", "first_seen_run": RUN_ID,
                            "track_until": ymd(pday(cd) + timedelta(days=TRACK_DAYS)), "last_seen_date": ymd(TODAY),
                            "last_attempted_date": ymd(TODAY), "missing_streak": "0", "status": "active",
                            "last_views": str(v.get("view_count", "")), "last_likes": str(v.get("like_count", "")),
                            "last_saves": str(v.get("favorites_count", ""))})
                rows.append(row)
            ctx["reg"] = reg = pd.concat([reg, pd.DataFrame(rows, columns=REG_COLS)], ignore_index=True)
            known.update(x["id"] for x in rows)
            rs["new"] += len(rows)
            save_registry(reg)                      # after every accepted draw: nothing is lost on a stop
        write_summary(ctx)
    for r, rs in ds["regions"].items():
        # capture-recapture style hint: share of returned videos already known (rises as the day's pool is exhausted)
        rs["dup_share"] = round(rs["dup_registry"] / rs["returned"], 3) if rs["returned"] else None
        log.info(f"   ✅ {label} {day} {r}: +{rs['new']} (had {rs['already_registered']}), {rs['requests']} requests, "
                 f"dup share {rs['dup_share']}, stop: {rs['stop']}")


def phase_discovery(ctx):
    ctx["state"]["discovery"] = {}
    if ymd(TODAY) > DISCOVERY_END:
        log.info(f"Discovery ended ({DISCOVERY_END}); tracking only.")
        return
    target = ymd(TODAY - timedelta(days=LAG_DAYS))
    log.info(f"=== DISCOVERY: posting day {target} (lag {LAG_DAYS} d), budget {ctx['budget'].remaining} ===")
    discover_day(ctx, target, "regular")
    # catch-up: posting days since DISCOVERY_START below target (missed runs), oldest first
    reg = ctx["reg"]
    counts = reg[reg["source"] == "discovery"].groupby(["query_day", "region"]).size()
    days, d = [], pday(DISCOVERY_START)
    while d < pday(target):
        dd = ymd(d)
        if any(counts.get((dd, r), 0) < NEW_PER_REGION for r in REGIONS):
            days.append(dd)
        d += timedelta(days=1)
    ctx["state"]["catchup_days_open"] = days
    for dd in days[:CATCHUP_DAYS]:
        if ctx["budget"].remaining < 3 * (math.ceil(NEW_PER_REGION / 30) + 5):
            log.info("   catch-up skipped: not enough budget left today"); break
        log.info(f"--- CATCH-UP posting day {dd} ---")
        discover_day(ctx, dd, "catchup")


# ---------------------------------------------------------------- summary / checks
def write_summary(ctx):
    b, st = ctx["budget"], ctx["state"]
    out = dict(st)
    out.update({"run_id": RUN_ID, "updated_at": utc_now(),
                "budget": {"daily_limit": DAILY_REQUEST_LIMIT, "safety_margin": SAFETY_MARGIN,
                           "already_used_today_before_run": ctx["already_used"], "used": b.used,
                           "remaining": b.remaining}})
    write_json_atomic(SUMMARY, out)


def steady_state_check(reg):
    """D-016: load once tracking is full (TRACK_DAYS − LAG_DAYS + 1 tracked posting days), incl. the old panel."""
    tracked_days = TRACK_DAYS - LAG_DAYS + 1
    new_tracked = NEW_PER_REGION * len(REGIONS) * tracked_days
    old = reg[reg["source"] == "old_panel"]
    old_req = len(pack_chunks(old.sort_values("create_date"))) if len(old) else 0
    new_req = math.ceil(new_tracked / CHUNK_SIZE) + tracked_days      # + ≥1 per posting-day boundary
    disc = len(REGIONS) * (math.ceil(NEW_PER_REGION / 30) + 5)
    total = new_req + old_req + disc
    return {"tracked_posting_days": tracked_days, "new_videos_tracked": new_tracked, "new_tracking_requests": new_req,
            "old_panel_videos": int(len(old)), "old_panel_requests": old_req, "discovery_requests_max": disc,
            "total_max": total, "fits_quota": total <= DAILY_REQUEST_LIMIT - SAFETY_MARGIN}


def main():
    setup_logging()
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    if NOW.hour >= LATEST_START_HOUR and not FORCE_LATE:
        log.error(f"STOP: it is {NOW:%H:%M} UTC. A run must not cross 00:00 UTC (quota reset). Start after "
                  f"00:00 UTC, or set FORCE_LATE=1.")
        return 3
    if ymd(TODAY) > PANEL_END:
        log.info(f"Collection period ended ({PANEL_END}). Nothing to do.")
        return 0
    os.makedirs(RUN_DIR, exist_ok=True)
    already = requests_already_used_today()
    reg = load_registry()
    ctx = {"reg": reg, "budget": Budget(already), "already_used": already, "request_no": 0, "token": None,
           "discovery_reserve": 0 if ymd(TODAY) > DISCOVERY_END else len(REGIONS) * (math.ceil(NEW_PER_REGION / 30) + 5),
           "state": {"status": "running", "started_at": utc_now(),
                     "settings": {k: globals()[k] for k in ("LAG_DAYS", "NEW_PER_REGION", "TRACK_DAYS", "PANEL_END",
                                  "DISCOVERY_START", "DISCOVERY_END", "CATCHUP_DAYS", "SUSPECT_AFTER",
                                  "MISSING_AFTER", "OUTAGE_SHARE", "CHUNK_SIZE")},
                     "steady_state": steady_state_check(reg)}}
    log.info("=" * 70)
    log.info(f"Daily panel pull v2 | run {RUN_ID} | UTC day {TODAY} | requests already used today: {already}")
    log.info(f"Settings: {ctx['state']['settings']}")
    log.info(f"Steady-state check (D-016): {ctx['state']['steady_state']}")
    if not ctx["state"]["steady_state"]["fits_quota"]:
        log.warning("⚠️ at full load the plan does not fit the quota: lower NEW_PER_REGION or the old panel")
    write_summary(ctx)
    code = 0
    try:
        k, sec = load_vault_secrets()
        ctx["token"] = Token(k, sec)
        ctx["token"].get()
        phase_tracking(ctx)
        phase_discovery(ctx)
        ctx["state"]["status"] = "finished"
        ctx["state"]["leftover_requests"] = ctx["budget"].remaining
        log.info(f"Leftover requests not used (D-016): {ctx['budget'].remaining}")
    except QuotaExhausted as e:
        ctx["state"]["status"] = f"stopped: quota exhausted ({e})"; log.warning(f"🛑 {ctx['state']['status']}")
    except FatalAPIError as e:
        ctx["state"]["status"] = f"stopped: fatal API error ({e})"; log.error(f"🛑 {ctx['state']['status']}"); code = 2
    except KeyboardInterrupt:
        ctx["state"]["status"] = "stopped: interrupted"; log.warning("🛑 interrupted - everything saved is kept")
        code = 130
    finally:
        reg = ctx["reg"]                            # always the latest registry (incl. discovery so far)
        save_registry(reg)
        ctx["state"]["finished_at"] = utc_now()
        ctx["state"]["registry"] = {"videos": int(len(reg)), **{s: int((reg["status"] == s).sum())
                                                                for s in ("active", "suspect", "missing")}}
        write_summary(ctx)
        log.info(f"Done: {ctx['state']['status']} | requests used {ctx['budget'].used} | registry {ctx['state']['registry']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
