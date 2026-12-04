"""
TikTok Research API extraction - 2026 run.

Based on the Nov 2025 pilot's fetch_videos.py (Nov 2025 pilot, unmodified copy in
original_copies/). Changes for 2026:
  - Daily quota (1,000 requests) is split evenly: every region x window query gets the
    same number of pages in pass 1; leftover quota is shared evenly in pass 2.
  - Every page is appended to the CSV as soon as it arrives (nothing lost on a crash).
  - Quota exhaustion (HTTP 429) stops the whole run cleanly instead of silently
    producing empty queries.
  - Retries with backoff on 5xx / network errors; token refreshed before it expires.
  - Empty pages no longer end a query while TikTok reports has_more = true.
  - Full audit trail in LOG_DIR: human-readable run log, one JSON line per API request,
    and a run summary rewritten after every page.
  - IDs kept exact (the pilot wrote music_id as a float, e.g. 7.29e+18, losing digits).
"""
import hashlib
import json
import logging
import os
import platform
import signal
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from config_vault import *

# TikTok Research API endpoint
API_BASE_URL = "https://open.tiktokapis.com/v2"
TOKEN_URL = f"{API_BASE_URL}/oauth/token/"
QUERY_URL = f"{API_BASE_URL}/research/video/query/"

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RUN_DATA_DIR = os.path.join(OUTPUT_DIR, f"run_{RUN_ID}")
RUN_LOG = os.path.join(LOG_DIR, f"run_{RUN_ID}.log")
REQUEST_LOG = os.path.join(LOG_DIR, f"requests_{RUN_ID}.jsonl")
SUMMARY_FILE = os.path.join(LOG_DIR, f"run_summary_{RUN_ID}.json")

log = logging.getLogger("extraction")


class QuotaExhausted(Exception):
    """TikTok says the daily request quota is used up."""


class FatalAPIError(Exception):
    """Access problem that will not fix itself (bad credentials, missing permission)."""


# === Helpers: logging ===
def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s UTC | %(levelname)-7s | %(message)s",
                                  "%Y-%m-%d %H:%M:%S")
    formatter.converter = time.gmtime
    for handler in (logging.FileHandler(RUN_LOG, encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def log_request(record):
    with open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# === Quota budget ===
class Budget:
    def __init__(self):
        self.limit = DAILY_REQUEST_LIMIT - SAFETY_MARGIN
        self.used = 0

    @property
    def remaining(self):
        return self.limit - self.used


# === Access token (valid ~2 hours; refreshed 5 minutes before expiry) ===
class Token:
    def __init__(self, client_key, client_secret):
        self.client_key = client_key
        self.client_secret = client_secret
        self.value = None
        self.expires_at = 0

    def get(self, force=False):
        if force or self.value is None or time.time() > self.expires_at - 300:
            response = requests.post(TOKEN_URL, data={
                "client_key": self.client_key,
                "client_secret": self.client_secret,
                "grant_type": "client_credentials",
            }, timeout=60)
            if response.status_code != 200 or "access_token" not in response.text:
                # Response text never contains the secret; safe to log
                raise FatalAPIError(f"Failed to get access token: HTTP {response.status_code} {response.text[:500]}")
            payload = response.json()
            self.value = payload["access_token"]
            self.expires_at = time.time() + int(payload.get("expires_in", 7200))
            log.info(f"🔑 Access token obtained (valid {payload.get('expires_in', '?')}s)")
        return self.value


# === One region x window query ===
class Query:
    def __init__(self, window, region):
        self.window_name = window["name"]
        self.start_date = window["start_date"]
        self.end_date = window["end_date"]
        self.region = region
        self.key = f"{self.window_name}_{region}"
        self.csv_path = os.path.join(RUN_DATA_DIR, f"{self.key}_all_videos.csv")
        self.search_id = None
        self.cursor = 0
        self.has_more = True
        self.failed = False
        self.requests = 0          # API calls made, including retries
        self.pages = 0             # successful pages
        self.empty_pages = 0
        self.videos_written = 0
        self.ids = set()
        self.duplicate_ids = 0
        self.unexpected_fields = set()
        self.stop_reason = "not started"
        self.errors = []
        self.started_at = None
        self.finished_at = None

    def to_dict(self):
        return {
            "window": self.window_name, "region": self.region,
            "start_date": self.start_date, "end_date": self.end_date,
            "csv_file": os.path.basename(self.csv_path),
            "requests": self.requests, "pages": self.pages, "empty_pages": self.empty_pages,
            "videos_written": self.videos_written, "unique_ids": len(self.ids),
            "duplicate_ids": self.duplicate_ids,
            "has_more_remaining": self.has_more and not self.failed,
            "last_cursor": self.cursor, "search_id": self.search_id,
            "stop_reason": self.stop_reason,
            "unexpected_fields": sorted(self.unexpected_fields),
            "errors": self.errors,
            "started_at": self.started_at, "finished_at": self.finished_at,
        }


def request_page(q, token, budget, pass_no, state):
    """Fetch the next page for q. Returns the API 'data' dict, or None if the query must stop."""
    body = {
        "query": {"and": [{"operation": "IN", "field_name": "region_code", "field_values": [q.region]}]},
        "start_date": q.start_date,
        "end_date": q.end_date,
        "max_count": 100,
        "cursor": q.cursor,
    }
    if q.search_id:
        body["search_id"] = q.search_id
    url = f"{QUERY_URL}?fields={','.join(VIDEO_FIELDS)}"

    for attempt in range(1, MAX_RETRIES + 2):
        if budget.remaining <= 0:
            raise QuotaExhausted("Local budget used up (safety margin reached)")
        budget.used += 1
        q.requests += 1
        state["request_no"] += 1
        record = {
            "ts_utc": utc_now(), "run_id": RUN_ID, "request_no": state["request_no"],
            "pass": pass_no, "query": q.key, "page_no": q.pages + 1, "attempt": attempt,
            "cursor_sent": q.cursor, "search_id_sent": q.search_id,
        }
        t0 = time.monotonic()
        try:
            response = requests.post(url, headers={
                "Authorization": f"Bearer {token.get()}",
                "Content-Type": "application/json",
            }, json=body, timeout=180)
        except requests.RequestException as e:
            record.update({"outcome": "network_error", "error": str(e)[:500],
                           "duration_s": round(time.monotonic() - t0, 2),
                           "budget_remaining": budget.remaining})
            log_request(record)
            log.warning(f"   🌐 Network error on {q.key} (attempt {attempt}): {e}")
            q.errors.append({"ts_utc": record["ts_utc"], "type": "network_error", "detail": str(e)[:300]})
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
            continue

        try:
            payload = response.json()
        except ValueError:
            payload = {}
        error = payload.get("error") or {}
        data = payload.get("data") or {}
        record.update({
            "http_status": response.status_code,
            "api_error_code": error.get("code"),
            "api_error_message": error.get("message"),
            "api_log_id": error.get("log_id"),
            "n_videos": len(data.get("videos") or []),
            "cursor_returned": data.get("cursor"),
            "has_more": data.get("has_more"),
            "search_id_returned": data.get("search_id"),
            "duration_s": round(time.monotonic() - t0, 2),
            "budget_remaining": budget.remaining,
        })

        if response.status_code == 200 and error.get("code") in (None, "ok"):
            record["outcome"] = "ok"
            log_request(record)
            return data

        code = error.get("code")
        detail = f"HTTP {response.status_code} {code}: {error.get('message') or response.text[:300]}"
        q.errors.append({"ts_utc": record["ts_utc"], "type": code or "http_error", "detail": detail[:300]})

        if response.status_code == 429 and code == "rate_limit_exceeded":
            record["outcome"] = "rate_limited_retry"
            log_request(record)
            log.warning(f"   ⏳ Per-second rate limit hit on {q.key}; waiting 60s")
            time.sleep(60)
            continue
        if response.status_code == 429:
            record["outcome"] = "quota_exhausted"
            log_request(record)
            raise QuotaExhausted(detail)
        if response.status_code == 401:
            record["outcome"] = "token_refresh_retry"
            log_request(record)
            if attempt > MAX_RETRIES:
                raise FatalAPIError(detail)
            log.warning(f"   🔑 Token rejected on {q.key}; refreshing")
            token.get(force=True)
            continue
        if response.status_code == 403:
            record["outcome"] = "fatal_permission"
            log_request(record)
            raise FatalAPIError(detail)
        if response.status_code >= 500:
            record["outcome"] = "server_error_retry" if attempt <= MAX_RETRIES else "server_error_gave_up"
            log_request(record)
            log.warning(f"   🔁 {detail} on {q.key} (attempt {attempt})")
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS[attempt - 1])
            continue

        # 400-type errors (e.g. invalid params / expired search_id): retrying will not help
        record["outcome"] = "client_error_gave_up"
        log_request(record)
        log.error(f"   ❌ {detail} on {q.key}; stopping this query")
        return None

    log.error(f"   ❌ {q.key}: gave up after {MAX_RETRIES + 1} attempts")
    return None


def append_page(q, videos):
    for video in videos:
        q.unexpected_fields.update(set(video) - set(VIDEO_FIELDS))
    # dtype=object keeps 19-digit IDs as exact integers
    df = pd.DataFrame(videos, dtype=object)
    for field in VIDEO_FIELDS:
        if field not in df.columns:
            df[field] = None
    df = df[VIDEO_FIELDS]
    df.to_csv(q.csv_path, mode="a", header=not os.path.exists(q.csv_path), index=False)
    q.videos_written += len(df)
    for video_id in df["id"]:
        if video_id in q.ids:
            q.duplicate_ids += 1
        else:
            q.ids.add(video_id)


def run_query(q, max_pages, token, budget, pass_no, state):
    if max_pages <= 0 or not q.has_more or q.failed:
        return
    if q.started_at is None:
        q.started_at = utc_now()
    q.finished_at = None
    log.info(f"📥 [pass {pass_no}] {q.key} | {q.start_date}-{q.end_date} | "
             f"up to {max_pages} pages | budget left {budget.remaining}")
    pages_this_pass = 0
    while q.has_more and pages_this_pass < max_pages:
        data = request_page(q, token, budget, pass_no, state)
        if data is None:
            q.failed = True
            q.stop_reason = "error (see errors)"
            break
        videos = data.get("videos") or []
        pages_this_pass += 1
        q.pages += 1
        q.cursor = data.get("cursor", q.cursor)
        q.search_id = data.get("search_id") or q.search_id
        q.has_more = bool(data.get("has_more"))
        if videos:
            append_page(q, videos)
        else:
            q.empty_pages += 1
        write_summary(state)
        time.sleep(SLEEP_INTERVAL)

    if not q.failed:
        q.stop_reason = "page cap reached (more available)" if q.has_more else "complete (no more results)"
    q.finished_at = utc_now()
    log.info(f"   ✅ {q.key}: {q.videos_written} videos ({len(q.ids)} unique), "
             f"{q.pages} pages, {q.requests} requests - {q.stop_reason}")
    write_summary(state)


def write_summary(state):
    queries = state["queries"]
    summary = {
        "run_id": RUN_ID,
        "status": state["status"],
        "started_at": state["started_at"],
        "updated_at": utc_now(),
        "data_dir_host": "restricted_data/raw/2026/" + os.path.basename(RUN_DATA_DIR),
        "budget": {"daily_limit": DAILY_REQUEST_LIMIT, "safety_margin": SAFETY_MARGIN,
                   "used": state["budget"].used, "remaining": state["budget"].remaining},
        "totals": {
            "videos_written": sum(q.videos_written for q in queries),
            "unique_ids": sum(len(q.ids) for q in queries),
            "requests": sum(q.requests for q in queries),
        },
        "stop_message": state.get("stop_message"),
        "queries": [q.to_dict() for q in queries],
    }
    write_json_atomic(SUMMARY_FILE, summary)


def log_run_header():
    log.info("=" * 78)
    log.info(f"TikTok Research API extraction | run {RUN_ID}")
    log.info("=" * 78)
    log.info(f"Python {platform.python_version()} | pandas {pd.__version__} | requests {requests.__version__}")
    log.info(f"fetch_videos.py sha256 {sha256_of(__file__)}")
    log.info(f"config_vault.py sha256 {sha256_of(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config_vault.py'))}")
    log.info(f"Regions: {REGIONS}")
    log.info(f"Windows: {[w['name'] + ' ' + w['start_date'] + '-' + w['end_date'] for w in TIME_WINDOWS]}")
    log.info(f"Fields ({len(VIDEO_FIELDS)}): {VIDEO_FIELDS}")
    log.info(f"Budget: {DAILY_REQUEST_LIMIT} - {SAFETY_MARGIN} margin | pass-1 cap {MAX_PAGES_PER_QUERY} pages/query")
    log.info(f"Data  -> {RUN_DATA_DIR} (host: restricted_data/raw/2026)")
    log.info(f"Logs  -> {RUN_LOG}, {REQUEST_LOG}, {SUMMARY_FILE}")


def handle_sigterm(signum, frame):
    raise KeyboardInterrupt("SIGTERM received (docker stop)")


if __name__ == "__main__":
    setup_logging()
    signal.signal(signal.SIGTERM, handle_sigterm)
    os.makedirs(RUN_DATA_DIR, exist_ok=True)
    log_run_header()

    budget = Budget()
    queries = [Query(w, r) for w in TIME_WINDOWS for r in REGIONS]
    state = {"queries": queries, "budget": budget, "status": "running",
             "started_at": utc_now(), "request_no": 0}
    write_summary(state)
    exit_code = 0

    try:
        client_key, client_secret = load_vault_secrets()
        token = Token(client_key, client_secret)
        token.get()

        # Pass 1: round-robin, ROUND_PAGES pages per query per round, up to
        # MAX_PAGES_PER_QUERY each. Every cell grows together, so an early stop
        # (quota, crash) still leaves the 3x3 grid balanced.
        log.info(f"=== PASS 1: {len(queries)} queries, up to {MAX_PAGES_PER_QUERY} pages each, "
                 f"{ROUND_PAGES} per round ===")
        round_no = 1
        while True:
            open_queries = [q for q in queries if q.has_more and not q.failed and q.pages < MAX_PAGES_PER_QUERY]
            if not open_queries:
                break
            log.info(f"--- Pass 1, round {round_no}: {len(open_queries)} open queries ---")
            for q in open_queries:
                run_query(q, min(ROUND_PAGES, MAX_PAGES_PER_QUERY - q.pages), token, budget, 1, state)
            round_no += 1

        # Pass 2: share leftover quota evenly (same round-robin) among queries that still have more
        round_no = 1
        while budget.remaining > 0:
            open_queries = [q for q in queries if q.has_more and not q.failed]
            share = min(ROUND_PAGES, budget.remaining // len(open_queries)) if open_queries else 0
            if share == 0:
                log.info(f"No further even share possible ({budget.remaining} requests left, "
                         f"{len(open_queries)} open queries). Stopping.")
                break
            log.info(f"--- Pass 2, round {round_no}: {len(open_queries)} open queries, {share} pages each ---")
            for q in open_queries:
                run_query(q, share, token, budget, 2, state)
            round_no += 1

        state["status"] = "finished"
    except QuotaExhausted as e:
        state["status"] = "stopped: daily quota exhausted"
        state["stop_message"] = str(e)
        log.warning(f"🛑 Daily quota exhausted - stopping cleanly. {e}")
    except FatalAPIError as e:
        state["status"] = "stopped: fatal API/access error"
        state["stop_message"] = str(e)
        log.error(f"🛑 Fatal access error - check the API project/credentials. {e}")
        exit_code = 2
    except KeyboardInterrupt as e:
        state["status"] = "stopped: interrupted"
        state["stop_message"] = str(e) or "KeyboardInterrupt"
        log.warning(f"🛑 Interrupted - all pages fetched so far are saved. {e}")
        exit_code = 130
    except Exception as e:
        state["status"] = "crashed"
        state["stop_message"] = repr(e)
        log.exception("💥 Unexpected error - all pages fetched so far are saved")
        exit_code = 1
    finally:
        for q in queries:
            if q.stop_reason == "not started" or (q.started_at and not q.finished_at):
                q.stop_reason = f"not finished ({state['status']})"
        write_summary(state)
        log.info("=" * 78)
        log.info(f"RUN {RUN_ID} {state['status'].upper()}")
        log.info(f"Requests used: {budget.used} / {budget.limit}")
        log.info(f"Videos written: {sum(q.videos_written for q in queries)} "
                 f"({sum(len(q.ids) for q in queries)} unique)")
        for q in queries:
            log.info(f"   {q.key:<30} {q.videos_written:>6} videos {q.requests:>4} req  {q.stop_reason}")
        log.info("Next: docker compose run --rm validator   (checks this run)")
        log.info("=" * 78)

    sys.exit(exit_code)
