"""
One-off random snapshots with spare quota (T-34; docs/design/ANALYSIS_SCENARIOS.md v2 / v2.1; D-056, D-057, D-058).
RUN BY THE STUDENT ONLY, by hand, AFTER the daily pull (D-044). Keys from Vault like fetch_videos.py.
Never writes to the panel registry.

Plans (env SNAPSHOT_PLAN):
  day1  = pre-test (12) + Christmas 2025 (477) + Easter 2026 market-anchored (180) + S4 1–19 Sep 2026 (114) + lag monitor (6)
  day2  = Christmas 2024 (474, skipped if the pre-test showed a much lower 2024 yield) + Easter 2025 (180) + lag monitor (6)
  pretest = only the 12-request pre-test
  bf_extra = 66 balanced extra draws (Mon–Sun windows, D-060): early Nov 2024/2025 (RO eMAG BF) + start of IT Amazon BF week, all 3 markets
  day3 = 1 Oct spare quota (D-063): re-test empty draws, baseline draws 2+3, Pre60/Post30 draw 2
  day4 = 2 Oct spare quota (D-064, 846 requests, priority order): Pre30 draw 3, S4 draw 3, baseline draw 4, Easter draw 2,
         Black Friday core draw 4, D-060 sub-window days draw 3, lag monitor
  day5 = 3 Oct spare quota (D-065, 949 requests, priority order, stops at the budget): S4 draw 4, Pre60 draw 3, Post30 draw 3,
         Pre30 draw 4, Easter draw 3, D-060 sub-window days draw 4, Black Friday core draw 5
Each task = one `is_random` request (max_count 100, no pagination) for one region × posting day × draw number.
Tasks are interleaved round-robin in a fixed seeded order, so a partial run stays balanced. The run is resumable: finished tasks
are recorded in a progress file and skipped on a rerun.

Files (DATA_DIR = restricted_data/raw/2026):
  snapshots/<plan>/run_<RUN_ID>/<block>.csv     rows with measured_at_utc, run_id, block, query_region, query_day, draw_no
  snapshots/<plan>/progress.json                finished task keys (IDs never stored here)
Logs (LOG_DIR, aggregates only): snapshot_<plan>_<RUN_ID>.log, requests_snapshot_<RUN_ID>.jsonl, summary_snapshot_<RUN_ID>.json
Analysis notes: de-duplicate by video ID within region-day before weighting (w = 1/unique n per region-day, day-averaged estimand).
"""
import glob
import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from config_vault import VIDEO_FIELDS, load_vault_secrets

DAILY_REQUEST_LIMIT = int(os.getenv("DAILY_REQUEST_LIMIT", "1000"))
SAFETY_MARGIN = int(os.getenv("SAFETY_MARGIN", "10"))
RESERVE = int(os.getenv("RESERVE", "20"))
PLAN = os.getenv("SNAPSHOT_PLAN", "pretest")
LATEST_START_HOUR = int(os.getenv("LATEST_START_HOUR", "22"))
FORCE_LATE = int(os.getenv("FORCE_LATE", "0"))
YIELD_STOP_RATIO = float(os.getenv("YIELD_STOP_RATIO", "0.5"))   # 2024 block skipped if 2024 yield < 50% of 2025
DATA_DIR = os.getenv("DATA_DIR", "/app/data")
LOG_DIR = os.getenv("LOG_DIR", "/app/logs")
FIELDS = list(dict.fromkeys(VIDEO_FIELDS + ["favorites_count"]))
QUERY_URL = "https://open.tiktokapis.com/v2/research/video/query/"
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
MAX_RETRIES, BACKOFF, SLEEP_BETWEEN = 3, [5, 15, 30], 0.25
REGIONS = ["GB", "IT", "RO"]

NOW = datetime.now(timezone.utc)
RUN_ID = NOW.strftime("%Y%m%dT%H%M%SZ")
PLAN_DIR = os.path.join(DATA_DIR, "snapshots", PLAN)
RUN_DIR = os.path.join(PLAN_DIR, f"run_{RUN_ID}")
PROGRESS = os.path.join(PLAN_DIR, "progress.json")
REQUEST_LOG = os.path.join(LOG_DIR, f"requests_snapshot_{RUN_ID}.jsonl")
SUMMARY = os.path.join(LOG_DIR, f"summary_snapshot_{RUN_ID}.json")
log = logging.getLogger("snapshot")


class QuotaExhausted(Exception):
    pass


class FatalAPIError(Exception):
    pass


# ---------------------------------------------------------------- plan definition
def days(a, b):
    d, out = date.fromisoformat(a), []
    while d <= date.fromisoformat(b):
        out.append(d.strftime("%Y%m%d")); d += timedelta(days=1)
    return out


def block(name, a, b, draws, regions=REGIONS):
    return [(name, r, d, k) for r in regions for d in days(a, b) for k in range(1, draws + 1)]


def pretest():
    # one Nov/Dec 2024 day and one Nov/Dec 2025 day × 3 regions × 2 draws (overlap)
    return block("PRETEST_2024", "2024-12-05", "2024-12-05", 2) + block("PRETEST_2025", "2025-12-05", "2025-12-05", 2)


def christmas(y):
    y1 = y + 1
    core = ("2024-11-25", "2024-12-02") if y == 2024 else ("2025-11-24", "2025-12-01")
    pre60_end = (date.fromisoformat(core[0]) - timedelta(days=1)).isoformat()
    pre30_start = (date.fromisoformat(core[1]) + timedelta(days=1)).isoformat()
    return (block(f"XMAS{y}_BASELINE", f"{y}-09-26", f"{y}-10-25", 1) +
            block(f"XMAS{y}_PRE60", f"{y}-10-26", pre60_end, 1) +
            block(f"XMAS{y}_BFCORE", core[0], core[1], 3) +
            block(f"XMAS{y}_PRE30", pre30_start, f"{y}-12-24", 2) +
            block(f"XMAS{y}_POST30", f"{y}-12-25", f"{y1}-01-23", 1))


def easter_2026():
    return (block("EASTER2026_PRE30", "2026-03-06", "2026-04-04", 1, ["GB", "IT"]) +
            block("EASTER2026_PRE30", "2026-03-13", "2026-04-11", 1, ["RO"]) +     # Orthodox Easter 12 Apr 2026
            block("EASTER2026_POST30", "2026-04-05", "2026-05-04", 1, ["GB", "IT"]) +
            block("EASTER2026_POST30", "2026-04-12", "2026-05-11", 1, ["RO"]))


def easter_2025():
    return block("EASTER2025_PRE30", "2025-03-21", "2025-04-19", 1) + block("EASTER2025_POST30", "2025-04-20", "2025-05-19", 1)


def s4():
    return block("S4_SEP2026", "2026-09-01", "2026-09-19", 2)


def lag_monitor():
    today = NOW.date()
    return [("LAGMON", r, (today - timedelta(days=b)).strftime("%Y%m%d"), 1) for r in REGIONS for b in (7, 8)]


def bf_extra():
    """Balanced extra draws (all 3 markets, both years): early November (Romania's eMAG Black Friday: 8 Nov 2024, 7 Nov 2025)
    and the start of Italy's Amazon Black Friday week before the core (EVENT_DATES.md). Draw number 2 (the first draw already
    exists in XMAS<year>_PRE60), so rows are distinguishable; analysis de-duplicates and weights per region-day."""
    return (block("XMAS2024_EARLYNOV_X", "2024-11-04", "2024-11-10", 1) + block("XMAS2025_EARLYNOV_X", "2025-11-03", "2025-11-09", 1) +
            block("XMAS2024_AMZSTART_X", "2024-11-21", "2024-11-24", 1) + block("XMAS2025_AMZSTART_X", "2025-11-20", "2025-11-23", 1))


def day3():
    """1 Oct 2026 spare quota (D-063): re-test empty draws first, then extra draws so blocks are more balanced.
    Draw numbers continue after the existing draws, so (block family, query_region, query_day, draw_no) never clashes."""
    def extra(name, a, b, first_draw, n, skip=()):
        return [(name, r, d, first_draw + k) for r in REGIONS for d in days(a, b) if d not in skip for k in range(n)]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # already draw 2 in bf_extra
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    return ([("RETEST_XMAS2024_BFCORE", r, "20241126", 4) for r in REGIONS] + [("RETEST_XMAS2025_PRE30", "RO", "20251217", 3)] +
            extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 2, 2) + extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 2, 2) +
            extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 2, 1, skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 2, 1, skip24) +
            extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 2, 1) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 2, 1))


def day4_groups():
    """2 Oct 2026 spare quota (D-064): extra draws in priority order (first group = most valuable). Draw numbers continue after
    the existing draws of the same block family. Skipped: RO 17 Dec 2025 (draw 3 exists as a re-test) and 26 Nov 2024
    (confirmed archive gap, draw 4 exists as a re-test)."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    ro_easter = lambda name, a, b: extra(name, a, b, 2, ["RO"])   # Orthodox Easter 12 Apr 2026
    return [
        # 1. Pre30 draw 3 (134) + RO 17 Dec 2025 draw 4 (1): its draw 1 was empty, so it gets 3 valid draws like the other days
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 3, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 3) + [("XMAS2025_PRE30_X", "RO", "20251217", 4)],
        # 2. S4 draw 3 (57): time-sensitive, second age per posting day (analysis must model age, never pool by 1/n across days)
        extra("S4_SEP2026_X", "2026-09-01", "2026-09-19", 3),
        # 3. baseline draw 4 (177): shared control of every Christmas contrast
        extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 4) +
        extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 4, skip={"20240928"}),
        # 4. Easter draw 2 (360): the only blocks still at 1 draw; Pre30 and Post30, both years, together
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 2, ["GB", "IT"]) + ro_easter("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11") +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 2, ["GB", "IT"]) + ro_easter("EASTER2026_POST30_X", "2026-04-12", "2026-05-11") +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 2) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 2),
        # 5. Black Friday core draw 4 (45)
        extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 4) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 4, skip={"20241126"}),
        # 6. D-060 sub-window days (the bf_extra days) draw 3 (66)
        [(b, r, d, 3) for b, r, d, _ in bf_extra()],
    ]


def day4():
    """Groups in priority order, seeded shuffle inside each group, lag monitor last: a run that stops early (quota) has finished
    the most valuable groups and stays balanced inside the group it stopped in."""
    rng, out = random.Random(20261002), []
    for g in day4_groups():
        rng.shuffle(g)
        out += g
    return out + lag_monitor()


def day5_groups():
    """3 Oct 2026 spare quota (D-065, under the D-064 rule): 949 requests in priority order; longer than the expected budget on
    purpose – the run stops cleanly when the budget is used up and the lowest-priority tail is left (resumable). Draw number =
    last existing draw + 1 on every region-day. No lag monitor (lags 9–11 are already probed by the daily pull)."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days: group 6
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    return [
        # 1. S4 draw 4 (51): time-sensitive; 1–2 Sep left out (older than the panel's 31-day age range on 3 Oct)
        extra("S4_SEP2026_X", "2026-09-03", "2026-09-19", 4),
        # 2. Pre60 draw 3 on the days outside the D-060 sub-windows (111): every Pre60 day then has 3 draws
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 3, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 3, skip=skip24),
        # 3. Post30 draw 3 (180): last Christmas block still at 2 draws
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 3) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 3),
        # 4. Pre30 draw 4 (134) + RO 17 Dec 2025 draw 5 (1) + RO 27 Sep 2025 baseline draw 5 (1): 4 valid draws on both sides
        #    of the primary S3 contrast
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 4, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 4) +
        [("XMAS2025_PRE30_X", "RO", "20251217", 5), ("XMAS2025_BASELINE_X", "RO", "20250927", 5)],
        # 5. Easter draw 3 (360), Pre30 and Post30, both years
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 3, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 3, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 3, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 3, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 3) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 3),
        # 6. D-060 sub-window days draw 4 (66)
        [(b, r, d, 4) for b, r, d, _ in bf_extra()],
        # 7. Black Friday core draw 5 (45)
        extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 5) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 5, skip={"20241126"}),
    ]


def day5():
    """Same ordering rule as day4: groups in priority order, seeded shuffle inside each group."""
    rng, out = random.Random(20261003), []
    for g in day5_groups():
        rng.shuffle(g)
        out += g
    return out


def day6_groups():
    """4 Oct 2026 spare quota (D-066, under the D-064 rule): 471 requests in priority order, deliberately below the budget
    (3 Oct review: each random draw costs 2-3 requests more in 30-day refreshes). Run after the day5 tail. Draw number =
    last existing draw + 1 on every region-day; RO 17 Dec 2025 and RO 27 Sep 2025 had one empty draw, so they get draw 6."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    return [
        # 1. S4 draw 5 (48): time-sensitive; 3 Sep left out (older than the panel's 31-day age range on 4 Oct)
        extra("S4_SEP2026_X", "2026-09-04", "2026-09-19", 5),
        # 2. Pre30 draw 5 (134) + RO 17 Dec 2025 draw 6 (1): primary S3 contrast, 5 valid draws everywhere
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 5, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 5) + [("XMAS2025_PRE30_X", "RO", "20251217", 6)],
        # 3. baseline draw 5 (176) + RO 27 Sep 2025 draw 6 (1): shared control; 28 Sep 2024 is a confirmed archive gap
        extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 5, skip={("RO", "20250927")}) +
        extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 5, skip={"20240928"}) + [("XMAS2025_BASELINE_X", "RO", "20250927", 6)],
        # 4. Pre60 draw 4 outside the D-060 sub-windows (111)
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 4, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 4, skip=skip24),
    ]


def day6():
    """Same ordering rule as day4/day5."""
    rng, out = random.Random(20261004), []
    for g in day6_groups():
        rng.shuffle(g)
        out += g
    return out



def day7():
    """5 Oct 2026 fallback (D-067, review 4 Oct "B-minimal"): S4 draw 6 only (45), adds little refresh load. 4 Sep left out
    (past the panel's 31-day age range on 5 Oct). Used only if the by-ID work (T-37) is not approved and tested in time."""
    return [("S4_SEP2026_X", r, d, 6) for r in REGIONS for d in days("2026-09-05", "2026-09-19")]


def day8_groups():
    """5 Oct 2026 evening fill (D-068, D-064 rule: spare quota used in full): longer than the budget on purpose – the run stops
    cleanly at the budget and the tail is resumable. Lowest-draw blocks first. Draw number = last existing draw + 1."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    return [
        # 1. Post30 draw 4 (180) + Easter draw 4 (360): the blocks still at 3 draws
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 4) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 4) +
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 4, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 4, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 4, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 4, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 4) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 4),
        # 2. Pre60 draw 5 outside the sub-windows (111) + sub-window days draw 5 (66)
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 5, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 5, skip=skip24) +
        [(b, r, d, 5) for b, r, d, _ in bf_extra()],
        # 3. Black Friday core draw 6 (45)
        extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 6) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 6, skip={"20241126"}),
        # 4. Pre30 draw 6 (134) + RO 17 Dec 2025 draw 7 (1)
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 6, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 6) + [("XMAS2025_PRE30_X", "RO", "20251217", 7)],
        # 5. baseline draw 6 (176) + RO 27 Sep 2025 draw 7 (1)
        extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 6, skip={("RO", "20250927")}) +
        extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 6, skip={"20240928"}) + [("XMAS2025_BASELINE_X", "RO", "20250927", 7)],
    ]


def day8():
    rng, out = random.Random(20261005), []
    for g in day8_groups():
        rng.shuffle(g)
        out += g
    return out


def fill_20261006():
    """6 Oct 2026 evening fill (pull day 9, D-071): plans are named by date from now on. Lowest-draw blocks first, written longer
    than the budget (~378) on purpose – stops cleanly at the budget, resumable. No S4 blocks (they feed the backtrack, D-070)."""
    def extra(name, a, b, draw, regions=REGIONS):
        return [(name, r, d, draw) for r in regions for d in days(a, b)]
    groups = [
        # 1. Christmas Post30 draw 5, both years (180)
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 5) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 5),
        # 2. Easter draw 5, both years, Pre30 and Post30 (360; RO on Orthodox dates in 2026)
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 5, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 5, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 5, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 5, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 5) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 5),
    ]
    rng, out = random.Random(20261006), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out


def fill_20261007():
    """7 Oct 2026 fill (pull day 10, D-071/D-073): runs after the fill_20261006 tail. Written to 717 tasks, longer than the expected
    ~475 budget on purpose (stops at the budget, resumable). No S4 blocks, no draw-5 tasks (those are fill_20261006)."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    groups = [
        # 1. Pre60 draw 6 outside the sub-windows (111) + sub-window days draw 6 (66)
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 6, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 6, skip=skip24) +
        [(b, r, d, 6) for b, r, d, _ in bf_extra()],
        # 2. Christmas Post30 draw 6, both years (180)
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 6) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 6),
        # 3. Easter draw 6, both years (360; RO on Orthodox dates in 2026)
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 6, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 6, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 6, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 6, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 6) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 6),
    ]
    rng, out = random.Random(20261007), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out


def fill_20261008():
    """8 Oct 2026 fill (pull day 11, D-075 – student: use the full quota): draw 7 for the Christmas blocks, all at draw 6. Written to
    534 tasks, longer than the ~411 budget on purpose (stops at the budget, resumable). No S4, no Easter (draw 6 complete 8 Oct)."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    groups = [
        # 1. Pre30 draw 7 (134) + RO 17 Dec 2025 draw 8 (1) – primary S3 contrast
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 7, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 7) + [("XMAS2025_PRE30_X", "RO", "20251217", 8)],
        # 2. Black Friday core draw 7 (45; 26 Nov 2024 = archive gap)
        extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 7) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 7, skip={"20241126"}),
        # 3. baseline draw 7 (176) + RO 27 Sep 2025 draw 8 (1; 28 Sep 2024 = archive gap)
        extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 7, skip={("RO", "20250927")}) +
        extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 7, skip={"20240928"}) + [("XMAS2025_BASELINE_X", "RO", "20250927", 8)],
        # 4. Pre60 draw 7 outside the sub-windows (111) + sub-window days draw 7 (66)
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 7, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 7, skip=skip24) +
        [(b, r, d, 7) for b, r, d, _ in bf_extra()],
    ]
    rng, out = random.Random(20261008), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out


def fill_20261009():
    """9 Oct 2026 fill (pull day 12, D-076 – student: use the full quota as on 8 Oct): runs after the fill_20261008 tail. Draw 7 for the
    blocks fill_20261008 does not cover: Christmas Post30 (180) → Easter (360). 540 tasks, stops at the budget, resumable."""
    def extra(name, a, b, draw, regions=REGIONS):
        return [(name, r, d, draw) for r in regions for d in days(a, b)]
    groups = [
        # 1. Christmas Post30 draw 7, both years (180)
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 7) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 7),
        # 2. Easter draw 7, both years (360; RO on Orthodox dates in 2026)
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 7, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 7, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 7, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 7, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 7) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 7),
    ]
    rng, out = random.Random(20261009), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out


def fill_20261010():
    """10 Oct 2026 fill (pull day 13, D-078): new posting days first, then repeats. Runs after the fill_20261009 tail.
    1. Easter Pre60 (60–31 days before Easter, the 30 days before Pre30), never pulled: 2025 + 2026, draw 1 for every cell, then draw 2 (360).
    2. Draw 8 on the S3 primary-contrast blocks: Pre30 (+ RO 17 Dec 2025 draw 9), Black Friday core, baseline (+ RO 27 Sep 2025 draw 9) (357).
    717 tasks, longer than the ~600 budget on purpose (stops at the budget, resumable). No S4."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if (r, d) not in skip and d not in skip]
    def pre60(draw):   # RO 2026 on Orthodox Easter 12 Apr; 2025 both churches 20 Apr
        return (extra("EASTER2026_PRE60", "2026-02-04", "2026-03-05", draw, ["GB", "IT"]) + extra("EASTER2026_PRE60", "2026-02-11", "2026-03-12", draw, ["RO"]) +
                extra("EASTER2025_PRE60", "2025-02-19", "2025-03-20", draw))
    groups = [
        pre60(1),
        pre60(2),
        extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 8, skip={("RO", "20251217")}) +
        extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 8) + [("XMAS2025_PRE30_X", "RO", "20251217", 9)] +
        extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 8) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 8, skip={"20241126"}) +
        extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 8, skip={("RO", "20250927")}) +
        extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 8, skip={"20240928"}) + [("XMAS2025_BASELINE_X", "RO", "20250927", 9)],
    ]
    rng, out = random.Random(20261010), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out

def fill_20261011():
    """11 Oct 2026 fill (pull day 14): runs after the fill_20261010 tail with the ~130 spare. Easter Pre60 2025 + 2026 (new block, 2 draws so far):
    draw 3 for every cell (180), then draw 4 (180). 360 tasks, longer than the budget on purpose (stops at the budget, resumable). No S4."""
    def pre60(draw):   # same cells as fill_20261010
        return ([("EASTER2026_PRE60", r, d, draw) for r in ("GB", "IT") for d in days("2026-02-04", "2026-03-05")] +
                [("EASTER2026_PRE60", "RO", d, draw) for d in days("2026-02-11", "2026-03-12")] +
                [("EASTER2025_PRE60", r, d, draw) for r in REGIONS for d in days("2025-02-19", "2025-03-20")])
    rng, out = random.Random(20261011), []
    for g in (pre60(3), pre60(4)):
        rng.shuffle(g)
        out += g
    return out

def fill_20261012():
    """12 Oct 2026 fill (pull day 15, D-079 note 11 Oct): runs after the fill_20261011 tail. Draw 9 on the S3 primary-contrast blocks, 2025 first
    (Pre30 + RO 17 Dec 2025 draw 10, Black Friday core, baseline + RO 27 Sep 2025 draw 10), then 2024 (replication). Easter Pre60 waits for a D-061 role.
    357 tasks, longer than the ~240 budget on purpose (stops at the budget, resumable). No S4."""
    def extra(name, a, b, draw, skip=()):
        return [(name, r, d, draw) for r in REGIONS for d in days(a, b) if (r, d) not in skip and d not in skip]
    y2025 = (extra("XMAS2025_PRE30_X", "2025-12-02", "2025-12-24", 9, skip={("RO", "20251217")}) + [("XMAS2025_PRE30_X", "RO", "20251217", 10)] +
             extra("XMAS2025_BFCORE_X", "2025-11-24", "2025-12-01", 9) +
             extra("XMAS2025_BASELINE_X", "2025-09-26", "2025-10-25", 9, skip={("RO", "20250927")}) + [("XMAS2025_BASELINE_X", "RO", "20250927", 10)])
    y2024 = (extra("XMAS2024_PRE30_X", "2024-12-03", "2024-12-24", 9) + extra("XMAS2024_BFCORE_X", "2024-11-25", "2024-12-02", 9, skip={"20241126"}) +
             extra("XMAS2024_BASELINE_X", "2024-09-26", "2024-10-25", 9, skip={"20240928"}))
    rng, out = random.Random(20261012), []
    for g in (y2025, y2024):
        rng.shuffle(g)
        out += g
    return out


def fill_20261013():
    """13 Oct 2026 fill (pull day 16, quality review day 15): runs after the fill_20261012 tail. Draw 8 on the D-061 secondary family, all at draw 7:
    1. Christmas Pre60 outside the sub-windows (111) + sub-window days (66), 2. Christmas Post30 (180), 3. Easter Pre30/Post30 (360; RO 2026 Orthodox).
    717 tasks, longer than the ~340 budget on purpose (stops at the budget, resumable). No S4, no Easter Pre60 (no D-061 role yet)."""
    def extra(name, a, b, draw, regions=REGIONS, skip=()):
        return [(name, r, d, draw) for r in regions for d in days(a, b) if d not in skip]
    skip25 = set(days("2025-11-03", "2025-11-09") + days("2025-11-20", "2025-11-23"))   # D-060 sub-window days
    skip24 = set(days("2024-11-04", "2024-11-10") + days("2024-11-21", "2024-11-24"))
    groups = [
        extra("XMAS2025_PRE60_X", "2025-10-26", "2025-11-23", 8, skip=skip25) + extra("XMAS2024_PRE60_X", "2024-10-26", "2024-11-24", 8, skip=skip24) +
        [(b, r, d, 8) for b, r, d, _ in bf_extra()],
        extra("XMAS2025_POST30_X", "2025-12-25", "2026-01-23", 8) + extra("XMAS2024_POST30_X", "2024-12-25", "2025-01-23", 8),
        extra("EASTER2026_PRE30_X", "2026-03-06", "2026-04-04", 8, ["GB", "IT"]) + extra("EASTER2026_PRE30_X", "2026-03-13", "2026-04-11", 8, ["RO"]) +
        extra("EASTER2026_POST30_X", "2026-04-05", "2026-05-04", 8, ["GB", "IT"]) + extra("EASTER2026_POST30_X", "2026-04-12", "2026-05-11", 8, ["RO"]) +
        extra("EASTER2025_PRE30_X", "2025-03-21", "2025-04-19", 8) + extra("EASTER2025_POST30_X", "2025-04-20", "2025-05-19", 8),
    ]
    rng, out = random.Random(20261013), []
    for g in groups:
        rng.shuffle(g)
        out += g
    return out

def fill_20261014():
    """14 Oct 2026 fill (pull day 17, quality review day 16): runs after the fill_20261013 tail with the ~60 spare. Draw 9 on the D-061 secondary family,
    same cells as fill_20261013 (Christmas Pre60 + sub-windows 177, Post30 180, Easter Pre30/Post30 360). Primary draw 10 waits for T-38 (D-081).
    717 tasks, longer than the budget on purpose (stops at the budget, resumable). No S4, no Easter Pre60."""
    rng, out, plan = random.Random(20261014), [], [(b, r, d, 9) for b, r, d, _ in fill_20261013()]
    for g in (plan[:177], plan[177:357], plan[357:]):
        rng.shuffle(g)
        out += g
    return out

FILLS = {"fill_20261006": fill_20261006, "fill_20261007": fill_20261007, "fill_20261008": fill_20261008, "fill_20261009": fill_20261009,
         "fill_20261010": fill_20261010, "fill_20261011": fill_20261011, "fill_20261012": fill_20261012,
         "fill_20261013": fill_20261013, "fill_20261014": fill_20261014}   # D-071: new random plans are named fill_YYYYMMDD

ORDERED_PLANS = ("day4", "day5", "day6", "day7", "day8")   # plus every fill_* plan: they come in their own priority order


def build_plan():
    if PLAN in FILLS:
        return FILLS[PLAN]()
    if PLAN == "day8":
        return day8()
    if PLAN == "day7":
        return day7()
    if PLAN == "day6":
        return day6()
    if PLAN == "day5":
        return day5()
    if PLAN == "day4":
        return day4()
    if PLAN == "day3":
        return day3()
    if PLAN == "bf_extra":
        return [(b, r, d, 2) for b, r, d, _ in bf_extra()]
    if PLAN == "pretest":
        return pretest()
    if PLAN == "day1":
        return pretest() + christmas(2025) + easter_2026() + s4() + lag_monitor()
    if PLAN == "day2":
        return christmas(2024) + easter_2025() + lag_monitor()
    raise SystemExit(f"unknown SNAPSHOT_PLAN {PLAN!r} (use pretest, day1, day2, bf_extra, day3, day4, day5, day6, day7, day8, " + ", ".join(FILLS) + ")")


def interleave(tasks):
    """Pre-test first, lag monitor last, the rest round-robin: draw 1 of every region-day before draw 2, seeded order.
    day4–day8 and every fill_* plan are already in their own priority order and are returned unchanged."""
    if PLAN in ORDERED_PLANS or PLAN.startswith("fill_"):
        return tasks
    first = [t for t in tasks if t[0].startswith(("PRETEST", "RETEST"))]
    last = [t for t in tasks if t[0] == "LAGMON"]
    rest = [t for t in tasks if t not in first and t not in last]
    rng = random.Random(20260929)
    out = []
    for k in sorted({t[3] for t in rest}):
        batch = [t for t in rest if t[3] == k]
        rng.shuffle(batch)
        out += batch
    return first + out + last


def key(t):
    return f"{t[0]}|{t[1]}|{t[2]}|{t[3]}"


# ---------------------------------------------------------------- API
def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def used_today():
    today, n = NOW.date().isoformat(), 0
    for p in glob.glob(os.path.join(LOG_DIR, "requests_*.jsonl")):
        if p == REQUEST_LOG:
            continue
        with open(p, encoding="utf-8") as f:
            n += sum(1 for line in f if f'"ts_utc": "{today}' in line)
    return n


class Ctx:
    def __init__(self, already):
        self.limit = DAILY_REQUEST_LIMIT - SAFETY_MARGIN - RESERVE - already
        self.used, self.request_no, self.token, self.token_exp, self.key = 0, 0, None, 0, None

    def tok(self, force=False):
        if force or not self.token or time.time() > self.token_exp - 300:
            k, s = self.key
            r = requests.post(TOKEN_URL, data={"client_key": k, "client_secret": s, "grant_type": "client_credentials"},
                              timeout=60)
            if r.status_code != 200 or "access_token" not in r.text:
                raise FatalAPIError(f"token request failed: HTTP {r.status_code}")
            p = r.json(); self.token, self.token_exp = p["access_token"], time.time() + int(p.get("expires_in", 7200))
        return self.token


def call(ctx, body, label):
    for attempt in range(1, MAX_RETRIES + 2):
        if ctx.used >= ctx.limit:
            raise QuotaExhausted("local budget used up (reserve and safety margin kept)")
        ctx.used += 1; ctx.request_no += 1
        rec = {"ts_utc": utc_now(), "run_id": RUN_ID, "request_no": ctx.request_no, "plan": PLAN, "label": label,
               "attempt": attempt}
        try:
            r = requests.post(f"{QUERY_URL}?fields={','.join(FIELDS)}", json=body, timeout=180,
                              headers={"Authorization": f"Bearer {ctx.tok()}", "Content-Type": "application/json"})
        except requests.RequestException as e:
            rec.update({"outcome": "network_error", "error": str(e)[:200]}); _log(rec)
            if attempt <= MAX_RETRIES:
                time.sleep(BACKOFF[attempt - 1])
            continue
        try:
            payload = r.json()
        except ValueError:
            payload = {}
        err, data = payload.get("error") or {}, payload.get("data") or {}
        code = err.get("code")
        rec.update({"http_status": r.status_code, "api_error_code": code, "api_log_id": err.get("log_id"),
                    "n_videos": len(data.get("videos") or []), "has_more": data.get("has_more")})
        if r.status_code == 200 and code in (None, "ok"):
            rec["outcome"] = "ok"; _log(rec); time.sleep(SLEEP_BETWEEN); return data
        if r.status_code == 429 and code == "rate_limit_exceeded":
            rec["outcome"] = "rate_limited_retry"; _log(rec); time.sleep(60); continue
        if r.status_code == 429:
            rec["outcome"] = "quota_exhausted"; _log(rec); raise QuotaExhausted(f"HTTP 429 {code}")
        if r.status_code == 401:
            rec["outcome"] = "token_refresh_retry"; _log(rec); ctx.tok(force=True); continue
        if r.status_code == 403:
            rec["outcome"] = "fatal_permission"; _log(rec); raise FatalAPIError(f"HTTP 403 {code}")
        if r.status_code >= 500:
            rec["outcome"] = "server_error_retry" if attempt <= MAX_RETRIES else "server_error_gave_up"; _log(rec)
            if attempt <= MAX_RETRIES:
                time.sleep(BACKOFF[attempt - 1])
            continue
        rec["outcome"] = "client_error_skipped"; _log(rec)
        return None
    return None


def _log(rec):
    with open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- run
def pretest_yields():
    """Latest pre-test summary: videos per ok request for 2024 and 2025."""
    best = None
    for p in sorted(glob.glob(os.path.join(LOG_DIR, "summary_snapshot_*.json"))):
        s = json.load(open(p))
        if s.get("blocks", {}).get("PRETEST_2024") and s["blocks"].get("PRETEST_2025"):
            best = s
    if not best:
        return None
    y = {}
    for yr in ("2024", "2025"):
        b = best["blocks"][f"PRETEST_{yr}"]
        ok = sum(x["draws_ok"] for x in b.values())
        y[yr] = sum(x["returned"] for x in b.values()) / ok if ok else 0
    return y


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s UTC | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"); fmt.converter = time.gmtime
    for h in (logging.FileHandler(os.path.join(LOG_DIR, f"snapshot_{PLAN}_{RUN_ID}.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt); log.addHandler(h)
    log.setLevel(logging.INFO)
    if NOW.hour >= LATEST_START_HOUR and not FORCE_LATE:
        log.error(f"STOP: {NOW:%H:%M} UTC – start after 00:00 UTC or set FORCE_LATE=1"); return 3
    tasks = interleave(build_plan())
    if PLAN == "day2":
        y = pretest_yields()
        if y and y["2025"] and y["2024"] < YIELD_STOP_RATIO * y["2025"]:
            log.warning(f"2024 yield {y['2024']:.0f}/request < {YIELD_STOP_RATIO:.0%} of 2025 ({y['2025']:.0f}): "
                        "Christmas 2024 block SKIPPED (review rule)")
            tasks = [t for t in tasks if not t[0].startswith("XMAS2024")]
    os.makedirs(RUN_DIR, exist_ok=True)
    done = set(json.load(open(PROGRESS))) if os.path.exists(PROGRESS) else set()
    todo = [t for t in tasks if key(t) not in done]
    already = used_today()
    ctx = Ctx(already)
    blocks = defaultdict(lambda: defaultdict(lambda: {"requests": 0, "draws_ok": 0, "errors": 0, "returned": 0,
                                                       "hours": [0] * 24, "outside_target_day": 0, "ids": set()}))
    state = {"run_id": RUN_ID, "plan": PLAN, "status": "running", "tasks_total": len(tasks), "tasks_done_before": len(done),
             "tasks_todo": len(todo), "already_used_today": already, "budget_for_run": ctx.limit}
    log.info(f"Snapshot plan {PLAN} | {len(tasks)} tasks, {len(done)} done before, {len(todo)} to do | "
             f"used today {already} | budget for this run {ctx.limit} (reserve {RESERVE})")

    def write_summary():
        out = dict(state); out["requests_used"] = ctx.used; out["updated_at"] = utc_now()
        out["blocks"] = {b: {r: {k: v for k, v in x.items() if k != "ids"} | {"unique": len(x["ids"]),
                                                                                "dup_share": round(1 - len(x["ids"]) / x["returned"], 3) if x["returned"] else None,
                                                                                "hours_covered": sum(1 for c in x["hours"] if c)}
                             for r, x in rs.items()} for b, rs in blocks.items()}
        tmp = SUMMARY + ".tmp"; json.dump(out, open(tmp, "w"), indent=2); os.replace(tmp, SUMMARY)

    code = 0
    try:
        ctx.key = load_vault_secrets()
        ctx.tok()
        for n, t in enumerate(todo, 1):
            name, region, day, draw = t
            b = blocks[name][region]
            body = {"query": {"and": [{"operation": "IN", "field_name": "region_code", "field_values": [region]}]},
                    "start_date": day, "end_date": day, "max_count": 100, "is_random": True}
            u0 = ctx.used
            data = call(ctx, body, f"{name} {region} {day} #{draw}")
            b["requests"] += ctx.used - u0
            if data is None:
                b["errors"] += 1
            else:
                vids = data.get("videos") or []
                b["draws_ok"] += 1; b["returned"] += len(vids)
                for v in vids:
                    b["ids"].add(str(v.get("id")))
                    if v.get("create_time"):
                        ts = datetime.fromtimestamp(int(v["create_time"]), timezone.utc)
                        b["hours"][ts.hour] += 1
                        b["outside_target_day"] += int(ts.strftime("%Y%m%d") != day)
                if vids and name != "LAGMON":
                    df = pd.DataFrame(vids, dtype=object)
                    for c in FIELDS:
                        if c not in df.columns:
                            df[c] = None
                    df = df[FIELDS]
                    for col, val in (("draw_no", draw), ("query_day", day), ("query_region", region), ("block", name),
                                     ("run_id", RUN_ID), ("measured_at_utc", utc_now())):
                        df.insert(0, col, val)
                    p = os.path.join(RUN_DIR, f"{name}.csv")
                    df.to_csv(p, mode="a", header=not os.path.exists(p), index=False)
                done.add(key(t))
                tmp = PROGRESS + ".tmp"; json.dump(sorted(done), open(tmp, "w")); os.replace(tmp, PROGRESS)
            if n % 25 == 0 or n == len(todo):
                log.info(f"   {n}/{len(todo)} tasks | requests used {ctx.used}/{ctx.limit}")
                write_summary()
        state["status"] = "finished"
    except QuotaExhausted as e:
        state["status"] = f"stopped: {e}"; log.warning(f"🛑 {state['status']} – rerun tomorrow continues where it stopped")
    except FatalAPIError as e:
        state["status"] = f"stopped: fatal ({e})"; log.error(f"🛑 {state['status']}"); code = 2
    except KeyboardInterrupt:
        state["status"] = "stopped: interrupted"; code = 130
    finally:
        state["tasks_done_total"] = len(done)
        write_summary()
        for name in sorted(blocks):
            rs = blocks[name]
            log.info(f"   {name}: " + ", ".join(f"{r} {x['returned']} videos/{x['draws_ok']} draws"
                                             f" ({sum(1 for c in x['hours'] if c)}h)" for r, x in sorted(rs.items())))
        log.info(f"Done: {state['status']} | requests used {ctx.used} | tasks done {len(done)}/{len(tasks)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
