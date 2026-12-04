"""Offline test of language_s3.py (RQ2): synthetic snapshot tree with a planted change of the gap. No real data, no network.
Run inside the image:  docker compose run --rm s3-test"""
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_language_gap as tg  # noqa: E402  (sets the temp folders and env; fixtures: labels + frozen config)
import language_s3 as s3  # noqa: E402

TMP = tg.TMP
for d in ("data/snapshots/day1/run_A", "data/snapshots/fill/run_B"):
    os.makedirs(os.path.join(TMP, d))
tg.build_fixtures(TMP)
random.seed(5)
rows_a, rows_b, vid = [], [], 0


def add(rows, block, region, day, draw, lang, views_log, measured, created_days_before):
    global vid
    vid += 1
    created = pd.Timestamp(measured) - pd.Timedelta(days=created_days_before)
    rows.append({"measured_at_utc": measured, "block": block, "query_region": region, "query_day": day, "draw_no": draw,
                 "id": str(50000 + vid), "create_time": int(created.timestamp()), "username": f"s{vid % 300}",
                 "video_description": tg.sent(lang) + " #tag", "voice_to_text": "", "view_count": int(np.exp(views_log)),
                 "region_code": region})
    return rows[-1]


for yr, base_day0, ev_day0 in ((2025, "2025-09-26", "2025-11-24"), (2024, "2024-09-26", "2024-11-25")):
    for region, loc in (("IT", "it"), ("RO", "ro")):
        for period, day0, delta, age in (("baseline", base_day0, 0.0, 380), ("event", ev_day0, 0.3, 300)):
            for di in range(10):
                day = (pd.Timestamp(day0) + pd.Timedelta(days=di)).strftime("%Y%m%d")
                draws = 3 if di == 0 else 1                         # one region-day with 3x more draws: equal weight via w
                for dr in range(1, draws + 1):
                    for k in range(12):
                        lang = "en" if k % 3 == 0 else loc
                        y = 6 + (delta if lang == "en" else 0) + random.gauss(0, 0.05)
                        add(rows_a, f"XMAS{yr}_{'BASELINE' if period == 'baseline' else 'PRE30'}", region, day, dr, lang, y,
                            "2026-10-01T20:00:00Z", age + random.random() * 5)
# the same video in a later draw (fill run) must be dropped, the earliest kept
first = rows_a[0]
rows_b.append({**first, "measured_at_utc": "2026-10-09T20:00:00Z", "draw_no": 9, "view_count": 10 ** 9})
add(rows_b, "PRETEST_2025", "IT", "20251205", 1, "en", 20, "2026-09-29T12:00:00Z", 300)      # must be excluded
add(rows_b, "XMAS2025_EARLYNOV_X", "IT", "20251105", 1, "it", 6, "2026-09-30T20:00:00Z", 330)  # Pre-60: not in the model
add(rows_b, "RETEST_XMAS2025_PRE30", "RO", "20251210", 1, "ro", 6, "2026-10-01T21:00:00Z", 300)  # kept
pd.DataFrame(rows_a).to_csv(os.path.join(TMP, "data/snapshots/day1/run_A/XMAS.csv"), index=False)
pd.DataFrame(rows_b).to_csv(os.path.join(TMP, "data/snapshots/fill/run_B/MIX.csv"), index=False)

s, info, cross = s3.load_snapshots()
assert info["rows PRETEST/S4 excluded"] == 1
assert info["duplicate rows removed (earliest kept)"] == 1
assert (s["views"] < 10 ** 8).all(), "the later duplicate (huge views) must be dropped"
assert "XMAS2025_EARLYNOV" in cross.index and cross.loc["XMAS2025_EARLYNOV", "not in model"] == 1
assert ((s["family"] == "XMAS2025_PRE30") & (s["query_region"] == "RO") & (s["query_day"] == "20251210")).any(), "RETEST kept"
w_day0 = s[(s["query_region"] == "IT") & (s["query_day"] == "20250926")]["w"].sum()
w_day1 = s[(s["query_region"] == "IT") & (s["query_day"] == "20250927")]["w"].sum()
assert abs(w_day0 - 1) < 1e-9 and abs(w_day1 - 1) < 1e-9, "each region-day must get total weight 1"

out = "\n".join(s3.main())
for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
    assert sec in out, sec
assert "age overlap between baseline and event = none" in out
sec4 = out.split("## 4.")[1].split("## 5.")[0]
row = [l for l in sec4.splitlines() if l.startswith("| 2025 | IT |")][0]
d = float(row.split("|")[7])
assert abs(d - 0.3) < 0.1, f"planted change of the gap (+0.3) must be recovered, got {d}"
assert "- IT: yes" in out, "2024 replicates the planted change"
for leak in ("questo", "s12", "50001"):
    assert leak not in out, f"output must be aggregate only: {leak}"
dg = "\n".join(s3.diagnose())
assert "| 2025 | IT | baseline | en |" in dg and "share 0 views" in dg
for leak in ("questo", "s12", "50001"):
    assert leak not in dg, f"diagnostic must be aggregate only: {leak}"
print("test_language_s3: all checks pass")
