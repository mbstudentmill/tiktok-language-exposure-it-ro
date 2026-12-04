"""Offline test of count_eligibility.py with a synthetic panel (no network, no real data).
Cells: GB 20 Sep measured daily to age 30 (eligible at 14/21/28); IT 20 Sep with a 4-day gap around age 14
(not bracketed at 14, eligible at 21/28); RO 20 Sep first seen at age 15 (late for 14, R4) but in time for 21."""
import importlib
import os
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
TMP = tempfile.mkdtemp()
os.environ["DATA_DIR"] = D = os.path.join(TMP, "data"); os.environ["LOG_DIR"] = L = os.path.join(TMP, "logs")
import count_eligibility as ce  # noqa: E402
ce = importlib.reload(ce)

POST = datetime(2026, 9, 20, 10, tzinfo=timezone.utc)
N = 4
reg, meas = [], {}


def add(region, measure_days, first_seen_day):
    for i in range(N):
        vid = f"{region}{i:04d}"
        reg.append({"id": vid, "region": region, "create_date": "20260920", "source": "discovery",
                    "first_seen_run": (POST.date() + timedelta(days=first_seen_day)).strftime("%Y%m%dT200000Z")})
        for k in measure_days:
            t = POST + timedelta(days=k, hours=10)          # measured at 20:00 UTC = age k days + 10 h
            run = t.strftime("%Y%m%dT195500Z")
            meas.setdefault(run, []).append({"measured_at_utc": t.isoformat(), "id": vid,
                                             "create_time": int(POST.timestamp()), "view_count": 100,
                                             "video_description": "never read"})


add("GB", range(9, 31), 9)
add("IT", [k for k in range(9, 31) if not 12 <= k <= 15], 9)     # gap 11 -> 16 = 120 h > 72 h around age 14
add("RO", range(15, 31), 15)
os.makedirs(os.path.join(D, "panel"))
pd.DataFrame(reg).to_csv(os.path.join(D, "panel", "registry.csv"), index=False)
for run, rows in meas.items():
    os.makedirs(os.path.join(D, "daily", f"run_{run}"))
    pd.DataFrame(rows).to_csv(os.path.join(D, "daily", f"run_{run}", "tracking.csv"), index=False)

res = ce.main()
cell = {(x, r["region"]): r for x, recs in res["cells_by_day"].items() for r in recs}
assert cell[(14, "GB")]["eligible"] and cell[(21, "GB")]["eligible"] and cell[(28, "GB")]["eligible"]
assert not cell[(14, "IT")]["eligible"] and cell[(14, "IT")]["bracketed"] == 0, "72 h gap rule"
assert cell[(21, "IT")]["eligible"]
assert cell[(14, "RO")]["in_time"] == 0 and not cell[(14, "RO")]["eligible"], "late top-up rule (R4)"
assert cell[(21, "RO")]["eligible"] and res["ages"][14]["late_topups"] == N
pinned14 = res["ages"][14]["windows"]["pinned"]
assert pinned14["cells"] == 43 * 3 and pinned14["eligible"] == 1, "never-arriving cells count as failed"
cut21 = res["ages"][21]["windows"]["cut"]                           # last run 20 Oct -> cut end 28 Sep
assert cut21["end"] == "2026-09-28" and cut21["cells"] == 27 and cut21["eligible"] == 3
assert res["r2_pinned"] == "S1 descriptive"
assert 9 <= res["measurement_age_days"]["min"] < 10 and res["measurement_age_days"]["max"] < 31, "age units"
md = [f for f in os.listdir(L) if f.endswith(".md")][0]
assert "never read" not in open(os.path.join(L, md)).read()
print("test_count_eligibility: all checks pass")
