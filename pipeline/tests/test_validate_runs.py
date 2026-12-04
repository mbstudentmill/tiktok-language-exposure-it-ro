"""Offline test of validate_runs.py with synthetic runs (no network, no real data).
Builds one snapshot run and one daily run that match their summaries (expect PASS), then breaks them
(lost row, missing file, registry mismatch) and expects FAIL."""
import importlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
TMP = tempfile.mkdtemp()
os.environ["DATA_DIR"] = os.path.join(TMP, "data"); os.environ["LOG_DIR"] = os.path.join(TMP, "logs")
os.makedirs(os.environ["LOG_DIR"]); os.makedirs(os.environ["DATA_DIR"])
import validate_runs as vr  # noqa: E402
vr = importlib.reload(vr)
D, L = os.environ["DATA_DIR"], os.environ["LOG_DIR"]


def ts(day, hour=12):
    return int(datetime.strptime(day, "%Y%m%d").replace(hour=hour, tzinfo=timezone.utc).timestamp())


def vids(prefix, n, day, region):
    return [{"id": f"{prefix}{i:06d}", "create_time": ts(day, i % 24), "region_code": region} for i in range(n)]


# ---- snapshot run: block A (2 regions, 2 draws on one day) + LAGMON (not saved)
SNAP = "20260101T000000Z"
rows, blocks = [], {"BLOCK_A": {}, "LAGMON": {"GB": {"requests": 1, "draws_ok": 1, "errors": 0, "returned": 0,
                                                       "unique": 0, "outside_target_day": 0}}}
for r, base in (("GB", "71"), ("IT", "72")):
    v = vids(base + "1", 50, "20251201", r) + vids(base + "2", 40, "20251201", r)
    for i, x in enumerate(v):
        rows.append({"measured_at_utc": "t", "run_id": SNAP, "block": "BLOCK_A", "query_region": r,
                     "query_day": "20251201", "draw_no": 1 if i < 50 else 2, **x})
    blocks["BLOCK_A"][r] = {"requests": 2, "draws_ok": 2, "errors": 0, "returned": 90, "unique": 90, "outside_target_day": 0}
pd.DataFrame(rows).to_csv(os.path.join(D, "t.csv"), index=False)
sd = os.path.join(D, "snapshots", "planx", f"run_{SNAP}"); os.makedirs(sd)
shutil.move(os.path.join(D, "t.csv"), os.path.join(sd, "BLOCK_A.csv"))
json.dump(["k1", "k2", "k3", "k4", "k5"], open(os.path.join(D, "snapshots", "planx", "progress.json"), "w"))
json.dump({"run_id": SNAP, "plan": "planx", "status": "finished", "tasks_total": 5, "tasks_done_before": 0,
           "requests_used": 5, "blocks": blocks}, open(os.path.join(L, f"summary_snapshot_{SNAP}.json"), "w"))

# ---- daily run: tracking 30 videos, discovery 20 per region on one day; registry 60 + 30 tracked
DAY = "20260102T000000Z"
dd = os.path.join(D, "daily", f"run_{DAY}"); os.makedirs(dd); os.makedirs(os.path.join(D, "panel"))
old = vids("81", 30, "20251220", "GB")
pd.DataFrame([{"measured_at_utc": "t", "run_id": DAY, "mode": "tracking", "query_region": "", "query_day": "x", **x}
              for x in old]).to_csv(os.path.join(dd, "tracking.csv"), index=False)
disc, new = [], {}
for r, base in (("GB", "91"), ("IT", "92"), ("RO", "93")):
    v = vids(base, 20, "20251222", r)
    disc += [{"measured_at_utc": "t", "run_id": DAY, "mode": "discovery", "query_region": r, "query_day": "20251222", **x} for x in v]
    new[r] = {"new": 20}
pd.DataFrame(disc).to_csv(os.path.join(dd, "discovery.csv"), index=False)
reg = pd.DataFrame([{"id": x["id"], "status": "active"} for x in old] + [{"id": x["id"], "status": "active"} for x in disc])
reg.to_csv(os.path.join(D, "panel", "registry.csv"), index=False)
json.dump({"run_id": DAY, "status": "finished", "budget": {"used": 4},
           "tracking": {"due_videos": 31, "returned": 30, "recovered_by_retry": 0, "not_returned": 1},
           "discovery": {"20251222": {"regions": new}},
           "registry": {"videos": 90, "active": 90, "suspect": 0, "missing": 0}},
          open(os.path.join(L, f"summary_daily_{DAY}.json"), "w"))

C = []
C.append(("snapshot run matching its summary = PASS", vr.validate_snapshot(SNAP).verdict == "PASS"))
C.append(("daily run matching its summary = PASS", vr.validate_daily(DAY, True).verdict == "PASS"))

# break the snapshot: one lost row
p = os.path.join(sd, "BLOCK_A.csv"); good = pd.read_csv(p, dtype=str); good.iloc[1:].to_csv(p, index=False)
r = vr.validate_snapshot(SNAP)
C.append(("snapshot lost row = FAIL", r.verdict == "FAIL" and any("rows" in c["check"] for c in r.checks)))
good.to_csv(p, index=False)
# corrupted ID (float format)
bad = good.copy(); bad.loc[0, "id"] = "7.1e+18"; bad.to_csv(p, index=False)
C.append(("snapshot corrupted ID = FAIL", any("corrupted" in c["check"] for c in vr.validate_snapshot(SNAP).checks)))
good.to_csv(p, index=False)
# missing block file
os.rename(p, p + ".x")
C.append(("snapshot missing block file = FAIL", vr.validate_snapshot(SNAP).verdict == "FAIL"))
os.rename(p + ".x", p)
C.append(("snapshot restored = PASS", vr.validate_snapshot(SNAP).verdict == "PASS"))

# break the daily run: a discovery video missing from the registry
rp = os.path.join(D, "panel", "registry.csv"); rg = pd.read_csv(rp, dtype=str); rg.iloc[:-1].to_csv(rp, index=False)
r = vr.validate_daily(DAY, True)
C.append(("daily video missing from registry = FAIL", r.verdict == "FAIL" and any("registry" in c["check"] for c in r.checks)))
rg.to_csv(rp, index=False)
# tracking row lost
tp = os.path.join(dd, "tracking.csv"); tr = pd.read_csv(tp, dtype=str); tr.iloc[1:].to_csv(tp, index=False)
C.append(("daily tracking row lost = FAIL", vr.validate_daily(DAY, True).verdict == "FAIL"))
tr.to_csv(tp, index=False)
C.append(("daily restored = PASS", vr.validate_daily(DAY, True).verdict == "PASS"))

# ---- backtrack run (D-070): matching = PASS, lost row / bad attempted.csv / missing gate = FAIL
BT = "20261007T190000Z"
bd = os.path.join(D, "backtrack", f"run_{BT}"); os.makedirs(bd)
ids_bt = [f"95{i:08d}" for i in range(300)]
pd.DataFrame([{"measured_at_utc": "t", "run_id": BT, "mode": "backtrack", "query_region": "", "query_day": "x", "id": i}
              for i in ids_bt[:290]]).to_csv(os.path.join(bd, "tracking.csv"), index=False)
pd.DataFrame([{"id": i, "region": "GB", "create_date": "20260915", "returned": int(n < 290)} for n, i in enumerate(ids_bt)]).to_csv(
    os.path.join(bd, "attempted.csv"), index=False)
sb = {"run_id": BT, "utc_day": "2026-10-07", "status": "finished", "due_videos": 300, "chunks": 4, "returned": 290, "not_returned": 10,
      "rows_written": 290, "requests_used": 5, "gate": None, "chunks_skipped_error": 0, "outage_suspected": False,
      "by_region_day": {"GB|20260915": {"due": 300, "returned": 290, "not_returned": 10}}}
json.dump(sb, open(os.path.join(L, f"summary_backtrack_{BT}.json"), "w"))
with open(os.path.join(L, f"requests_backtrack_{BT}.jsonl"), "w") as f_:
    f_.write('{"ts_utc": "2026-10-07T19:00:01+00:00"}\n' * 5)
C.append(("backtrack run matching its summary = PASS", vr.validate_backtrack(BT).verdict == "PASS"))
tb = pd.read_csv(os.path.join(bd, "tracking.csv"), dtype=str); tb.iloc[:-1].to_csv(os.path.join(bd, "tracking.csv"), index=False)
C.append(("backtrack lost row = FAIL", any(c["check"] == "rows" and c["level"] == "FAIL" for c in vr.validate_backtrack(BT).checks)))
tb.to_csv(os.path.join(bd, "tracking.csv"), index=False)
ab = pd.read_csv(os.path.join(bd, "attempted.csv"), dtype=str); ab.iloc[:-3].to_csv(os.path.join(bd, "attempted.csv"), index=False)
C.append(("backtrack attempted.csv short = FAIL", vr.validate_backtrack(BT).verdict == "FAIL"))
ab.to_csv(os.path.join(bd, "attempted.csv"), index=False)
json.dump({**sb, "chunks": 195}, open(os.path.join(L, f"summary_backtrack_{BT}.json"), "w"))
C.append(("backtrack finished without a passed gate = FAIL", vr.validate_backtrack(BT).verdict == "FAIL"))
json.dump(sb, open(os.path.join(L, f"summary_backtrack_{BT}.json"), "w"))
os.remove(os.path.join(bd, "attempted.csv"))
r = vr.validate_backtrack(BT)
C.append(("backtrack without attempted.csv (6 Oct run) = WARN only", r.verdict == "WARN"))
r.write()

# reports contain no IDs
for rid in (SNAP, DAY):
    vr.validate_snapshot(rid).write() if rid == SNAP else vr.validate_daily(rid, True).write()
text = "".join(open(os.path.join(L, f)).read() for f in os.listdir(L) if f.startswith("validation_"))
C.append(("reports contain no video IDs", not any(x in text for x in ("711000", "811000", "911000", "81000000", "9500000"))))

for name, ok in C:
    print(("PASS " if ok else "FAIL ") + name)
ok = all(p for _, p in C)
print(f"{sum(p for _, p in C)}/{len(C)} {'ALL PASS' if ok else 'SOME FAILED'}")
shutil.rmtree(TMP)
sys.exit(0 if ok else 1)
