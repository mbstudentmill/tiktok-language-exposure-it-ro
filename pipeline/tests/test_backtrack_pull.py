"""Offline test of backtrack_pull.py against a simulated API (no network, no Vault). Run: python3 tests/test_backtrack_pull.py"""
import importlib, json, os, random, sys, tempfile, types, glob
from datetime import date, datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
sys.modules.setdefault("hvac", types.ModuleType("hvac"))
import pandas as pd

class R:
    def __init__(s, st, p): s.status_code, s._p, s.text = st, p, json.dumps(p)
    def json(s): return s._p

def make_api(keep=0.97, calls=None):
    calls = calls if calls is not None else []
    def post(url, json=None, data=None, headers=None, timeout=None):
        if "oauth" in url: return R(200, {"access_token": "t", "expires_in": 7200})
        calls.append(json)
        f = json["query"]["and"][0]
        assert f["field_name"] == "video_id" and f["operation"] == "IN" and len(f["field_values"]) <= 95
        rng = random.Random(len(calls))
        vids = [{"id": i, "create_time": 1758000000, "view_count": 9, "favorites_count": 1} for i in f["field_values"] if rng.random() < keep]
        return R(200, {"data": {"videos": vids, "has_more": False}, "error": {"code": "ok"}})
    return post, calls

def setup(tmp, used_today=0):
    rng = random.Random(1); pool = {}
    for day in range(1, 20):
        for reg in ("GB", "IT", "RO"):
            pool[(day, reg)] = [str(7_400_000_000_000_000_000 + day * 10**7 + i + {"GB": 0, "IT": 10**5, "RO": 2 * 10**5}[reg]) for i in range(70)]
    for plan, run, draws in (("day1", "run_a", (0, 1)), ("day4", "run_b", (1,))):    # draw 1 repeated in day4 → duplicates
        d = f"{tmp}/data/snapshots/{plan}/{run}"; os.makedirs(d, exist_ok=True)
        rows = [{"measured_at_utc": "x", "run_id": run, "block": "S4", "query_region": reg, "query_day": f"202609{day:02d}",
                 "draw_no": k, "id": i, "video_description": "caption"} for (day, reg), ids in pool.items() for k in draws
                for i in ids[k * 35:(k + 1) * 35]]
        pd.DataFrame(rows).to_csv(f"{d}/S4_SEP2026{'_X' if plan != 'day1' else ''}.csv", index=False)
    os.makedirs(f"{d}/../../day1/run_a", exist_ok=True)
    pd.DataFrame([{"id": "999", "query_region": "GB", "query_day": "20260910"}]).to_csv(f"{tmp}/data/snapshots/day4/run_b/XMAS2025_PRE30_X.csv", index=False)
    os.makedirs(f"{tmp}/logs", exist_ok=True)
    with open(f"{tmp}/logs/requests_daily_x.jsonl", "w") as f_:
        f_.write('{"ts_utc": "2026-10-06T18:00:00+00:00"}\n' * used_today + '{"ts_utc": "2026-10-05T18:00:00+00:00"}\n' * 50)

def run(tmp, api, **env):
    os.environ.update({"DATA_DIR": f"{tmp}/data", "LOG_DIR": f"{tmp}/logs", **{k: str(v) for k, v in env.items()}})
    import daily_pull as dp; dp = importlib.reload(dp)
    dp.TODAY, dp.NOW = date(2026, 10, 6), datetime(2026, 10, 6, 19, 0, tzinfo=timezone.utc)
    dp.requests.post = api; dp.time.sleep = lambda s: None; dp.log.handlers.clear()
    import backtrack_pull as bt; bt = importlib.reload(bt)
    bt.load_vault_secrets = lambda: ("k", "s")
    code = bt.main()   # a refused run (exit 4) writes no summary
    return bt, code, (json.load(open(bt.SUMMARY)) if os.path.exists(bt.SUMMARY) else {})

C = []
tmp = tempfile.mkdtemp(); setup(tmp, used_today=115)
before = {p: os.path.getmtime(p) for p in glob.glob(f"{tmp}/data/**/*", recursive=True) if os.path.isfile(p)}
api, calls = make_api()
bt, code, s = run(tmp, api)
# 6–19 Sep = 14 days × 3 regions × 70 unique IDs (draw 1 appears twice); 5 Sep and older left out
C.append(("IDs de-duplicated and limited to 6–19 Sep (2,940 of 5,985 rows)", s["due_videos"] == 14 * 3 * 70 and s["s4_rows_read"] == 19 * 3 * 105))
C.append(("only S4 files read (other blocks ignored)", "999" not in set(pd.read_csv(f"{tmp}/data/backtrack/run_{bt.RUN_ID}/tracking.csv", dtype=str)["id"])))
C.append(("finished; gate passed at ~97%", code == 0 and s["status"] == "finished" and s["gate"]["passed"]))
C.append(("budget = 1000 - 10 - 115 used today - 20 reserve, capped at 250", s["budget_for_run"] == 250 and s["requests_used"] <= 250))
C.append(("rows written = returned (incl. retry), no duplicates", s["rows_written"] == s["returned"] and
          pd.read_csv(f"{tmp}/data/backtrack/run_{bt.RUN_ID}/tracking.csv", dtype=str)["id"].is_unique))
C.append(("one retry recovers some misses", s["recovered_by_retry"] > 0 and s["returned"] + s["not_returned"] == s["due_videos"]))
after = {p: os.path.getmtime(p) for p in before}
C.append(("existing files untouched (snapshots, daily log)", after == before))
C.append(("request log written in the shared format (counted by every script)",
          all('"ts_utc": "' in l for l in open(f"{tmp}/logs/requests_backtrack_{bt.RUN_ID}.jsonl")) and
          sum(1 for _ in open(f"{tmp}/logs/requests_backtrack_{bt.RUN_ID}.jsonl")) == s["requests_used"]))
C.append(("no registry, no deletions", not os.path.exists(f"{tmp}/data/panel")))
att = pd.read_csv(f"{tmp}/data/backtrack/run_{bt.RUN_ID}/attempted.csv", dtype=str)
C.append(("attempted.csv = every due ID once, returned flag matches the summary", len(att) == s["due_videos"] and att["id"].is_unique
          and int(att["returned"].astype(int).sum()) == s["returned"]))
C.append(("counts by region × posting day add up; outage flag false at ~2% missed", sum(v["due"] for v in s["by_region_day"].values()) == s["due_videos"]
          and sum(v["not_returned"] for v in s["by_region_day"].values()) == s["not_returned"] and s["outage_suspected"] is False))
api2, calls2 = make_api()
bt, code, s2 = run(tmp, api2)
C.append(("second run on the same UTC day refused, 0 requests", code == 4 and not calls2))
tmp2 = tempfile.mkdtemp(); setup(tmp2, used_today=960)
api3, calls3 = make_api()
bt, code, s3 = run(tmp2, api3)
C.append(("after 960 used: budget 10, never exceeded, stops cleanly", s3["budget_for_run"] == 10 and len(calls3) == 10 and s3["status"].startswith("stopped")))
tmp3 = tempfile.mkdtemp(); setup(tmp3)
api4, calls4 = make_api(keep=0.5)
bt, code, s4 = run(tmp3, api4)
C.append(("gate fails below 90% → stops after 6 chunks", s4["status"] == "stopped: gate failed" and len(calls4) == 6 and not s4["gate"]["passed"]))
def due_days(today):
    import daily_pull as dp
    dp.TODAY = today
    import backtrack_pull as b2; b2 = importlib.reload(b2)
    return set(b2.load_ids()[0]["create_date"])
os.environ.update({"DATA_DIR": f"{tmp}/data", "LOG_DIR": f"{tmp}/logs"})
C.append(("age cut-off: 7 Oct still includes 6 Sep, 8 Oct drops it", "20260906" in due_days(date(2026, 10, 7)) and "20260906" not in due_days(date(2026, 10, 8))))
os.environ.pop("DATA_DIR"); os.environ.pop("LOG_DIR")
ok = all(p for _, p in C)
for n, p in C: print(("PASS " if p else "FAIL ") + n)
print(f"{sum(p for _, p in C)}/{len(C)} " + ("ALL PASS" if ok else "SOME FAILED")); sys.exit(0 if ok else 1)
