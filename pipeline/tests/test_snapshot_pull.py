"""Offline test of snapshot_pull.py against a simulated API (no network, no Vault). Run: python3 tests/test_snapshot_pull.py"""
import importlib, json, os, random, sys, tempfile, types
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
sys.modules.setdefault("hvac", types.ModuleType("hvac"))
import pandas as pd

class R:
    def __init__(s, st, p): s.status_code, s._p, s.text = st, p, json.dumps(p)
    def json(s): return s._p

def make_api(quota=10**6, yield_2024=70, calls=None):
    calls = calls if calls is not None else []
    def post(url, json=None, data=None, headers=None, timeout=None):
        if "oauth" in url: return R(200, {"access_token": "t", "expires_in": 7200})
        calls.append(json)
        assert "favorites_count" in url and json.get("is_random") is True and json["start_date"] == json["end_date"]
        assert "cursor" not in json, "no pagination"
        if len(calls) > quota: return R(429, {"error": {"code": "daily_quota_limit_exceeded"}})
        day = json["start_date"]; n = yield_2024 if day.startswith("2024") else 70
        base = int(datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp())
        vids = [{"id": str(7_300_000_000_000_000_000 + random.randint(0, 10**15)), "create_time": base + random.randint(0, 86399),
                 "view_count": 5, "favorites_count": 1, "region_code": json["query"]["and"][0]["field_values"][0]} for _ in range(n)]
        return R(200, {"data": {"videos": vids, "has_more": True}, "error": {"code": "ok"}})
    return post, calls

def run(tmp, plan, api, **env):
    os.environ.update({"DATA_DIR": f"{tmp}/data", "LOG_DIR": f"{tmp}/logs", "SNAPSHOT_PLAN": plan, **{k: str(v) for k, v in env.items()}})
    import snapshot_pull as sp; sp = importlib.reload(sp)
    sp.NOW = datetime(2026, 9, 29, 12, 0, tzinfo=timezone.utc)
    sp.requests.post = api; sp.load_vault_secrets = lambda: ("k", "s"); sp.time.sleep = lambda s: None; sp.log.handlers.clear()
    code = sp.main(); return sp, code, json.load(open(sp.SUMMARY))

C = []
import snapshot_pull as sp0
os.environ["SNAPSHOT_PLAN"] = "day1"; sp0 = importlib.reload(sp0)
t = sp0.build_plan(); cnt = {}
for x in t: cnt[x[0]] = cnt.get(x[0], 0) + 1
C.append(("day1 plan = 789 requests", len(t) == 789))
C.append(("Christmas 2025 = 477", sum(v for k, v in cnt.items() if k.startswith("XMAS2025")) == 477))
C.append(("BF core 2025 = 8 days x 3 regions x 3 draws", cnt["XMAS2025_BFCORE"] == 72))
ro_pre = sorted(d for b, r, d, k in t if b == "EASTER2026_PRE30" and r == "RO")
C.append(("RO Easter 2026 Pre30 = 13 Mar-11 Apr (Orthodox)", ro_pre[0] == "20260313" and ro_pre[-1] == "20260411"))
os.environ["SNAPSHOT_PLAN"] = "day2"; sp0 = importlib.reload(sp0)
C.append(("day2 plan = 660", len(sp0.build_plan()) == 660))
order = sp0.interleave(sp0.build_plan())
C.append(("lag monitor last", all(x[0] == "LAGMON" for x in order[-6:])))

tmp = tempfile.mkdtemp()
api, calls = make_api(quota=300)
sp, code, s = run(tmp, "day1", api)
C.append(("quota stop clean", s["status"].startswith("stopped") and code == 0))
C.append(("pre-test ran first", all(c["start_date"] in ("20241205", "20251205") for c in calls[:12])))
first_round = calls[12:200]
_saved_plan = sp0.PLAN; sp0.PLAN = "day1"   # no reload here (a reload would change RUN_ID/RUN_DIR of the module under test)
mid = [x for x in sp0.interleave(sp0.build_plan()) if not x[0].startswith(("PRETEST", "LAGMON"))]
sp0.PLAN = _saved_plan
first2 = next(i for i, x in enumerate(mid) if x[3] == 2)
C.append(("round-robin: every draw-1 task comes before any draw-2 task", all(x[3] == 1 for x in mid[:first2]) and sum(1 for x in mid if x[3] == 1) == first2))
C.append(("no panel registry written", not os.path.exists(f"{tmp}/data/panel/registry.csv")))
csvs = [f for f in os.listdir(sp.RUN_DIR) if f.endswith(".csv")]
df = pd.concat(pd.read_csv(os.path.join(sp.RUN_DIR, f), dtype=str) for f in csvs)
C.append(("rows have measured_at, block, draw_no, favorites_count", {"measured_at_utc", "block", "draw_no", "favorites_count"} <= set(df.columns)))
C.append(("IDs exact", df["id"].str.fullmatch(r"\d{19}").all()))
blocks_seen = {c["start_date"][:4] for c in calls[12:]}
C.append(("partial run is spread over blocks (2025 + 2026 days)", {"2025", "2026"} <= blocks_seen))
done_before = len(json.load(open(sp.PROGRESS)))
api2, calls2 = make_api()
sp, code, s = run(tmp, "day1", api2)
C.append(("resume: only remaining tasks requested", len(calls2) == 789 - done_before and s["status"] == "finished"))
C.append(("hours + dup_share in summary", all("hours_covered" in x and "dup_share" in x for b in s["blocks"].values() for x in b.values())))

tmp3 = tempfile.mkdtemp()
api3, calls3 = make_api(yield_2024=20)
sp, code, s = run(tmp3, "pretest", api3)
api4, calls4 = make_api()
sp, code, s = run(tmp3, "day2", api4)
C.append(("day2 skips Christmas 2024 if 2024 yield < 50% of 2025", not any(c["start_date"].startswith("2024") for c in calls4) and len(calls4) == 186))

os.environ["FORCE_LATE"] = "0"
import snapshot_pull as spl; spl = importlib.reload(spl)
spl.NOW = datetime(2026, 9, 29, 23, 0, tzinfo=timezone.utc); spl.log.handlers.clear()
C.append(("late start refused", spl.main() == 3))

os.environ["SNAPSHOT_PLAN"] = "bf_extra"; spb = importlib.reload(sp0)
pb = spb.build_plan(); from collections import Counter as _C
C.append(("bf_extra = 66 requests, balanced 22 per market", len(pb) == 66 and set(_C(r for _, r, _, _ in pb).values()) == {22}))
C.append(("bf_extra dates Mon-Sun: 4-10 Nov 2024, 3-9 Nov 2025, 21-24 Nov 2024, 20-23 Nov 2025", sorted({d for _, _, d, _ in pb})[0] == "20241104" and "20241111" not in {d for _, _, d, _ in pb} and "20251110" not in {d for _, _, d, _ in pb} and "20251109" in {d for _, _, d, _ in pb} and "20251123" in {d for _, _, d, _ in pb}))
C.append(("bf_extra uses draw number 2", {k for *_, k in pb} == {2}))
sp0.PLAN = "day3"; p3 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
from collections import Counter as _C3
C.append(("day3 = 655 requests, balanced per market (218 GB/IT, 219 RO)", len(p3) == 655 and _C3(r for _, r, _, _ in p3) == {"GB": 218, "IT": 218, "RO": 219}))
C.append(("day3 re-tests come first", [t[0] for t in p3[:4]].count("RETEST_XMAS2024_BFCORE") + [t[0] for t in p3[:4]].count("RETEST_XMAS2025_PRE30") == 4))
C.append(("day3 skips bf_extra days, no duplicate tasks", "20251105" not in {d for b, _, d, _ in p3 if b == "XMAS2025_PRE60_X"} and len(set(p3)) == len(p3)))
C.append(("day3 baseline has draws 2 and 3", {k for b, _, _, k in p3 if "BASELINE" in b} == {2, 3}))
sp0.PLAN = "day4"; sp0.NOW = datetime(2026, 10, 2, 19, 30, tzinfo=timezone.utc); p4 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
n4 = _C3(b for b, *_ in p4); fam = lambda b: b[:-2] if b.endswith("_X") else b
C.append(("day4 = 846 requests (fits the 871 budget with 25 for retries), balanced 282 per market", len(p4) == 846 and set(_C3(r for _, r, _, _ in p4).values()) == {282}))
C.append(("day4 priority order: Pre30 (135) first, then S4 (57), baseline (177), Easter (360), core (45), sub-windows (66), lag monitor last",
          all("PRE30_X" in b and b.startswith("XMAS") for b, *_ in p4[:135]) and all(b == "S4_SEP2026_X" for b, *_ in p4[135:192])
          and all("BASELINE" in b for b, *_ in p4[192:369]) and all(b.startswith("EASTER") for b, *_ in p4[369:729])
          and all("BFCORE" in b for b, *_ in p4[729:774]) and all(b.endswith(("EARLYNOV_X", "AMZSTART_X")) for b, *_ in p4[774:840])
          and all(b == "LAGMON" for b, *_ in p4[840:])))
C.append(("day4 both years together: Pre30 68+1/66, baseline 90/87, core 24/21, Easter 180/180", n4["XMAS2025_PRE30_X"] == 69 and n4["XMAS2024_PRE30_X"] == 66
          and n4["XMAS2025_BASELINE_X"] == 90 and n4["XMAS2024_BASELINE_X"] == 87 and n4["XMAS2025_BFCORE_X"] == 24 and n4["XMAS2024_BFCORE_X"] == 21
          and sum(v for b, v in n4.items() if b.startswith("EASTER2026")) == 180 and sum(v for b, v in n4.items() if b.startswith("EASTER2025")) == 180))
C.append(("day4 skips confirmed archive gaps (28 Sep 2024, 26 Nov 2024); RO 17 Dec 2025 only as draw 4", not any(d in ("20240928", "20241126") for _, _, d, _ in p4)
          and [k for b, r, d, k in p4 if (r, d) == ("RO", "20251217")] == [4]))
C.append(("day4 no duplicate tasks; nothing saved for posting days from 20 Sep 2026 (panel)", len(set(p4)) == len(p4)
          and all(d < "20260920" for b, _, d, _ in p4 if b != "LAGMON") and sorted({d for b, _, d, _ in p4 if b == "LAGMON"}) == ["20260924", "20260925"]))
_old = set()
for _pl in ("day1", "day2", "bf_extra", "day3"):
    sp0.PLAN = _pl; _old |= {(fam(b).replace("RETEST_", ""), r, d, k) for b, r, d, k in sp0.build_plan() if b != "LAGMON"}
sp0.PLAN = _saved_plan
C.append(("day4 draw numbers never clash with day1/day2/bf_extra/day3 (block family, region, day, draw)", not ({(fam(b), r, d, k) for b, r, d, k in p4} & _old)))
_prev = {}
for f_, r, d, k in _old: _prev[(f_, r, d)] = max(k, _prev.get((f_, r, d), 0))
C.append(("day4 draw number = last existing draw + 1 on every region-day", all(k == _prev.get((fam(b), r, d), 0) + 1 for b, r, d, k in p4 if b != "LAGMON")))
tmp4 = tempfile.mkdtemp(); os.makedirs(f"{tmp4}/logs")
with open(f"{tmp4}/logs/requests_daily_x.jsonl", "w") as f_: f_.write('{"ts_utc": "2026-09-29T10:00:00+00:00"}\n' * 99)
api5, calls5 = make_api()
sp, code, s = run(tmp4, "day4", api5)
C.append(("day4 full run after a 99-request daily: finished inside the budget of 871", s["status"] == "finished" and s["budget_for_run"] == 871 and s["requests_used"] == len(calls5) <= 871))
C.append(("day4 run: lag monitor not saved, no panel registry written", "LAGMON.csv" not in os.listdir(sp.RUN_DIR) and not os.path.exists(f"{tmp4}/data/panel/registry.csv")))
tmp5 = tempfile.mkdtemp(); api6, calls6 = make_api(quota=200)
sp, code, s = run(tmp5, "day4", api6)
C.append(("day4 early stop after 200: Pre30 (135) and S4 (57) complete before anything else", s["status"].startswith("stopped") and code == 0 and len(json.load(open(sp.PROGRESS))) == 200
          and sum(1 for k_ in json.load(open(sp.PROGRESS)) if "PRE30_X" in k_) == 135 and sum(1 for k_ in json.load(open(sp.PROGRESS)) if k_.startswith("S4_")) == 57))
sp0.PLAN = "day5"; p5 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
n5 = _C3(b for b, *_ in p5); _old5 = _old | {(fam(b), r, d, k) for b, r, d, k in p4 if b != "LAGMON"}; _prev5 = {}
for f_, r, d, k in _old5: _prev5[(f_, r, d)] = max(k, _prev5.get((f_, r, d), 0))
C.append(("day5 = 949 requests (316 GB/IT, 317 RO), no duplicate tasks, no lag monitor", len(p5) == 949 == len(set(p5)) and _C3(r for _, r, _, _ in p5) == {"GB": 316, "IT": 316, "RO": 317} and "LAGMON" not in n5))
C.append(("day5 priority order: S4 (51), Pre60 (111), Post30 (180), Pre30 + 2 single days (136), Easter (360), sub-windows (66), core (45)",
          all(b == "S4_SEP2026_X" for b, *_ in p5[:51]) and all("PRE60_X" in b for b, *_ in p5[51:162]) and all("POST30_X" in b and b.startswith("XMAS") for b, *_ in p5[162:342])
          and all(b.startswith("XMAS") and ("PRE30_X" in b or "BASELINE" in b) for b, *_ in p5[342:478]) and all(b.startswith("EASTER") for b, *_ in p5[478:838])
          and all(b.endswith(("EARLYNOV_X", "AMZSTART_X")) for b, *_ in p5[838:904]) and all("BFCORE" in b for b, *_ in p5[904:])))
C.append(("day5 draw number = last existing draw + 1 on every region-day (incl. day4); no clash with any earlier plan", all(k == _prev5.get((fam(b), r, d), 0) + 1 for b, r, d, k in p5)
          and not ({(fam(b), r, d, k) for b, r, d, k in p5} & _old5)))
C.append(("day5 both years together, gaps skipped, S4 3-19 Sep only, nothing for panel days", n5["XMAS2025_PRE60_X"] == 54 and n5["XMAS2024_PRE60_X"] == 57 and n5["XMAS2025_POST30_X"] == n5["XMAS2024_POST30_X"] == 90
          and n5["XMAS2025_PRE30_X"] == 69 and n5["XMAS2024_PRE30_X"] == 66 and n5["XMAS2025_BASELINE_X"] == 1 and n5["XMAS2025_BFCORE_X"] == 24 and n5["XMAS2024_BFCORE_X"] == 21
          and not any(d in ("20240928", "20241126") for _, _, d, _ in p5) and min(d for b, _, d, _ in p5 if b.startswith("S4")) == "20260903" and all(d < "20260920" for _, _, d, _ in p5)))
tmp6 = tempfile.mkdtemp(); os.makedirs(f"{tmp6}/logs")
with open(f"{tmp6}/logs/requests_daily_x.jsonl", "w") as f_: f_.write('{"ts_utc": "2026-09-29T10:00:00+00:00"}\n' * 150)
api7, calls7 = make_api()
sp, code, s = run(tmp6, "day5", api7)
_done5 = json.load(open(sp.PROGRESS))
C.append(("day5 after a 150-request daily: stops cleanly at the budget of 820, never above it", s["status"].startswith("stopped") and code == 0 and s["budget_for_run"] == 820 and len(calls7) == 820 == len(_done5)))
C.append(("day5 budget stop: groups 1-4 complete (478), Easter partly done, sub-windows and core untouched; no registry", sum(1 for k_ in _done5 if not k_.startswith("EASTER")) == 478
          and not any(("EARLYNOV" in k_ or "AMZSTART" in k_ or "BFCORE" in k_) for k_ in _done5) and not os.path.exists(f"{tmp6}/data/panel/registry.csv")))
api8, calls8 = make_api()
sp, code, s = run(tmp6, "day5", api8, DAILY_REQUEST_LIMIT=10**6)
C.append(("day5 resume: only the remaining 129 tasks requested", len(calls8) == 949 - 820 and s["status"] == "finished"))
sp0.PLAN = "day6"; p6 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
n6 = _C3(b for b, *_ in p6); _old6 = _old5 | {(fam(b), r, d, k) for b, r, d, k in p5}; _prev6 = {}
for f_, r, d, k in _old6: _prev6[(f_, r, d)] = max(k, _prev6.get((f_, r, d), 0))
C.append(("day6 = 471 requests, no duplicate tasks, no lag monitor", len(p6) == 471 == len(set(p6)) and "LAGMON" not in n6))
C.append(("day6 priority order: S4 (48), Pre30 (135), baseline (177), Pre60 (111)",
          all(b == "S4_SEP2026_X" for b, *_ in p6[:48]) and all("PRE30_X" in b for b, *_ in p6[48:183])
          and all("BASELINE" in b for b, *_ in p6[183:360]) and all("PRE60_X" in b for b, *_ in p6[360:])))
C.append(("day6 draw number = last existing draw + 1 on every region-day (incl. day5); no clash with any earlier plan", all(k == _prev6.get((fam(b), r, d), 0) + 1 for b, r, d, k in p6)
          and not ({(fam(b), r, d, k) for b, r, d, k in p6} & _old6)))
C.append(("day6 gaps skipped, S4 4-19 Sep only, nothing for panel days", not any(d in ("20240928", "20241126") for _, _, d, _ in p6)
          and min(d for b, _, d, _ in p6 if b.startswith("S4")) == "20260904" and all(d < "20260920" for _, _, d, _ in p6)))
tmp7 = tempfile.mkdtemp(); os.makedirs(f"{tmp7}/logs")
with open(f"{tmp7}/logs/requests_daily_x.jsonl", "w") as f_: f_.write('{"ts_utc": "2026-09-29T10:00:00+00:00"}\n' * 700)
os.environ["DAILY_REQUEST_LIMIT"] = "1000"; api9, calls9 = make_api()
sp, code, s = run(tmp7, "day6", api9)
_done6 = json.load(open(sp.PROGRESS))
C.append(("day6 after 700 used: stops cleanly at the budget of 270, S4 + Pre30 complete first", s["status"].startswith("stopped") and code == 0
          and s["budget_for_run"] == 270 and len(calls9) == 270 == len(_done6) and sum(1 for k_ in _done6 if k_.startswith("S4_") or "PRE30_X" in k_) == 183))
sp0.PLAN = "day7"; p7 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_old7 = _old6 | {(fam(b), r, d, k) for b, r, d, k in p6}; _prev7 = {}
for f_, r, d, k in _old7: _prev7[(f_, r, d)] = max(k, _prev7.get((f_, r, d), 0))
C.append(("day7 = 45 requests, S4 5-19 Sep only, draw = last existing + 1, no clash", len(p7) == 45 == len(set(p7))
          and all(b == "S4_SEP2026_X" for b, *_ in p7) and min(d for _, _, d, _ in p7) == "20260905" and max(d for _, _, d, _ in p7) == "20260919"
          and all(k == _prev7.get((fam(b), r, d), 0) + 1 for b, r, d, k in p7) and not ({(fam(b), r, d, k) for b, r, d, k in p7} & _old7)))
sp0.PLAN = "day8"; p8 = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_old8 = _old7 | {(fam(b), r, d, k) for b, r, d, k in p7}; _prev8 = {}
for f_, r, d, k in _old8: _prev8[(f_, r, d)] = max(k, _prev8.get((f_, r, d), 0))
C.append(("day8 = 1,074 requests, no duplicates, gaps skipped, nothing for panel days", len(p8) == 1074 == len(set(p8))
          and not any(d in ("20240928", "20241126") for _, _, d, _ in p8) and all(d < "20260920" for _, _, d, _ in p8)))
C.append(("day8 priority: Post30 + Easter (540), Pre60 + sub-windows (177), core (45), Pre30 (135), baseline (177)",
          all(("POST30_X" in b and b.startswith("XMAS")) or b.startswith("EASTER") for b, *_ in p8[:540])
          and all("PRE60_X" in b or b.endswith(("EARLYNOV_X", "AMZSTART_X")) for b, *_ in p8[540:717]) and all("BFCORE" in b for b, *_ in p8[717:762])
          and all("PRE30_X" in b and b.startswith("XMAS") for b, *_ in p8[762:897]) and all("BASELINE" in b for b, *_ in p8[897:])))
C.append(("day8 draw number = last existing draw + 1 on every region-day (incl. day5-day7); no clash", all(k == _prev8.get((fam(b), r, d), 0) + 1 for b, r, d, k in p8)
          and not ({(fam(b), r, d, k) for b, r, d, k in p8} & _old8)))
tmp8 = tempfile.mkdtemp(); os.makedirs(f"{tmp8}/logs")
with open(f"{tmp8}/logs/requests_daily_x.jsonl", "w") as f_: f_.write('{"ts_utc": "2026-09-29T10:00:00+00:00"}\n' * 160)
os.environ["DAILY_REQUEST_LIMIT"] = "1000"; api10, calls10 = make_api()
sp, code, s = run(tmp8, "day8", api10)
_done8 = json.load(open(sp.PROGRESS))
C.append(("day8 after 160 used: stops cleanly at the budget of 810, groups 1-3 complete first", s["status"].startswith("stopped") and code == 0
          and s["budget_for_run"] == 810 and len(calls10) == 810 == len(_done8) and sum(1 for k_ in _done8 if "BASELINE" not in k_ and not ("PRE30_X" in k_ and k_.startswith("XMAS"))) == 762))
sp0.PLAN = "fill_20261006"; pf = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldf = _old8 | {(fam(b), r, d, k) for b, r, d, k in p8}; _prevf = {}
for f_, r, d, k in _oldf: _prevf[(f_, r, d)] = max(k, _prevf.get((f_, r, d), 0))
C.append(("fill_20261006 = 540 tasks, Post30 (180) then Easter (360), no S4, no duplicates", len(pf) == 540 == len(set(pf))
          and all("POST30_X" in b and b.startswith("XMAS") for b, *_ in pf[:180]) and all(b.startswith("EASTER") for b, *_ in pf[180:])
          and not any(b.startswith("S4") for b, *_ in pf)))
C.append(("fill_20261006 draw number = last existing draw + 1 (after day8); no clash", all(k == _prevf.get((fam(b), r, d), 0) + 1 for b, r, d, k in pf)
          and not ({(fam(b), r, d, k) for b, r, d, k in pf} & _oldf)))
tmpf = tempfile.mkdtemp(); os.makedirs(f"{tmpf}/logs")
with open(f"{tmpf}/logs/requests_daily_x.jsonl", "w") as f_: f_.write('{"ts_utc": "2026-09-29T10:00:00+00:00"}\n' * 592)
os.environ["DAILY_REQUEST_LIMIT"] = "1000"; apif, callsf = make_api()
sp, code, s = run(tmpf, "fill_20261006", apif)
C.append(("fill_20261006 after 592 used: stops cleanly at the budget of 378, Post30 complete first", s["status"].startswith("stopped") and code == 0
          and s["budget_for_run"] == 378 and len(callsf) == 378 and sum(1 for k_ in json.load(open(sp.PROGRESS)) if "POST30" in k_ and k_.startswith("XMAS")) == 180))
sp0.PLAN = "fill_20261007"; pg = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldg = _oldf | {(fam(b), r, d, k) for b, r, d, k in pf}; _prevg = {}
for f_, r, d, k in _oldg: _prevg[(f_, r, d)] = max(k, _prevg.get((f_, r, d), 0))
C.append(("fill_20261007 = 717 tasks in priority order (Pre60 + sub-windows 177, Post30 180, Easter 360), no S4, no duplicates",
          len(pg) == 717 == len(set(pg)) and all("PRE60_X" in b or b.endswith(("EARLYNOV_X", "AMZSTART_X")) for b, *_ in pg[:177])
          and all("POST30_X" in b and b.startswith("XMAS") for b, *_ in pg[177:357]) and all(b.startswith("EASTER") for b, *_ in pg[357:])
          and not any(b.startswith("S4") for b, *_ in pg)))
C.append(("fill_20261007 draw number = last existing draw + 1 (after fill_20261006); no clash with any earlier plan",
          all(k == _prevg.get((fam(b), r, d), 0) + 1 for b, r, d, k in pg) and not ({(fam(b), r, d, k) for b, r, d, k in pg} & _oldg)))
sp0.PLAN = "fill_20261007"; C.append(("fill_* plans keep their own order (interleave does not re-sort)", sp0.interleave(sp0.build_plan()) == sp0.build_plan())); sp0.PLAN = _saved_plan
sp0.PLAN = "fill_20261008"; ph = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldh = _oldg | {(fam(b), r, d, k) for b, r, d, k in pg}; _prevh = {}
for f_, r, d, k in _oldh: _prevh[(f_, r, d)] = max(k, _prevh.get((f_, r, d), 0))
C.append(("fill_20261008 = 534 tasks in priority order (Pre30 135, BF core 45, baseline 177, Pre60 + sub-windows 177), no S4/Easter, no duplicates",
          len(ph) == 534 == len(set(ph)) and all("PRE30_X" in b for b, *_ in ph[:135]) and all("BFCORE_X" in b for b, *_ in ph[135:180])
          and all("BASELINE_X" in b for b, *_ in ph[180:357]) and all("PRE60_X" in b or b.endswith(("EARLYNOV_X", "AMZSTART_X")) for b, *_ in ph[357:])
          and not any(b.startswith(("S4", "EASTER")) for b, *_ in ph)))
C.append(("fill_20261008 draw number = last existing draw + 1 (after fill_20261007); no clash with any earlier plan",
          all(k == _prevh.get((fam(b), r, d), 0) + 1 for b, r, d, k in ph) and not ({(fam(b), r, d, k) for b, r, d, k in ph} & _oldh)))
sp0.PLAN = "fill_20261009"; pi = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldi = _oldh | {(fam(b), r, d, k) for b, r, d, k in ph}; _previ = {}
for f_, r, d, k in _oldi: _previ[(f_, r, d)] = max(k, _previ.get((f_, r, d), 0))
C.append(("fill_20261009 = 540 tasks (Christmas Post30 180, then Easter 360), no S4, no duplicates",
          len(pi) == 540 == len(set(pi)) and all("POST30_X" in b and b.startswith("XMAS") for b, *_ in pi[:180])
          and all(b.startswith("EASTER") for b, *_ in pi[180:]) and not any(b.startswith("S4") for b, *_ in pi)))
C.append(("fill_20261009 draw number = last existing draw + 1 (after fill_20261008); no clash with any earlier plan",
          all(k == _previ.get((fam(b), r, d), 0) + 1 for b, r, d, k in pi) and not ({(fam(b), r, d, k) for b, r, d, k in pi} & _oldi)))
sp0.PLAN = "fill_20261010"; pj = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldj = _oldi | {(fam(b), r, d, k) for b, r, d, k in pi}; _prevj = {}
for f_, r, d, k in _oldj: _prevj[(f_, r, d)] = max(k, _prevj.get((f_, r, d), 0))
C.append(("fill_20261010 = 717 tasks: Easter Pre60 draw 1 (180), draw 2 (180), then draw 8 Pre30/BF core/baseline (357); 30 days per cell; no S4, no duplicates",
          len(pj) == 717 == len(set(pj)) and all("PRE60" in b and b.startswith("EASTER") and k == 1 for b, r, d, k in pj[:180])
          and all("PRE60" in b and k == 2 for b, r, d, k in pj[180:360]) and all(b.endswith(("PRE30_X", "BFCORE_X", "BASELINE_X")) for b, *_ in pj[360:])
          and all(sum(1 for b, r, d, k in pj if b == bb and r == rr and k == 1) == 30 for bb in ("EASTER2026_PRE60", "EASTER2025_PRE60") for rr in sp0.REGIONS)
          and not any(b.startswith("S4") for b, *_ in pj)))
C.append(("fill_20261010 draw number = last existing draw + 1 (Easter Pre60 new: 1, 2); no clash with any earlier plan",
          all(k == _prevj.get((fam(b), r, d), 0) + 1 for b, r, d, k in pj if k != 2 or "PRE60" not in b)
          and all(k == 2 for b, r, d, k in pj[180:360]) and not ({(fam(b), r, d, k) for b, r, d, k in pj} & _oldj)))
sp0.PLAN = "fill_20261011"; pk = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldk = _oldj | {(fam(b), r, d, k) for b, r, d, k in pj}
C.append(("fill_20261011 = 360 tasks: Easter Pre60 draw 3 (180) then draw 4 (180); 30 days per cell; same cells as fill_20261010; no duplicates",
          len(pk) == 360 == len(set(pk)) and all(k == 3 for *_, k in pk[:180]) and all(k == 4 for *_, k in pk[180:])
          and {(b, r, d) for b, r, d, k in pk[:180]} == {(b, r, d) for b, r, d, k in pj[:180]} == {(b, r, d) for b, r, d, k in pk[180:]}))
C.append(("fill_20261011 draw number follows fill_20261010 (draws 1-2 → 3-4); no clash with any earlier plan",
          not ({(fam(b), r, d, k) for b, r, d, k in pk} & _oldk) and all((fam(b), r, d, 2) in _oldk for b, r, d, k in pk)))
sp0.PLAN = "fill_20261012"; pl = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldl = _oldk | {(fam(b), r, d, k) for b, r, d, k in pk}; _prevl = {}
for f_, r, d, k in _oldl: _prevl[(f_, r, d)] = max(k, _prevl.get((f_, r, d), 0))
C.append(("fill_20261012 = 357 tasks: draw 9 Pre30/BF core/baseline, 2025 first (183) then 2024 (174); same cells as fill_20261010 draw 8; no S4/Easter, no duplicates",
          len(pl) == 357 == len(set(pl)) and all(b.startswith("XMAS2025") for b, *_ in pl[:183]) and all(b.startswith("XMAS2024") for b, *_ in pl[183:])
          and {(b, r, d) for b, r, d, k in pl} == {(b, r, d) for b, r, d, k in pj[360:]}))
C.append(("fill_20261012 draw number = last existing draw + 1 (after fill_20261010); no clash with any earlier plan",
          all(k == _prevl.get((fam(b), r, d), 0) + 1 for b, r, d, k in pl) and not ({(fam(b), r, d, k) for b, r, d, k in pl} & _oldl)))
sp0.PLAN = "fill_20261013"; pm = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldm = _oldl | {(fam(b), r, d, k) for b, r, d, k in pl}; _prevm = {}
for f_, r, d, k in _oldm: _prevm[(f_, r, d)] = max(k, _prevm.get((f_, r, d), 0))
C.append(("fill_20261013 = 717 tasks: draw 8 Christmas Pre60 + sub-windows (177), Post30 (180), Easter Pre30/Post30 (360); same cells as their draw 7; no S4/Pre60 Easter, no duplicates",
          len(pm) == 717 == len(set(pm)) and all(k == 8 for *_, k in pm) and len({(b, r, d) for b, r, d, k in pm[:177]} - {(b, r, d) for b, r, d, k in ph}) == 0
          and {(b, r, d) for b, r, d, k in pm[177:]} == {(b, r, d) for b, r, d, k in pi} and all("POST30" in b for b, *_ in pm[177:357])
          and not any(b.startswith("S4") or b.startswith("EASTER") and "PRE60" in b for b, *_ in pm)))
C.append(("fill_20261013 draw number = last existing draw + 1 (all 7 → 8); no clash with any earlier plan",
          all(k == _prevm.get((fam(b), r, d), 0) + 1 for b, r, d, k in pm) and not ({(fam(b), r, d, k) for b, r, d, k in pm} & _oldm)))
sp0.PLAN = "fill_20261014"; pn = sp0.interleave(sp0.build_plan()); sp0.PLAN = _saved_plan
_oldn = _oldm | {(fam(b), r, d, k) for b, r, d, k in pm}; _prevn = {}
for f_, r, d, k in _oldn: _prevn[(f_, r, d)] = max(k, _prevn.get((f_, r, d), 0))
C.append(("fill_20261014 = 717 tasks: draw 9 on the same cells as fill_20261013, same group order (Pre60 + sub-windows, Post30, Easter); no duplicates",
          len(pn) == 717 == len(set(pn)) and all(k == 9 for *_, k in pn)
          and all({(b, r, d) for b, r, d, k in pn[a:z]} == {(b, r, d) for b, r, d, k in pm[a:z]} for a, z in ((0, 177), (177, 357), (357, 717)))))
C.append(("fill_20261014 draw number = last existing draw + 1 (8 → 9); no clash with any earlier plan",
          all(k == _prevn.get((fam(b), r, d), 0) + 1 for b, r, d, k in pn) and not ({(fam(b), r, d, k) for b, r, d, k in pn} & _oldn)))
os.environ["DAILY_REQUEST_LIMIT"] = "1000"
ok = all(p for _, p in C)
for n, p in C: print(("PASS " if p else "FAIL ") + n)
print(f"{sum(p for _, p in C)}/{len(C)} " + ("ALL PASS" if ok else "SOME FAILED")); sys.exit(0 if ok else 1)
