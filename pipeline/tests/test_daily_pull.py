"""
Offline test of daily_pull.py v2 against a simulated TikTok API (no network, no Vault, no real data).
Run from pipeline/:  python3 tests/test_daily_pull.py
Covers the independent review's scenarios: quota stop during discovery, same-day rerun, paged tracking answers,
a small region pool with rising duplicates, a missed run day (catch-up), a mass outage, the late-start guard.
"""
import importlib
import json
import os
import random
import sys
import tempfile
import types
from datetime import date, datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.modules.setdefault("hvac", types.ModuleType("hvac"))

import pandas as pd  # noqa: E402

random.seed(11)
POOL_SIZE = {"GB": 100_000, "IT": 50_000, "RO": 1_000}   # videos per region per posting day (RO small)
POOLS = {}            # (region, day) -> list of ids
CATALOGUE = {}        # id -> video
GONE = set()


def pool(region, day):
    key = (region, day)
    if key not in POOLS:
        base = int(datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp())
        ids = []
        for _ in range(POOL_SIZE[region]):
            vid = str(7_300_000_000_000_000_000 + random.randint(0, 10**15))
            CATALOGUE[vid] = {"id": vid, "region_code": region, "create_time": base + random.randint(0, 86399),
                              "view_count": 10, "like_count": 1, "favorites_count": 0}
            ids.append(vid)
        POOLS[key] = ids
    return POOLS[key]


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._p


class FakeAPI:
    PAGE = 60   # the API may return fewer than max_count

    def __init__(self, quota=10_000, error_every=0, outage=0.0, quota_after_discovery_calls=None):
        self.calls, self.quota, self.error_every, self.outage = 0, quota, error_every, outage
        self.bodies, self.discovery_calls, self.qadc = [], 0, quota_after_discovery_calls
        self.pending = {}

    def post(self, url, json=None, data=None, headers=None, timeout=None):
        if "oauth" in url:
            return FakeResp(200, {"access_token": "t", "expires_in": 7200})
        self.calls += 1
        self.bodies.append(json)
        assert "favorites_count" in url
        if self.calls > self.quota or (self.qadc is not None and self.discovery_calls >= self.qadc):
            return FakeResp(429, {"error": {"code": "daily_quota_limit_exceeded"}})
        if self.error_every and self.calls % self.error_every == 0:
            return FakeResp(500, {"error": {"code": "internal_error"}})
        cond = json["query"]["and"][0]
        s, e = json["start_date"], json["end_date"]
        assert (datetime.strptime(e, "%Y%m%d") - datetime.strptime(s, "%Y%m%d")).days <= 30, "window > 30 days"
        # everything drifts forward over time: bump counts
        for v in CATALOGUE.values():
            v["view_count"] += 1
        if cond["field_name"] == "video_id":
            assert len(cond["field_values"]) <= 100
            key = json.get("search_id") or f"s{self.calls}"
            if json.get("cursor") and key in self.pending:
                rest = self.pending.pop(key)
            else:
                rest = []
                for i in cond["field_values"]:
                    v = CATALOGUE.get(i)
                    if not v or i in GONE or random.random() < self.outage:
                        continue
                    d = datetime.fromtimestamp(v["create_time"], timezone.utc).strftime("%Y%m%d")
                    if s <= d <= e:
                        rest.append(v)
            page, rest = rest[:self.PAGE], rest[self.PAGE:]
            if rest:
                self.pending[key] = rest
            return FakeResp(200, {"data": {"videos": page, "has_more": bool(rest), "cursor": 1, "search_id": key},
                                  "error": {"code": "ok"}})
        assert json.get("is_random") is True and s == e
        self.discovery_calls += 1
        ids = random.sample(pool(cond["field_values"][0], s), k=min(70, POOL_SIZE[cond["field_values"][0]]))
        ids.append(ids[0])                                   # a duplicate inside one response
        return FakeResp(200, {"data": {"videos": [CATALOGUE[i] for i in ids], "has_more": True},
                              "error": {"code": "ok"}})


def run_day(tmp, day, api, hour=1, **env):
    os.environ.update({"DATA_DIR": os.path.join(tmp, "data"), "LOG_DIR": os.path.join(tmp, "logs"),
                       "NEW_PER_REGION": "300", "LAG_DAYS": "7", "TRACK_DAYS": "31", "PANEL_END": "20261130",
                       "DISCOVERY_START": (day - timedelta(days=7)).strftime("%Y%m%d") if env.pop("fresh", False)
                       else os.environ.get("DISCOVERY_START", "20260924"), "CATCHUP_DAYS": "2",
                       **{k: str(v) for k, v in env.items()}})
    import daily_pull
    dp = importlib.reload(daily_pull)
    dp.TODAY = day
    dp.NOW = datetime(day.year, day.month, day.day, hour, 0, tzinfo=timezone.utc)
    dp.RUN_ID = day.strftime("%Y%m%dT") + f"{hour:02d}0000Z"
    dp.RUN_DIR = os.path.join(dp.DATA_DIR, "daily", f"run_{dp.RUN_ID}")
    dp.REQUEST_LOG = os.path.join(dp.LOG_DIR, f"requests_daily_{dp.RUN_ID}.jsonl")
    dp.SUMMARY = os.path.join(dp.LOG_DIR, f"summary_daily_{dp.RUN_ID}.json")
    dp.requests.post = api.post
    dp.load_vault_secrets = lambda: ("k", "s")
    dp.time.sleep = lambda s: None
    dp.log.handlers.clear()
    code = dp.main()
    summ = json.load(open(dp.SUMMARY)) if os.path.exists(dp.SUMMARY) else {}
    reg = pd.read_csv(dp.REGISTRY, dtype=str, keep_default_na=False) if os.path.exists(dp.REGISTRY) else None
    return dp, code, summ, reg


def main():
    tmp = tempfile.mkdtemp()
    d0 = date(2026, 10, 1)
    os.environ["DISCOVERY_START"] = (d0 - timedelta(days=7)).strftime("%Y%m%d")
    C = []

    # 1. late-start guard
    dp, code, s, reg = run_day(tmp, d0, FakeAPI(), hour=23)
    C.append(("late start refused (exit 3, nothing requested)", code == 3 and reg is None))

    # 2. day 1: discovery only, equal regions, IDs exact, duplicates inside a response removed
    dp, code, s, reg = run_day(tmp, d0, FakeAPI(error_every=13))
    day1 = (d0 - timedelta(days=7)).strftime("%Y%m%d")
    regions = s["discovery"][day1]["regions"]
    C.append(("day1 finished", code == 0 and s["status"] == "finished"))
    C.append(("day1 300 per region", all(r["new"] == 300 for r in regions.values())))
    C.append(("day1 no duplicate IDs in registry", reg["id"].is_unique and len(reg) == 900))
    C.append(("duplicates inside a response counted", all(r["dup_within_response"] > 0 for r in regions.values())))
    disc = pd.read_csv(os.path.join(dp.RUN_DIR, "discovery.csv"), dtype=str)
    C.append(("rows: timestamp, run, mode, query_day, favorites_count",
              {"measured_at_utc", "run_id", "mode", "query_day", "favorites_count"} <= set(disc.columns)))
    C.append(("IDs exact (19 digits)", disc["id"].str.fullmatch(r"\d{19}").all()))
    C.append(("errors not counted as empty draws", all(r["stop"] == "target reached" for r in regions.values())))

    # 3. same-day rerun tops up, does not double
    dp, code, s, reg = run_day(tmp, d0, FakeAPI(), hour=2)
    C.append(("rerun same day: no second batch", len(reg) == 900))
    C.append(("rerun same day: no re-tracking", s["tracking"]["due_videos"] == 0))

    # 4. day 2 with paging: tracking before discovery, all returned despite 60-per-page answers
    api = FakeAPI()
    dp, code, s, reg = run_day(tmp, d0 + timedelta(days=1), api)
    C.append(("day2 tracking first", api.bodies[0]["query"]["and"][0]["field_name"] == "video_id"))
    C.append(("day2 paging followed: 900/900 returned", s["tracking"]["returned"] == 900 and s["tracking"]["not_returned"] == 0))
    C.append(("archive-lag metric logged per region", set(s["tracking"]["changed_counts_share"]) == {"GB", "IT", "RO"}))

    # 5. small RO pool: duplicates rise and are logged
    ro = s["discovery"][(d0 + timedelta(days=1) - timedelta(days=7)).strftime("%Y%m%d")]["regions"]["RO"]
    C.append(("small pool: dup share logged", ro["dup_share"] is not None))

    # 6. quota runs out DURING discovery: every discovered ID is in the registry
    api = FakeAPI(quota_after_discovery_calls=4)
    dp, code, s, reg = run_day(tmp, d0 + timedelta(days=2), api)
    disc = pd.read_csv(os.path.join(dp.RUN_DIR, "discovery.csv"), dtype=str)
    C.append(("quota stop in discovery is clean", s["status"].startswith("stopped: quota")))
    C.append(("no discovered video lost from registry", disc["id"].isin(reg["id"]).all()))

    # 7. missed day (d0+3 skipped) -> catch-up on d0+4 fills the open posting days
    dp, code, s, reg = run_day(tmp, d0 + timedelta(days=4), FakeAPI())
    kinds = {d: v["kind"] for d, v in s["discovery"].items()}
    C.append(("catch-up fills missed posting days", list(kinds.values()).count("catchup") >= 1))

    # 8. 10% genuinely gone: suspect after 2 days, missing after 6, date = first miss
    gone = set(random.sample(list(reg["id"]), 90)); GONE.update(gone)
    first = d0 + timedelta(days=5)
    for k in range(7):
        dp, code, s, reg = run_day(tmp, first + timedelta(days=k), FakeAPI())
        if k == 1:
            C.append(("suspect after 2 days (still tracked)", (reg.loc[reg["id"].isin(gone), "status"] == "suspect").all()))
    g = reg[reg["id"].isin(gone)]
    C.append(("missing after 6 days", (g["status"] == "missing").all()))
    C.append(("missing_since = first miss date", (g["missing_since"] == first.strftime("%Y%m%d")).all()))

    # 9. mass outage day: misses not counted
    before = reg.set_index("id")["missing_streak"].copy()
    dp, code, s, reg = run_day(tmp, first + timedelta(days=7), FakeAPI(outage=0.3))
    after = reg.set_index("id")["missing_streak"]
    active_ids = reg.loc[reg["status"] == "active", "id"]
    C.append(("outage guard on", s["tracking"]["outage_guard"] is True))
    C.append(("outage: no new misses counted", (after[active_ids] == before.reindex(active_ids).fillna("0")).all()))

    # 10. tracking stops after TRACK_DAYS; steady-state includes old panel field
    dp, code, s, reg = run_day(tmp, d0 + timedelta(days=45), FakeAPI())
    C.append(("no tracking beyond TRACK_DAYS for early cohorts",
              s["tracking"]["due_videos"] < int((reg["status"] != "missing").sum())))
    C.append(("steady-state models old panel", "old_panel_requests" in s["steady_state"]))

    # 11. invalid old panel file stops before any request
    tmp2 = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp2, "data", "panel"))
    pd.DataFrame({"id": ["7.3e18"], "region": ["GB"], "create_date": ["20241201"]}).to_csv(
        os.path.join(tmp2, "data", "panel", "old_panel_ids.csv"), index=False)
    api = FakeAPI()
    try:
        run_day(tmp2, d0, api)
        stopped = False
    except SystemExit:
        stopped = True
    C.append(("invalid old panel stops before requests", stopped and api.calls == 0))

    ok = True
    for name, passed in C:
        ok &= bool(passed)
        print(("PASS " if passed else "FAIL ") + name)
    print(f"{sum(bool(p) for _, p in C)}/{len(C)} " + ("ALL PASS" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
