"""Offline test of explore_features.py + explore_wave1.py: synthetic snapshots over the real calendar, planted English gap −1.0.
No real data, no network. Run inside the image:  docker compose run --rm explore-test"""
import glob
import json
import os
import random
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_language_gap as tg  # noqa: E402  (temp folders, env, labels + frozen config)
import explore_features as xf  # noqa: E402
import explore_wave1 as w1  # noqa: E402
import periods  # noqa: E402

tg.build_fixtures(tg.TMP)
random.seed(7)
os.makedirs(os.path.join(tg.TMP, "data/snapshots/fx/run_1"), exist_ok=True)
rows, vid = [], 0
for season, period, market, day in periods.calendar():
    if season not in ("XMAS2025", "EASTER2026"):
        continue
    loc = {"GB": "en", "IT": "it", "RO": "ro"}[market]
    for k in range(6):
        vid += 1
        lang = "en" if k % 3 == 0 else (loc if k % 3 == 1 else "none")
        cap = "" if lang == "none" else tg.sent(lang) + " #fyp #perte @amico"
        gap = -1.0 if (lang == "en" and market != "GB") else 0.0
        created = datetime(day.year, day.month, day.day, 8 + k, tzinfo=timezone.utc)
        rows.append({"measured_at_utc": "2026-10-01T20:00:00Z", "block": f"{season}_{period.upper()}", "query_region": market,
                     "query_day": day.strftime("%Y%m%d"), "draw_no": 1, "id": str(70000 + vid), "create_time": int(created.timestamp()),
                     "video_description": cap, "voice_to_text": "", "username": f"user{100000 + vid % 400}" if k == 5 else f"maker{vid % 400}",
                     "view_count": int(np.exp(7 + gap + random.gauss(0, 0.2))), "like_count": 50, "comment_count": 3, "share_count": 1,
                     "favorites_count": 2, "hashtag_names": "['fyp', 'perte']", "music_id": str(5 + vid % 30), "video_duration": 20 + k,
                     "effect_ids": "['0']", "playlist_id": "0", "video_tag": "", "video_mention_list": "['amico']",
                     "sticker_info_list": json.dumps([{"sticker_name": "poll"}]) if k == 2 else "", "region_code": market})
rows.append({**rows[0], "block": "PRETEST_2025", "view_count": 10 ** 9})        # excluded
pd.DataFrame(rows).to_csv(os.path.join(tg.TMP, "data/snapshots/fx/run_1/X.csv"), index=False)

# unit checks
assert xf.local_hour(datetime(2025, 7, 1, 12, tzinfo=timezone.utc), "RO") == 15 and xf.local_hour(datetime(2025, 12, 1, 12, tzinfo=timezone.utc), "RO") == 14
assert xf.local_hour(datetime(2025, 10, 26, 0, 30, tzinfo=timezone.utc), "GB") == 1 and xf.local_hour(datetime(2025, 10, 26, 1, 30, tzinfo=timezone.utc), "GB") == 1
assert xf.BAIT_EN.match("fyp") and xf.BAIT_LOCAL.match("perte") and xf.parse_list("['a', 'b']") == ["a", "b"]

feat = xf.build()
assert len(feat) == len(rows) - 1 and set(feat["half"]) == {"discovery", "validation"}
assert "username" not in feat.columns and "id" not in feat.columns and "video_description" not in feat.columns
out = "\n".join(w1.main())
est = glob.glob(os.path.join(w1.OUT, "w1_discovery_estimates_*.csv"))[0]
e = pd.read_csv(est)
a1 = e[(e["angle"] == "A1") & (e["market"] == "IT") & (e["season"] == "XMAS2025")]
vals = [float(v) for v in a1["estimate"] if v != "not estimable"]          # short periods (Black Friday core) are not estimable in a half
assert len(vals) >= 3 and all(abs(v + 1.0) < 0.25 for v in vals), f"planted gap −1.0 must be recovered: {vals}"
assert (e["angle"] == "A1-RD").any() and (e["angle"] == "X3").any() and (e["angle"] == "X2").any()
# the planted gap is the same in every period, so the change at the event must be ~0 (catches reporting the wrong coefficient)
ev_ = [float(v) for v in e[(e["angle"] == "RQ2-half") & (e["market"] == "IT")]["estimate"] if v != "not estimable"]
assert ev_ and all(abs(v) < 0.3 for v in ev_), f"English×Event must be ~0 when the gap is constant, got {ev_}"
neg = [float(v) for v in e[(e["angle"] == "X12") & (e["spec"] == "English×Event on log_dur")]["estimate"] if v != "not estimable"]
assert all(abs(v) < 0.3 for v in neg), f"negative control on duration must be ~0, got {neg}"
for f_ in glob.glob(os.path.join(w1.OUT, "*.csv")):
    txt = open(f_).read()
    for leak in ("questo", "maker1", "user1000", "70001", "amico"):
        assert leak not in txt, f"{os.path.basename(f_)} must be aggregate only: {leak}"
print("test_explore: all checks pass")
