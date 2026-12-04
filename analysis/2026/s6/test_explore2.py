"""Offline test of explore_wave2.py: synthetic panel (+ tracking, registry status) and S4 feature rows. No real data, no network.
Run inside the image:  docker compose run --rm explore-test2"""
import os
import random
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_language_gap as tg  # noqa: E402  (temp folders, env, panel + labels + frozen config)
import explore_wave2 as w2  # noqa: E402

tg.build_fixtures(tg.TMP)
random.seed(3)
D = os.path.join(tg.TMP, "data")
disc = pd.read_csv(os.path.join(D, "daily/run_1/discovery.csv"), dtype=str)
reg = pd.read_csv(os.path.join(D, "panel/registry.csv"), dtype=str)
reg["status"] = ["missing" if i % 17 == 0 else "active" for i in range(len(reg))]
reg.to_csv(os.path.join(D, "panel/registry.csv"), index=False)
rows = []
for r in disc.itertuples():                                   # tracking to age 30; English videos grow 0.4 log points less
    created = pd.Timestamp(int(r.create_time), unit="s", tz="UTC")
    en = r.video_description.split()[0] in tg.WORDS["en"]
    for age in (12, 20, 30):
        v = float(r.view_count) * np.exp((0.6 if en else 1.0) * (age - 12) / 18)
        rows.append({"id": r.id, "measured_at_utc": (created + pd.Timedelta(days=age)).strftime("%Y-%m-%dT%H:%M:%SZ"), "view_count": int(v)})
os.makedirs(os.path.join(D, "daily/run_2"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(D, "daily/run_2/tracking.csv"), index=False)
os.makedirs(os.path.join(tg.TMP, "derived/explore"), exist_ok=True)
s4 = []
for k in range(600):                                           # S4 feature rows with a planted English gap −0.8
    mk, en = ("IT", "RO")[k % 2], k % 3 == 0
    s4.append(dict(season="S4", market=mk, pred="en" if en else ("it" if mk == "IT" else "ro"), query_day=f"202609{1 + k % 19:02d}",
                   creator=k, age_days=5 + k % 7, views=int(np.exp(8 - (0.8 if en else 0) + random.gauss(0, 0.2)))))
pd.DataFrame(s4).to_csv(os.path.join(tg.TMP, "derived/explore/features.csv.gz"), index=False)

out = "\n".join(w2.main())
e = pd.read_csv([os.path.join(w2.OUT, f) for f in os.listdir(w2.OUT) if f.startswith("w2_estimates")][0])
x1 = e[(e["angle"] == "X1") & (e["market"] == "IT")]["estimate"].astype(float).iloc[0]
assert abs(x1 + 0.8) < 0.15, f"planted S4 gap −0.8 must be recovered, got {x1}"
x4 = e[(e["angle"] == "X4") & (e["market"] == "IT")]["estimate"].astype(float).iloc[0]
assert -0.6 < x4 < -0.2, f"planted growth difference (−0.4) must come out negative, got {x4}"
assert "## H1 gate table" in out and "## attrition" in out
for f_ in os.listdir(w2.OUT):
    txt = open(os.path.join(w2.OUT, f_)).read()
    for leak in ("questo", "@u1", "9001", "c12"):                    # whole tokens only: "6.90012" is a number, not an ID
        assert not re.search(rf"(?<![\w.]){re.escape(leak)}(?![\w.])", txt), f"{f_} must be aggregate only: {leak}"
print("test_explore2: all checks pass")
