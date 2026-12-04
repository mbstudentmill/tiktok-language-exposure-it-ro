"""Offline test of language_gap.py (RQ1): synthetic panel, labels and frozen config. No real data, no network.
Run inside the image:  docker compose run --rm gap-test"""
import json
import os
import random
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp()
os.environ.update(DERIVED_DIR=os.path.join(TMP, "derived"), OUT_DIR=os.path.join(TMP, "out"), DATA_DIR=os.path.join(TMP, "data"),
                  BOOT="100")
for d in ("derived", "out", "data/panel", "data/daily/run_1"):
    os.makedirs(os.path.join(TMP, d))
import language_gap as lg  # noqa: E402
import evaluate_language_id as ev  # noqa: E402

random.seed(2)
WORDS = {"en": "the and with today love this video look new".split(),
         "it": "il che con oggi amore questo nuovo guarda bella".split(),
         "ro": "și cu azi dragoste acest nou uite frumoasă este".split()}
sent = lambda l, n=6: " ".join(random.choice(WORDS[l]) for _ in range(n))


def build_fixtures(tmp):
    """Synthetic panel (3 markets x 10 days x 40 videos; English +0.5 log views in IT/RO), labels and frozen config."""
    reg, disc, i = [], [], 0
    for mk, loc in (("IT", "it"), ("RO", "ro"), ("GB", "en")):
        for day in range(20, 30):
            for k in range(40):
                i += 1
                lang = random.choice(["en", loc, loc, "none"])
                cap = ("#fyp #viral" if lang == "none" else sent(lang) + " #fyp @someone")   # hashtag-only caption = none
                views = int(np.exp(6 + (0.5 if lang == "en" and mk != "GB" else 0) + random.gauss(0, 0.3)))
                created = pd.Timestamp(f"2026-09-{day}", tz="UTC") + pd.Timedelta(hours=k % 24)
                reg.append({"id": str(9000 + i), "region": mk, "create_date": f"202609{day}", "source": "discovery"})
                disc.append({"id": str(9000 + i), "video_description": cap, "voice_to_text": "", "username": f"c{i % 150}",
                             "view_count": views, "create_time": int(created.timestamp()),
                             "measured_at_utc": (created + pd.Timedelta(days=10 + k % 5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "sticker_info_list": json.dumps([{"sticker_text": sent(loc, 3)}]) if k % 3 == 0 else "",
                             "lang": lang, "mk": mk})
    pd.DataFrame(reg).to_csv(os.path.join(tmp, "data/panel/registry.csv"), index=False)
    dd = pd.DataFrame(disc)
    dd.drop(columns=["lang", "mk"]).to_csv(os.path.join(tmp, "data/daily/run_1/discovery.csv"), index=False)
    lab = dd[dd["lang"] != "none"].sample(150, random_state=1).reset_index(drop=True)
    rows, design = [], []
    for j, r in lab.iterrows():
        lid = f"L{j + 1:03d}"
        rows.append({"label_id": lid, "open_video": f"https://www.tiktok.com/@u{j}/video/{r['id']}", "caption": r["video_description"],
                     "hashtags": "['fyp']", "speech_to_text": "", "label": r["lang"], "other_language": "", "confidence": "sure",
                     "watched_video": "y", "notes": "", "labelled_on": "2026-12-02"})
        design.append({"label_id": lid, "id": r["id"], "stratum": f"{r['mk']}-{'none' if j % 7 == 0 else 'local'}", "weight": 1.0 + j % 4})
    pd.DataFrame(rows).to_csv(ev.TRACKER, index=False)
    pd.DataFrame(design).to_csv(ev.DESIGN, index=False)
    json.dump({"model": "charlr", "input": "text+hashtags", "fields": ["caption", "speech", "hashtags"], "frozen_at_utc": "test",
               "settings": {"ngram": [2, 5], "C": 10.0, "class_weight": "balanced", "weights": {"caption": 1, "speech": 1, "hashtags": 0}}},
              open(os.path.join(ev.DERIVED, "method_c_frozen.json"), "w"))


if __name__ == "__main__":
    build_fixtures(TMP)
    # text rule
    assert lg.strip_caption("ciao #fyp @anna https://x.y bella") == "ciao bella"
    assert lg.n_letters(lg.strip_caption("#fyp #viral 🔥 123")) == 0
    # regression: exact model with fixed effects and weights; weights = 1 gives the unweighted fit; two-way runs
    k = np.arange(200)
    df = pd.DataFrame({"x": (k * 7 % 5 > 2).astype(float), "a": (k * 3 % 11).astype(float), "g": [str(v % 8) for v in k],
                       "c": k % 13, "w": 1.0 + k % 3})
    df["y"] = 1.0 * df["x"] + 0.05 * df["a"] + df["g"].astype(int) * 0.7
    r = lg.regress(df, "y", ["x", "a"], fe="g", cluster=("g", "c"))
    assert abs(r["b"][0] - 1.0) < 1e-6 and abs(r["b"][1] - 0.05) < 1e-6 and r["G"] == 8
    rw = lg.regress(df, "y", ["x", "a"], fe="g", w="w", cluster=("g",))
    assert abs(rw["b"][0] - 1.0) < 1e-6
    df["one"] = 1.0
    r1, r0 = lg.regress(df, "y", ["x"], fe="g", w="one", cluster=("g",)), lg.regress(df, "y", ["x"], fe="g", cluster=("g",))
    assert np.allclose(r1["b"], r0["b"]) and np.allclose(r1["se"], r0["se"])
    rc = lg.regress(df, "y", ["x", "a"], w="w", cluster=("g",), const=True)
    assert len(rc["b"]) == 2, "constant must not be reported"
    assert abs(lg.t975(19) - 2.093) < 0.005 and abs(lg.t975(1000) - 1.962) < 0.002

    out = "\n".join(lg.main())
    for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert sec in out, sec
    main_it = [l for l in out.splitlines() if l.startswith("| IT | main:")][0]
    assert float(main_it.split("|")[3]) > 0.3, "synthetic English premium (+0.5) must come out clearly positive"
    cov_it = [l for l in out.splitlines() if l.startswith("| IT | 400 |")][0]
    assert float(cov_it.split("|")[-2].strip().rstrip("%")) > 15, "hashtag-only captions must be predicted none"
    for leak in ("questo", "@u1", "9001", "c12"):
        assert leak not in out, f"output must be aggregate only: {leak}"
    print("test_language_gap: all checks pass")
