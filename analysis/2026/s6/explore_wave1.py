"""Wave 1 of the exploratory catalogue (D-094): snapshot angles on one half of the posting days (HALF=discovery by default).
Reads restricted_data/derived/explore/features.csv.gz; writes aggregate CSVs to /out/explore/ and a short markdown summary.
Exploratory and descriptive only. Cells with < 10 videos or < 5 creators are suppressed. No text, IDs or usernames anywhere.
Angles: X13 quality · cells (C2, C3, B1, B2, B8, B9, X6–X9, music, duration, language shares) · histograms · within-period gaps +
X2 hurdle (A1 levels) · boundary discontinuities (A1/A4) · X5 age vs calendar · X14 placebos · X12 negative controls ·
X6 English by source · exclusion specs (spam, bots, branded, AI) · X3 Gelbach decomposition · C1/X21 engagement given views ·
GB English benchmark (A5) · feasibility counts (F1, X11) · seasonal-term misclassification check.
Run: docker compose run --rm explore-w1      Test: docker compose run --rm explore-test
"""
import os

import numpy as np
import pandas as pd

import evaluate_language_id as ev
import language_gap as lg

FEATURES = os.path.join(os.getenv("DERIVED_DIR", "/derived"), "explore", "features.csv.gz")
OUT = os.path.join(ev.OUT, "explore")
HALF = os.getenv("HALF", "discovery")
LOCAL = {"IT": "it", "RO": "ro", "GB": "en"}
MIN_V, MIN_C = 10, 5
BOUNDARIES = [("XMAS", "pre60", "bfcore"), ("XMAS", "bfcore", "pre30"), ("XMAS", "pre30", "post30"), ("EASTER", "pre30", "post30")]
SPAN = 7


def load():
    f = pd.read_csv(FEATURES, dtype={"query_day": str, "pull_day": str, "draw_no": str})
    f = f[f["half"] == HALF].copy()
    f["y"] = np.log1p(f["views"])
    f["group"] = [("local" if p == LOCAL[m] else p) if p in ("en", "it", "ro") else p for p, m in zip(f["pred"], f["market"])]
    f.loc[(f["market"] == "GB") & (f["pred"] == "en"), "group"] = "en"
    f["english"] = (f["group"] == "en").astype(float)
    f["log_letters"], f["log_dur"] = np.log1p(f["letters"]), np.log1p(f["duration"].clip(lower=0))
    f["log_music"], f["log_age"] = np.log1p(f["music_reuse"]), np.log(f["age_days"].where(f["age_days"] > 0))
    f["dup3"] = (f["dup_creators"] >= 3).astype(int)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * f["local_hour"] / 24), np.cos(2 * np.pi * f["local_hour"] / 24)
    f["en_source"] = np.select([(f["pred_caption"] == "en") & (f["pred_speech"] == "en"), f["pred_caption"] == "en",
                                f["pred_speech"] == "en"], ["caption+speech", "caption only", "speech only"], "neither")
    f["dur_bin"] = pd.cut(f["duration"], [-1, 15, 30, 60, 180, 1e9], labels=["≤15s", "16–30s", "31–60s", "1–3min", ">3min"]).astype(str)
    f["tags_bin"] = pd.cut(f["n_hashtags"], [-1, 0, 2, 5, 10, 1e9], labels=["0", "1–2", "3–5", "6–10", ">10"]).astype(str)
    f["music_bin"] = pd.cut(f["music_reuse"], [-1, 0, 1, 9, 1e9], labels=["none", "once", "2–9", "≥10"]).astype(str)
    f["day_idx"] = pd.to_datetime(f["query_day"], format="%Y%m%d")
    return f


def ok(g):
    return len(g) >= MIN_V and g["creator"].nunique() >= MIN_C


# ------------------------------------------------------------------ cells and histograms
def cells(f):
    by = ["season", "period", "market", "group"]
    subs = ["all", "text_type", "en_source", "bait_en", "bait_local", "has_cta", "has_url", "seasonal_term", "branded", "aigc",
            "has_effect", "has_sticker", "has_playlist", "bot_handle", "dup3", "dur_bin", "tags_bin", "music_bin", "subwindow"]
    rows = []
    for sv in subs:
        keys = by + ([] if sv == "all" else [sv])
        for k, g in f.groupby(keys, dropna=False):
            k = k if isinstance(k, tuple) else (k,)
            base = dict(zip(by, k[:4]), subgroup_var=sv, subgroup_level="" if sv == "all" else str(k[4]))
            if not ok(g):
                rows.append({**base, "n_videos": "suppressed"})
                continue
            v, y = g["views"], g["y"]
            q = np.percentile(y.dropna(), [10, 25, 50, 75, 90, 99])
            rows.append({**base, "n_videos": len(g), "n_creators": g["creator"].nunique(), "n_days": g["query_day"].nunique(),
                         "mean_log_views": y.mean(), "sd_log_views": y.std(), "wmean_log_views": np.average(y.fillna(0), weights=g["w"]),
                         "share_0": (v == 0).mean(), "share_gt1k": (v > 1e3).mean(), "share_gt10k": (v > 1e4).mean(),
                         "share_gt100k": (v > 1e5).mean(), "share_gt1m": (v > 1e6).mean(),
                         **{f"q{p}": x for p, x in zip((10, 25, 50, 75, 90, 99), q)},
                         **{f"mean_log_{c}": np.log1p(g[c]).mean() for c in ("likes", "comments", "shares", "favorites")},
                         "mean_duration": g["duration"].mean(), "mean_hashtags": g["n_hashtags"].mean()})
    return pd.DataFrame(rows)


def hist(f):
    f = f.assign(bin=(np.floor(np.log10(1 + f["views"]) / 0.25) * 0.25).clip(0, 8))
    h = f.groupby(["season", "period", "market", "group", "bin"]).agg(n=("y", "size"), wn=("w", "sum")).reset_index()
    return h[h["n"] >= MIN_V]


# ------------------------------------------------------------------ estimates
EST = []


def est(angle, spec, d, y, xs, terms, fe="query_day", cluster=("query_day",), w=None, const=False, **meta):
    r = lg.regress(d, y, xs, fe=fe, w=w, cluster=cluster, const=const) if len(d) else None
    for t in terms:
        i = xs.index(t) if t in xs else terms.index(t)    # named term; display labels (X6) map by position
        row = dict(angle=angle, spec=spec, term=t, half=HALF, **meta)
        if r is None:
            EST.append({**row, "estimate": "not estimable", "n": len(d)})
            continue
        EST.append({**row, "estimate": r["b"][i], "se": r["se"][i], "ci_lo": r["lo"][i], "ci_hi": r["hi"][i], "mde_80": 2.8 * r["se"][i],
                    "n": r["n"], "G": r["G"]})
    return r


def gaps(f):
    """Within-period English − local gaps (no cross-period comparison: age differs) + hurdle split (X2) + exclusion specs."""
    for (se, pe, mk), g in f[f["market"].isin(["IT", "RO"])].groupby(["season", "period", "market"]):
        d = g[g["group"].isin(["en", "local"])].assign(zero=lambda x: (x["views"] == 0).astype(float), le10=lambda x: (x["views"] <= 10).astype(float))
        m = dict(season=se, period=pe, market=mk, family="gap")
        est("A1", "gap log(1+views), day FE + log age", d, "y", ["english", "log_age"], ["english"], **m)
        est("X2", "P(views = 0)", d, "zero", ["english", "log_age"], ["english"], **m)
        est("X2", "P(views <= 10)", d, "le10", ["english", "log_age"], ["english"], **m)
        est("X2", "log(1+views) | views > 0", d[d["views"] > 0], "y", ["english", "log_age"], ["english"], **m)
        for name, cond in (("excl. duplicate-text clusters", d["dup3"] == 0), ("excl. bot-like handles", d["bot_handle"] == 0),
                           ("excl. branded", d["branded"] == 0), ("excl. AI-generated label", d["aigc"] == 0),
                           ("excl. seasonal terms", d["seasonal_term"] == 0)):
            est("A1-excl", name, d[cond], "y", ["english", "log_age"], ["english"], **m)
        src = g[g["group"].isin(["en", "local"])].copy()
        for s_ in ("caption+speech", "caption only", "speech only"):
            src[f"src_{s_}"] = ((src["group"] == "en") & (src["en_source"] == s_)).astype(float)
        present = [s_ for s_ in ("caption+speech", "caption only", "speech only") if src[f"src_{s_}"].sum() >= MIN_V]
        if present:
            est("X6", "English by source vs local", src, "y", [f"src_{s_}" for s_ in present] + ["log_age"], present, **m)
        ctrl = d.copy()
        for c, lab in (("likes", "log likes"), ("comments", "log comments"), ("shares", "log shares"), ("favorites", "log favourites")):
            ctrl[f"l_{c}"] = np.log1p(ctrl[c])
            est("X21", f"{lab} given log(1+views)", ctrl, f"l_{c}", ["english", "y", "log_age"], ["english"], **m)


def boundaries(f):
    """Discontinuity at period boundaries (age is continuous across the cut): English×after with linear day trends each side."""
    for kind, a, b in BOUNDARIES:
        for se in sorted(f["season"].unique()):
            if not se.startswith(kind):
                continue
            for mk in ("IT", "RO", "GB"):
                g = f[(f["season"] == se) & (f["market"] == mk)]
                if mk == "GB":
                    g = g[g["group"].isin(["en", "other"])].assign(english=lambda x: (x["group"] == "en").astype(float))
                else:
                    g = g[g["group"].isin(["en", "local"])]
                left, right = g[g["period"] == a], g[g["period"] == b]
                if left.empty or right.empty:
                    continue
                cut = right["day_idx"].min()
                d = pd.concat([left[left["day_idx"] >= cut - pd.Timedelta(days=SPAN)], right[right["day_idx"] < cut + pd.Timedelta(days=SPAN)]])
                d = d.assign(after=(d["day_idx"] >= cut).astype(float), t=(d["day_idx"] - cut).dt.days.astype(float))
                d["en_after"], d["en_t"], d["t_after"] = d["english"] * d["after"], d["english"] * d["t"], d["t"] * d["after"]
                d["en_t_after"] = d["en_t"] * d["after"]
                est("A1-RD", f"{a}|{b} ±{SPAN}d, English×after (GB: English vs other)", d, "y",
                    ["english", "after", "en_after", "t", "en_t", "t_after", "en_t_after"], ["en_after"], fe=None, const=True,
                    season=se, period=f"{a}|{b}", market=mk, family="F-RQ2")


def age_calendar(f):
    """X5: age slope identified only by pull-date variation within posting day (region-day FE), per 30 days."""
    for (se, mk), g in f.groupby(["season", "market"]):
        d = g[g["group"].isin(["en", "local"])].assign(age30=lambda x: x["age_days"] / 30)
        d["en_age30"] = d["english"] * d["age30"]
        est("X5", "age per 30 days within posting day (all languages)", g.assign(age30=g["age_days"] / 30), "y", ["age30"], ["age30"],
            season=se, period="all", market=mk, family="descriptive")
        est("X5", "English×age per 30 days within posting day", d, "y", ["age30", "en_age30"], ["en_age30"],
            season=se, period="all", market=mk, family="descriptive")


def placebos(f):
    """X14: pseudo-events inside non-event periods (Christmas baseline, Easter pre-60): later half vs earlier half, and 7-day windows."""
    rows = []
    for (se, pe, mk), g in f[f["market"].isin(["IT", "RO"])].groupby(["season", "period", "market"]):
        if pe not in ("baseline", "pre60"):
            continue
        d = g[g["group"].isin(["en", "local"])]
        days = sorted(pd.to_datetime(d["day_idx"].unique()))
        if len(days) < 10:
            continue
        for start in [days[len(days) // 2]] + days[::3]:
            ins = (d["day_idx"] >= start) & (d["day_idx"] < start + pd.Timedelta(days=7 if start != days[len(days) // 2] else 400))
            x = d.assign(ev_=ins.astype(float))
            x["en_ev"] = x["english"] * x["ev_"]
            r = lg.regress(x, "y", ["english", "ev_", "en_ev", "log_age"], cluster=("query_day",), const=True)
            if r:
                rows.append(dict(season=se, period=pe, market=mk, pseudo_start=pd.Timestamp(start).strftime("%Y%m%d"),
                                 kind="second half" if start == days[len(days) // 2] else "7-day window", d=r["b"][2],
                                 ci_lo=r["lo"][2], ci_hi=r["hi"][2], half=HALF))
    return pd.DataFrame(rows)


def negative_controls(f):
    """X12: does the composition of English vs local change at the Christmas event? (outcomes that language should not move)."""
    for (se, mk), g in f[f["season"].str.startswith("XMAS") & f["market"].isin(["IT", "RO"])].groupby(["season", "market"]):
        d = g[g["group"].isin(["en", "local"]) & g["period"].isin(["baseline", "bfcore", "pre30"])].copy()
        d["event"] = d["period"].isin(["bfcore", "pre30"]).astype(float)
        d["en_ev"], d["age_c"] = d["english"] * d["event"], d["age_days"] - d["age_days"].mean()
        for out in ("log_dur", "log_letters", "has_speech", "n_hashtags", "branded", "bait_en", "y"):
            est("X12" if out != "y" else "RQ2-half", f"English×Event on {out}", d, out, ["english", "event", "en_ev", "age_c"], ["en_ev"],
                fe=None, const=True, w="w", season=se, period="baseline vs event", market=mk, family="F-RQ2" if out == "y" else "descriptive")


def gelbach(f):
    """X3: how much of the within-period gap is accounted for by observable composition (Gelbach 2016), day FE."""
    groups = {"text amount": ["log_letters", "has_speech", "n_emoji"], "hashtags": ["n_hashtags", "bait_en", "bait_local"],
              "mentions/CTA/URL": ["n_mentions", "has_cta", "has_url"], "duration": ["log_dur"],
              "effects/stickers/playlist": ["has_effect", "has_sticker", "has_playlist"], "branded/AI": ["branded", "aigc"],
              "sound reuse": ["log_music"], "posting hour": ["hour_sin", "hour_cos"], "spam signals": ["dup3", "bot_handle"]}
    zs = [z for v in groups.values() for z in v]
    for (se, mk), g in f[f["market"].isin(["IT", "RO"])].groupby(["season", "market"]):
        d = g[g["group"].isin(["en", "local"])].copy()
        d["pday"] = d["period"] + "|" + d["query_day"]
        d = d[["y", "english", "log_age", "pday"] + zs].replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 200:
            continue
        cols = ["y", "english", "log_age"] + zs
        dm = d[cols] - d.groupby("pday")[cols].transform("mean")
        Xb, Xf = dm[["english", "log_age"]].values, dm[["english", "log_age"] + zs].values
        bb = np.linalg.lstsq(Xb, dm["y"].values, rcond=None)[0]
        bf = np.linalg.lstsq(Xf, dm["y"].values, rcond=None)[0]
        gam = np.linalg.lstsq(Xb, dm[zs].values, rcond=None)[0][0]          # coefficient of English in each Z on (English, age)
        contrib = gam * bf[2:]
        row = dict(angle="X3", season=se, market=mk, half=HALF, n=len(d), gap_base=bb[0], gap_full=bf[0], explained=bb[0] - bf[0])
        for name, v in groups.items():
            row[f"contrib: {name}"] = sum(contrib[zs.index(z)] for z in v)
        EST.append(row)


def gb_benchmark(f):
    """A5: GB English-only change at the Christmas event (benchmark for English content in general)."""
    for se, g in f[(f["market"] == "GB") & f["season"].str.startswith("XMAS")].groupby("season"):
        d = g[(g["group"] == "en") & g["period"].isin(["baseline", "bfcore", "pre30"])].copy()
        d["event"], d["age_c"] = d["period"].isin(["bfcore", "pre30"]).astype(float), d["age_days"] - d["age_days"].mean()
        est("A5", "GB English: event − baseline (age-confounded)", d, "y", ["event", "age_c"], ["event"], fe=None, const=True, w="w",
            season=se, period="baseline vs event", market="GB", family="descriptive")


def quality_and_feasibility(f):
    q = [dict(check=k, n=int(v)) for k, v in {
        "rows": len(f), "likes > views": (f["likes"] > f["views"]).sum(), "views = 0 and likes > 0": ((f["views"] == 0) & (f["likes"] > 0)).sum(),
        "favourites > views": (f["favorites"] > f["views"]).sum(), "duration = 0 or missing": ((f["duration"] <= 0) | f["duration"].isna()).sum(),
        "age missing or <= 0": ((f["age_days"] <= 0) | f["age_days"].isna()).sum(), "branded label": f["branded"].sum(),
        "AI-generated label": f["aigc"].sum()}.items()]
    fz = []
    for mk, g in f[f["market"].isin(["IT", "RO"])].groupby("market"):
        cg = g[g["group"].isin(["en", "local"])].groupby("creator")["group"].nunique()
        mg = g[(g["music_reuse"] > 0) & g["group"].isin(["en", "local"])]
        fz += [dict(market=mk, check="creators with both English and local videos", n=int((cg > 1).sum())),
               dict(market=mk, check="creators with >= 2 classified videos", n=int(g[g["group"].isin(["en", "local"])].groupby("creator").size().ge(2).sum()))]
        fz.append(dict(market=mk, check="videos on a sound shared by >= 2 videos (en/local)", n=int((mg["music_reuse"] >= 2).sum())))
    return pd.DataFrame(q), pd.DataFrame(fz)


def misclass(f):
    """Seasonal vocabulary and predicted English: share predicted English among rows with/without a seasonal term, per period."""
    g = f[f["market"].isin(["IT", "RO"]) & (f["letters"] >= 3)].groupby(["season", "period", "market", "seasonal_term"])
    out = g.agg(n=("english", "size"), share_pred_english=("english", "mean")).reset_index()
    return out[out["n"] >= MIN_V]


def main():
    EST.clear()
    f = load()
    os.makedirs(OUT, exist_ok=True)
    tabs = {"cells": cells(f), "hist": hist(f), "placebo": placebos(f), "misclass": misclass(f)}
    tabs["quality"], tabs["feasibility"] = quality_and_feasibility(f)
    for fn in (gaps, boundaries, age_calendar, negative_controls, gelbach, gb_benchmark):
        fn(f)
    tabs["estimates"] = pd.DataFrame(EST)
    stamp = ev.stamp()
    for k, t in tabs.items():
        t.to_csv(os.path.join(OUT, f"w1_{HALF}_{k}_{stamp}.csv"), index=False)
    e = tabs["estimates"]
    lines = [f"# Exploratory wave 1 – {HALF} half ({stamp})", "", f"Rows used: {len(f):,}. Tables in outputs/explore/ (w1_{HALF}_*_{stamp}.csv). "
             "Exploratory and descriptive (D-094); discovery estimates are screening only – confirm on the validation half.", ""]
    for ang in ("A1", "X2", "A1-RD", "X5", "X6", "X21", "X12", "RQ2-half", "A5"):
        s = e[(e.get("angle") == ang) & e["estimate"].map(lambda v: isinstance(v, float))] if len(e) else e
        if len(s):
            lines += [f"## {ang}", "", "| season | period | market | spec | term | estimate | 95% CI | MDE | n | G |", "|---|---|---|---|---|---|---|---|---|---|"]
            lines += [f"| {r.season} | {r.period} | {r.market} | {r.spec} | {r.term} | {r.estimate:.3f} | {r.ci_lo:.3f} – {r.ci_hi:.3f} | "
                      f"{r.mde_80:.2f} | {int(r.n):,} | {int(r.G)} |" for r in s.itertuples()]
            lines.append("")
    gb = e[e.get("angle") == "X3"] if len(e) else e
    if len(gb):
        lines += ["## X3 decomposition (log points)", "", "```", gb.drop(columns=[c for c in gb.columns if gb[c].isna().all()]).round(3).to_string(index=False), "```", ""]
    return ev.write(f"explore_w1_{HALF}", lines)


if __name__ == "__main__":
    main()
