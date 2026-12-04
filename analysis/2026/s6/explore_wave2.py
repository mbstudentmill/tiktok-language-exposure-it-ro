"""Wave 2 of the exploratory catalogue (D-094): panel and S4. Docker only; aggregate output only (CSV + markdown).
X1  RQ1 replication on S4 (posting days 1–19 Sep 2026; never used for labels or refits) – same model as RQ1
X4  panel growth: log-view change from first measurement to the last measurement at age >= 28, by language; trajectories by age
D3  attrition: share of panel videos marked missing/suspect, by language and market
X10 posting time: local-hour distribution by language and market (self-selection towards GB/US hours)
F1  creators in the panel with both English and local videos (feasibility count)
H1  gate table (recall/precision with CIs) for the classifier actually used for RQ1/RQ2 (stripped-text refit)
X17 Romanian diacritics and recall of RO-ro (hand labels, cross-validated)
Run: docker compose run --rm explore-w2      Test: docker compose run --rm explore-test2
"""
import glob
import os

import numpy as np
import pandas as pd

import evaluate_language_id as ev
import explore_features as xf
import language_gap as lg

OUT = os.path.join(ev.OUT, "explore")
FEATURES = os.path.join(os.getenv("DERIVED_DIR", "/derived"), "explore", "features.csv.gz")
LOCAL = lg.LOCAL
MIN_V = 10


def s4_replication(est):
    f = pd.read_csv(FEATURES, dtype={"query_day": str})
    f = f[f["season"] == "S4"].copy()
    f["y"] = np.log1p(f["views"])
    f["log_age"] = np.log(f["age_days"].where(f["age_days"] > 0))
    for mk in ("IT", "RO"):
        d = f[(f["market"] == mk) & f["pred"].isin(["en", LOCAL[mk]])].assign(english=lambda x: (x["pred"] == "en").astype(float))
        r = lg.regress(d, "y", ["english", "log_age"], fe="query_day", cluster=("query_day", "creator"))
        est.append(dict(angle="X1", spec="S4 replication: English − local, day FE, log age, two-way clustered", market=mk,
                        **({"estimate": r["b"][0], "ci_lo": r["lo"][0], "ci_hi": r["hi"][0], "se": r["se"][0], "mde_80": 2.8 * r["se"][0],
                            "n": r["n"], "G": r["G"]} if r else {"estimate": "not estimable", "n": len(d)})))
    return f


def panel_tracking(panel):
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in ("id", "measured_at_utc", "view_count"))
             for p in sorted(glob.glob(os.path.join(lg.DATA_DIR, "daily", "run_*", "tracking.csv")))]
    if not parts:
        return pd.DataFrame(columns=["id", "age", "y"])
    t = pd.concat(parts, ignore_index=True)
    t["day"] = t["measured_at_utc"].str[:10]
    t = t.sort_values("measured_at_utc").drop_duplicates(["id", "day"])
    t = t.merge(panel[["id", "created"]], on="id", how="inner")
    t["age"] = (pd.to_datetime(t["measured_at_utc"], utc=True, errors="coerce") - t["created"]).dt.total_seconds() / 86400
    t["y"] = np.log1p(pd.to_numeric(t["view_count"], errors="coerce"))
    return t[["id", "age", "y"]].dropna()


def growth(panel, t, est):
    first = panel[["id", "y", "age_days"]].rename(columns={"y": "y0", "age_days": "a0"})
    late = t[t["age"] >= 28].sort_values("age").groupby("id").last().reset_index().rename(columns={"y": "y1", "age": "a1"})
    g = panel.merge(first, on="id").merge(late, on="id", how="inner")
    g["growth"] = g["y1"] - g["y0"]
    g["log_span"] = np.log((g["a1"] - g["a0"]).clip(lower=0.5))
    for mk in ("IT", "RO"):
        d = g[(g["region"] == mk) & g["pred"].isin(["en", LOCAL[mk]])].assign(english=lambda x: (x["pred"] == "en").astype(float))
        r = lg.regress(d, "growth", ["english", "log_span"], fe="day", cluster=("day", "creator"))
        est.append(dict(angle="X4", spec="log-view growth first measurement → last at age ≥ 28, English − local", market=mk,
                        **({"estimate": r["b"][0], "ci_lo": r["lo"][0], "ci_hi": r["hi"][0], "se": r["se"][0], "mde_80": 2.8 * r["se"][0],
                            "n": r["n"], "G": r["G"]} if r else {"estimate": "not estimable", "n": len(d)})))
    tr = t.merge(panel[["id", "region", "pred"]], on="id")
    tr["age_int"] = tr["age"].round().astype(int)
    tr = tr[tr["age_int"].between(9, 31)]
    traj = tr.groupby(["region", "pred", "age_int"])["y"].agg(["size", "mean", "std"]).reset_index()
    return traj[traj["size"] >= MIN_V].rename(columns={"size": "n", "mean": "mean_log_views", "std": "sd_log_views"})


def attrition(panel):
    reg = pd.read_csv(os.path.join(lg.DATA_DIR, "panel", "registry.csv"), dtype=str, keep_default_na=False, usecols=["id", "status"])
    a = panel.merge(reg, on="id", how="left")
    out = a.groupby(["region", "pred"]).agg(n=("id", "size"), missing=("status", lambda s: (s == "missing").mean()),
                                           suspect=("status", lambda s: (s == "suspect").mean())).reset_index()
    return out[out["n"] >= MIN_V]


def posting_time(panel):
    h = panel.groupby(["region", "pred", "local_hour"]).size().rename("n").reset_index()
    h["share"] = h["n"] / h.groupby(["region", "pred"])["n"].transform("sum")
    tot = h.groupby(["region", "pred"])["n"].transform("sum")
    return h[tot >= MIN_V]


def diacritics(data, oof):
    ro = data[(data["market"] == "RO") & (data["label"] == "ro")].copy()
    txt = ro["caption"] + " " + ro["speech"]
    ro["dia"] = np.select([txt.str.contains("[șțȘȚ]"), txt.str.contains("[şţŞŢ]"), txt.str.contains("[ăâîĂÂÎ]")],
                          ["comma ș/ț", "cedilla ş/ţ", "ă/â/î only"], "no diacritics")
    ro["hit"] = (oof.loc[ro.index] == "ro").values
    out = ro.groupby("dia").agg(n=("hit", "size"), recall_unweighted=("hit", "mean")).reset_index()
    out["recall_weighted"] = [np.average(ro.loc[ro["dia"] == k, "hit"], weights=ro.loc[ro["dia"] == k, "weight"]) for k in out["dia"]]
    return out[out["n"] >= 5]


def main():
    est = []
    os.makedirs(OUT, exist_ok=True)
    panel = lg.load_panel()
    data = lg.labelled(panel)
    model, oof, _, _ = lg.method_model(data)
    panel["pred"] = lg.predict(model, panel)
    oof_by_id = pd.Series(oof.values, index=data["id"].values)
    lab = panel["id"].isin(oof_by_id.index)
    panel.loc[lab, "pred"] = panel.loc[lab, "id"].map(oof_by_id).values
    panel["created"] = pd.to_datetime(pd.to_numeric(panel["create_time"], errors="coerce"), unit="s", utc=True)
    panel["local_hour"] = [xf.local_hour(t.to_pydatetime(), m) if pd.notna(t) else np.nan for t, m in zip(panel["created"], panel["region"])]
    s4_replication(est)
    t = panel_tracking(panel)
    tabs = {"trajectories": growth(panel, t, est), "attrition": attrition(panel), "posting_hour": posting_time(panel),
            "diacritics": diacritics(data, oof)}
    both = panel[panel["pred"].isin(["en", "it", "ro"])].groupby(["region", "creator"])["pred"].nunique()
    tabs["feasibility"] = pd.DataFrame([dict(market=m, check="panel creators with English and local videos", n=int((both.loc[m] > 1).sum()))
                                        for m in ("IT", "RO") if m in both.index.get_level_values(0)])
    gate = ev.gate_table(data.assign(stratum=data["stratum"]), oof)
    tabs["estimates"] = pd.DataFrame(est)
    stamp = ev.stamp()
    for k, v in tabs.items():
        v.to_csv(os.path.join(OUT, f"w2_{k}_{stamp}.csv"), index=False)
    lines = [f"# Exploratory wave 2 – panel and S4 ({stamp})", "", "Exploratory and descriptive (D-094). Tables in outputs/explore/ (w2_*).", "",
             "## X1 / X4 estimates", "", "| angle | market | spec | estimate | 95% CI | MDE | n | G |", "|---|---|---|---|---|---|---|---|"]
    for r in est:
        if isinstance(r["estimate"], float):
            lines.append(f"| {r['angle']} | {r['market']} | {r['spec']} | {r['estimate']:.3f} | {r['ci_lo']:.3f} – {r['ci_hi']:.3f} | "
                         f"{r['mde_80']:.2f} | {r['n']:,} | {r['G']} |")
        else:
            lines.append(f"| {r['angle']} | {r['market']} | {r['spec']} | not estimable | – | – | {r['n']} | – |")
    lines += ["", "## H1 gate table for the classifier used in RQ1/RQ2 (stripped-text refit, 5-fold CV)"] + gate
    for k in ("attrition", "diacritics", "feasibility"):
        lines += ["", f"## {k}", "", "```", tabs[k].round(3).to_string(index=False), "```"]
    return ev.write("explore_w2", lines)


if __name__ == "__main__":
    main()
