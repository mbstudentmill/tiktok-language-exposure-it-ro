"""RQ2: seasonal change of the English-vs-local gap on the retrospective snapshots (S3), descriptive (D-092). Docker only;
aggregate output only. Specification fixed in D-092 before this script existed.

Rows: snapshots/*/run_*/*.csv, PRETEST_* and S4_* excluded; market = query_region; period from query_day:
  Christmas 2025: baseline 20250926-20251025, event (Black Friday core + Pre-30) 20251124-20251224
  Christmas 2024: baseline 20240926-20241025, event 20241125-20241224
De-duplicate (query_region, query_day, id), keep the earliest measured_at_utc. w = 1/N_dm (unique videos per market x posting day).
Language: the same method and text rule as RQ1 (language_gap.py). Per market x year, rows predicted en or local:
  weighted LS  log(1+views) = a + b*English + g*Event + d*English*Event + c*(age - mean age); SEs clustered by posting day, t(G-1).
Run: docker compose run --rm s3      Test: docker compose run --rm s3-test
"""
import glob
import os
import re

import numpy as np
import pandas as pd

import evaluate_language_id as ev
import language_gap as lg

PERIODS = {2025: {"baseline": ("20250926", "20251025"), "event": ("20251124", "20251224")},
           2024: {"baseline": ("20240926", "20241025"), "event": ("20241125", "20241224")}}
WANT = ["measured_at_utc", "block", "query_region", "query_day", "draw_no", "id", "create_time", "video_description",
        "voice_to_text", "username", "view_count", "region_code"]
SEASONAL = re.compile(r"black ?friday|cyber monday|christmas|xmas|merry|santa|\bsales?\b|\bgifts?\b|natale|babbo|regal[oi]|saldi|"
                      r"scont[oi]|crăciun|craciun|cadou(?:ri)?|reduceri?|ofert[aă]", re.I)


def period_of(day):
    for year, ps in PERIODS.items():
        for name, (a, b) in ps.items():
            if a <= day <= b:
                return year, name
    return None, None


def family(block):
    return re.sub(r"_X$", "", re.sub(r"^RETEST_", "", block))


def load_snapshots():
    files = sorted(glob.glob(os.path.join(lg.DATA_DIR, "snapshots", "*", "run_*", "*.csv")))
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in WANT) for p in files]
    s = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=WANT)
    for c in WANT:
        if c not in s:
            s[c] = ""
    info = {"files": len(files), "rows read": len(s)}
    excl = s["block"].str.startswith(("PRETEST", "S4_"))
    info["rows PRETEST/S4 excluded"] = int(excl.sum())
    s = s[~excl].copy()
    yp = s["query_day"].map(period_of)
    s["year"], s["period"] = yp.str[0], yp.str[1]
    s["family"] = s["block"].map(family)
    cross = s.assign(period=s["period"].fillna("not in model")).groupby(["family", "period"]).size().unstack(fill_value=0)
    s = s[s["period"].notna()].copy()
    info["rows in baseline/event"] = len(s)
    n0 = len(s)
    s = s.sort_values("measured_at_utc").drop_duplicates(["query_region", "query_day", "id"])
    info["duplicate rows removed (earliest kept)"] = n0 - len(s)
    info["region_code differs from query_region"] = int((s["region_code"] != s["query_region"]).sum())
    s["caption"], s["speech"] = s["video_description"], s["voice_to_text"]
    s = lg.prep_text(s)
    s["views"] = pd.to_numeric(s["view_count"], errors="coerce")
    created = pd.to_datetime(pd.to_numeric(s["create_time"], errors="coerce"), unit="s", utc=True)
    s["age_days"] = (pd.to_datetime(s["measured_at_utc"], utc=True, errors="coerce") - created).dt.total_seconds() / 86400
    s["y"] = np.log1p(s["views"])
    s["day"] = s["query_day"]
    s["w"] = 1.0 / s.groupby(["query_region", "query_day"])["id"].transform("size")
    s["event"] = (s["period"] == "event").astype(float)
    s["seasonal_term"] = (s["caption_s"] + " " + s["speech"]).str.contains(SEASONAL)
    s["creator"] = pd.factorize(s["username"].where(s["username"] != "", "_none_" + s["id"]))[0]
    return s, info, cross


def diagnose():
    """Counts-only diagnostic of the groups in the S3 model (added 3 Dec after the 2024 IT anomaly; no estimates)."""
    model, _, _, _ = lg.method_model(lg.labelled(pd.DataFrame(columns=["id", "sticker", "y"])))
    s, _, _ = load_snapshots()
    s["pred"] = lg.predict(model, s)
    lines = [f"# RQ2 diagnostic – composition of the model groups (counts only) ({ev.stamp()})", "",
             "| Year | Market | Period | Predicted | n | share 0 views | median log(1+views) | creators | largest creator share | "
             "top-10 creators share | largest posting-day share |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (yr, mk, pe, pr), g in s[s["query_region"].isin(["IT", "RO"]) & s["pred"].isin(["en", "it", "ro"])].groupby(
            ["year", "query_region", "period", "pred"]):
        if pr not in ("en", lg.LOCAL[mk]):
            continue
        vc, dc = g["creator"].value_counts(), g["query_day"].value_counts()
        lines.append(f"| {int(yr)} | {mk} | {pe} | {pr} | {len(g):,} | {(g['views'] == 0).mean():.1%} | {g['y'].median():.2f} | "
                     f"{len(vc):,} | {vc.iloc[0] / len(g):.1%} | {vc.iloc[:10].sum() / len(g):.1%} | {dc.iloc[0] / len(g):.1%} |")
    lines += ["", "Zero-view share by draw number, predicted-English rows (post hoc, D-093):", "",
              "| Year | Market | Period | draw | n | share 0 views |", "|---|---|---|---|---|---|"]
    e = s[s["query_region"].isin(["IT", "RO"]) & (s["pred"] == "en")]
    for (yr, mk, pe, dr), g in e.groupby(["year", "query_region", "period", "draw_no"]):
        lines.append(f"| {int(yr)} | {mk} | {pe} | {dr} | {len(g):,} | {(g['views'] == 0).mean():.1%} |")
    return ev.write("s3_diagnostic", lines)


def did(d, fe=False):
    d = d.copy()
    d["english_event"] = d["english"] * d["event"]
    d["age_c"] = d["age_days"] - d["age_days"].mean()
    if fe:
        return lg.regress(d, "y", ["english", "english_event", "age_c"], fe="day", w="w", cluster=("day",))
    return lg.regress(d, "y", ["english", "event", "english_event", "age_c"], w="w", cluster=("day",), const=True)


def main():
    panel_free = lg.labelled(pd.DataFrame(columns=["id", "sticker", "y"]))      # labels only; views not needed here
    model, _, cfg, fz = lg.method_model(panel_free)
    s, info, cross = load_snapshots()
    s["pred"] = lg.predict(model, s)
    lines = [f"# RQ2 – seasonal change of the English − local gap, snapshots (descriptive) ({ev.stamp()})", "",
             f"Method: frozen settings refitted on stripped text, same as RQ1 (settings {cfg}); specification D-092.",
             "**Descriptive only: recall gate failed; S3 label audit not done (D-092).**", "",
             "## 1. Input reconciliation", ""] + [f"- {k}: {v:,}" for k, v in info.items()]
    lines += ["", "Block family × assigned period (rows before de-duplication):", "",
              "| Family | " + " | ".join(cross.columns) + " |", "|---|" + "---|" * len(cross.columns)]
    lines += [f"| {f} | " + " | ".join(str(v) for v in r.values) + " |" for f, r in cross.iterrows()]

    lines += ["", "## 2. Age at measurement (days) and overlap", "",
              "| Year | Market | Period | n | min | p5 | median | p95 | max |", "|---|---|---|---|---|---|---|---|---|"]
    overlap = []
    for (yr, mk, pe), g in s.groupby(["year", "query_region", "period"]):
        a = g["age_days"].dropna()
        if len(a):
            q = np.percentile(a, [0, 5, 50, 95, 100])
            lines.append(f"| {yr} | {mk} | {pe} | {len(a):,} | " + " | ".join(f"{v:.0f}" for v in q) + " |")
    for (yr, mk), g in s.groupby(["year", "query_region"]):
        b, e = g.loc[g["period"] == "baseline", "age_days"].dropna(), g.loc[g["period"] == "event", "age_days"].dropna()
        if len(b) and len(e):
            ov = min(b.max(), e.max()) - max(b.min(), e.min())
            overlap.append(f"- {yr} {mk}: age overlap between baseline and event = {'none' if ov <= 0 else f'{ov:.0f} days'}")
    lines += [""] + overlap

    lines += ["", "## 3. Coverage: predicted language (share of de-duplicated videos) and draws per region-day", "",
              "| Year | Market | Period | region-days | draws per region-day (min/median/max) | en | it | ro | other | none |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for (yr, mk, pe), g in s.groupby(["year", "query_region", "period"]):
        dr = g.groupby("query_day")["draw_no"].nunique()
        sh = g["pred"].value_counts(normalize=True)
        lines.append(f"| {yr} | {mk} | {pe} | {g['query_day'].nunique()} | {dr.min()}/{dr.median():.0f}/{dr.max()} | " +
                     " | ".join(f"{sh.get(k, 0):.1%}" for k in ("en", "it", "ro", "other", "none")) + " |")

    lines += ["", "## 4. Main result: change of the English − local gap at the event (d), per market and year", "",
              "Weighted LS (w = 1/N_dm), age centred; SEs clustered by posting day; 95% CI with t(G−1). b = baseline gap "
              "(English − local); d = English×Event; −d is the change of the local − English gap.", "",
              "| Year | Market | n English (base/event) | n local (base/event) | b baseline gap | 95% CI | d (change at event) | 95% CI | n | G |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for yr in (2025, 2024):
        for mk in ("IT", "RO"):
            d = s[(s["year"] == yr) & (s["query_region"] == mk) & s["pred"].isin(["en", lg.LOCAL[mk]])].copy()
            d["english"] = (d["pred"] == "en").astype(float)
            cnt = lambda lab, pe: int(((d["pred"] == lab) & (d["period"] == pe)).sum())
            r = did(d)
            results[(yr, mk)] = r
            head = f"| {yr} | {mk} | {cnt('en', 'baseline')}/{cnt('en', 'event')} | {cnt(lg.LOCAL[mk], 'baseline')}/{cnt(lg.LOCAL[mk], 'event')} | "
            if r is None:
                lines.append(head + "not estimable | – | – | – | – | – |")
                continue
            lines.append(head + f"{r['b'][0]:.3f} | {r['lo'][0]:.3f} – {r['hi'][0]:.3f} | {r['b'][2]:.3f} | "
                         f"{r['lo'][2]:.3f} – {r['hi'][2]:.3f} | {r['n']:,} | {r['G']} |")
    lines += ["", "Replication (descriptive): only if the 2025 d is distinguishable from 0; then 2024 d must have the same sign and a CI excluding 0:"]
    for mk in ("IT", "RO"):
        a, b = results.get((2025, mk)), results.get((2024, mk))
        if a is None or b is None:
            lines.append(f"- {mk}: not estimable")
        elif a["lo"][2] <= 0 <= a["hi"][2]:
            lines.append(f"- {mk}: not applicable – the 2025 change is not distinguishable from 0 (D-093 overrides the D-092 rule)")
        else:
            ok = np.sign(a["b"][2]) == np.sign(b["b"][2]) and (b["lo"][2] > 0 or b["hi"][2] < 0)
            lines.append(f"- {mk}: {'yes' if ok else 'no'}")

    lines += ["", "## 5. Sensitivities (d, change at event)", "", "| Year | Market | Specification | d | 95% CI | n | G |",
              "|---|---|---|---|---|---|---|"]
    for yr in (2025, 2024):
        for mk in ("IT", "RO"):
            d = s[(s["year"] == yr) & (s["query_region"] == mk) & s["pred"].isin(["en", lg.LOCAL[mk]])].copy()
            d["english"] = (d["pred"] == "en").astype(float)
            for name, r, i in (("posting-day fixed effects (weighted)", did(d, fe=True), 1),
                               ("without seasonal-term rows", did(d[~d["seasonal_term"]]), 2),
                               ("post hoc (D-093): views > 0 only", did(d[d["views"] > 0]), 2)):
                lines.append(f"| {yr} | {mk} | {name} | " + (f"{r['b'][i]:.3f} | {r['lo'][i]:.3f} – {r['hi'][i]:.3f} | {r['n']:,} | {r['G']} |"
                                                            if r else "not estimable | – | – | – |"))

    lines += ["", "## 6. Diagnostic: English × age slope within each period (× 60 days), next to d", "",
              "| Year | Market | baseline slope×60 | event slope×60 | d |", "|---|---|---|---|---|"]
    for yr in (2025, 2024):
        for mk in ("IT", "RO"):
            d = s[(s["year"] == yr) & (s["query_region"] == mk) & s["pred"].isin(["en", lg.LOCAL[mk]])].copy()
            d["english"] = (d["pred"] == "en").astype(float)
            out = []
            for pe in ("baseline", "event"):
                g = d[d["period"] == pe].copy()
                g["age_c"] = g["age_days"] - g["age_days"].mean()
                g["english_age"] = g["english"] * g["age_c"]
                r = lg.regress(g, "y", ["english", "age_c", "english_age"], w="w", cluster=("day",), const=True)
                out.append(f"{r['b'][2] * 60:.3f}" if r else "–")
            main_r = results.get((yr, mk))
            lines.append(f"| {yr} | {mk} | {out[0]} | {out[1]} | {main_r['b'][2]:.3f} |" if main_r else f"| {yr} | {mk} | {out[0]} | {out[1]} | – |")
    lines += ["", "Event and baseline videos are measured at different ages (section 2); the linear common age slope is an assumption "
              "(D-092). If the slopes above are comparable in size to d, d is not interpretable."]
    return ev.write("s3", lines)


if __name__ == "__main__":
    import sys
    diagnose() if "diagnose" in sys.argv[1:] else main()
