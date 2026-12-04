"""Reprint the dissertation's main reported results from the shared aggregate tables (no TikTok rows needed).
Run from the repository root:  python3 analysis/2026/s6/verify_claims.py
Each line prints a claim as stated in the dissertation and the value recomputed from the files in analysis/2026/outputs/.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs")
EXP = os.path.join(OUT, "explore")
sys.path.insert(0, HERE)
import explore_fdr  # noqa: E402


def num(df):
    d = df[pd.to_numeric(df["estimate"], errors="coerce").notna()].copy()
    d["estimate"] = d["estimate"].astype(float)
    return d


def md_row(path, start):
    for line in open(path, encoding="utf-8"):
        if line.startswith(start):
            return [c.strip() for c in line.strip().strip("|").split("|")]
    raise SystemExit(f"row not found in {os.path.basename(path)}: {start}")


def main():
    elig = os.path.join(HERE, "..", "..", "..", "pipeline", "logs", "eligibility_20261118T142820Z.md")
    if os.path.exists(elig):
        print("== Fixed-age rule: qualifying posting-day × market groups (eligibility_20261118T142820Z.md)")
        for age in ("14", "21", "28"):
            r = md_row(elig, f"| {age} | pinned |")
            print(f"   age {age}: {r[4]} of {r[3]} ({r[5]}) – rule needs 80%")
    ev = os.path.join(OUT, "language_id_evaluate_20261203T172430Z.md")
    print("== Language identification, accuracy requirement recall ≥ 0.80 (language_id_evaluate_20261203T172430Z.md)")
    for mk, lab in (("IT", "en"), ("IT", "it"), ("RO", "en"), ("RO", "ro"), ("GB", "en")):
        r = md_row(ev, f"| {mk} | {lab} |")
        print(f"   {mk} {lab}: recall {r[4]}, precision {r[5]}, {r[6]}")
    print("== Panel gap checks (language_id_gap_20261203T183746Z.md)")
    for mk in ("IT", "RO"):
        for spec in ("+ log(1+letters) + has speech", "letters >= 20 only", "+ posting-hour fixed effects"):
            r = md_row(os.path.join(OUT, "language_id_gap_20261203T183746Z.md"), f"| {mk} | {spec} |")
            print(f"   {mk} {spec}: {r[2]} (95% CI {r[3]})")
    s3 = os.path.join(OUT, "language_id_s3_20261203T183806Z.md")
    print("== Seasonal comparison, change of the gap at the event (language_id_s3_20261203T183806Z.md)")
    for yr in ("2025", "2024"):
        for mk in ("IT", "RO"):
            r = md_row(s3, f"| {yr} | {mk} | ")
            print(f"   {yr} {mk}: normal-period gap {r[4]} ({r[5]}); change at the event {r[6]} ({r[7]}); n {r[8]}")
    print("== Panel gap, English − local, log(1+views) (language_id_gap_20261203T183746Z.md)")
    for mk in ("IT", "RO"):
        r = md_row(os.path.join(OUT, "language_id_gap_20261203T183746Z.md"), f"| {mk} | main:")
        print(f"   {mk}: {r[2]} (95% CI {r[3]}), n {r[4]}, posting days {r[5]}")
    print("== Independent September 2026 sample (language_id_explore_w2_20261203T191543Z.md)")
    for mk in ("IT", "RO"):
        r = md_row(os.path.join(OUT, "language_id_explore_w2_20261203T191543Z.md"), f"| X1 | {mk} |")
        print(f"   {mk}: {r[3]} (95% CI {r[4]}), n {r[6]}")
    sc = os.path.join(OUT, "snapshot_counts_20261204T014111Z.md")
    print("== Snapshot totals (snapshot_counts_20261204T014111Z.md): " + "; ".join(f"{r[0]} {r[1]}" for r in
          ([c.strip() for c in l.strip().strip("|").split("|")] for l in open(sc, encoding="utf-8") if l.startswith("| ") and not l.startswith("| Step"))))
    halves = [os.path.join(OUT, f) for f in ("language_id_explore_w1_discovery_20261203T192100Z.md", "language_id_explore_w1_validation_20261203T192112Z.md")]
    rows = [int(re.search(r"Rows used: ([\d,]+)", open(p, encoding="utf-8").read()).group(1).replace(",", "")) for p in halves]
    print(f"== Christmas/Easter snapshot videos: discovery {rows[0]:,} + held-out {rows[1]:,} = {sum(rows):,} (rows used, wave 1)")
    e = num(pd.read_csv(os.path.join(EXP, "w1_validation_estimates_20261203T192112Z.csv")))
    pool = (e["season"] == "XMAS2024") & (e["market"] == "IT")
    a1 = e[e["angle"] == "A1"]
    print("== Held-out posting days (w1_validation_estimates_20261203T192112Z.csv)")
    print(f"   English − local gap negative in {int((a1.estimate < 0).sum())} of {len(a1)} groups; median excluding the 2024 Italy "
          f"zero-view pool {a1.loc[~(pool[a1.index] & a1.period.isin(['baseline', 'pre60'])), 'estimate'].median():.2f}")
    z = e[(e["angle"] == "X2") & (e["spec"] == "P(views = 0)") & ~pool]
    pos = e[(e["angle"] == "X2") & e["spec"].str.startswith("log(1+views)")]
    print(f"   zero-view share difference outside 2024 Italy: median {z.estimate.median():.3f}, max {z.estimate.max():.3f}; "
          f"gap among viewed videos negative {int((pos.estimate < 0).sum())}/{len(pos)}")
    x6 = e[e["angle"] == "X6"]
    cap, sp = x6[x6.term == "caption only"], x6[x6.term == "speech only"]
    print(f"   English in caption: negative {int((cap.estimate < 0).sum())}/{len(cap)}, median {cap.estimate.median():.2f}; "
          f"English only in speech: negative {int((sp.estimate < 0).sum())}/{len(sp)}, median {sp.estimate.median():.2f}")
    for spec, g in e[e["angle"] == "X21"].groupby("spec"):
        print(f"   {spec}: positive {int((g.estimate > 0).sum())}/{len(g)}, median {g.estimate.median():.2f}")
    raw = pd.read_csv(os.path.join(EXP, "w1_validation_estimates_20261203T192112Z.csv"))
    x3 = raw[raw["angle"] == "X3"]
    x3 = x3[~((x3["season"] == "XMAS2024") & (x3["market"] == "IT"))]
    print(f"   text amount accounts for {x3['contrib: text amount'].min():.2f} to {x3['contrib: text amount'].max():.2f}; "
          f"remaining gap {x3['gap_full'].min():.2f} to {x3['gap_full'].max():.2f} (2024 Italy aside)")
    s = e[(e["angle"] == "RQ2-half") & (e["season"] == "XMAS2025")]
    pl = pd.read_csv(os.path.join(EXP, "w1_validation_placebo_20261203T192112Z.csv"))
    print("   Christmas 2025 change (held-out): " + "; ".join(f"{r.market} {r.estimate:+.2f} ({r.ci_lo:.2f} to {r.ci_hi:.2f})" for r in s.itertuples())
          + f"; fake-event range 95%: {pl.d.quantile(.025):.2f} to {pl.d.quantile(.975):.2f}")
    print("== False-discovery correction (Benjamini–Hochberg)")
    explore_fdr.main(os.path.join(EXP, "w1_validation_estimates_20261203T192112Z.csv"), write=False)
    h = pd.read_csv(os.path.join(EXP, "w2_posting_hour_20261203T191543Z.csv"))
    h = h[h["pred"].isin(["en", "it", "ro"])]
    early = h["band"].eq("00–05") if "band" in h else h["local_hour"].between(0, 5)     # shared copy: hours grouped into bands
    night = h[early].groupby(["region", "pred"])["n"].sum() / h.groupby(["region", "pred"])["n"].sum()
    print("== Posting 0–5h local time: " + ", ".join(f"{k[0]} {k[1]} {v:.1%}" for k, v in night.items() if k in (("IT", "en"), ("IT", "it"), ("RO", "en"), ("RO", "ro"))))
    d = pd.read_csv(os.path.join(EXP, "w2_diacritics_20261203T191543Z.csv"))
    print("== Romanian recall by diacritics: " + ", ".join(f"{r.dia} {r.recall_unweighted:.2f} (n {int(r.n)})" for r in d.itertuples()))
    ev = os.path.join(OUT, "language_id_evaluate_20261203T172430Z.md")
    k = [l for l in open(ev, encoding="utf-8") if "Cohen's kappa" in l and "n =" in l]
    print("== Labeller consistency: " + (k[0].strip() if k else "not found"))


if __name__ == "__main__":
    main()
