"""False-discovery correction (Benjamini–Hochberg) for the held-out half of the exploratory analysis (D-094/D-095).
Reads only the aggregate estimates table (no restricted data) and writes a q-value table + summary next to it.
p-values: two-sided Student t with (posting days − 1) degrees of freedom, as the confidence intervals.
Run (no Docker needed):  python3 explore_fdr.py <path to w1_validation_estimates_*.csv>
"""
import math
import os
import sys

import numpy as np
import pandas as pd

FAMILIES = {"A1": "gap per period", "X21": "engagement at equal views"}


def t_pvalue(t, df):
    """Two-sided p-value of Student t via numerical integration of the density (no SciPy needed)."""
    if not np.isfinite(t) or df < 1:
        return np.nan
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    x = np.linspace(0, abs(t), 4001)
    return max(0.0, 1 - 2 * np.trapezoid(c * (1 + x ** 2 / df) ** (-(df + 1) / 2), x))


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pp = p[ok]
    order = np.argsort(pp)
    adj, prev = np.empty(len(pp)), 1.0
    for rank, i in list(enumerate(order))[::-1]:
        prev = min(prev, pp[i] * len(pp) / (rank + 1))
        adj[i] = prev
    q[ok] = adj
    return q


def main(path, write=True):
    """write=False only prints (used by verify_claims.py, so checking never overwrites the shipped tables)."""
    e = pd.read_csv(path)
    n = e[pd.to_numeric(e["estimate"], errors="coerce").notna() & e["angle"].isin(FAMILIES)].copy()
    n["estimate"] = n["estimate"].astype(float)
    n["p"] = [t_pvalue(b / s, g - 1) if s > 0 else np.nan for b, s, g in zip(n["estimate"], n["se"], n["G"])]
    n["q_bh"] = np.nan
    for _, idx in n.groupby("angle").groups.items():     # one family per angle (all outcomes of X21 together)
        n.loc[idx, "q_bh"] = bh(n.loc[idx, "p"].values)
    out = path.replace("_estimates_", "_fdr_")
    if write:
        n.to_csv(out, index=False)
    lines = [f"# False-discovery correction (Benjamini–Hochberg within each family) – {os.path.basename(path)}", ""]
    for ang, name in FAMILIES.items():
        for spec, g in n[n["angle"] == ang].groupby("spec"):
            lines.append(f"- {name} – {spec}: {len(g)} estimates, {int((g['estimate'] < 0).sum())} negative, "
                         f"{int((g['estimate'] > 0).sum())} positive, {int((g['q_bh'] < 0.05).sum())} with q < 0.05 "
                         f"({int(((g['q_bh'] < 0.05) & (g['estimate'] < 0)).sum())} negative, {int(((g['q_bh'] < 0.05) & (g['estimate'] > 0)).sum())} positive)")
    lines += ["", "Note: few posting days per estimate (10–16); placebo checks show these intervals are too narrow, so q-values are optimistic."]
    if write:
        with open(out.replace(".csv", ".md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    assert abs(t_pvalue(2.093, 19) - 0.05) < 0.002 and list(np.round(bh([0.01, 0.04, 0.03]), 3)) == [0.03, 0.04, 0.04]
    main(sys.argv[1])
