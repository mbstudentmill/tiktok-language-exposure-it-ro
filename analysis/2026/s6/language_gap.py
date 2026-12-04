"""RQ1: descriptive English-vs-local gap on the panel with the frozen language method + diagnostics (D-091, D-092).
Docker only; aggregate output only. Nothing here is confirmatory: the pre-registered recall gate failed.

Text rule (D-092): caption with #hashtags, @mentions and URLs removed + speech; < 3 letters -> 'none'. The frozen settings (D-088)
are refitted on this stripped text of the 450 main rows (same hyperparameters, no re-tuning).
Sections: 1 recall by stratum group (5-fold CV) · 2 exploratory: + sticker text · 3 contamination of the predicted groups ·
4 coverage on the panel · 5 descriptive gap (two-way clustered) + sensitivities · 6 text presence vs views ·
7 hand-label check on text-bearing strata · 8 creator concentration.
Run: docker compose run --rm gap      Test: docker compose run --rm gap-test
"""
import ast
import glob
import json
import os
import re
from datetime import date, datetime

import numpy as np
import pandas as pd

import evaluate_language_id as ev

DATA_DIR = os.getenv("DATA_DIR", "/data")
START = date(2026, 9, 20)
LOCAL = {"IT": "it", "RO": "ro", "GB": "en"}
FIELDS = ("caption_s", "speech")
STICKER_FIELDS = ("caption_s", "speech", "sticker")
WANT = ["id", "video_description", "voice_to_text", "username", "view_count", "create_time", "measured_at_utc",
        "sticker_info_list"]
URL = re.compile(r"https?://\S+|www\.\S+")
TAG = re.compile(r"[#@]\S+")
Z = 1.959964


# ------------------------------------------------------------------ text
def strip_caption(s):
    return " ".join(TAG.sub(" ", URL.sub(" ", s or "")).split())


def n_letters(s):
    return sum(ch.isalpha() for ch in s)


def prep_text(df):
    df["caption_s"] = df["caption"].map(strip_caption)
    df["letters"] = (df["caption_s"] + " " + df["speech"]).map(n_letters)
    df["has_speech"] = (df["speech"].str.strip() != "").astype(float)
    return df


def sticker_text(value):
    """All text strings inside the sticker list (format not assumed: JSON or Python literal, nested)."""
    if not value:
        return ""
    try:
        obj = json.loads(value)
    except (ValueError, TypeError):
        try:
            obj = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return str(value)
    out = []

    def walk(o):
        if isinstance(o, str):
            if not o.strip().isdigit():
                out.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    walk(obj)
    return " ".join(out)


# ------------------------------------------------------------------ frozen method (refit on stripped text)
def frozen_cfg():
    with open(os.path.join(ev.DERIVED, "method_c_frozen.json")) as f:
        fz = json.load(f)
    cfg = dict(fz["settings"])
    cfg["ngram"] = tuple(cfg["ngram"])
    w = cfg["weights"]
    cfg["weights"] = {"caption_s": w.get("caption", 1), "speech": w.get("speech", 1), "sticker": 1.0}
    return fz, cfg


def fill(df, fields):
    return df[list(fields)].replace("", "_")


def fit(cfg, df, fields=FIELDS):
    return ev.charlr_model(cfg, list(fields)).fit(fill(df, fields), df["label"])


def predict(model, df, fields=FIELDS):
    return np.where(df["letters"].values < 3, "none", model.predict(fill(df, fields)))


def cv_predict(cfg, data, fields=FIELDS):
    oof = pd.Series(index=data.index, dtype=object)
    for tr, te in ev.folds(data["label"].values, ev.FOLDS):
        oof.iloc[te] = predict(fit(cfg, data.iloc[tr], fields), data.iloc[te], fields)
    return oof


def method_model(data):
    """Refit of the frozen settings on all labelled rows (stripped text); returns model, CV predictions, description."""
    fz, cfg = frozen_cfg()
    return fit(cfg, data), cv_predict(cfg, data), cfg, fz


# ------------------------------------------------------------------ regression
def t975(df):
    """Student t 0.975 quantile (Cornish-Fisher expansion; exact to ~3 decimals for df >= 5)."""
    z = Z
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + \
        (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)


def _vc(X, u, groups, k):
    xtx = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    s = pd.DataFrame(X * u[:, None]).groupby(groups).sum().values
    meat = s.T @ s
    g, n = len(np.unique(groups)), len(u)
    return xtx @ meat @ xtx * g / max(g - 1, 1) * (n - 1) / max(n - k, 1), g


def regress(df, y, xs, fe=None, w=None, cluster=("day",), const=False):
    """(Weighted) least squares; one set of fixed effects absorbed by (weighted) demeaning; clustered SEs, one- or two-way
    (Cameron-Gelbach-Miller: V_a + V_b - V_ab). Returns dict with b, se, ci (t with G-1, G = clusters of the first variable)."""
    cols = [y] + xs + ([fe] if fe else []) + list(cluster) + ([w] if w else [])
    d = df[list(dict.fromkeys(cols))].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 30 or (fe and d[fe].nunique() < 3) or d[cluster[0]].nunique() < 5:
        return None
    wt = d[w].values.astype(float) if w else np.ones(len(d))
    Z_ = d[[y] + xs].astype(float)
    if fe:
        sw = pd.Series(wt, index=d.index)
        means = (Z_.mul(sw, axis=0)).groupby(d[fe]).transform("sum").div(sw.groupby(d[fe]).transform("sum"), axis=0)
        Z_ = Z_ - means
    Y, X = Z_[y].values, Z_[xs].values
    if const and not fe:
        X = np.column_stack([np.ones(len(X)), X])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    r = np.sqrt(wt)
    Xw, Yw = X * r[:, None], Y * r
    beta = np.linalg.pinv(Xw.T @ Xw) @ Xw.T @ Yw
    u = Yw - Xw @ beta
    k = X.shape[1]
    va, ga = _vc(Xw, u, d[cluster[0]].values, k)
    v = va
    if len(cluster) == 2:
        vb, _ = _vc(Xw, u, d[cluster[1]].values, k)
        vab, _ = _vc(Xw, u, (d[cluster[0]].astype(str) + "|" + d[cluster[1]].astype(str)).values, k)
        v = va + vb - vab
    se = np.sqrt(np.clip(np.diag(v), 0, None))
    off = 1 if (const and not fe) else 0
    t = t975(ga - 1)
    return {"b": beta[off:], "se": se[off:], "lo": beta[off:] - t * se[off:], "hi": beta[off:] + t * se[off:],
            "n": len(d), "G": ga, "t": t}


def fmt(r, i=0):
    return (f"{r['b'][i]:.3f} | {r['lo'][i]:.3f} – {r['hi'][i]:.3f} | {r['n']:,} | {r['G']}") if r else "not estimable | – | – | –"


# ------------------------------------------------------------------ data
def load_panel():
    reg = pd.read_csv(os.path.join(DATA_DIR, "panel", "registry.csv"), dtype=str, keep_default_na=False,
                      usecols=["id", "region", "create_date", "source"])
    reg = reg[(reg["source"] == "discovery") &
              (reg["create_date"].map(lambda s: datetime.strptime(s, "%Y%m%d").date()) >= START)]
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in WANT)
             for p in sorted(glob.glob(os.path.join(DATA_DIR, "daily", "run_*", "discovery.csv")))]
    d = pd.concat(parts, ignore_index=True)
    for c in WANT:
        if c not in d:
            d[c] = ""
    d = d.sort_values("measured_at_utc").drop_duplicates("id")          # first measurement per video
    p = reg[["id", "region", "create_date"]].merge(d, on="id", how="inner")
    p["caption"], p["speech"] = p["video_description"], p["voice_to_text"]
    p["sticker"] = p["sticker_info_list"].map(sticker_text)
    p = prep_text(p)
    p["views"] = pd.to_numeric(p["view_count"], errors="coerce")
    created = pd.to_datetime(pd.to_numeric(p["create_time"], errors="coerce"), unit="s", utc=True)
    measured = pd.to_datetime(p["measured_at_utc"], utc=True, errors="coerce")
    p["age_days"] = (measured - created).dt.total_seconds() / 86400
    p["log_age"] = np.log(p["age_days"].where(p["age_days"] > 0))
    p["hour"] = created.dt.hour
    p["y"] = np.log1p(p["views"])
    p["day"] = p["create_date"]
    p["creator"] = pd.factorize(p["username"].where(p["username"] != "", "_none_" + p["id"]))[0]
    return p


def labelled(panel):
    t = ev.load()
    data = t[t["label_id"].str.startswith("L") & t["label"].isin(ev.LABELS)].reset_index(drop=True)
    data = data.merge(panel[["id", "sticker", "y"]], on="id", how="left")
    data["sticker"] = data["sticker"].fillna("")
    return prep_text(data)


# ------------------------------------------------------------------ report sections
def recall_table(data, oof, title):
    lines = ["", f"## {title}", "", "| Market | Label | Strata | n true | Recall unweighted | Recall weighted |",
             "|---|---|---|---|---|---|"]
    grp = np.where(data["stratum"].str.endswith("-none"), "little/no text", "text present")
    for mk in ("IT", "RO", "GB"):
        for lab in (("en", LOCAL[mk]) if mk != "GB" else ("en",)):
            for g in ("text present", "little/no text", "all"):
                m = (data["market"] == mk).values & (data["label"] == lab).values & ((grp == g) if g != "all" else True)
                if m.sum():
                    y, p, w = data["label"].values[m], oof.values[m], data["weight"].values[m]
                    lines.append(f"| {mk} | {lab} | {g} | {int(m.sum())} | {(p == y).mean():.2f} | {w[p == y].sum() / w.sum():.2f} |")
    return lines


def contamination(data, oof):
    lines = ["", "## 3. What the predicted groups contain (CV, weighted shares of the hand label)", "",
             "| Market | Predicted | n | true en | true local | true other | true it/ro (non-local) |", "|---|---|---|---|---|---|---|"]
    prec = {}
    for mk in ("IT", "RO"):
        for lab in ("en", LOCAL[mk]):
            m = (data["market"] == mk).values & (oof.values == lab)
            if not m.sum():
                continue
            w, t = data["weight"].values[m], data["label"].values[m]
            sh = lambda c: w[np.isin(t, c)].sum() / w.sum()
            other_lang = [x for x in ("it", "ro") if x != LOCAL[mk]]
            lines.append(f"| {mk} | {lab} | {int(m.sum())} | {sh(['en']):.2f} | {sh([LOCAL[mk]]):.2f} | {sh(['other', 'mixed', 'none']):.2f} | "
                         f"{sh(other_lang):.2f} |")
            prec[(mk, lab)] = sh([lab])
    return lines, prec


def hand_label_gap(data):
    """Weighted mean log(1+views), English - local, text-bearing strata only, within-stratum bootstrap CI."""
    rng = np.random.default_rng(ev.SEED)
    lines = ["", "## 7. Hand-label check: English − local on text-bearing strata (no model; weighted)", "",
             "| Market | n en | n local | gap | 95% CI (bootstrap) |", "|---|---|---|---|---|"]
    for mk in ("IT", "RO"):
        d = data[(data["market"] == mk) & ~data["stratum"].str.endswith("-none") & data["label"].isin(["en", LOCAL[mk]])
                 & data["y"].notna()].reset_index(drop=True)
        ne, nl = int((d["label"] == "en").sum()), int((d["label"] == LOCAL[mk]).sum())
        if ne < ev.MIN_N or nl < ev.MIN_N:
            lines.append(f"| {mk} | {ne} | {nl} | not estimable | – |")
            continue

        def gap(x):
            e, l_ = x[x["label"] == "en"], x[x["label"] == LOCAL[mk]]
            if not len(e) or not len(l_):
                return np.nan
            return np.average(e["y"], weights=e["weight"]) - np.average(l_["y"], weights=l_["weight"])
        groups = [np.flatnonzero(d["stratum"].values == s) for s in d["stratum"].unique()]
        boot = [gap(d.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])]) for _ in range(ev.BOOT)]
        lines.append(f"| {mk} | {ne} | {nl} | {gap(d):.3f} | {np.nanpercentile(boot, 2.5):.3f} – {np.nanpercentile(boot, 97.5):.3f} |")
    return lines


def main():
    panel = load_panel()
    data = labelled(panel)
    model, oof, cfg, fz = method_model(data)
    lines = [f"# RQ1 – language gap on the panel (descriptive) and diagnostics ({ev.stamp()})", "",
             f"Method: frozen settings of {fz['model']} (frozen {fz['frozen_at_utc']}) refitted on stripped text (caption without "
             f"#tags/@mentions/URLs + speech), settings {cfg}; < 3 letters -> none (D-092).",
             f"Panel videos: {len(panel):,} · hand-labelled videos: {len(data)} · outcome log(1+views) at first measurement.",
             "**Descriptive only: the pre-registered recall gate failed (language_id_evaluate_20261203T172430Z.md). Supersedes "
             "language_id_gap_20261203T175751Z.md (hashtags were not stripped).**"]
    lines += recall_table(data, oof, "1. Recall of the method by stratum group (5-fold CV on the hand labels)")
    _, cfg_s = frozen_cfg()
    lines += ["", f"Hand-labelled videos with any sticker text: {(data['sticker'].str.strip() != '').mean():.1%}."]
    lines += recall_table(data, cv_predict(cfg_s, data, STICKER_FIELDS), "2. Exploratory: + on-screen sticker text as an input")
    cont, prec = contamination(data, oof)
    lines += cont

    panel["pred"] = predict(model, panel)
    oof_by_id = pd.Series(oof.values, index=data["id"].values)          # D-093: labelled videos get out-of-fold predictions
    lab_rows = panel["id"].isin(oof_by_id.index)
    panel.loc[lab_rows, "pred"] = panel.loc[lab_rows, "id"].map(oof_by_id).values
    lines += ["", "## 4. Coverage on the panel (share of videos per predicted label)", "",
              "| Market | n | en | it | ro | other | none |", "|---|---|---|---|---|---|---|"]
    for mk in ("IT", "RO", "GB"):
        s = panel.loc[panel["region"] == mk, "pred"].value_counts(normalize=True)
        lines.append(f"| {mk} | {(panel['region'] == mk).sum():,} | " +
                     " | ".join(f"{s.get(k, 0):.1%}" for k in ("en", "it", "ro", "other", "none")) + " |")

    lines += ["", "## 5. Descriptive gap: English − local, log(1+views) (posting-day fixed effects; SEs two-way clustered by "
              "posting day and creator; 95% CI with t(G−1), G = posting days)", "",
              "| Market | Specification | b (English − local) | 95% CI | n | G |", "|---|---|---|---|---|---|"]
    for mk in ("IT", "RO"):
        d = panel[(panel["region"] == mk) & panel["pred"].isin(["en", LOCAL[mk]])].copy()
        d["english"] = (d["pred"] == "en").astype(float)
        d["log_letters"] = np.log1p(d["letters"])
        hours = pd.get_dummies(d["hour"], prefix="h", drop_first=True, dtype=float)
        d = pd.concat([d, hours], axis=1)
        specs = [("main: English + log(age)", ["english", "log_age"], d),
                 ("+ log(1+letters) + has speech", ["english", "log_age", "log_letters", "has_speech"], d),
                 ("letters >= 20 only", ["english", "log_age"], d[d["letters"] >= 20]),
                 ("+ posting-hour fixed effects", ["english", "log_age"] + list(hours.columns), d)]
        for name, xs, dd in specs:
            lines.append(f"| {mk} | {name} | {fmt(regress(dd, 'y', xs, fe='day', cluster=('day', 'creator')))} |")
        d3 = panel[(panel["region"] == mk) & panel["pred"].isin(["en", LOCAL[mk], "other"])].copy()
        d3["english"], d3["other"] = (d3["pred"] == "en").astype(float), (d3["pred"] == "other").astype(float)
        r3 = regress(d3, "y", ["english", "other", "log_age"], fe="day", cluster=("day", "creator"))
        lines.append(f"| {mk} | post hoc (D-093): + predicted-other group (English − local) | {fmt(r3, 0)} |")
        lines.append(f"| {mk} | post hoc (D-093): predicted other − local | {fmt(r3, 1)} |")
        r = regress(d, "y", ["english", "log_age"], fe="day", cluster=("day", "creator"))
        f = prec.get((mk, "en"), np.nan) + prec.get((mk, LOCAL[mk]), np.nan) - 1
        if r and f > 0.2:
            lines.append(f"| {mk} | illustrative only: swap-only disattenuation b / (prec_en + prec_local − 1) = b / {f:.2f} | "
                         f"{r['b'][0] / f:.3f} | – | – | – |")
    lines += ["", "exp(b) − 1 is a ratio of geometric means of (1 + views), not a percentage of views."]

    lines += ["", "## 6. Text presence vs views (≥ 10 letters of stripped caption + speech; same model and clustering)", "",
              "| Market | share with text | b (text − no text) | 95% CI | n | G |", "|---|---|---|---|---|---|"]
    for mk in ("IT", "RO", "GB"):
        d = panel[panel["region"] == mk].copy()
        d["has_text"] = (d["letters"] >= 10).astype(float)
        lines.append(f"| {mk} | {d['has_text'].mean():.1%} | "
                     f"{fmt(regress(d, 'y', ['has_text', 'log_age'], fe='day', cluster=('day', 'creator')))} |")

    lines += hand_label_gap(data)

    lines += ["", "## 8. Creator concentration in the gap sample", "",
              "| Market | videos | creators | creators with > 1 video | their share of videos | largest creator share |",
              "|---|---|---|---|---|---|"]
    for mk in ("IT", "RO"):
        d = panel[(panel["region"] == mk) & panel["pred"].isin(["en", LOCAL[mk]])]
        vc = d["creator"].value_counts()
        lines.append(f"| {mk} | {len(d):,} | {len(vc):,} | {int((vc > 1).sum()):,} | {vc[vc > 1].sum() / max(len(d), 1):.1%} | "
                     f"{vc.max() / max(len(d), 1):.2%} |")
    return ev.write("gap", lines)


if __name__ == "__main__":
    main()
