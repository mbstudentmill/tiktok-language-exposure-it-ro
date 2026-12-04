"""Language identification for short TikTok text: four models, scored against hand labels.

Models
  lingua    Lingua - n-gram language models, all languages
  langid    langid.py (Lui & Baldwin, 2012)
  fasttext  fastText lid.176 (Joulin et al., 2017)
  charlr    character n-gram TF-IDF + logistic regression, trained on the hand labels themselves

Inputs per video: caption, speech-to-text, hashtags. Usernames are used only in a separate sensitivity run,
because a username describes the creator, not the language of the video.
Label set: en, it, ro, mixed, other, none ("none" = no wording to judge, or the model abstains).

Modes
  predict   Run the three pre-trained models on every sampled video and store their top-2 predictions.
            Prints only run time, text coverage and overall agreement between models - no language counts.
  evaluate  Nested stratified cross-validation (5 outer, 3 inner folds) on the labelled videos. Inner folds choose the settings
            (thresholds, hashtags on/off, field weights, n-grams, regularisation, class weights); outer folds
            score the chosen settings on videos they never saw. Scores are weighted by inverse sampling
            probability, because videos were sampled by predicted group. Selection rule, fixed in advance:
            highest mean macro-recall across the Italian and Romanian markets.

Usage: python evaluate_language_id.py predict | evaluate
Row-level files stay in DERIVED_DIR; only aggregate tables are written to OUT_DIR.
"""
import ast
import itertools
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DERIVED = os.getenv("DERIVED_DIR", "/derived")
OUT = os.getenv("OUT_DIR", "/out")
FASTTEXT_MODEL = os.getenv("FASTTEXT_MODEL", "/models/lid.176.bin")
TRACKER = os.path.join(DERIVED, "labelling_tracker.csv")
DESIGN = os.path.join(DERIVED, "sample_design.csv")
PREDICTIONS = os.path.join(DERIVED, "language_id_predictions.csv")
LABELS = ["en", "it", "ro", "mixed", "other", "none"]
CORE = {"en", "it", "ro"}
PRETRAINED = ["lingua", "langid", "fasttext"]
VARIANTS = {"text": ("caption", "speech"), "text+hashtags": ("caption", "speech", "hashtags"),
            "text+hashtags+username": ("caption", "speech", "hashtags", "username")}
SEED, FOLDS, INNER_FOLDS = 20261118, 5, 3
BOOT, MIN_N = int(os.getenv("BOOT", "1000")), 10

# settings searched in the inner folds
RULE_GRID = [dict(min_chars=m, threshold=t, mixed_ratio=r)
             for m, t, r in itertools.product((5, 10, 20), (0.3, 0.5, 0.7), (None, 0.3, 0.6))]
CHARLR_GRID = [dict(ngram=n, C=c, class_weight=cw, weights=w)
               for n, c, cw, w in itertools.product(((1, 3), (2, 5)), (0.1, 1.0, 10.0), (None, "balanced"),
                                                    ({"caption": 1, "speech": 1, "hashtags": 0},
                                                     {"caption": 1, "speech": 1, "hashtags": 0.5},
                                                     {"caption": 1, "speech": 0.5, "hashtags": 0.5}))]


# ------------------------------------------------------------------ data
def hashtags_text(value):
    try:
        tags = ast.literal_eval(value) if value else []
    except (ValueError, SyntaxError):
        tags = [value]
    return " ".join("#" + str(t) for t in tags) if isinstance(tags, list) else str(tags)


def load():
    t = pd.read_csv(TRACKER, dtype=str, keep_default_na=False)
    d = pd.read_csv(DESIGN, dtype={"label_id": str, "id": str, "stratum": str})
    t = t.merge(d, on="label_id", how="left")
    t["market"] = t["stratum"].str.split("-").str[0]
    t["speech"] = t["speech_to_text"]
    t["hashtags"] = t["hashtags"].map(hashtags_text)
    t["username"] = t["open_video"].str.extract(r"/@([^/]*)/video/", expand=False).fillna("").str.replace("_", " ")
    t["label"] = t["label"].str.strip().str.lower()
    for c in ("notes", "confidence", "watched_video", "labelled_on"):
        t[c] = t[c].str.strip().str.lower() if c in t else ""
    return t


def join(row, fields):
    return " ".join(" ".join(str(row[f]) for f in fields if row[f]).split())


# ------------------------------------------------------------------ pre-trained models -> top-2 (lang, prob)
def build_pretrained():
    from lingua import LanguageDetectorBuilder
    import langid.langid as lid
    import fasttext
    lingua = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()
    langid = lid.LanguageIdentifier.from_modelstring(lid.model, norm_probs=True)
    ft = fasttext.load_model(FASTTEXT_MODEL)

    def lingua_top(text):
        v = lingua.compute_language_confidence_values(text)[:2]
        return [(x.language.iso_code_639_1.name.lower(), float(x.value)) for x in v]

    def langid_top(text):
        return [(lang, float(p)) for lang, p in langid.rank(text)[:2]]

    def fasttext_top(text):
        labels, probs = ft.predict(text.replace("\n", " "), k=2)
        return [(lab.replace("__label__", ""), float(p)) for lab, p in zip(labels, probs)]

    return {"lingua": lingua_top, "langid": langid_top, "fasttext": fasttext_top}


def apply_rule(top, text, min_chars, threshold, mixed_ratio):
    """Map a model's top-2 output to the label set."""
    if len(text) < min_chars or not top or top[0][1] < threshold:
        return "none"
    (l1, p1), (l2, p2) = top[0], (top[1] if len(top) > 1 else ("", 0.0))
    if mixed_ratio is not None and l1 in CORE and l2 in CORE and p2 >= mixed_ratio * p1:
        return "mixed"
    return l1 if l1 in CORE else "other"


def predict(models=None):
    t = load()
    models = models or build_pretrained()
    rows, timing = [], {}
    for name, fn in models.items():
        start = time.time()
        for variant, fields in VARIANTS.items():
            for r in t.to_dict("records"):
                text = join(r, fields)
                top = fn(text) if text else []
                rows.append({"label_id": r["label_id"], "model": name, "variant": variant, "chars": len(text),
                             "l1": top[0][0] if top else "", "p1": top[0][1] if top else 0.0,
                             "l2": top[1][0] if len(top) > 1 else "", "p2": top[1][1] if len(top) > 1 else 0.0})
        timing[name] = time.time() - start
    p = pd.DataFrame(rows)
    p.to_csv(PREDICTIONS, index=False)
    # aggregate only: coverage and pairwise agreement of the default setting, no language counts
    default = dict(min_chars=10, threshold=0.5, mixed_ratio=None)
    base = p[p["variant"] == "text+hashtags"].copy()
    base["pred"] = [apply_rule(_top(r), "x" * r["chars"], **default) for r in base.to_dict("records")]
    wide = base.pivot(index="label_id", columns="model", values="pred")
    lines = [f"# Language identification - predict run ({stamp()})", "",
             f"Videos: {len(t)} · text variants: {len(VARIANTS)} · rows with >= 10 characters of text "
             f"(caption + speech + hashtags): {(base.groupby('label_id')['chars'].first() >= 10).mean():.1%}", "",
             "| Model | Run time (s) |", "|---|---|"] + [f"| {m} | {s:.1f} |" for m, s in timing.items()]
    lines += ["", "Agreement between models (default setting, all labels pooled):", "", "| Pair | Agreement |", "|---|---|"]
    for a, b in itertools.combinations(models, 2):
        lines.append(f"| {a} – {b} | {(wide[a] == wide[b]).mean():.1%} |")
    return write("predict", lines)


def _top(r):
    top = [(r["l1"], r["p1"])] if r["l1"] else []
    return top + ([(r["l2"], r["p2"])] if r["l2"] else [])


# ------------------------------------------------------------------ trained model
def charlr_model(cfg, fields):
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    weights = {f: cfg["weights"].get(f, 1.0) for f in fields}
    cols = [(f, TfidfVectorizer(analyzer="char_wb", ngram_range=cfg["ngram"], lowercase=True), f)
            for f in fields if weights[f] > 0]
    return Pipeline([("features", ColumnTransformer(cols, transformer_weights={f: weights[f] for f, _, _ in cols})),
                     ("clf", LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=3000))])


def charlr_predict(model, x, raw):
    pred = model.predict(x)
    empty = raw.apply(lambda r: len(" ".join(r).strip()) < 3, axis=1).values
    return np.where(empty, "none", pred)           # no text at all -> none, whatever the classifier says


# ------------------------------------------------------------------ nested cross-validation
def score(y, p, w):
    from sklearn.metrics import recall_score
    present = [c for c in LABELS if c in set(y)]
    return recall_score(y, p, labels=present, average="macro", sample_weight=w, zero_division=0)


def folds(y, k):
    from sklearn.model_selection import StratifiedKFold
    k = max(2, min(k, int(pd.Series(y).value_counts().max())))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # rare classes: fewer members than folds is expected
        return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def fit_predict(kind, cfg, train, test, preds, fields):
    if kind == "charlr":
        x_cols = list(fields)
        fill = lambda df: df[x_cols].replace("", "_")   # an all-empty field would leave TF-IDF with no vocabulary
        model = charlr_model(cfg, x_cols).fit(fill(train), train["label"])
        return charlr_predict(model, fill(test), test[x_cols])
    sub = preds.loc[test["label_id"]]
    return np.array([apply_rule(_top(r), "x" * r["chars"], **cfg) for r in sub.to_dict("records")])


def nested(kind, data, preds, fields, grid):
    """Outer folds score; inner folds choose cfg. Returns out-of-fold predictions and the chosen cfgs."""
    oof, chosen = pd.Series(index=data.index, dtype=object), []
    for tr, te in folds(data["label"].values, FOLDS):
        train, test = data.iloc[tr], data.iloc[te]
        best, best_s = None, -1.0
        for cfg in grid:
            s = []
            for itr, ite in folds(train["label"].values, INNER_FOLDS):
                a, b = train.iloc[itr], train.iloc[ite]
                s.append(score(b["label"].values, fit_predict(kind, cfg, a, b, preds, fields), b["weight"].values))
            if np.mean(s) > best_s:
                best, best_s = cfg, float(np.mean(s))
        oof.iloc[te] = fit_predict(kind, best, train, test, preds, fields)
        chosen.append(best)
    return oof, chosen


def evaluate():
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
    t = load()
    main = t[t["label_id"].str.startswith("L")]
    bad = main[~main["label"].isin(LABELS)]
    if len(bad) and not os.getenv("PROTOCOL_CHECK"):
        raise SystemExit(f"STOP: {len(bad)} main rows unlabelled or invalid ({', '.join(bad['label_id'].head(10))}); run fix_tracker.py")
    data = main[main["label"].isin(LABELS)].reset_index(drop=True)
    lines = [f"# Language identification - evaluation ({stamp()})", "",
             f"Labelled videos used: {len(data)} · outer/inner folds: {FOLDS}/{INNER_FOLDS} (a class with fewer rows than folds is missing from some test folds) · "
             "scores weighted by inverse sampling probability", ""]
    if len(data) < 450:
        lines += [f"**Protocol check only ({len(data)} labels): these numbers are not results.**", ""]
    p = pd.read_csv(PREDICTIONS, dtype={"label_id": str, "l1": str, "l2": str}, keep_default_na=False)
    runs = []
    for variant, fields in VARIANTS.items():
        sensitivity = "username" in variant
        for m in PRETRAINED:
            pv = p[(p["model"] == m) & (p["variant"] == variant)].set_index("label_id")
            runs.append((m, variant, sensitivity, *nested("rule", data, pv, fields, RULE_GRID)))
        grid = [dict(c, weights={**c["weights"], "username": 1}) for c in CHARLR_GRID] if sensitivity else CHARLR_GRID
        if variant != "text":                           # charlr chooses the hashtag weight itself (0 = off)
            runs.append(("charlr", variant, sensitivity, *nested("charlr", data, None, fields, grid)))
    lines += ["## Summary (macro-recall, weighted)", "", "| Model | Input | Sensitivity | All | IT | RO | GB |", "|---|---|---|---|---|---|---|"]
    best = None
    for m, variant, sens, oof, chosen in runs:
        by = {mk: score(data.loc[data.market == mk, "label"].values, oof[data.market == mk].values,
                        data.loc[data.market == mk, "weight"].values) if (data.market == mk).any() else float("nan")
              for mk in ("IT", "RO", "GB")}
        allr = score(data["label"].values, oof.values, data["weight"].values)
        lines.append(f"| {m} | {variant} | {'yes' if sens else ''} | {allr:.3f} | {by['IT']:.3f} | {by['RO']:.3f} | {by['GB']:.3f} |")
        sel = np.nanmean([by["IT"], by["RO"]])
        if not sens and (best is None or sel > best[0]):
            best = (sel, m, variant, oof, chosen)
    sel, m, variant, oof, chosen = best
    lines += ["", f"**Selected (rule fixed in advance: highest mean macro-recall over IT and RO):** {m} on '{variant}' "
              f"({sel:.3f})", "", "Settings chosen in the outer folds:"] + [f"- {c}" for c in chosen]
    pr, rc, f1, n = precision_recall_fscore_support(data["label"], oof, labels=LABELS, sample_weight=data["weight"], zero_division=0)
    lines += ["", "## Selected model per label (weighted)", "", "| Label | Precision | Recall | F1 | Labelled n |", "|---|---|---|---|---|"]
    counts = data["label"].value_counts()
    lines += [f"| {lab} | {pr[i]:.3f} | {rc[i]:.3f} | {f1[i]:.3f} | {int(counts.get(lab, 0))} |" for i, lab in enumerate(LABELS)]
    lines += ["", "## Recall per market and label (selected model; < 0.80 = cell reported descriptively)", "",
              "| Market | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for mk in ("IT", "RO", "GB"):
        d = data.market == mk
        if d.any():
            _, r, _, s = precision_recall_fscore_support(data.loc[d, "label"], oof[d], labels=LABELS,
                                                         sample_weight=data.loc[d, "weight"], zero_division=0)
            lines.append(f"| {mk} | " + " | ".join(f"{r[i]:.2f}" if s[i] else "–" for i in range(len(LABELS))) + " |")
    cm = confusion_matrix(data["label"], oof, labels=LABELS)
    lines += ["", "## Confusion matrix (selected model; rows = hand label, columns = prediction; unweighted counts)", "",
              "| | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    lines += [f"| {lab} | " + " | ".join(str(v) for v in cm[i]) + " |" for i, lab in enumerate(LABELS)]
    lines += gate_table(data, oof) + market_confusion(data, oof) + sensitivity_table(data, oof) + checks(data)
    re = t[t["label_id"].str.startswith("R") & t["label"].isin(LABELS)][["id", "label"]]
    pairs = re.merge(data[["id", "label"]], on="id", suffixes=("_repeat", "_first"))
    if len(pairs) >= 10:
        rng = np.random.default_rng(SEED)
        k = cohen_kappa_score(pairs["label_first"], pairs["label_repeat"])
        boot = [cohen_kappa_score(*pairs.iloc[i][["label_first", "label_repeat"]].T.values)
                for i in (rng.integers(0, len(pairs), len(pairs)) for _ in range(BOOT))]
        lines += ["", "## Labeller consistency (repeat rows)", "",
                  f"n = {len(pairs)} · Cohen's kappa = {k:.3f} (95% CI {np.nanpercentile(boot, 2.5):.3f}–"
                  f"{np.nanpercentile(boot, 97.5):.3f}) · percent agreement = "
                  f"{(pairs['label_first'] == pairs['label_repeat']).mean():.1%}",
                  f"Distinct labelled_on dates: main rows {data['labelled_on'].str.strip().nunique()}, repeat rows "
                  f"{t.loc[t['label_id'].str.startswith('R'), 'labelled_on'].str.strip().nunique()} – if the repeat rows were not "
                  "labelled >= 7 days later (D-087), kappa is an upper bound (memory of first answers)."]
    lines += freeze(m, variant, data, p)
    return write("evaluate", lines)


# ------------------------------------------------------------------ added 3 Dec (D-088)
def _w_rate(y, p, w, lab, kind):
    """Weighted recall (kind='recall') or precision for one label."""
    den = (y == lab) if kind == "recall" else (p == lab)
    return (w[den & (y == p)].sum() / w[den].sum()) if w[den].sum() > 0 else np.nan


def _boot(d, oof, lab, kind):
    """95% CI: resample rows within each sampling stratum (the design), keep each row's weight."""
    rng = np.random.default_rng(SEED)
    y, p, w = d["label"].values, oof.values, d["weight"].values
    groups = [np.flatnonzero(d["stratum"].values == s) for s in d["stratum"].unique()]
    est = []
    for _ in range(BOOT):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        est.append(_w_rate(y[idx], p[idx], w[idx], lab, kind))
    return np.nanpercentile(est, 2.5), np.nanpercentile(est, 97.5)


def gate_table(data, oof):
    """Per market x label: weighted recall and precision with bootstrap CI, true-class n and Kish effective n."""
    lines = ["", "## Gate table (selected model; weighted; 95% CI by within-stratum bootstrap)", "",
             f"Cells with fewer than {MIN_N} hand-labelled true-class rows are marked 'not estimable'. "
             "Gate: recall >= 0.80 (ANALYSIS_SCENARIOS v3).", "",
             "| Market | Label | n true | Kish n_eff | Recall (95% CI) | Precision (95% CI) | Gate |", "|---|---|---|---|---|---|---|"]
    for mk in ("IT", "RO", "GB"):
        d = (data.market == mk).values
        if not d.any():
            continue
        sub, so = data[d].reset_index(drop=True), oof[d].reset_index(drop=True)
        for lab in LABELS:
            true = (sub["label"] == lab).values
            n = int(true.sum())
            if n == 0:
                continue
            w = sub.loc[true, "weight"].values
            neff = w.sum() ** 2 / (w ** 2).sum()
            if n < MIN_N:
                lines.append(f"| {mk} | {lab} | {n} | {neff:.1f} | not estimable | – | – |")
                continue
            r, pr = (_w_rate(sub["label"].values, so.values, sub["weight"].values, lab, k) for k in ("recall", "precision"))
            (rl, rh), (pl, ph) = _boot(sub, so, lab, "recall"), _boot(sub, so, lab, "precision")
            gate = "pass" if rl >= 0.80 else ("pass (point only)" if r >= 0.80 else "fail")
            lines.append(f"| {mk} | {lab} | {n} | {neff:.1f} | {r:.2f} ({rl:.2f}–{rh:.2f}) | {pr:.2f} ({pl:.2f}–{ph:.2f}) | {gate} |")
    lines += ["", "Stratum population sizes (sampling frame, from sample_design weights):", "",
              "| Stratum | Sampled | Population |", "|---|---|---|"]
    g = data.groupby("stratum")["weight"].agg(["size", "sum"])
    lines += [f"| {s} | {int(r['size'])} | {r['sum']:.0f} |" for s, r in g.iterrows()]
    return lines


def market_confusion(data, oof):
    from sklearn.metrics import confusion_matrix
    lines = []
    for mk in ("IT", "RO", "GB"):
        d = (data.market == mk).values
        if d.any():
            cm = confusion_matrix(data.loc[d, "label"], oof[d], labels=LABELS)
            lines += ["", f"### Confusion matrix {mk} (rows = hand label, columns = prediction; unweighted counts)", "",
                      "| | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
            lines += [f"| {lab} | " + " | ".join(str(v) for v in cm[i]) + " |" for i, lab in enumerate(LABELS)]
    return lines


OUTSIDE = ["comment", "location", "located", "flag", "handle", "username", "user name", "picture", "photo",
           "song", "music", "country", "place", "city", "looks like", "seems"]


def sensitivity_table(data, oof):
    """Selected model's out-of-fold predictions re-scored on subsets (no refit)."""
    notes = data["notes"].str.lower()
    subsets = {
        "all labelled rows": np.ones(len(data), bool),
        "without unavailable videos and 'unsure' labels": ((data["watched_video"] != "unavailable")
                                                           & (data["confidence"] != "unsure")).values,
        "without rows whose notes cite evidence the guide excludes": (~notes.apply(lambda n: any(k in n for k in OUTSIDE))).values,
        "video watched (y)": (data["watched_video"] == "y").values,
        "text only (n)": (data["watched_video"] == "n").values,
    }
    lines = ["", "## Sensitivity (selected model; weighted macro-recall)", "", "| Subset | n | IT | RO | GB |", "|---|---|---|---|---|"]
    for name, s in subsets.items():
        cells = []
        for mk in ("IT", "RO", "GB"):
            d = s & (data.market == mk).values
            cells.append(f"{score(data.loc[d, 'label'].values, oof[d].values, data.loc[d, 'weight'].values):.3f}" if d.sum() >= MIN_N else "–")
        lines.append(f"| {name} | {int(s.sum())} | " + " | ".join(cells) + " |")
    return lines


def checks(data):
    """Leakage checks (counts only): repeated creators, duplicate texts, duplicate video IDs."""
    user = data["username"].replace("", np.nan).dropna()
    text = (data["caption"] + " " + data["speech"]).str.strip().replace("", np.nan).dropna()
    return ["", "## Checks", "",
            f"Creators with more than one labelled video: {int((user.value_counts() > 1).sum())} "
            f"({int(user.value_counts()[user.value_counts() > 1].sum())} videos) · "
            f"duplicate caption+speech texts: {int(text.duplicated(keep=False).sum())} videos · "
            f"duplicate video IDs: {int(data['id'].duplicated().sum())}"]


def freeze(model, variant, data, preds):
    """Method C: choose settings for the selected model by 3-fold CV on ALL labelled rows, store config + hash."""
    import hashlib
    import json
    fields = VARIANTS[variant]
    if model == "charlr":
        kind, grid, pv = "charlr", CHARLR_GRID, None
    else:
        kind, grid = "rule", RULE_GRID
        pv = preds[(preds["model"] == model) & (preds["variant"] == variant)].set_index("label_id")
    best, best_s = None, -1.0
    for cfg in grid:
        s = [score(data.iloc[te]["label"].values, fit_predict(kind, cfg, data.iloc[tr], data.iloc[te], pv, fields),
                   data.iloc[te]["weight"].values) for tr, te in folds(data["label"].values, INNER_FOLDS)]
        if np.mean(s) > best_s:
            best, best_s = cfg, float(np.mean(s))
    with open(__file__, "rb") as f:
        code = hashlib.sha256(f.read()).hexdigest()
    frozen = {"model": model, "input": variant, "fields": list(fields), "settings": best, "cv_macro_recall": best_s,
              "labels_used": int(len(data)), "evaluate_code_sha256": code, "frozen_at_utc": stamp(),
              "mixed_other_rule": "apply_rule(): below threshold or too short -> none; top-2 both core and p2 >= ratio*p1 -> mixed; "
                                  "non-core top -> other"}
    blob = json.dumps(frozen, sort_keys=True, default=str, indent=1)
    with open(os.path.join(DERIVED, "method_c_frozen.json"), "w") as f:
        f.write(blob)
    return ["", "## Method C frozen (D-088)", "",
            f"Model {model} on '{variant}', settings {best} (3-fold CV on all {len(data)} labelled rows, macro-recall {best_s:.3f}).",
            f"Config SHA-256: {hashlib.sha256(blob.encode()).hexdigest()} · evaluation code SHA-256: {code}",
            "Note: the choice among the 7 candidate model/input runs is made on the same out-of-fold predictions it is "
            "reported on (not nested), so the selected model's scores are slightly optimistic; read the gate from the CI lower bound."]


# ------------------------------------------------------------------ output
def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write(mode, lines):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"language_id_{mode}_{stamp()}.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    {"predict": predict, "evaluate": evaluate}[sys.argv[1]]()
