"""S6 hand-label sample + tracker (T-48, D-087). Runs in Docker only (row-level text never leaves restricted_data).

Population = the S1 panel (registry source = discovery, posting day >= 20 Sep 2026), text from each video's first
measurement (discovery.csv). Strata = market x method-B label group (method B = existing strict Lingua check,
analysis/2026/language_detection.py: caption + hashtags + speech, all languages, conf >= 0.50):
  local (IT-it, RO-ro, GB-en) · en (IT, RO) · other (any other language) · none (no / too little text, conf < 0.50)
Targets in TARGETS (450); a stratum smaller than its target is taken whole. Seed fixed. 10% re-label rows at the end.

Writes (row level, restricted):  /derived/labelling_tracker.csv  (blind: no market, no predicted label, no engagement)
                                 /derived/sample_design.csv      (label_id -> id, stratum, weight; do not open while labelling)
Writes (aggregate, open zone):   /out/s6_sample_<UTC>.md         (n sampled per stratum and target only)
Refuses to overwrite an existing tracker (labels would be lost).
"""
import glob
import os
import sys
from datetime import date, datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from language_detection import CONF, detect, text_b  # noqa: E402

DATA_DIR = os.getenv("DATA_DIR", "/data")
DERIVED = os.getenv("DERIVED_DIR", "/derived")
OUT = os.getenv("OUT_DIR", "/out")
SEED = 20261118
START = date(2026, 9, 20)
LOCAL = {"GB": "en", "IT": "it", "RO": "ro"}
TARGETS = {("IT", "local"): 60, ("IT", "en"): 60, ("IT", "other"): 30, ("IT", "none"): 20,
           ("RO", "local"): 60, ("RO", "en"): 60, ("RO", "other"): 30, ("RO", "none"): 20,
           ("GB", "local"): 60, ("GB", "other"): 30, ("GB", "none"): 20}
RELABEL_SHARE = 0.10
TEXT_COLS = ["id", "video_description", "hashtag_names", "voice_to_text", "username"]
FILL_COLS = ["label", "other_language", "confidence", "watched_video", "notes", "labelled_on"]


def group(region, code, conf):
    if code is None or conf < CONF:
        return "none"
    if code == LOCAL[region]:
        return "local"
    return "en" if code == "en" else "other"


def load_panel():
    reg = pd.read_csv(os.path.join(DATA_DIR, "panel", "registry.csv"), dtype=str, keep_default_na=False,
                      usecols=["id", "region", "create_date", "source"])
    reg = reg[(reg["source"] == "discovery") &
              (reg["create_date"].map(lambda s: datetime.strptime(s, "%Y%m%d").date()) >= START)]
    parts = [pd.read_csv(p, dtype=str, keep_default_na=False, usecols=TEXT_COLS)
             for p in sorted(glob.glob(os.path.join(DATA_DIR, "daily", "run_*", "discovery.csv")))]
    txt = pd.concat(parts, ignore_index=True).drop_duplicates("id")      # first discovery row per video
    return reg[["id", "region"]].merge(txt, on="id", how="left").fillna("")


def detector():
    from lingua import LanguageDetectorBuilder
    return LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()


def main(det=None):
    tracker = os.path.join(DERIVED, "labelling_tracker.csv")
    if os.path.exists(tracker):
        raise SystemExit(f"STOP: {tracker} exists - it may hold labels. Move it to an archive folder first.")
    det = det or detector()
    df = load_panel()
    res = [detect(det, text_b(r)) for r in df.to_dict("records")]
    df["stratum"] = [f"{r}-{group(r, c, v)}" for r, (c, v) in zip(df["region"], res)]
    picks, design = [], []
    for (region, g), n in TARGETS.items():
        pool = df[df["stratum"] == f"{region}-{g}"]
        take = pool.sample(n=min(n, len(pool)), random_state=SEED)
        picks.append(take.assign(weight=len(pool) / len(take) if len(take) else 0))
        design.append({"stratum": f"{region}-{g}", "target": n, "sampled": len(take), "short_of_target": len(take) < n})
    s = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)    # shuffle: blind order
    s["label_id"] = [f"L{i + 1:03d}" for i in range(len(s))]
    re = s.sample(n=round(RELABEL_SHARE * len(s)), random_state=SEED + 1).copy()
    re["label_id"] = [f"R{i + 1:03d}" for i in range(len(re))]
    rows = pd.concat([s, re], ignore_index=True)
    rows["open_video"] = "https://www.tiktok.com/@" + rows["username"] + "/video/" + rows["id"]
    os.makedirs(DERIVED, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    out = rows[["label_id", "open_video", "video_description", "hashtag_names", "voice_to_text"]].rename(
        columns={"video_description": "caption", "hashtag_names": "hashtags", "voice_to_text": "speech_to_text"})
    for c in FILL_COLS:
        out[c] = ""
    out.to_csv(tracker, index=False)
    rows[["label_id", "id", "stratum", "weight"]].to_csv(os.path.join(DERIVED, "sample_design.csv"), index=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [f"# S6 hand-label sample ({stamp}) - aggregate only", f"Seed {SEED} · {len(s)} videos + {len(re)} re-label rows "
             f"= {len(rows)} tracker rows · population = S1 panel ({len(df):,} videos)", "",
             "| Stratum (market - method-B group) | Target | Sampled | Short of target |", "|---|---|---|---|"]
    lines += [f"| {d['stratum']} | {d['target']} | {d['sampled']} | {'yes' if d['short_of_target'] else ''} |" for d in design]
    with open(os.path.join(OUT, f"s6_sample_{stamp}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()
