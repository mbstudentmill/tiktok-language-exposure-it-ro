"""S6 labelling progress (T-48). Prints counts only - never which language was chosen (no label distribution
before the language method is frozen, ANALYSIS_SCENARIOS v3). Prints counts only.
Run: python3 s6_progress.py <path to restricted_data/derived/s6/labelling_tracker.csv>   (student, own terminal)
"""
import sys

import pandas as pd

CODES = {"en", "it", "ro", "mixed", "other", "none"}


def report(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    main, re = t[t["label_id"].str.startswith("L")], t[t["label_id"].str.startswith("R")]
    lab = t["label"].str.strip().str.lower()
    bad = t[(lab != "") & ~lab.isin(CODES)]
    other_missing = t[(lab == "other") & (t["other_language"].str.strip() == "")]
    done_main, done_re = (main["label"].str.strip() != "").sum(), (re["label"].str.strip() != "").sum()
    unsure = (t["confidence"].str.strip().str.lower() == "unsure").sum()
    print(f"Main sample: {done_main}/{len(main)} labelled · re-label rows: {done_re}/{len(re)} "
          f"(do these last, after a break of >= 7 days)")
    wv = t["watched_video"].str.strip().str.lower()
    print(f"Marked unsure: {unsure} · watched: {(wv == 'y').sum()} · video unavailable: {(wv == 'unavailable').sum()}")
    bad_wv = t[(wv != "") & ~wv.isin({"y", "n", "unavailable"})]
    if len(bad_wv):
        print(f"FIX: {len(bad_wv)} rows with watched_video not y / n / unavailable: " + ", ".join(bad_wv["label_id"].head(20)))
    if len(bad):
        print(f"FIX: {len(bad)} rows with an unknown label code (allowed: {', '.join(sorted(CODES))}): "
              + ", ".join(bad["label_id"].head(20)))
    if len(other_missing):
        print(f"FIX: {len(other_missing)} rows labelled 'other' without other_language: " + ", ".join(other_missing["label_id"].head(20)))
    return {"done_main": int(done_main), "bad": len(bad), "other_missing": len(other_missing)}


if __name__ == "__main__":
    report(sys.argv[1])
