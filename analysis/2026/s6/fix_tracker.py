"""Clean the hand-labelled tracker exported from a spreadsheet program (T-48, D-088). Prints IDs and counts only.

Run (student, own terminal):
  python3 fix_tracker.py "<path to the exported labelled CSV>"
What it does:
  - reads the export by column position (header names may have been changed in the spreadsheet)
  - checks the label IDs match the original tracker exactly (same 495 IDs)
  - lower-cases codes, maps full language names to codes, clears other_language where label is not 'other'
  - moves the current tracker to backups/ (timestamped), then writes the clean file as labelling_tracker.csv; never deletes
  - --private-unavailable: sets watched_video = unavailable where the notes say private/removed/deleted/unavailable
  - lists row IDs (no row text) to re-check against LABELLING_GUIDE.md
"""
import csv
import os
import shutil
import sys
from datetime import datetime, timezone

import pandas as pd

S6 = os.path.join(os.getenv("RESTRICTED_DATA_DIR", "restricted_data"), "derived", "s6")
COLS = ["label_id", "open_video", "caption", "hashtags", "speech_to_text",
        "label", "other_language", "confidence", "watched_video", "notes", "labelled_on"]
NAMES = {"english": "en", "italian": "it", "romanian": "ro", "mix": "mixed", "no": "none", "": ""}
CODES = {"en", "it", "ro", "mixed", "other", "none"}
# notes mentioning evidence the guide does not allow (judge the video's own wording only)
PRIVATE = "private|removed|unavailable|deleted"
PRIVATE_FIX = "--private-unavailable" in sys.argv
OUTSIDE = ["comment", "location", "located", "flag", "handle", "username", "user name", "picture", "photo",
           "song", "music", "country", "place", "city", "looks like", "seems"]


def read_export(path):
    # csv module, not pd.read_csv: spreadsheet exports may start with a 1-field title line (table name)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    width = max(len(r) for r in rows)
    raw = pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)
    start = raw.index[raw[0].str.strip() == "label_id"]
    if len(start) == 0:
        raise SystemExit("STOP: no 'label_id' header found in the first column")
    t = raw.iloc[start[0] + 1:].reset_index(drop=True)
    if t.shape[1] < len(COLS):
        raise SystemExit(f"STOP: expected {len(COLS)} columns, found {t.shape[1]}")
    t = t.iloc[:, :len(COLS)]
    t.columns = COLS
    return t[t["label_id"].str.strip() != ""].reset_index(drop=True)


def clean(t):
    t = t.copy()
    t["label_id"] = t["label_id"].str.strip()
    for c in ["label", "other_language", "confidence", "watched_video"]:
        t[c] = t[c].str.strip().str.lower()
        t[c] = t[c].str.replace(r"[^a-z]", "", regex=True)  # drop dots, spaces, hidden characters
    t["label"] = t["label"].map(lambda v: NAMES.get(v, v))
    t.loc[t["label"] != "other", "other_language"] = ""
    t["confidence"] = t["confidence"].map(
        lambda v: "unsure" if v.startswith(("uns", "not", "no", "maybe")) else "sure" if v.startswith(("sur", "yes")) else v)
    t["watched_video"] = t["watched_video"].map(
        lambda v: {"yes": "y", "no": "n", "private": "unavailable", "removed": "unavailable", "na": "unavailable"}.get(v, v))
    return t


def report(t):
    main, rep = t["label_id"].str.startswith("L"), t["label_id"].str.startswith("R")
    ids = lambda m: ", ".join(t.loc[m, "label_id"]) or "none"
    notes = t["notes"].str.lower()
    print(f"Rows: {main.sum()} main + {rep.sum()} re-label")
    print(f"Labelled: main {(main & (t['label'] != '')).sum()}/{main.sum()} · re-label {(rep & (t['label'] != '')).sum()}/{rep.sum()}")
    print(f"FIX unknown label code: {ids((t['label'] != '') & ~t['label'].isin(CODES))}")
    print(f"FIX empty label: {ids(t['label'] == '')}")
    print(f"FIX 'other' without other_language: {ids((t['label'] == 'other') & (t['other_language'] == ''))}")
    bad_c = ~t["confidence"].isin({"sure", "unsure"})
    print(f"FIX confidence not sure/unsure: {ids(bad_c)} (values found: {sorted(set(t.loc[bad_c, 'confidence']))})")
    bad_w = ~t["watched_video"].isin({"y", "n", "unavailable"})
    print(f"FIX watched_video not y/n/unavailable: {ids(bad_w)} (values found: {sorted(set(t.loc[bad_w, 'watched_video']))})")
    print(f"CHECK notes say private/removed but watched_video is not 'unavailable': "
          f"{ids(notes.str.contains(PRIVATE) & (t['watched_video'] != 'unavailable'))}")
    print(f"CHECK notes mention evidence the guide excludes (comments, location, flags, handle, song...): "
          f"{ids(notes.apply(lambda n: any(k in n for k in OUTSIDE)))}")
    for name, m in [("main", main), ("re-label", rep)]:
        d = t.loc[m & (t["labelled_on"].str.strip() != ""), "labelled_on"].str.strip()
        print(f"labelled_on ({name}): {d.nunique()} distinct dates; values: {', '.join(sorted(d.unique())[:10]) or 'none'}")


def main(path):
    orig_path = os.path.join(S6, "labelling_tracker.csv")
    t = clean(read_export(path))
    orig = pd.read_csv(orig_path, dtype=str, keep_default_na=False)
    if set(t["label_id"]) != set(orig["label_id"]) or t["label_id"].duplicated().any():
        raise SystemExit(f"STOP: label IDs differ from the original tracker "
                         f"(export {len(t)}, original {len(orig)}); nothing written")
    if PRIVATE_FIX:
        m = t["notes"].str.lower().str.contains(PRIVATE) & (t["watched_video"] != "unavailable")
        t.loc[m, "watched_video"] = "unavailable"
        print(f"Set watched_video = unavailable (notes say private/removed): {m.sum()} rows")
    report(t)
    os.makedirs(os.path.join(S6, "backups"), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    shutil.move(orig_path, os.path.join(S6, "backups", f"labelling_tracker_before_{stamp}.csv"))
    shutil.copy2(path, os.path.join(S6, "backups", f"labelling_export_{stamp}.csv"))
    t.to_csv(orig_path, index=False)
    print(f"Written: labelling_tracker.csv (clean). Previous tracker and your export kept in backups/ ({stamp}).")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else os.path.join(S6, "labelling_tracker_labelled.csv"))
