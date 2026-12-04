"""
Language detection + exploratory descriptives for one extraction run.

Method A replicates the Nov 2025 V2 notebook exactly
(the 2025 pilot notebook):
  text = description + hashtags + username + voice_to_text + sticker text
  Lingua restricted to EN/IT/RO, minimum relative distance 0.10,
  texts < 10 characters -> no detection, high confidence = confidence >= 0.50

Method B is a stricter sensitivity check:
  text = description + hashtags + voice_to_text (no username, no stickers)
  Lingua over ALL languages, so non-EN/IT/RO videos become "other" instead of
  being forced into one of the three.

Outputs
  /derived/  (restricted folder, row level: id + labels, never shared)
  /out/      (aggregates only: counts, medians, percentages)

Usage: python language_detection.py <RUN_ID>
"""
import ast
import glob
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

RUN_ID = sys.argv[1] if len(sys.argv) > 1 else None   # None when imported (s6/s6_sample.py reuses text_b/detect)
DATA_DIR = f"/data/run_{RUN_ID}"
DERIVED_DIR = "/derived"
OUT_DIR = "/out"
REGIONS = ["GB", "IT", "RO"]
LANGS = ["en", "it", "ro"]
CONF = 0.50


def parse_list(value):
    if not value:
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def text_a(row):
    """Exact replica of construct_enhanced_text_signal (V2)."""
    parts = []
    if row["video_description"]:
        parts.append(row["video_description"].strip())
    hashtags = parse_list(row["hashtag_names"])
    if isinstance(hashtags, list):
        parts.append(" ".join("#" + str(h) for h in hashtags))
    elif hashtags:
        parts.append(str(hashtags))
    if row["username"]:
        parts.append(row["username"].strip().replace("@", "").replace("_", " "))
    if row["voice_to_text"]:
        parts.append(row["voice_to_text"].strip())
    stickers = parse_list(row["sticker_info_list"])
    if isinstance(stickers, list):
        for sticker in stickers:
            if isinstance(sticker, dict):
                for key in ["text", "name", "label", "title"]:
                    if sticker.get(key):
                        parts.append(str(sticker[key]))
    elif stickers:
        parts.append(str(stickers))
    return " ".join(" ".join(parts).split())


def text_b(row):
    parts = [row["video_description"].strip()] if row["video_description"] else []
    hashtags = parse_list(row["hashtag_names"])
    if isinstance(hashtags, list):
        parts.append(" ".join("#" + str(h) for h in hashtags))
    if row["voice_to_text"]:
        parts.append(row["voice_to_text"].strip())
    return " ".join(" ".join(parts).split())


def detect(detector, text, restrict_to=None):
    if not text or len(text.strip()) < 10:
        return None, 0.0
    values = detector.compute_language_confidence_values(text)
    if not values:
        return None, 0.0
    best = values[0]
    code = best.language.iso_code_639_1.name.lower()
    if restrict_to is not None and code not in restrict_to:
        code = "other"
    return code, best.value


def main():
    frames = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*_all_videos.csv"))):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        name = os.path.basename(path).replace("_all_videos.csv", "")
        df["window"], df["query_region"] = name.rsplit("_", 1)
        df["event"] = df["window"].str.rsplit("_", n=1).str[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["region_code"] = df["region_code"].str.upper()

    det_a = LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.ITALIAN, Language.ROMANIAN
    ).with_minimum_relative_distance(0.10).build()
    det_b = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

    res_a = [detect(det_a, text_a(r)) for r in df.to_dict("records")]
    res_b = [detect(det_b, text_b(r), restrict_to=set(LANGS)) for r in df.to_dict("records")]
    df["lang_a"], df["conf_a"] = zip(*res_a)
    df["lang_b"], df["conf_b"] = zip(*res_b)
    df["lang_a_hc"] = df["lang_a"].where(df["conf_a"] >= CONF)
    df["lang_b_hc"] = df["lang_b"].where(df["conf_b"] >= CONF)

    # Row-level labels -> restricted folder only
    df[["id", "window", "region_code", "lang_a", "conf_a", "lang_b", "conf_b"]].to_csv(
        os.path.join(DERIVED_DIR, f"language_labels_{RUN_ID}.csv"), index=False)

    # ---------- aggregates ----------
    for col in ["view_count", "like_count", "comment_count", "share_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["engagement_rate"] = (df["like_count"] + df["comment_count"] + df["share_count"]) / (df["view_count"] + 1)
    df["branded"] = df["video_tag"].str.contains("Branded Type", na=False)
    df["aigc"] = df["video_tag"].str.contains("AIGC Type", na=False)

    grid_a = df.dropna(subset=["lang_a_hc"]).groupby(["region_code", "lang_a_hc"]).size().unstack(fill_value=0)
    grid_a = grid_a.reindex(index=REGIONS, columns=LANGS, fill_value=0)
    grid_b = df.dropna(subset=["lang_b_hc"]).groupby(["region_code", "lang_b_hc"]).size().unstack(fill_value=0)
    grid_b = grid_b.reindex(index=REGIONS, columns=LANGS + ["other"], fill_value=0)

    both = df.dropna(subset=["lang_a_hc", "lang_b_hc"])
    both = both[both["lang_b_hc"] != "other"]
    agreement = float((both["lang_a_hc"] == both["lang_b_hc"]).mean()) if len(both) else None

    hc = df.dropna(subset=["lang_a_hc"])
    desc = hc.groupby(["region_code", "lang_a_hc"]).agg(
        n=("id", "size"),
        median_views=("view_count", "median"),
        median_likes=("like_count", "median"),
        median_comments=("comment_count", "median"),
        median_shares=("share_count", "median"),
        median_engagement_rate=("engagement_rate", "median"),
        pct_branded=("branded", "mean"),
        pct_aigc=("aigc", "mean"),
    ).reindex(pd.MultiIndex.from_product([REGIONS, LANGS], names=["region", "language"]))
    desc["pct_branded"] *= 100
    desc["pct_aigc"] *= 100

    per_region = df.groupby("region_code").agg(
        videos=("id", "size"),
        no_detection_a=("lang_a", lambda s: int(s.isna().sum())),
        below_conf_a=("conf_a", lambda s: int(((s > 0) & (s < CONF)).sum())),
        high_conf_a=("lang_a_hc", lambda s: int(s.notna().sum())),
        branded=("branded", "sum"),
        aigc=("aigc", "sum"),
    ).reindex(REGIONS)

    grid_event = hc.groupby(["event", "region_code", "lang_a_hc"]).size().unstack(fill_value=0).reindex(columns=LANGS, fill_value=0)

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = {
        "run_id": RUN_ID, "generated_at": stamp, "videos": int(len(df)),
        "method_a": "V2 replica: desc+hashtags+username+voice+stickers, Lingua EN/IT/RO, rel.dist 0.10, conf>=0.50",
        "method_b": "desc+hashtags+voice, Lingua all languages, conf>=0.50, non EN/IT/RO -> other",
        "grid_a": grid_a.to_dict(), "grid_b": grid_b.to_dict(),
        "agreement_a_vs_b_where_both_confident": agreement,
        "per_region": per_region.to_dict(orient="index"),
    }
    with open(os.path.join(OUT_DIR, f"language_summary_{RUN_ID}.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    desc.round(4).to_csv(os.path.join(OUT_DIR, f"descriptives_region_language_{RUN_ID}.csv"))
    grid_event.to_csv(os.path.join(OUT_DIR, f"grid_by_event_{RUN_ID}.csv"))

    pd.set_option("display.width", 160)
    print(f"Run {RUN_ID}: {len(df):,} videos\n")
    print("Per region (method A):\n", per_region, "\n")
    print("GRID A (V2 replica, high confidence):\n", grid_a, "\n  total:", int(grid_a.values.sum()), "\n")
    print("GRID B (strict, all languages):\n", grid_b, "\n  total:", int(grid_b.values.sum()), "\n")
    print(f"Agreement A vs B (both confident, B not 'other'): {agreement:.1%} of {len(both):,}\n")
    print("Exploratory descriptives (method A, high confidence) - NOT significance tested:\n", desc.round(3), "\n")
    print("By event:\n", grid_event)


if __name__ == "__main__":
    main()
