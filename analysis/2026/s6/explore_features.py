"""Step 0 of the exploratory catalogue (D-094): one row-level feature table for all snapshot videos.
Docker only. Writes ONLY to restricted_data/derived/explore/ (row level, no text, no usernames, no IDs); prints counts only.
Language = the frozen method with the D-092 text rule (language_gap.py), applied to caption+speech, caption only and speech only.
Run: docker compose run --rm explore-features
"""
import ast
import glob
import os
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import language_gap as lg
import periods

OUT_DIR = os.path.join(os.getenv("DERIVED_DIR", "/derived"), "explore")
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_days.txt")
WANT = ["measured_at_utc", "block", "query_region", "query_day", "draw_no", "id", "create_time", "video_description",
        "voice_to_text", "username", "view_count", "like_count", "comment_count", "share_count", "favorites_count",
        "hashtag_names", "music_id", "video_duration", "effect_ids", "playlist_id", "video_tag", "video_mention_list",
        "sticker_info_list"]
BAIT_EN = re.compile(r"^(fyp\w*|foryou\w*|fy|viral\w*|trending\w*|xyzbca|creatorsearchinsights|tiktok\w*|explore\w*)$")
BAIT_LOCAL = re.compile(r"^(perte+|neiperte+|perteee+|xte|pentrutine+|pentruttine|pt|virale|tendinte)$")
CTA = re.compile(r"\b(?:follow|like|share|comment|subscribe|segui\w*|commenta\w*|condividi|urm[aă]re[sș]te|urmariti|abon\w*|"
                 r"comenteaz\w*|distribuie)\b", re.I)
HANDLE = re.compile(r"^(user\d+|[a-z._]*\d{6,}[a-z._]*)$")
SEASONAL = re.compile(r"black ?friday|cyber monday|christmas|xmas|merry|santa|\bsales?\b|\bgifts?\b|natale|babbo|regal[oi]|saldi|"
                      r"scont[oi]|crăciun|craciun|cadou(?:ri)?|reduceri?|ofert[aă]|easter|pasqua|pa[sș]te", re.I)


def parse_list(v):
    if not v or v in ("[]", "0"):
        return []
    try:
        x = ast.literal_eval(v)
        return list(x) if isinstance(x, (list, tuple)) else [x]
    except (ValueError, SyntaxError):
        return [t for t in re.split(r"[,\s]+", v.strip("[]")) if t]


def n_emoji(s):
    return sum(1 for ch in s if ord(ch) >= 0x1F300 or 0x2600 <= ord(ch) <= 0x27BF)


def last_sunday(y, m):
    d = datetime(y, m + 1, 1) - timedelta(days=1) if m < 12 else datetime(y, 12, 31)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def local_hour(ts, market):
    """EU/UK daylight saving: last Sunday of March 01:00 UTC to last Sunday of October 01:00 UTC."""
    base = {"GB": 0, "IT": 1, "RO": 2}[market]
    start = last_sunday(ts.year, 3).replace(hour=1, tzinfo=timezone.utc)
    end = last_sunday(ts.year, 10).replace(hour=1, tzinfo=timezone.utc)
    return (ts.hour + base + (1 if start <= ts < end else 0)) % 24


def text_type(r):
    cap, sp = n_letters_cached(r["caption_s"]), r["speech_letters"]
    if cap >= 3 and sp >= 3:
        return "caption+speech"
    if sp >= 3:
        return "speech only"
    if cap >= 20:
        return "long caption"
    if cap >= 3:
        return "short caption"
    if r["n_hashtags"] > 0:
        return "hashtags only"
    if r["n_mentions"] > 0:
        return "mentions only"
    if r["n_emoji"] > 0:
        return "emoji only"
    return "empty"


def n_letters_cached(s):
    return lg.n_letters(s)


def load_split():
    sp = pd.read_csv(SPLIT, dtype=str)
    return {(r.season, r.market, r.query_day): (r.period, r.half) for r in sp.itertuples()}


def build(model=None):
    files = sorted(glob.glob(os.path.join(lg.DATA_DIR, "snapshots", "*", "run_*", "*.csv")))
    s = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in WANT) for p in files], ignore_index=True)
    for c in WANT:
        if c not in s:
            s[c] = ""
    info = {"rows read": len(s)}
    s = s[~s["block"].str.startswith("PRETEST")].copy()
    s = s.sort_values("measured_at_utc").drop_duplicates(["query_region", "query_day", "id"])
    info["rows after PRETEST exclusion and de-duplication"] = len(s)
    split = load_split()
    s["season"] = np.where(s["block"].str.startswith("S4"), "S4",
                           s["block"].str.replace(r"^RETEST_", "", regex=True).str.extract(r"^(XMAS\d{4}|EASTER\d{4})", expand=False).fillna(""))
    ph = [split.get((se, m, d)) for se, m, d in zip(s["season"], s["query_region"], s["query_day"])]
    s["period"] = [p[0] if p else ("s4" if se == "S4" else "") for p, se in zip(ph, s["season"])]
    s["half"] = [p[1] if p else ("S4" if se == "S4" else "") for p, se in zip(ph, s["season"])]
    info["rows outside the calendar (dropped)"] = int((s["half"] == "").sum())
    s = s[s["half"] != ""].copy()
    s["family"] = s["block"].str.replace(r"^RETEST_", "", regex=True).str.replace(r"_X$", "", regex=True)
    s["subwindow"] = np.where(s["family"].str.contains("EARLYNOV"), "earlynov", np.where(s["family"].str.contains("AMZSTART"), "amzstart", ""))
    s["market"] = s["query_region"]
    s["caption"], s["speech"] = s["video_description"], s["voice_to_text"]
    s = lg.prep_text(s)
    s["speech_letters"] = s["speech"].map(lg.n_letters)
    model = model or lg.method_model(lg.labelled(pd.DataFrame(columns=["id", "sticker", "y"])))[0]
    s["pred"] = lg.predict(model, s)
    cap_only = s.assign(speech="", letters=s["caption_s"].map(lg.n_letters))
    sp_only = s.assign(caption_s="", letters=s["speech_letters"])
    s["pred_caption"], s["pred_speech"] = lg.predict(model, cap_only), lg.predict(model, sp_only)
    tags = s["hashtag_names"].map(parse_list)
    low = tags.map(lambda t: [str(x).lower().lstrip("#") for x in t])
    s["n_hashtags"] = tags.map(len)
    s["bait_en"] = low.map(lambda t: any(BAIT_EN.match(x) for x in t)).astype(int)
    s["bait_local"] = low.map(lambda t: any(BAIT_LOCAL.match(x) for x in t)).astype(int)
    s["n_mentions"] = s["caption"].str.count(r"@\w") + s["video_mention_list"].map(lambda v: len(parse_list(v)))
    s["n_emoji"] = s["caption"].map(n_emoji)
    s["has_url"] = s["caption"].str.contains(r"https?://|www\.", regex=True).astype(int)
    s["has_cta"] = (s["caption"] + " " + s["speech"]).str.contains(CTA).astype(int)
    s["seasonal_term"] = (s["caption_s"] + " " + s["speech"]).str.contains(SEASONAL).astype(int)
    s["text_type"] = s.apply(text_type, axis=1)
    s["has_effect"] = s["effect_ids"].map(lambda v: int(any(str(x) not in ("0", "") for x in parse_list(v))))
    s["has_sticker"] = (s["sticker_info_list"].str.strip().isin(["", "[]"]) == False).astype(int)  # noqa: E712
    s["has_playlist"] = (~s["playlist_id"].isin(["", "0"])).astype(int)
    s["branded"] = s["video_tag"].str.contains("Branded", case=False).astype(int)
    s["aigc"] = s["video_tag"].str.contains("AIGC", case=False).astype(int)
    s["duration"] = pd.to_numeric(s["video_duration"], errors="coerce")
    mus = s["music_id"].where(~s["music_id"].isin(["", "0"]))
    s["music_reuse"] = mus.map(mus.value_counts()).fillna(0).astype(int)      # videos in the whole set sharing the sound
    key = s["caption_s"].str.lower().where(s["caption_s"].map(lg.n_letters) >= 10)
    s["dup_creators"] = key.map(s.assign(k=key).dropna(subset=["k"]).groupby("k")["username"].nunique()).fillna(0).astype(int)
    s["bot_handle"] = s["username"].str.lower().str.match(HANDLE).astype(int)
    s["creator"] = pd.factorize(s["username"].where(s["username"] != "", "_none_" + s["id"]))[0]
    created = pd.to_datetime(pd.to_numeric(s["create_time"], errors="coerce"), unit="s", utc=True)
    measured = pd.to_datetime(s["measured_at_utc"], utc=True, errors="coerce")
    s["age_days"] = (measured - created).dt.total_seconds() / 86400
    s["pull_day"] = measured.dt.strftime("%Y%m%d")
    s["local_hour"] = [local_hour(t.to_pydatetime(), m) if pd.notna(t) else np.nan for t, m in zip(created, s["market"])]
    s["weekday"] = created.dt.weekday
    for c, src in (("views", "view_count"), ("likes", "like_count"), ("comments", "comment_count"), ("shares", "share_count"),
                   ("favorites", "favorites_count")):
        s[c] = pd.to_numeric(s[src], errors="coerce")
    s["w"] = 1.0 / s.groupby(["market", "query_day"])["id"].transform("size")
    keep = ["season", "period", "half", "family", "subwindow", "market", "query_day", "draw_no", "pull_day", "age_days", "local_hour",
            "weekday", "pred", "pred_caption", "pred_speech", "letters", "speech_letters", "has_speech", "n_hashtags", "bait_en",
            "bait_local", "n_mentions", "n_emoji", "has_url", "has_cta", "seasonal_term", "text_type", "has_effect", "has_sticker",
            "has_playlist", "branded", "aigc", "duration", "music_reuse", "dup_creators", "bot_handle", "creator", "views", "likes",
            "comments", "shares", "favorites", "w"]
    out = s[keep].reset_index(drop=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out.to_csv(os.path.join(OUT_DIR, "features.csv.gz"), index=False)
    info["feature rows written"] = len(out)
    for k, v in info.items():
        print(f"{k}: {v:,}")
    print(out.groupby(["season", "half"]).size().to_string())
    return out


if __name__ == "__main__":
    build()
