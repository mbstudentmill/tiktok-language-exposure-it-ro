"""Offline test of s6_sample.py + s6_progress.py on a synthetic panel (no network, no real data, no Lingua needed)."""
import os
import sys
import tempfile
import types

import pandas as pd

lingua = types.ModuleType("lingua")                      # stub: language_detection imports lingua at module level
lingua.Language = lingua.LanguageDetectorBuilder = None
sys.modules["lingua"] = lingua
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp()
os.environ.update(DATA_DIR=os.path.join(TMP, "data"), DERIVED_DIR=os.path.join(TMP, "derived"), OUT_DIR=os.path.join(TMP, "out"))
import s6_sample as s6  # noqa: E402
import s6_progress  # noqa: E402

LANG_TEXT = {"en": "this is english words", "it": "questo è italiano", "ro": "acesta este romana", "de": "das ist deutsch", "": ""}


class Best:
    def __init__(self, code, v):
        self.language = types.SimpleNamespace(iso_code_639_1=types.SimpleNamespace(name=code.upper())); self.value = v


class FakeDet:
    def compute_language_confidence_values(self, text):
        for code, t in LANG_TEXT.items():
            if code and text.startswith(t):
                return [Best(code, 0.9)]
        return []


reg, disc, i = [], [], 0
mix = {"GB": {"en": 300, "it": 5, "de": 40, "": 50}, "IT": {"it": 300, "en": 80, "de": 40, "": 50},
       "RO": {"ro": 300, "en": 25, "it": 20, "": 50}}          # RO-en (25) is short of its target 60
for region, langs in mix.items():
    for code, n in langs.items():
        for _ in range(n):
            vid = f"7{i:018d}"; i += 1
            reg.append({"id": vid, "region": region, "create_date": "20260925", "source": "discovery"})
            disc.append({"id": vid, "video_description": LANG_TEXT[code], "hashtag_names": "", "voice_to_text": "",
                         "username": f"user{i}", "view_count": "999"})
reg.append({"id": "9" * 19, "region": "IT", "create_date": "20260910", "source": "discovery"})   # before 20 Sep: excluded
D = os.environ["DATA_DIR"]
os.makedirs(os.path.join(D, "panel")); os.makedirs(os.path.join(D, "daily", "run_20261001T000000Z"))
pd.DataFrame(reg).to_csv(os.path.join(D, "panel", "registry.csv"), index=False)
pd.DataFrame(disc).to_csv(os.path.join(D, "daily", "run_20261001T000000Z", "discovery.csv"), index=False)

rows = s6.main(det=FakeDet())
tracker = pd.read_csv(os.path.join(os.environ["DERIVED_DIR"], "labelling_tracker.csv"), dtype=str, keep_default_na=False)
design = pd.read_csv(os.path.join(os.environ["DERIVED_DIR"], "sample_design.csv"))
n_main = sum(min(n, {"RO-en": 25, "RO-other": 20}.get(f"{r}-{g}", n)) for (r, g), n in s6.TARGETS.items())
assert (tracker["label_id"].str.startswith("L")).sum() == n_main == 405
assert (tracker["label_id"].str.startswith("R")).sum() == round(0.1 * n_main)
assert not {"region", "stratum", "weight", "view_count", "username", "id"} & set(tracker.columns), "tracker must be blind"
assert "9" * 19 not in set(design["id"].astype(str)), "pre-20 Sep video excluded"
assert set(design["stratum"]) >= {"GB-local", "IT-en", "RO-other", "IT-none"}
w = design[design["stratum"] == "IT-local"]["weight"].iloc[0]
assert abs(w - 300 / 60) < 1e-9, "weight = stratum size / sampled"
assert design[design["stratum"] == "RO-en"]["weight"].iloc[0] == 1.0
out = open([os.path.join(os.environ["OUT_DIR"], f) for f in os.listdir(os.environ["OUT_DIR"])][0]).read()
assert "| RO-en | 60 | 25 | yes |" in out and "questo" not in out
try:
    s6.main(det=FakeDet()); raise AssertionError("must refuse to overwrite")
except SystemExit:
    pass
tracker.loc[0, "label"] = "it"; tracker.loc[0, "watched_video"] = "unavailable"; tracker.loc[1, "label"] = "italian"; tracker.loc[2, "label"] = "other"
p = os.path.join(TMP, "t.csv"); tracker.to_csv(p, index=False)
r = s6_progress.report(p)
assert r == {"done_main": 3, "bad": 1, "other_missing": 1}
print("test_s6: all checks pass")
