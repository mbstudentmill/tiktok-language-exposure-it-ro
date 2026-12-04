"""Offline test of evaluate_language_id.py: synthetic videos, stub pre-trained models, real scikit-learn.
No real data, no network. Run inside the image:  docker compose run --rm langid-test"""
import os
import random
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp()
os.environ.update(DERIVED_DIR=os.path.join(TMP, "derived"), OUT_DIR=os.path.join(TMP, "out"))
os.makedirs(os.environ["DERIVED_DIR"])
import evaluate_language_id as ev  # noqa: E402

random.seed(1)
WORDS = {"en": "the and with today love this video look new".split(),
         "it": "il che con oggi amore questo nuovo guarda bella".split(),
         "ro": "și cu azi dragoste acest nou uite frumoasă este".split(),
         "es": "el con hoy amor este nuevo mira hermosa".split()}


def sentence(lang, n=6):
    return " ".join(random.choice(WORDS[lang]) for _ in range(n))


rows, design = [], []
spec = [("en", "GB"), ("it", "IT"), ("ro", "RO"), ("en", "IT"), ("en", "RO"), ("mixed", "IT"), ("other", "RO"), ("none", "GB")]
i = 0
for label, market in spec:
    for _ in range(14):
        i += 1
        if label == "mixed":
            cap, sp = sentence("it"), sentence("en")
        elif label == "other":
            cap, sp = sentence("es"), ""
        elif label == "none":
            cap, sp = "", ""
        else:
            cap, sp = sentence(label), sentence(label, 4)
        rows.append({"label_id": f"L{i:03d}", "open_video": f"https://www.tiktok.com/@user_{i}/video/{7000 + i}",
                     "caption": cap, "hashtags": "['fyp', 'viral']", "speech_to_text": sp, "label": label,
                     "other_language": "es" if label == "other" else "", "confidence": "sure", "watched_video": "n",
                     "notes": "", "labelled_on": "2026-11-18"})
        design.append({"label_id": f"L{i:03d}", "id": str(7000 + i), "stratum": f"{market}-x", "weight": 1.0 + (i % 5)})   # unequal weights
for j in range(1, 13):                                     # repeat rows, same answer -> kappa 1
    src = rows[j * 9]
    rows.append({**src, "label_id": f"R{j:03d}"})
    design.append({"label_id": f"R{j:03d}", "id": design[j * 9]["id"], "stratum": design[j * 9]["stratum"], "weight": 2.0})
pd.DataFrame(rows).to_csv(ev.TRACKER, index=False)
pd.DataFrame(design).to_csv(ev.DESIGN, index=False)


def oracle(text):                                          # stub model: knows the vocabulary, top-2 with probabilities
    hits = {l: sum(w in text.split() for w in ws) for l, ws in WORDS.items()}
    ranked = sorted(hits.items(), key=lambda kv: -kv[1])
    tot = sum(hits.values()) or 1
    return [(l, h / tot) for l, h in ranked[:2] if h]


def coin(text):                                            # stub model: always says English
    return [("en", 0.9), ("it", 0.1)]


ev.CHARLR_GRID = ev.CHARLR_GRID[:2]                        # keep the test fast
out = "\n".join(ev.predict(models={"lingua": oracle, "langid": coin, "fasttext": oracle}))
assert "lingua – fasttext | 100.0%" in out, "identical models must agree fully"
for word in ("questo", "user_", "| en |", "| it |"):
    assert word not in out, f"predict output must not show text or language counts: {word}"
p = pd.read_csv(ev.PREDICTIONS)
assert len(p) == 3 * len(ev.VARIANTS) * len(rows)

res = "\n".join(ev.evaluate())
assert "Protocol check only" in res
assert "Selected (rule fixed in advance" in res and "| charlr |" in res
sel = [l for l in res.splitlines() if l.startswith("**Selected")][0]
assert "langid" not in sel, "the always-English model must not be selected"
assert "Cohen's kappa = 1.000" in res
assert "## Gate table" in res and "Kish n_eff" in res and "Confusion matrix IT" in res and "## Sensitivity" in res
assert "## Method C frozen" in res and os.path.exists(os.path.join(os.environ["DERIVED_DIR"], "method_c_frozen.json"))
assert "questo" not in res and "user_" not in res, "evaluation output must be aggregate only"
assert ev.apply_rule([("it", 0.6), ("en", 0.4)], "x" * 20, 10, 0.3, 0.6) == "mixed"
assert ev.apply_rule([("de", 0.9)], "x" * 20, 10, 0.3, None) == "other"
assert ev.apply_rule([("it", 0.2)], "x" * 20, 10, 0.3, None) == "none"
assert ev.apply_rule([("it", 0.9)], "x" * 4, 10, 0.3, None) == "none"
print("test_evaluate_language_id: all checks pass")
