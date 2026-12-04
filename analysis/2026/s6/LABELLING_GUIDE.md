# S6 hand-labelling guide (T-48, D-087)

The hand labels are the **answer key** for the language-identification models (RQ3). Every model is scored against them,
and the main analysis only trusts a language cell whose models reach recall ≥ 0.80 on these labels (ANALYSIS_SCENARIOS v3).

## 1. Make the tracker (once, ~10 min, own terminal)
```bash
mkdir -p "<restricted data folder>/derived/s6"
cd "<project folder>/analysis/2026/s6"
docker compose build
docker compose run --rm s6
```
It prints a small table (stratum, target, sampled). Record that table (aggregate only). It creates:
- `restricted_data/derived/s6/labelling_tracker.csv` – **the file you work in** (~495 rows: L001–L450 + R001–R045)
- `restricted_data/derived/s6/sample_design.csv` – **do not open while labelling** (it shows which group each video was drawn from)

The tracker never leaves `restricted_data/` – no copies to Desktop, Drive, email or chat.

## 2. Label each row
Open the CSV in Numbers or Excel (keep it CSV when saving). Read `caption`, `hashtags`, `speech_to_text`. Open the video
(`open_video`) only when the text is not enough. Rows are in random order and show no market and no predicted language: don't look them up.

**Question to answer: in which language is the video's own wording?** (caption sentences + speech + on-screen text if you watch)

| `label` | Use when |
|---|---|
| `en` / `it` / `ro` | The wording is in that language. Single loanwords ("weekend", "outfit", "sale") don't change it |
| `mixed` | Two languages each carry real content (each at least a full phrase), e.g. Italian caption + English speech |
| `other` | Another language → write it in `other_language` (e.g. `es`, `de`, `ar`) |
| `none` | No wording to judge: only emojis, hashtags, music, usernames, numbers |

Rules:
- **Hashtags alone are not language evidence** (`#fyp #viral` = `none`). Hashtags count only as support when there is wording.
- **The username is not evidence.** Judge the words, not who you think the creator is (the model check with usernames is separate).
- `confidence` = `sure` or `unsure`. `notes` = anything odd. `labelled_on` = date.
- `watched_video` = `y` (watched it) · `n` (text was enough) · `unavailable` (private, removed, or won't play).
- **Video private or gone:** the tracker still holds the caption and speech text saved at collection – label from that text as usual.
  If that text is not enough, use `none` + `unsure` and note `unavailable`. Never skip a row (skipping would bias the sample).

## Saving and backups
- Your labels live **only in `restricted_data/derived/s6/labelling_tracker.csv`** (not in Git, never copied out). Save as CSV after
  every few rows (Numbers: File → Export To → CSV over the same file; Excel: Save As → CSV UTF-8, same name).
- At the end of each session make a dated backup next to it (nothing is ever overwritten or deleted):
  `cd "<restricted data folder>/derived/s6" && mkdir -p backups && cp -n labelling_tracker.csv "backups/labelling_tracker_$(date -u +%Y%m%dT%H%M%SZ).csv"`
- Then run the progress check (below): if it reports the same rows done as you expect, the save worked.
- Can't decide in ~1 minute → best guess + `unsure` + a note. Don't go back to change earlier rows.

## 3. Pace (serious time, but bounded)
- Text-only rows take ~20–30 s; rows needing the video take ~1–2 min → **~6–8 hours for the 450 main rows**.
- Sessions of 60–90 min (~100 rows), with breaks; fatigue lowers quality.
- **Batch 1 = L001–L060 first**, then the model evaluation is run once on batch 1 to check the protocol works
  (protocol check only, not a result).
- **R001–R045 last, at least 7 days after the main rows**: they are repeats of earlier rows, scored for your own
  consistency (Cohen's kappa). Single labeller by design: the labeller reads all three languages.

## 4. Check progress (any time, counts only)
```bash
python3 "<project folder>/analysis/2026/s6/s6_progress.py" \
  "<restricted data folder>/derived/s6/labelling_tracker.csv"
```
It reports rows done, unsure, invalid codes. It never shows how many of each language (that stays blind until the method is frozen).

## 5. What happens with the labels (model test – on your TikTok videos, not public data)
- Candidates: Lingua (pilot tool), langid.py, fastText/GlotLID, and a character n-gram classifier trained on your videos.
- Inputs tested: caption, speech, hashtags with/without; **username as a separate sensitivity run**.
- Tuning (thresholds, field weights, class weights, n-gram range, regularisation) by **nested stratified 5-fold cross-validation
  on these labels**: tuning never sees the fold it is scored on. Results weighted by `sample_design.csv` (videos were drawn by group).
- Report per language × market: precision, recall, confusion matrix; label-error sensitivity for every main estimate.
