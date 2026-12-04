# Does TikTok Favour English? Video Exposure in Italy and Romania – code

MSc AI and Data Analytics dissertation artefact (Mariana Balauca, 2026).

The project compares the recorded views of TikTok videos whose caption or speech is in English with videos in the local language
(Italian, Romanian), with Great Britain as an English-language reference. Data come from the TikTok Research API.

**What is here:** the full code – data collection, validation, language identification, the analyses – with tests that run on
synthetic data. **What is not here:** TikTok data of any kind. Under the TikTok Research Tools Terms, data obtained through the API
(including video IDs) may not be shared, and research findings are published only after TikTok has received a copy. The findings are
reported in the dissertation; the aggregate result tables were provided to the examiners with the submission and will be added here
after the publication notice period.

## Contents
| Folder | What it does |
|---|---|
| `pipeline/` | Data collection through the TikTok Research API: daily tracking of new videos (`daily_pull.py`), retrospective seasonal samples (`snapshot_pull.py`), re-measurement by video ID (`backtrack_pull.py`), run validation (`validate_runs.py`), counts of usable measurement days (`count_eligibility.py`). API keys are read from a local HashiCorp Vault, never stored in code. |
| `pipeline/tests/` | Offline tests against a simulated API (no network, no data). |
| `analysis/2026/language_detection.py` | Earlier rule-based language check, used only to draw the hand-labelled sample. |
| `analysis/2026/s6/` | Hand-labelled language check and everything after it: sample draw (`s6_sample.py`), evaluation of four language-identification methods with nested cross-validation and bootstrap confidence intervals (`evaluate_language_id.py`), English-vs-local view gap on the daily panel (`language_gap.py`), seasonal comparison (`language_s3.py`), the exploratory analyses declared in advance (`explore_features.py`, `explore_wave1.py`, `explore_wave2.py`, posting-day split `periods.py` / `split_days.txt`), false-discovery correction (`explore_fdr.py`), snapshot totals (`snapshot_counts.py`, counts only), and `verify_claims.py`, which reprints the main reported results from the aggregate tables. Labelling helpers run by the author on the private tracker: `s6_progress.py` (progress counts only) and `fix_tracker.py` (cleans the spreadsheet export; checks IDs and codes). Tests on synthetic data: `test_evaluate_language_id.py`, `test_language_gap.py`, `test_language_s3.py`, `test_explore.py`, `test_explore2.py`, `test_s6.py` (sampler and progress); `explore_fdr.py` and `snapshot_counts.py` carry their own built-in checks. |

## Running the tests (Docker; no data needed)
```bash
cd analysis/2026/s6
docker compose build langid
docker compose run --rm langid-test      # language-identification evaluation
docker compose run --rm gap-test         # view gap on the daily panel
docker compose run --rm s3-test          # seasonal comparison
docker compose run --rm explore-test     # exploratory feature table and first analysis set
docker compose run --rm explore-test2    # panel, September sample, diacritics, posting hours
python3 test_s6.py                       # hand-label sample draw and progress (pandas only)

cd ../../../pipeline                     # Python 3.11 (as in pipeline/Dockerfile); a virtual environment is advised
pip install -r requirements.txt
python3 tests/test_daily_pull.py         # each test file runs on its own against a simulated API
python3 tests/test_snapshot_pull.py
python3 tests/test_backtrack_pull.py
python3 tests/test_validate_runs.py
python3 tests/test_count_eligibility.py
python3 tests/test_api_probe.py          # stall probe: request count and aggregate-only report
```

## Running on real data
Requires your own TikTok Research API access. Copy `env.example` to `.env` next to the `docker-compose.yml` you use and set
`RESTRICTED_DATA_DIR` to your data folder. All row-level outputs stay in that folder; only aggregate tables are written to
`analysis/2026/outputs/`.

## Data protection
No captions, usernames, video IDs or engagement rows are stored in this repository; a pre-commit hook blocks data files. Usernames are
used only inside the analysis containers (to group standard errors by creator) and are never written to any output. Results are
reported in aggregate only.

## Declaration on the use of AI tools
In line with the module brief, which permits the use of AI as the artefact, AI coding assistants were used in developing the software artefact. I take responsibility for all research decisions, the data collection, the hand-labelling of 450 videos (495 labels, including 45 repeats to check consistency) and the interpretation of the results; analysis choices and protocol deviations are recorded in the project's decision log and run journal (available on request, with the 1–2 December annotation sessions written up afterwards rather than logged day by day). The text of this dissertation is my own work.

## Licence
All rights reserved – see `LICENSE`.
