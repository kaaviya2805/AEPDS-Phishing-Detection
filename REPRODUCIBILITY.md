# AEPDS reproducibility guide

Code, data and results supporting the AEPDS phishing-website detection study (PSO-tuned XGBoost and a stacking ensemble), evaluated on the UCI Phishing Websites data and on a seven-day live collection (8-14 November 2026).

- Code repository: https://github.com/kaaviya2805/AEPDS-Phishing-Detection (MIT licence)
- Data, model and results archive: kept privately by the authors until the licence verification is complete (a public Zenodo record with a DOI is planned); editors and reviewers can request access from the corresponding author
- Last verified in a fresh environment: 17 November 2026; the checks in sections 4.1-4.3 were repeated on 25 November 2026 after the exact Tranco rank column was removed (section 8)

All commands are Windows PowerShell, run from the repository root. On Linux or macOS use forward slashes.

## 1. What can be reproduced

| Result | How | Needs private data? |
|---|---|---|
| Live dataset: features, labels, model probabilities and predictions | `release/data/live_dataset.csv` | No |
| Predictions follow from released features and model | section 4.2 | No |
| Live recall/FPR tables (all records and unique-URL basis) | `src/public_live_analysis.py` (section 4.3) | No |
| Paired McNemar / bootstrap / Holm on the UCI test set | `src/paired_stats.py` (section 4.4) | No |
| UCI training, validation-selected threshold, bootstrap CIs | `src/train_stacking_verified.py`, `src/rigorous_stat_comparison.py` (section 4.5) | No (needs the public UCI file) |
| PSO hyper-parameter search | `src/train.py` (section 4.6, long run) | No |
| Frozen live hostname split and release build | `check_split_reproducibility.py`, `src/make_public_release.py` | **Yes** (raw URLs; private HMAC key) |
| Repeated-URL flags | `src/make_repeat_flags.py` | **Yes** (private archives) |
| Daily collection diagnostics (`release/data/collection_diagnostics/`) | `src/diagnose_live_day.py`, `src/diagnose_live_day_fixed.py` (Day 7) | **Yes** (private archives) |
| Live data collection | `src/collect_live_dataset.py` | **Cannot be re-run**: depended on live OpenPhish and Tranco data at collection time |
| Localhost feature-manipulation experiment | `src/realistic_manipulation.py`; results in `release/results/realistic_manipulation_results/` | No (local server only) |

Scripts that need private data are included for transparency. Their outputs are in `release/`.

## 2. Layout

```text
README.md, REPRODUCIBILITY.md, LICENSE, CITATION.cff
requirements.txt               project dependencies
requirements-repro.txt         pinned versions used for the reported results (Python 3.13.14)
check_split_reproducibility.py split check (needs private archives)
src/                           code (run as: python -m src.<module>, or python src\<file>.py where noted)
release/                       extracted from the Zenodo archive: data/, models/, results/,
                               MANIFEST.sha256, release_info.json, DATA_DICTIONARY.md
```

## 3. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-repro.txt
```

Obtain the data archive and extract it so that `release/MANIFEST.sha256` exists. The archive is currently kept privately by the authors (see section 9); editors and reviewers can request access from the corresponding author. Sections 4.5 and 4.6 need only this repository and the public UCI file.

## 4. Reproduction steps

### 4.1 Verify file integrity

Every file in `release/` is listed in `release/MANIFEST.sha256`:

```powershell
cd release
Get-Content MANIFEST.sha256 | ForEach-Object { $h,$p = $_ -split '  ',2; $f = Join-Path (Get-Location) $p; if (-not (Test-Path $f)) {"MISSING $p"} elseif ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -ne $h) {"CHANGED $p"} }
cd ..
```

No output means all files match. Reference hashes:

- Model `release/models/stacking_model_verified.joblib`: `c49acee4b1637c42df02275bfcd952fc28f7841e7903b64801bf220082d17677`
- Feature extractor `src/feature_extractor.py`: `2e3d74afde81c88420da37399942bf2272ae1350f8716aa3741f0ed70b42a7a1`
- UCI file `data/phishing_data.csv` (800,203 bytes): `a4b16abbd8610e4f53fd63e8eb3da793157a961111ed5e9d9d8afa21af866995`

### 4.2 Check that released predictions follow from released features and model

```powershell
python -c "import joblib,pandas as pd,numpy as np; from src import config; m=joblib.load('release/models/stacking_model_verified.joblib'); d=pd.read_csv('release/data/live_dataset.csv'); p=m.predict_proba(d[config.ALL_FEATURES])[:,1]; print('max abs diff:', float(np.abs(p-d.aepds_prob_phishing).max())); print('prediction mismatches at 0.254:', int(((p>=0.254).astype(int)!=d.aepds_pred).sum()))"
```

Expected: a difference of about 1e-16 and 0 mismatches.

### 4.3 Live evaluation tables

```powershell
# all 2,086 collected records (1,050 phishing, 1,036 legitimate)
python src\public_live_analysis.py --csv release\data\live_dataset.csv --out release\results\public_live_analysis_all_records
# unique-URL basis (1,050 phishing, 978 legitimate; repeated URLs counted once)
python src\public_live_analysis.py --csv release\data\live_dataset.csv --exclude-file release\data\repeated_url_records.csv --out release\results\public_live_analysis_unique_urls
```

Expected: overall phishing recall 0.635 (667/1,050) on both bases; overall false-positive rate 0.023 (all records) and 0.025 (unique URLs); recall 0.922 on phishing pages that were not alive and 0.398 on alive pages. The threshold, 0.254, was selected on validation data and is fixed; nothing is tuned on live data.

### 4.4 Paired statistical comparison (UCI held-out test set, 1,170 rows)

```powershell
python src\paired_stats.py --csv release\results\paired_test_predictions.csv --reference PSO_XGB --threshold AEPDS_stack=0.254 --threshold PSO_XGB=0.202 --n-boot 10000 --seed 42 --out release\results\paired_stats_rerun
```

Expected (AEPDS stacking vs PSO-XGBoost): exact two-sided McNemar p = 0.8388 with b = 11 (reference correct, stacking wrong) and c = 13 (reference wrong, stacking correct). The paired bootstrap gives a recall difference of -1.16 points (95% CI about -2.20 to -0.31) and a precision difference of +1.30 points, so the comparison is a precision/recall trade-off rather than an overall improvement. Resampling is by row because the `domain` column is empty for the UCI data.

### 4.5 UCI training and statistical comparison (retrains the models)

Save the UCI file as `data/phishing_data.csv` and check its SHA-256 (section 4.1). Then:

```powershell
mkdir data, models
python -m src.train_stacking_verified
python -m src.rigorous_stat_comparison
```

All random seeds are 42. Verified on 17 November 2026: the validation-selected threshold is 0.254 and the held-out test metrics are accuracy 94.79%, precision 94.58%, recall 95.36%, F1 94.97%, FPR 5.83%; PSO-XGBoost (threshold 0.202) gives 94.62%, 93.28%, 96.52% and 94.87%; the exact McNemar p-value is 0.8388. Model file bytes may differ across library versions and platforms, so compare metrics, not file hashes. `train_stacking_verified.py` also prints diagnostics at the default 0.5 threshold; the reported numbers are those at threshold 0.254. In `rigorous_stat_comparison.py` the McNemar "statistic 11.0" is the smaller discordant count of the exact test, not a chi-square value. This script uses 1,000 bootstrap resamples for the individual F1 confidence intervals, whereas `paired_stats.py` uses 10,000 paired resamples; these are separate procedures.

### 4.6 PSO search (optional, long)

```powershell
python -m src.train --quick     # smoke test
python -m src.train             # full search, 30 particles x 100 iterations
```

The fixed hyper-parameters used by the scripts above (learning rate 0.084, max depth 10, 329 trees) are the stored result of this search.

## 5. Live dataset notes

- 2,086 records, 8-14 November 2026, 298 per day (150 phishing from the OpenPhish Community Feed, 148 legitimate sampled from the Tranco list: 37 per rank band in four bands, 1-1,000, 1,001-10,000, 10,001-100,000 and 100,001-1,000,000). Labels are source-derived (`label_source`) and were **not independently verified**.
- Day 7 (14 November) comes from a corrected re-collection (`source_archive = live_archive_day7_fixed`) after a bug in the Day 7 collection probes. The failed Day 7 archive is not used. The patch was not applied retrospectively to Days 1-6.
- The extractor version is `v2` for all days. Five features are constant placeholders (`web_traffic`, `Page_Rank`, `Google_Index`, `Links_pointing_to_page`, `Statistical_report`). Lookup failures use fallback values, marked by the `ok_*` columns and `lookup_errors`.
- Split: hostname-grouped `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, groups = SHA-256 of the lower-cased hostname, test = fold 1 (1,669 train / 417 test). `group_id` in the release is a keyed HMAC of the hostname, so hostnames cannot be recovered by guessing, while train/test separation remains checkable.
- Raw URLs, hostnames and domains are not published. The exact Tranco rank (`tranco_rank`) was also removed from the dataset (section 8); Tranco is the sampling source only.
- **Repeated URLs.** 58 records repeat a URL that appeared earlier in the collection (all legitimate; listed in `release/data/repeated_url_records.csv`). The release keeps them, giving 1,036 legitimate records; the daily diagnostics deduplicate within each day (147 legitimate on 10 and 13 November). Counting each URL once gives 978 legitimate URLs. The same-day pairs on 10 November (records 777/816) and 13 November (records 1685/1723) differ only in the Tranco rank value, which is not published.
- Daily rows are not independent samples (shared phishing campaigns and hosting domains).

## 6. Known limitations

- Live labels come from OpenPhish and Tranco and were not manually verified.
- The UCI predictions file has no domain information, so no domain-clustered analysis is possible there.
- The feature-manipulation experiment uses localhost pages, one synthetic benign-style page and one model. DNS, WHOIS and SSL manipulation were not tested, and external lookups stayed at fallback values. It does not demonstrate real-world evasion.
- `src/evaluate_verified_corrected.py` is not part of the reproduction path: an earlier version tuned its threshold on the test set. Use `rigorous_stat_comparison.py` (validation-based threshold).

## 7. Not covered by this package

Other experiment scripts in the project (for example `train_pso_stack.py`, `train_ensemble.py`, the Mendeley-dataset evaluations and other exploratory scripts) are not part of this release.

## 8. Release notes

- **Exact Tranco rank removed (25 November 2026).** `release/data/live_dataset.csv` no longer contains the `tranco_rank` column, because the Tranco list combines data from several providers under different licences. All other columns, the row order, the record IDs and the frozen split are unchanged, and the predictions and all tables recomputed from the changed file are identical to those from the earlier file (checked with sections 4.2 and 4.3). The original file is kept privately and is not published. `MANIFEST.sha256` was regenerated. Tranco remains the sampling source for the legitimate websites (stratified by rank band, 37 per band per day) and is cited.

- `release/results/seven_day_recall_analysis.txt` was regenerated on 17 November 2026 from the archived data; an earlier version of this file did not match the current archives. It reports false-positive rates on the 978 unique legitimate URLs, and the list of top registered domains was omitted.
- Added after the original release build: `release/data/repeated_url_records.csv`, `release/results/public_live_analysis_all_records/`, `release/results/public_live_analysis_unique_urls/`, and a note in `DATA_DICTIONARY.md`. `MANIFEST.sha256` was rebuilt (34 files); `release_info.json` describes the original build.

## 9. Data sources, licences and citation

- **Code:** MIT License, see `LICENSE` (copyright the authors).
- **UCI Phishing Websites dataset** (CC BY 4.0): Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- **Phishing URLs:** OpenPhish Community Feed (https://www.openphish.com), accessed 8-14 November 2026. OpenPhish's published terms restrict commercial use and sharing of the data with third parties, so no URLs, hostnames or raw feed files are released: only derived features, labels and model outputs. OpenPhish Support confirmed in writing on 20 November 2026 that the URL-free derived dataset may be published and that CC BY-NC 4.0 is acceptable, on the condition that OpenPhish and the Community Feed are named as the source. The dataset will be made public once the licence verification for all its sources is complete.
- **Legitimate websites:** sampled from the Tranco list (https://tranco-list.eu; Le Pochat et al., NDSS 2019, https://arxiv.org/abs/1806.01156), stratified by rank band. The Tranco list combines data from several providers under different licences, so no domains and no exact rank values are published; Tranco is used as the sampling source only.
- **Terms for the live evaluation dataset in `release/`:** intended release under CC BY-NC 4.0, with the OpenPhish Community Feed and Tranco credited, once the licence verification is complete. Until then the dataset is kept privately by the authors and is available to editors and reviewers on request.
- **How to cite this package:** see `CITATION.cff`. The Zenodo DOI will be added when the data record is published.
