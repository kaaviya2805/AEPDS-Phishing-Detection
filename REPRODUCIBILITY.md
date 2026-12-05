# AEPDS reproducibility guide

Code, data and results supporting the AEPDS phishing-website detection study (PSO-tuned XGBoost and a stacking ensemble), evaluated on the UCI Phishing Websites data and on a seven-day live collection (8-14 November 2026).

- Code repository: https://github.com/kaaviya2805/AEPDS-Phishing-Detection (MIT licence)
- Data, model and results archive (Zenodo): [10.5281/zenodo.24554156](https://doi.org/10.5281/zenodo.24554156), CC BY-NC 4.0, restricted files available for non-commercial research on request
- Last verified in a fresh environment: 17 November 2026; the integrity, prediction and table checks (sections 2-5) were repeated on 25 November 2026 after the exact Tranco rank column was removed (section 10)

All commands are Windows PowerShell, run from the repository root. On Linux or macOS use forward slashes.

This guide covers three separate activities, which use different data:

1. **Model development** on the UCI Phishing Websites dataset: section 7.
2. **Live evaluation** on 2,086 records collected between 8 and 14 November 2026: sections 8 and 9 describe the data and its limitations.
3. **Reproducibility** of the reported live-evaluation results from the released model, features and output files: sections 1 to 6.

## At a glance: what can be reproduced

| Result | How | Needs private data? |
|---|---|---|
| Live dataset: features, labels, model probabilities and predictions | `release/data/live_dataset.csv` | No |
| Predictions follow from released features and model | section 4 | No |
| One-command check of the live results against the archived tables | `src/reproduce_live_results.py` (section 6) | No |
| Live recall/FPR tables (all records and unique-URL basis) | `src/public_live_analysis.py` (section 5) | No |
| Paired McNemar / bootstrap / Holm on the UCI test set | `src/paired_stats.py` (section 6) | No |
| UCI training, validation-selected threshold, bootstrap CIs | `src/train_stacking_verified.py`, `src/rigorous_stat_comparison.py` (section 7) | No (needs the public UCI file) |
| PSO hyper-parameter search | `src/train.py` (section 7, long run) | No |
| Frozen live hostname split and release build | `check_split_reproducibility.py`, `src/make_public_release.py` | **Yes** (raw URLs; private HMAC key) |
| Repeated-URL flags | `src/make_repeat_flags.py` | **Yes** (private archives) |
| Live data collection | `src/collect_live_dataset.py` | **Cannot be re-run**: depended on live OpenPhish and Tranco data at collection time |
| Localhost feature-manipulation experiment | `src/realistic_manipulation.py`; results in `release/results/realistic_manipulation_results/` | No (local server only) |

Scripts that need private data are included for transparency. Their outputs are in `release/`.

## 1. Obtain the Zenodo dataset

1. Open the Zenodo record, DOI [10.5281/zenodo.24554156](https://doi.org/10.5281/zenodo.24554156).
2. The files are restricted because of the licensing conditions of the underlying data sources (OpenPhish Community Feed, Tranco). They are available for non-commercial research on request: click "Request access", and state your affiliation and the purpose.
3. Download `AEPDS_release_v1.zip`.
4. Clone this repository and set up the environment (Python 3.13.14 and the pinned versions were used for the reported results):

```powershell
git clone https://github.com/kaaviya2805/AEPDS-Phishing-Detection.git
cd AEPDS-Phishing-Detection
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-repro.txt
```

5. Extract the zip file into a folder named `release` in the repository root, so that `release/MANIFEST.sha256` exists.

## 2. Required folder structure

```text
AEPDS-Phishing-Detection/
  README.md, REPRODUCIBILITY.md, LICENSE, CITATION.cff
  requirements.txt               project dependencies
  requirements-repro.txt         pinned versions used for the reported results
  check_split_reproducibility.py split check (needs private archives)
  src/                           code (run as: python -m src.<module>, or python src\<file>.py where noted)
  release/                       extracted from the Zenodo archive
    MANIFEST.sha256              SHA-256 of every file in the archive
    release_info.json, DATA_DICTIONARY.md
    data/                        live_dataset.csv, repeated_url_records.csv, collection_manifests/
    models/                      stacking_model_verified.joblib
    results/                     archived result tables and files (public_live_analysis_*, paired statistics, ...)
```

`data/phishing_data.csv` (the UCI file) is needed only for section 7 and is not part of the archive.

### 2.1 Verify file integrity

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

## 3. Load the trained model

The model is a scikit-learn stacking ensemble (XGBoost, Random Forest and Extra Trees with a Logistic Regression meta-learner) stored with joblib. Use the pinned library versions from `requirements-repro.txt`, otherwise loading can fail or give slightly different numbers.

```powershell
python -c "import joblib; from src import config; m = joblib.load('release/models/stacking_model_verified.joblib'); print(type(m).__name__); print(len(config.ALL_FEATURES), 'features')"
```

Expected: the class name of the stacking model and `30 features`. The model takes the 30 features listed in `src/config.py` (`ALL_FEATURES`), in that order, and returns the probability of phishing; a record is predicted as phishing if the probability is >= 0.254 (the threshold was selected on validation data and is fixed).

## 4. Reproduce the predictions

```powershell
python -c "import joblib,pandas as pd,numpy as np; from src import config; m=joblib.load('release/models/stacking_model_verified.joblib'); d=pd.read_csv('release/data/live_dataset.csv'); p=m.predict_proba(d[config.ALL_FEATURES])[:,1]; print('max abs diff:', float(np.abs(p-d.aepds_prob_phishing).max())); print('prediction mismatches at 0.254:', int(((p>=0.254).astype(int)!=d.aepds_pred).sum()))"
```

Expected: a difference of about 1e-16 and 0 mismatches.

The same check is part of the single command in section 6.

## 5. Calculate the evaluation metrics

Recall is the share of phishing records (label 1) predicted as phishing; the false-positive rate is the share of legitimate records (label 0) predicted as phishing; both are reported with 95% Wilson intervals.

```powershell
# all 2,086 collected records (1,050 phishing, 1,036 legitimate)
python src\public_live_analysis.py --csv release\data\live_dataset.csv --out results_check\all_records
# unique-URL basis (1,050 phishing, 978 legitimate; repeated URLs counted once)
python src\public_live_analysis.py --csv release\data\live_dataset.csv --exclude-file release\data\repeated_url_records.csv --out results_check\unique_urls
```

Expected: overall phishing recall 0.635 (667/1,050) on both bases; overall false-positive rate 0.023 (all records) and 0.025 (unique URLs); recall 0.922 on phishing pages that were not alive and 0.398 on alive pages. The threshold, 0.254, was selected on validation data and is fixed; nothing is tuned on live data.

The tables are written to `results_check/` as `public_live_analysis.csv` and `public_live_analysis.txt`; the archived tables in `release/results/` are left untouched, so that section 6 can compare against them.

## 6. Verify the reported results against the archived results

One command loads the model, recomputes the probabilities and predictions for all 2,086 records, recalculates the metrics (overall and per collection day) on both bases, and compares them with the archived tables in `release/results/public_live_analysis_all_records/` and `release/results/public_live_analysis_unique_urls/`:

```powershell
python -m src.reproduce_live_results --release release
```

Expected output: `[PASS]` for each of the four checks (probabilities reproduced, predictions identical, the all-records table reproduced and the unique-URL table reproduced), then `ALL CHECKS PASSED`. The overall figures should read recall 667/1,050 = 0.635 on both bases, and false-positive rates of 0.023 (all records) and 0.025 (unique URLs). Any difference is printed as `[FAIL]` with the differing value, and the exit code is 1.

The paired statistical comparison on the UCI held-out test set can be verified in the same way:

```powershell
python src\paired_stats.py --csv release\results\paired_test_predictions.csv --reference PSO_XGB --threshold AEPDS_stack=0.254 --threshold PSO_XGB=0.202 --n-boot 10000 --seed 42 --out results_check\paired_stats_rerun
```

Expected (AEPDS stacking vs PSO-XGBoost): exact two-sided McNemar p = 0.8388 with, in the script output, b = 11 (reference PSO-XGBoost correct, stacking wrong) and c = 13 (reference wrong, stacking correct). The manuscript uses the opposite order: b = 13 (AEPDS correct, PSO-XGBoost wrong) and c = 11; the p-value is symmetric, so it is unchanged. The paired bootstrap gives a recall difference of -1.16 points (95% CI about -2.20 to -0.31) and a precision difference of +1.30 points, so the comparison is a precision/recall trade-off rather than an overall improvement. Resampling is by row because the `domain` column is empty for the UCI data.

## 7. Model development on the UCI dataset (activity 1; retrains the models)

Save the UCI file as `data/phishing_data.csv` and check its SHA-256 (section 2.1). Then:

```powershell
python -m src.train_stacking_verified
python -m src.rigorous_stat_comparison
```

All random seeds are 42. The reported metrics should be reproduced; model file bytes may differ across library versions and platforms, so compare metrics, not file hashes. `rigorous_stat_comparison.py` uses 1,000 bootstrap resamples for the individual F1 confidence intervals, whereas `paired_stats.py` uses 10,000 paired resamples. These are separate procedures.

### PSO search (optional, long)

```powershell
python -m src.train --quick     # smoke test
python -m src.train             # full search, 30 particles x 100 iterations
```

The fixed hyper-parameters used by the scripts above (learning rate 0.084, max depth 10, 329 trees) are the values reported in the paper. No log of the original search run is included in the release, and re-running the search gives different settings of similar cross-validated F1 (about 0.953 to 0.958). The other XGBoost parameters are library defaults.

## 8. Live dataset notes

- 2,086 records, 8-14 November 2026, 298 per day (150 phishing from the OpenPhish Community Feed, 148 legitimate sampled from the Tranco list: 37 per rank band in four bands, 1-1,000, 1,001-10,000, 10,001-100,000 and 100,001-1,000,000). Labels are source-derived (`label_source`) and were **not independently verified**.
- Day 7 (14 November) comes from a corrected re-collection (`source_archive = live_archive_day7_fixed`) after a bug in the Day 7 collection probes. The failed Day 7 archive is not used. The patch was not applied retrospectively to Days 1-6.
- The extractor version is `v2` for all days. Five features are constant placeholders (`web_traffic`, `Page_Rank`, `Google_Index`, `Links_pointing_to_page`, `Statistical_report`). Lookup failures use fallback values, marked by the `ok_*` columns and `lookup_errors`.
- Split: hostname-grouped `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, groups = SHA-256 of the lower-cased hostname, test = fold 1 (1,669 train / 417 test). `group_id` in the release is a keyed HMAC of the hostname, so hostnames cannot be recovered by guessing, while train/test separation remains checkable.
- Raw URLs, hostnames and domains are not published. The exact Tranco rank (`tranco_rank`) was also removed from the dataset (section 10); Tranco is the sampling source only.
- **Repeated URLs.** 58 records repeat a URL that appeared earlier in the collection (all legitimate; listed in `release/data/repeated_url_records.csv`). The release keeps them, giving 1,036 legitimate records; the daily diagnostics deduplicate within each day (147 legitimate on 10 and 13 November). Counting each URL once gives 978 legitimate URLs. The same-day pairs on 10 November (records 777/816) and 13 November (records 1685/1723) differ only in the Tranco rank value, which is not published.
- Daily rows are not independent samples (shared phishing campaigns and hosting domains).

## 9. Known limitations

- Live labels come from OpenPhish and Tranco and were not manually verified.
- The UCI predictions file has no domain information, so no domain-clustered analysis is possible there.
- The feature-manipulation experiment uses localhost pages, one synthetic benign-style page and one model. DNS, WHOIS and SSL manipulation were not tested, and external lookups stayed at fallback values. It does not demonstrate real-world evasion.
- `src/evaluate_verified_corrected.py` is not part of the reproduction path: an earlier version tuned its threshold on the test set. Use `rigorous_stat_comparison.py` (validation-based threshold).

Other experiment scripts in the project (for example `train_pso_stack.py`, `train_ensemble.py`, the Mendeley-dataset evaluations and other exploratory scripts) are not part of this release.

## 10. Release notes

- **Exact Tranco rank removed (25 November 2026).** `release/data/live_dataset.csv` no longer contains the `tranco_rank` column, because the Tranco list combines data from several providers under different licences. All other columns, the row order, the record IDs and the frozen split are unchanged, and the predictions and all tables recomputed from the changed file are identical to those from the earlier file (checked with sections 4 and 5). The original file is kept privately and is not published. `MANIFEST.sha256` was regenerated. Tranco remains the sampling source for the legitimate websites (stratified by rank band, 37 per band per day) and is cited.
- `release/results/seven_day_recall_analysis.txt` was regenerated on 17 November 2026 from the archived data; an earlier version of this file did not match the current archives. It reports false-positive rates on the 978 unique legitimate URLs.
- Added after the original release build: `release/data/repeated_url_records.csv`, `release/results/public_live_analysis_all_records/`, `release/results/public_live_analysis_unique_urls/`, and a note in `DATA_DICTIONARY.md`.

## 11. Licences, data sources and citation

**What is licensed how**

| Material | Licence |
|---|---|
| Source code (GitHub repository) | MIT, see `LICENSE` (copyright the authors) |
| Live evaluation dataset, trained model and result files (Zenodo archive) | CC BY-NC 4.0, subject to the third-party data permissions and restrictions below |
| UCI Phishing Websites dataset | CC BY 4.0; not redistributed in this repository or in the archive |

The MIT licence covers the source code only. It does not cover the dataset or the other artifacts on Zenodo. The archive contains no URLs, hostnames, domains or Tranco rank values. The CC BY-NC 4.0 licence applies to the authors' compiled features, labels and model outputs and does not grant any rights in third-party material.

**Data sources**

- **UCI Phishing Websites dataset** (CC BY 4.0): Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- **Phishing URLs:** OpenPhish Community Feed (https://www.openphish.com), accessed 8-14 November 2026. OpenPhish's published terms restrict commercial use and sharing of the data with third parties, so no URLs, hostnames or raw feed files are released: only derived features, labels and model outputs. OpenPhish Support confirmed in writing on 20 November 2026 that the URL-free derived dataset may be published and that CC BY-NC 4.0 is acceptable, on the condition that OpenPhish and the Community Feed are named as the source.
- **Legitimate websites:** sampled from the Tranco list (https://tranco-list.eu; Le Pochat et al., NDSS 2019, https://arxiv.org/abs/1806.01156), stratified by rank band. The Tranco list combines data from several providers under different licences, so no domains and no exact rank values are published; Tranco is used as the sampling source only.
- **Access to the Zenodo files:** restricted because of these third-party licensing conditions, and available for non-commercial research on request.

**How to cite:** see `CITATION.cff`; the data archive is cited as https://doi.org/10.5281/zenodo.24554156.
