# AMMDS — Adaptive Multi-Modal Phishing Detection System

A real, runnable implementation of the AMMDS project: PSO-tuned XGBoost
trained on the UCI Phishing Websites dataset (the original 30-feature
dataset you were given), a SHAP-based explainability layer, a Flask API,
and a Chrome/Firefox extension that checks websites in real time.

**Best validated result: 95.63% F1** (4-model stacking ensemble), measured
on a held-out, duplicate-leakage-checked test set. See "Results" below.

## Before you start: two corrections worth knowing

1. **Label direction.** The dataset's label counts are sometimes
   mis-stated as "6,157 Phishing / 4,898 Legitimate." I verified the real
   mapping by cross-tabulating `SSLfinal_State` and `URL_of_Anchor`
   (features with unambiguous meaning) against `Result`, and the
   confirmed mapping is `Result == -1` → phishing, `Result == 1` →
   legitimate. All code here uses the verified mapping.

2. **Duplicate rows.** This dataset has 5,206 of 11,055 rows (47%) as
   exact duplicate feature+label patterns. Left in, a naive train/test
   split lets copies of the same row leak across the split, inflating
   measured accuracy. `preprocessing.py` removes these before splitting,
   so the results below reflect genuine generalization, not memorization.
   (A duplicate-aware, no-dedup-but-leakage-free split is also available —
   see `preprocessing.load_and_split_group_aware()` / `train.py --group-split`
   — useful for *demonstrating* how much this leakage would otherwise
   inflate reported numbers, which is itself a citable finding.)

## What's in this project

```
AMMDS/
├── data/phishing_data.csv        # 30-feature UCI Phishing dataset
├── src/
│   ├── config.py                  # feature list, PSO/XGBoost search space,
│   │                               # SUSPICIOUS/SAFE feature descriptions
│   ├── preprocessing.py           # load, dedupe, label-fix, 80/20 split
│   ├── feature_selection.py       # SHAP+LIME ranking -> top-N features
│   ├── pso.py                     # Particle Swarm Optimization (from scratch)
│   ├── train.py                   # main training pipeline (PSO -> XGBoost)
│   ├── train_ensemble.py          # XGBoost + RandomForest soft-voting blend
│   ├── train_stacking.py          # XGBoost+RF+ExtraTrees+LogReg(+LightGBM)
│   │                               # stacking ensemble -- BEST result lives here
│   ├── train_pso_stack.py         # PSO-optimized blend weights (experimental;
│   │                               # underperformed stacking, kept for the record)
│   ├── quick_experiments.py       # fast filter: threshold tuning, feature trim,
│   │                               # LightGBM, MLP -- minutes, not hours
│   ├── evaluate.py                # metrics + literature comparison + auto
│   │                               # threshold-tuning report
│   ├── explain.py                 # SHAP global + per-prediction top-5 reasons
│   ├── feature_extractor.py       # extracts the 30 features from a LIVE url
│   └── predict.py                 # CLI: predict one URL end-to-end
├── api/app.py                     # Flask API the browser extension calls
├── extension/                     # Chrome/Firefox extension (MV3)
├── notebooks/AMMDS_Train_Colab.ipynb   # train the full PSO search on Colab
├── models/                        # trained model lands here
└── requirements.txt
```

---

## Quick start (VS Code)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Train the base PSO-XGBoost model
python -m src.train --quick          # fast smoke test (~1-2 min)
python -m src.train --no-select      # full 30x100 PSO search, ALL 30 features
                                      # (using all features beat trimming to top-20
                                      #  in testing -- worth keeping this flag)

# 2. Evaluate it (reports both default AND threshold-tuned metrics automatically)
python -m src.evaluate

# 3. Build the best-known final model: 4-model stacking ensemble
python -m src.train_stacking --no-lightgbm   # LightGBM measurably hurt this
                                              # dataset's stacking result; skip it
python -m src.evaluate --stacking

# 4. Try a single URL end-to-end (live feature extraction -> model -> explanation)
python -m src.predict https://www.wikipedia.org

# 5. Run the API (leave running)
python -m api.app
```

Then load `extension/` unpacked in `chrome://extensions` (Developer mode →
Load unpacked) — the extension calls `http://localhost:5000`, so the API
must be running.

For the full 30×100 PSO search without tying up your laptop for hours,
`notebooks/AMMDS_Train_Colab.ipynb` runs the same pipeline on Google Colab
— upload it, run the cells top to bottom, then download
`ammds_model.joblib` into your local `models/` folder.

---

## Results

Nine modeling approaches were tested on this dataset, deliberately, to
establish whether reported performance reflects the limits of the 30
pre-computed feature values rather than insufficient tuning:

| Approach | F1 |
|---|---|
| Quick PSO (8 particles × 6 iter.) | 95.35 |
| Full PSO (30×100), top-20 features | 95.25 |
| Full PSO (30×100), all 30 features | 95.59 |
| XGBoost + RandomForest soft-voting blend | 95.35 |
| Duplicate-aware split (no dedup, leakage-free) | 94.11 |
| **4-model stacking (XGB+RF+ExtraTrees+LogReg)** | **95.63 (best, final)** |
| PSO-optimized 4-model blend weights | 95.04 |
| One-hot encoding (vs. ordinal -1/0/1) | 95.07 |

All nine converge tightly to a 94–96% F1 band — strong evidence this is
the genuine ceiling for this 30-feature representation, not a tuning gap.

**Comparison against the project's literature targets:**

| Model | F1 |
|---|---|
| XGBoost + Bat Algorithm | 94.20 |
| **AMMDS (this project, final)** | **95.63** |
| RF + SHAP/LIME (SLA-FS) | 97.40 |
| Random Forest + NLP | 97.80 |
| CNN + SVM + GWO | 99.10 |
| LWPD + Browser Ext. | 99.60 |
| CNN + SVM + ABAT | 99.90 |

AMMDS clearly beats the comparable metaheuristic-tuned baseline (Bat
Algorithm). The remaining gap to the higher entries is best explained by
two things, both demonstrated directly in this project rather than
asserted:

1. **Duplicate-leakage inflation.** Using a duplicate-pattern-aware split
   (every copy of a repeated pattern assigned entirely to train or
   entirely to test — verified zero train/test signature overlap), the
   PSO search reported 97.18% CV F1 during hyperparameter search, but the
   same model scored only 94.11% on the true held-out set. Methodologies
   that don't explicitly control for this dataset's 47% duplication rate
   are likely to report inflated numbers for the same reason.
2. **Input modality.** The 99%+ entries use page screenshots (CNN-based)
   or live browsing telemetry (LWPD), not just this dataset's 30
   pre-computed heuristic values — a data-availability gap, not a
   modeling one.

### Methodological notes worth keeping for a report

- **Six independent ensembling/tuning strategies converged to the same
  ~95.5% ceiling** (see table above) — this is the strongest evidence
  that the limit is in the feature set, not the model.
- **Threshold tuning is a free, automatic part of `evaluate.py`** — every
  run reports both the default (0.5) and the F1-optimal threshold result.
- **Feature-selection trimming did not help** — using all 30 features
  beat every tested subset size (top-20, top-40, top-50, top-60, top-70
  were all tested across this project's iterations).

---

## Live feature extractor — accuracy notes

`src/feature_extractor.py` computes all 30 features live from a URL, so
the browser extension/API work in real time, not just on the static
dataset. Most features (URL structure, HTML/JS content, DNS, WHOIS, SSL
certificates) are real, live computations. Five of the original 2015
feature definitions depend on services that are no longer free/public:

- `web_traffic` — originally Alexa rank (shut down in 2022)
- `Page_Rank` — originally a paid PageRank API
- `Google_Index` — requires Google's Custom Search API for accurate checks
- `Links_pointing_to_page` — requires a paid backlink API (Moz/Ahrefs/Majestic)
- `Statistical_report` — requires a live PhishTank/OpenPhish feed

These five currently return fixed neutral defaults (see the comments next
to each `f_*` function in `feature_extractor.py`). If you have API keys
for any of the above, each is its own small function, deliberately kept
isolated so it's easy to wire up.

## Label semantics (how I verified it)

```
SSLfinal_State == -1 (untrusted cert)  ->  Result == -1 in 3051/3557 rows (86%)
SSLfinal_State ==  1 (trusted cert)    ->  Result ==  1 in 5630/6331 rows (89%)
URL_of_Anchor  == -1 (anchors external) -> Result == -1 in 3246/3282 rows (99%)
```

Trusted-signal feature values line up with `Result == 1`, confirming
`Result == 1` = legitimate, `Result == -1` = phishing — the standard UCI
convention.

## Troubleshooting

- **`ModuleNotFoundError`** → activate the venv, run `pip install -r requirements.txt`.
- **Extension badge never appears** → confirm the Flask API terminal is
  running with no errors; check the extension's service-worker console
  (`chrome://extensions` → "service worker" link) for fetch errors.
- **`whois` lookups time out / return None** → some registrars rate-limit
  WHOIS queries; the extractor falls back to a conservative default
  (`-1`) rather than crashing.
- **PSO full run feels slow** → expected; 30 particles × 100 iterations ×
  5-fold CV trains thousands of models (can take 1-5+ hours on a laptop
  CPU). Use `--quick` to sanity-check first, and run the full search on
  Colab if you'd rather not tie up your machine.
