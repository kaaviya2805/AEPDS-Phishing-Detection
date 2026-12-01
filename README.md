# Adaptive Explainable Phishing Detection System (AEPDS)

## Overview

Adaptive Explainable Phishing Detection System (AEPDS) is a machine learning-based system designed to detect phishing websites using an ensemble learning approach and Explainable Artificial Intelligence (XAI).

The system uses a stacking ensemble consisting of XGBoost, Random Forest, Extra Trees and Logistic Regression. It classifies URLs as legitimate or phishing and provides interpretable explanations using LIME.

AEPDS also includes a Flask REST API and a Chrome browser extension for real-time phishing detection.

## What this repository covers

The repository supports three separate activities. They use different data and are described separately below.

| Activity | Data | Where it is described |
|---|---|---|
| **1. Model development**: training, tuning and validation on the UCI Phishing Websites dataset | UCI dataset (public, CC BY 4.0) | [Dataset](#dataset), [Model and Explainability](#model-and-explainability), [Installation](#installation) |
| **2. Live evaluation**: evaluation of the trained model on 2,086 records collected between 8 and 14 November 2026 | Live dataset on Zenodo (restricted files, available on request) | [Live evaluation](#live-evaluation) |
| **3. Reproducibility**: reproduction of the reported live-evaluation results from the released model, features and output files | Zenodo archive, extracted into `release/` | [Reproducibility and Data Availability](#reproducibility-and-data-availability), [REPRODUCIBILITY.md](REPRODUCIBILITY.md) |

The licences differ: the source code is MIT, while the data and artifacts on Zenodo are CC BY-NC 4.0, subject to the third-party permissions described under [Licences](#licences).

## Features

- Stacking ensemble for phishing website detection.
- XGBoost, Random Forest and Extra Trees base classifiers.
- Logistic Regression meta-classifier.
- Particle swarm optimisation (PSO) of the XGBoost hyper-parameters.
- Explainable predictions using LIME.
- SHAP-based feature analysis.
- Flask REST API.
- Chrome browser extension.
- Data preprocessing and duplicate removal.
- Validation-based decision threshold selection.
- Statistical model comparison (exact McNemar test, paired bootstrap, Holm correction).
- Live-deployment evaluation on a seven-day collection of phishing and legitimate URLs.

## Technologies Used

- Python
- Scikit-learn
- XGBoost
- Pandas and NumPy
- SHAP and LIME
- Flask
- Matplotlib
- HTML, CSS and JavaScript
- Chrome Extensions Manifest V3

## Project Structure

```text
AEPDS-Phishing-Detection/
│
├── api/
│   └── app.py
│
├── extension/
│   ├── background.js
│   ├── manifest.json
│   ├── popup.html
│   ├── popup.js
│   └── icons/
│
├── src/                       # Feature extraction, training, evaluation and analysis code
│   ├── config.py
│   ├── feature_extractor.py
│   ├── train_stacking_verified.py
│   └── ...
│
├── check_split_reproducibility.py
├── data/                      # Local datasets (not included)
├── models/                    # Local model artifacts (not included)
├── release/                   # Data, model and results archive from Zenodo (not stored in git)
│
├── REPRODUCIBILITY.md         # Step-by-step reproduction guide
├── requirements.txt
├── requirements-repro.txt     # Pinned versions used for the reproducibility package
├── README.md
├── CITATION.cff
└── LICENSE
```

## Machine Learning Workflow (activity 1: model development)

1. Load the phishing website dataset.
2. Clean the dataset and remove duplicate records.
3. Split the dataset into training and testing partitions.
4. Train the stacking ensemble.
5. Select the phishing classification threshold using validation data.
6. Evaluate the model on the held-out test set.
7. Generate local explanations using LIME.
8. Deploy the trained model through the Flask API.
9. Connect the API to the Chrome extension.

## Dataset

### UCI Phishing Websites dataset

The original UCI Phishing Websites dataset contains 11,055 records and 30 input features. Its original target column (`Result`) uses -1 for phishing websites and +1 for legitimate websites.

During preprocessing, the labels are converted to the following binary convention:

| Label | Class |
|---|---|
| 0 | Legitimate |
| 1 | Phishing |

The processed dataset is used for model training and evaluation. Exact duplicate records are removed during preprocessing.

The original dataset is not included in the current version of this repository (earlier commits from July to September 2026 contained a copy). Download it from the UCI Machine Learning Repository, save it as `data/phishing_data.csv` (the path set by `DATA_PATH` in `src/config.py`) and check its SHA-256:

```text
data/phishing_data.csv   800,203 bytes
SHA-256: a4b16abbd8610e4f53fd63e8eb3da793157a961111ed5e9d9d8afa21af866995
```

The dataset is distributed under the Creative Commons Attribution 4.0 (CC BY 4.0) licence. Please cite:

> Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X

### Live evaluation dataset

The seven-day live collection (8-14 November 2026) is described in [Live evaluation](#live-evaluation). It is not part of this repository: it is archived on Zenodo, DOI [10.5281/zenodo.24554156](https://doi.org/10.5281/zenodo.24554156), with restricted files that are available on request. It contains no URLs, hostnames, domains or Tranco rank values.

## Model and Explainability

AEPDS uses a stacking ensemble with:

- XGBoost
- Random Forest
- Extra Trees
- Logistic Regression as the meta-classifier

The XGBoost hyper-parameters were found by particle swarm optimisation (`src/pso.py`, `src/train.py`); the verified training script (`src/train_stacking_verified.py`) uses the resulting fixed values.

LIME is used to explain individual predictions by identifying feature conditions that influence the model's local predictions.

SHAP is used for feature-importance analysis.

The prediction threshold is selected using validation data rather than the held-out test set.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kaaviya2805/AEPDS-Phishing-Detection.git
cd AEPDS-Phishing-Detection
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

To reproduce the reported results with the exact package versions used (Python 3.13.14), use `requirements-repro.txt` instead.

### 4. Prepare the dataset

Download the UCI Phishing Websites dataset (see the Dataset section) and save it as `data/phishing_data.csv`, the path specified by `DATA_PATH` in `src/config.py`.

### 5. Train the model

Run:

```powershell
python -m src.train_stacking_verified
```

This generates the trained model and validation-selected threshold files required by the API.

### 6. Start the Flask API

Run:

```powershell
python -m api.app
```

The API runs locally at:

```text
http://127.0.0.1:5000
```

Check the API health endpoint:

```text
http://127.0.0.1:5000/health
```

## Chrome Extension Setup

1. Start the Flask API.
2. Open Google Chrome.
3. Navigate to `chrome://extensions/`.
4. Enable Developer mode.
5. Select **Load unpacked**.
6. Choose the project's `extension` folder.
7. Open a website and use the AEPDS extension to view its prediction.

The extension requires the local Flask API to be running.

## Evaluation

The project includes evaluation scripts and selected experimental artifacts covering:

- Classification performance.
- Precision, recall, F1-score and accuracy.
- False-positive rate.
- Threshold selection.
- Statistical model comparison.
- Live-deployment evaluation on the seven-day collection.
- Controlled localhost-based feature manipulation experiments.

Experimental results should be interpreted according to their documented limitations.

## Live evaluation

Activity 2 evaluates the trained model, which is fixed and not tuned on the live data, on pages collected live between 8 and 14 November 2026.

**Collection** (`src/collect_live_dataset.py`; it cannot be re-run, because it depended on live feeds)

- Each day, 150 phishing URLs were drawn at random (fixed seed) from the OpenPhish Community Feed and 148 legitimate websites were sampled from the Tranco list (37 from each of four rank bands: 1-1,000; 1,001-10,000; 10,001-100,000; 100,001-1,000,000). That gives 298 records per day and 2,086 in total (1,050 phishing, 1,036 legitimate).
- For every URL the 30 features were extracted live with `src/feature_extractor.py` (extractor version v2), together with diagnostics such as whether the page was alive, the HTTP status and redirects. Five features are constant placeholders, and lookup failures use documented fallback values.
- Day 7 (14 November) comes from a corrected re-collection after a bug in the probes of the first attempt (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).
- Labels come from the source (OpenPhish = phishing, Tranco = legitimate) and were not independently verified.

**Model and decision rule**

- The verified stacking ensemble (`models/stacking_model_verified.joblib`, trained on the UCI data only) with the validation-selected threshold 0.254. A record is predicted as phishing if its probability is >= 0.254.

**Evaluation** (`src/public_live_analysis.py`, `src/reproduce_live_results.py`)

- Recall (the share of phishing records detected) and false-positive rate (the share of legitimate records flagged), with 95% Wilson intervals, overall and by collection day, split, page alive, HTTP status class, scheme and redirects.
- Two bases are reported: all 2,086 records, and a unique-URL basis in which 58 repeated legitimate URLs are counted once (1,050 phishing, 978 legitimate).
- Daily samples are not independent (shared phishing campaigns and hosting domains). The release also marks a hostname-grouped train/test split (1,669 / 417 records), which the tables report separately.

**Reported results** (threshold 0.254): overall recall 0.635 (667 of 1,050 phishing records; 95% CI 0.606-0.664) on both bases; false-positive rate 0.023 on all records and 0.025 on unique URLs. Recall is 0.922 on phishing pages that were no longer alive and 0.398 on pages that were alive.

## Reproducibility and Data Availability

- **Code:** this repository, under the MIT licence.
- **Data, trained model and results archive:** Zenodo, DOI [10.5281/zenodo.24554156](https://doi.org/10.5281/zenodo.24554156). The files are restricted because of the licensing conditions of the underlying data sources (OpenPhish Community Feed, Tranco). They are available for non-commercial research on request: use the "Request access" button on the Zenodo record. Extract the archive into a folder named `release/` in the repository root.
- **Step-by-step instructions, expected outputs and file checksums:** [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- **Reproducible from this repository alone:** the UCI training and statistical comparison (`python -m src.train_stacking_verified`, `python -m src.rigorous_stat_comparison`) need only the public UCI file; see section 7 of REPRODUCIBILITY.md.

With the archive extracted into `release/` (PowerShell, repository root), one command loads the released model, recomputes the probabilities and predictions for all 2,086 records, recalculates recall and false-positive rate, and checks them against the archived tables:

```powershell
python -m src.reproduce_live_results --release release
```

It prints PASS or FAIL for each check. The individual steps (loading the model, reproducing predictions, calculating the metrics and verifying them) are explained in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

Not everything can be re-run publicly. The live collection depended on live OpenPhish and Tranco data at the time and cannot be repeated, and the scripts that build the release from the private URL archives need raw URLs and a private key that are not published. They are included for transparency; their outputs are in the archive.

## Limitations

- The API currently runs locally and requires a running Flask server.
- Some website features depend on external DNS, WHOIS and webpage information.
- Feature extraction may use fallback values when external lookups fail. Five features are constant placeholders in the live extractor.
- Live-evaluation labels come from OpenPhish and Tranco and were not independently verified. Daily live samples are not independent (shared phishing campaigns and hosting domains).
- Controlled localhost experiments do not establish real-world adversarial attack feasibility.
- The system is a research prototype and should not be treated as a guarantee that a website is safe.

## Future Improvements

- Cloud-based deployment.
- Improved real-time feature extraction.
- Expanded phishing datasets.
- Online model updates.
- Improved browser compatibility.
- Further adversarial robustness evaluation.

## Licences

| Material | Licence |
|---|---|
| Source code in this repository | MIT (see `LICENSE`) |
| Live evaluation dataset, trained model and result files on Zenodo | CC BY-NC 4.0, subject to the third-party data permissions and restrictions below |
| UCI Phishing Websites dataset | CC BY 4.0 (Mohammad & McCluskey, 2012); not redistributed here |

The MIT licence covers the source code only. It does not cover the dataset or the other artifacts on Zenodo.

The Zenodo archive contains no URLs, hostnames, domains or Tranco rank values: only features, labels and model outputs derived from them. The CC BY-NC 4.0 licence applies to the authors' compiled features, labels and model outputs and does not grant any rights in OpenPhish or Tranco material. OpenPhish confirmed in writing (20 November 2026) that the URL-free derived data may be published, and that CC BY-NC 4.0 is acceptable with OpenPhish and the Community Feed named as the source. Tranco is used only as a sampling source and is cited. See `REPRODUCIBILITY.md` for details.

## Acknowledgements and Data Sources

- UCI Phishing Websites dataset: Mohammad & McCluskey (2012), https://doi.org/10.24432/C51W2X.
- Phishing URLs for the live evaluation: OpenPhish Community Feed (https://openphish.com), accessed 8-14 November 2026.
- Legitimate websites were sampled from the Tranco list (https://tranco-list.eu): Le Pochat et al. (2019). Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation. NDSS 2019. https://arxiv.org/abs/1806.01156

## Authors

- Gobika G, Kaaviya M. B. and Harshith Nandikolla: Department of Computer Science and Engineering, Perunthalaivar Kamarajar Institute of Engineering and Technology, Karaikal, Puducherry, India
- Karthik N (corresponding author): Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, Puducherry, India
- Prabakaran N: School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, Tamil Nadu, India
