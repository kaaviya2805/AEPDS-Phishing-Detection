# Adaptive Explainable Phishing Detection System (AEPDS)

## Overview

Adaptive Explainable Phishing Detection System (AEPDS) is a machine learning-based system designed to detect phishing websites using an ensemble learning approach and Explainable Artificial Intelligence (XAI).

The system uses a stacking ensemble consisting of XGBoost, Random Forest, Extra Trees and Logistic Regression. It classifies URLs as legitimate or phishing and provides interpretable explanations using LIME.

AEPDS also includes a Flask REST API and a Chrome browser extension for real-time phishing detection.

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
└── LICENSE
```

## Machine Learning Workflow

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

A separate seven-day live collection (8-14 November 2026) was used for evaluation: 2,086 records (1,050 phishing URLs from the OpenPhish Community Feed and 1,036 legitimate websites sampled from the Tranco list), with 30 extracted features, extraction diagnostics, and the verified model's probabilities and predictions. Labels are source-derived and were not independently verified. Raw URLs, hostnames, domains and the exact Tranco rank are not published, and the live dataset is not part of this repository. It is kept privately by the authors until the licence verification for the third-party sources is complete, and is intended for release under CC BY-NC 4.0. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for details.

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

## Reproducibility and Data Availability

- **Code:** this repository, under the MIT licence.
- **Data, trained model and results archive:** kept privately by the authors while the licences of the third-party data sources (OpenPhish Community Feed, Tranco) are verified. Editors and reviewers can request access from the corresponding author; a public Zenodo record with a DOI is planned and will be linked here. Extract the archive into a folder named `release/` in the repository root.
- **Step-by-step instructions, expected outputs and file checksums:** [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- **Reproducible from this repository alone:** the UCI training and statistical comparison (`python -m src.train_stacking_verified`, `python -m src.rigorous_stat_comparison`) need only the public UCI file; see section 4.5 of REPRODUCIBILITY.md.

Quick check once you have the data archive (PowerShell, repository root; the archive is not public yet, see above):

```powershell
# 1. predictions follow from the released features and model
python -c "import joblib,pandas as pd,numpy as np; from src import config; m=joblib.load('release/models/stacking_model_verified.joblib'); d=pd.read_csv('release/data/live_dataset.csv'); p=m.predict_proba(d[config.ALL_FEATURES])[:,1]; print('max abs diff:', float(np.abs(p-d.aepds_prob_phishing).max())); print('mismatches at 0.254:', int(((p>=0.254).astype(int)!=d.aepds_pred).sum()))"

# 2. live evaluation tables from the public dataset
python src\public_live_analysis.py --csv release\data\live_dataset.csv --out results_check
```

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

## License

The source code is released under the MIT License (see `LICENSE`). The UCI Phishing Websites dataset is licensed separately under CC BY 4.0 (see above). The live evaluation dataset is not covered by the MIT licence: it is intended for release under CC BY-NC 4.0 once the licence verification for its third-party sources is complete (see `REPRODUCIBILITY.md`).

## Acknowledgements and Data Sources

- UCI Phishing Websites dataset: Mohammad & McCluskey (2012), https://doi.org/10.24432/C51W2X.
- Phishing URLs for the live evaluation: OpenPhish Community Feed (https://openphish.com), accessed 8-14 November 2026.
- Legitimate websites were sampled from the Tranco list (https://tranco-list.eu): Le Pochat et al. (2019). Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation. NDSS 2019. https://arxiv.org/abs/1806.01156

## Authors

- Gobika G, Kaaviya M. B. and Harshith Nandikolla: Department of Computer Science and Engineering, Perunthalaivar Kamarajar Institute of Engineering and Technology, Karaikal, Puducherry, India
- Karthik N (corresponding author): Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, Puducherry, India
- Prabakaran N: School of Computer Science and Engineering, Vellore Institute of Technology, Vellore, Tamil Nadu, India
