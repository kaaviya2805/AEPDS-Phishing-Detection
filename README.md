# Adaptive Explainable Phishing Detection System (AEPDS)

## Overview

Adaptive Explainable Phishing Detection System (AEPDS) is a machine learning-based system designed to detect phishing websites using an ensemble learning approach and Explainable Artificial Intelligence (XAI).

The system uses a stacking ensemble consisting of XGBoost, Random Forest, Extra Trees and Logistic Regression. It classifies URLs as legitimate or phishing and provides interpretable explanations using LIME.

AEPDS also includes a Flask REST API and a Chrome browser extension for real-time phishing detection.

## Features

- Stacking ensemble for phishing website detection.
- XGBoost, Random Forest and Extra Trees base classifiers.
- Logistic Regression meta-classifier.
- Explainable predictions using LIME.
- SHAP-based feature analysis.
- Flask REST API.
- Chrome browser extension.
- Data preprocessing and duplicate removal.
- Validation-based decision threshold selection.
- Statistical model comparison.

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
├── src/
|   |__config.py
│   ├── feature_extractor.py
│   ├── train_stacking_verified.py
│   └── ...
│
├── data/                  # Local dataset (not included)
├── models/                # Local model artifacts (not included)
├── public_release_draft/  # Selected evaluation artifacts
│
|
├── requirements.txt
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

The original UCI Phishing Websites dataset contains 11,055 records and 30 input features. Its original target column (`Result`) uses -1 for phishing websites and +1 for legitimate websites.

During preprocessing, the labels are converted to the following binary convention:

| Label | Class |
|---|---|
| 0 | Legitimate |
| 1 | Phishing |

The processed dataset is used for model training and evaluation. Exact duplicate records are removed during preprocessing.

The original dataset and other private data files are not included in this public repository. Download the dataset separately and place it at the location specified by `DATA_PATH` in `src/config.py`.

## Model and Explainability

AEPDS uses a stacking ensemble with:

- XGBoost
- Random Forest
- Extra Trees
- Logistic Regression as the meta-classifier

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

### 4. Prepare the dataset

Download the UCI Phishing Websites dataset.

Place the dataset at the path specified by `DATA_PATH` in `src/config.py`.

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
- Controlled localhost-based feature manipulation experiments.

Experimental results should be interpreted according to their documented limitations.

## Limitations

- The API currently runs locally and requires a running Flask server.
- Some website features depend on external DNS, WHOIS and webpage information.
- Feature extraction may use fallback values when external lookups fail.
- Controlled localhost experiments do not establish real-world adversarial attack feasibility.
- The system is a research prototype and should not be treated as a guarantee that a website is safe.

## Future Improvements

- Cloud-based deployment.
- Improved real-time feature extraction.
- Expanded phishing datasets.
- Online model updates.
- Improved browser compatibility.
- Further adversarial robustness evaluation.


## Author

Kaaviya M. B. 
Gobika G  
Nandikolla Harshith
