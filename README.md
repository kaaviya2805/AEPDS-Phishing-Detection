# Adaptive Explainable Phishing Detection System (AEPDS)

## Overview

Adaptive Explainable Phishing Detection System (AEPDS) is a machine learning-based solution for detecting phishing websites using an ensemble learning approach combined with explainable AI techniques. The system classifies websites as phishing or legitimate and provides interpretable explanations for each prediction using SHAP and LIME.

The project also includes a Flask REST API and a Chrome browser extension for real-time phishing detection.

---

## Features

- Ensemble machine learning model for phishing website detection
- Explainable AI using SHAP and LIME
- Flask REST API for prediction
- Chrome browser extension for real-time analysis
- Data preprocessing and feature engineering
- Hyperparameter optimization
- Threshold tuning for improved classification performance
- Statistical evaluation and model comparison

---

## Technologies Used

- Python
- Scikit-learn
- XGBoost
- Random Forest
- ExtraTrees
- Logistic Regression
- SHAP
- LIME
- Flask
- Pandas
- NumPy
- Matplotlib

---

## Project Structure

```
AEPDS-Phishing-Detection/
│
├── data/
├── models/
├── src/
├── extension/
├── app.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Workflow

1. Load and preprocess the phishing dataset
2. Train ensemble machine learning models
3. Optimize model parameters
4. Generate explainability using SHAP and LIME
5. Deploy the model through a Flask API
6. Perform real-time website detection using the Chrome extension

---

## Explainable AI

The prediction results are interpreted using:

- SHAP (SHapley Additive exPlanations)
- LIME (Local Interpretable Model-Agnostic Explanations)

These techniques improve transparency by explaining the contribution of each feature to the model's predictions.

---

## Browser Extension

The Chrome extension communicates with the Flask API to classify websites in real time and display phishing detection results to users.

---

## Installation

Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/AEPDS-Phishing-Detection.git
```

Move into the project directory

```bash
cd AEPDS-Phishing-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Flask application

```bash
python app.py
```

---

## Future Improvements

- Deep learning-based phishing detection
- Online model updates
- Cloud deployment
- Mobile application support
- Expanded browser compatibility

---

## Author

Kaaviya M B<br>
Gobika G<br>
Nandikolla Harshith
