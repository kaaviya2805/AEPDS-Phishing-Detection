# AMMDS - Adaptive Multi-Modal Detection System for Phishing Websites

## 📌 Overview
AMMDS is a machine learning system that detects phishing websites using
a combination of PSO (Particle Swarm Optimization)-tuned XGBoost and
stacking ensemble models. Built as part of my final-year internship project.

## 🎯 Objective
To accurately classify websites as phishing or legitimate using
lightweight, explainable URL and page-based features — deployable
as a real-time browser extension.

## 🧠 Key Features
- Dataset: UCI Phishing Websites Dataset (30 features)
- Model: PSO-optimized XGBoost + 4-model stacking ensemble
- Best F1 Score: ~95.6%
- Flask REST API for real-time predictions
- Chrome Extension (Manifest V3) for live phishing detection while browsing

## 🛠️ Tech Stack
- Python, scikit-learn, XGBoost
- Flask (API)
- JavaScript (Chrome Extension)
- Google Colab (model training/experimentation)

## 📂 Project Structure
├── preprocessing/        # Data cleaning & feature engineering
├── models/                # Training scripts (PSO, stacking, XGBoost)
├── flask_api/             # REST API for serving predictions
├── chrome_extension/      # Browser extension (MV3)
└── notebooks/             # Colab notebooks for experiments

## 🚀 How It Works
1. URL/page features are extracted (30 features from UCI dataset schema)
2. Features are passed through the trained stacking ensemble
3. Model returns a phishing/legitimate prediction with confidence score
4. Chrome extension displays a real-time warning if phishing is detected

## 📊 Results
- Achieved a best honest F1 score of ~95.6% via 4-model stacking ensemble
- Evaluated multiple approaches (single models, PSO-tuned XGBoost, stacking)

## 👩‍💻 Author
Kaaviya — Final Year B.Tech CSE Student
