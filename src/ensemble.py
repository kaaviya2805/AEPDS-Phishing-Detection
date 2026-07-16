# src/ensemble.py
import numpy as np

class BlendedEnsemble:
    def __init__(self, xgb, rf):
        self.xgb = xgb
        self.rf = rf
        self.classes_ = xgb.classes_
        
    def predict_proba(self, X):
        # 60% weight to optimized XGBoost, 40% to Random Forest
        return (self.xgb.predict_proba(X) * 0.6) + (self.rf.predict_proba(X) * 0.4)
        
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)