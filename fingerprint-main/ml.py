"""Model definitions (same pipelines as week10/week11) + loading/prediction."""
import joblib
import numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from features import FEATURES

MODELS_DIR = Path(__file__).resolve().parent / "models"
# Final model (week 11): strong regularisation removed overfitting -> train AUC ~= test AUC.
FINAL = "Final model (LR, C=0.0001)"


def prep():
    return [SimpleImputer(strategy="median"), StandardScaler()]


def model_defs():
    defs = {
        FINAL: make_pipeline(*prep(), LogisticRegression(C=0.0001, max_iter=2000, class_weight="balanced")),
        "Logistic Regression (C=1)": make_pipeline(*prep(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM (RBF)": make_pipeline(*prep(), CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced"), method="sigmoid", cv=3, ensemble=False)),
        "k-NN (k=15)": make_pipeline(*prep(), KNeighborsClassifier(n_neighbors=15)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
    }
    try:
        from xgboost import XGBClassifier
        defs["XGBoost"] = make_pipeline(SimpleImputer(strategy="median"), XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42))
    except Exception:  # not installed, or its OpenMP library is missing: the other models still work
        print("!! xgboost is not available -> XGBoost skipped (pip install xgboost)")
    return defs


def fname(name):
    return "".join(c if c.isalnum() else "_" for c in name) + ".joblib"


def load_models():
    out = {}
    for name in model_defs():
        m = joblib.load(MODELS_DIR / fname(name))
        # serve with a single process: some hosts (e.g. PythonAnywhere web apps) kill workers that start
        # extra processes/threads, which shows up as "502 Bad Gateway". Scoring a few windows is fast anyway.
        for step in getattr(m, "steps", [("", m)]):
            if hasattr(step[1], "n_jobs"):
                step[1].n_jobs = 1
        out[name] = m
    return out


def predict_all(models, feat_df):
    """feat_df: one row per window. Returns {model: median P(Parkinson) over windows} (median is robust to odd windows)."""
    X = feat_df[FEATURES]
    return {n: float(np.median(m.predict_proba(X)[:, 1])) for n, m in models.items()}
