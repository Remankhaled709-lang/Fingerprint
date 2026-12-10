"""evaluate(): GroupKFold by user_id -> AUC, sensitivity, specificity, F1."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score


def _scores(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan,
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,   # recall of Parkinson (1)
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,   # recall of Control (0)
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def evaluate(model, X, y, groups, n_splits=5, threshold=0.5):
    """
    Cross-validate `model` with GroupKFold so every user_id is entirely in train OR test.

    Returns (per_fold_df, summary_dict):
      per_fold_df : one row per fold (+ n_test_users, n_test_rows)
      summary_dict: mean/std over folds ("auc", "auc_std", ...) and "pooled_*" metrics
                    computed on all out-of-fold predictions together.
    """
    X, y, groups = pd.DataFrame(X), np.asarray(y).astype(int), np.asarray(groups)
    n_users = len(np.unique(groups))
    if n_splits > n_users:
        raise ValueError(f"n_splits={n_splits} > number of users ({n_users})")

    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups), 1):
        assert not set(groups[tr]) & set(groups[te]), "user leakage between train and test!"
        m = clone(model).fit(X.iloc[tr], y[tr])
        prob = m.predict_proba(X.iloc[te])[:, 1]
        oof[te] = prob
        rows.append({"fold": k, **_scores(y[te], prob, threshold),
                     "n_test_users": len(np.unique(groups[te])), "n_test_rows": len(te)})

    per_fold = pd.DataFrame(rows)
    summary = {}
    for m_ in ["auc", "sensitivity", "specificity", "f1"]:
        summary[m_] = per_fold[m_].mean()          # NaN folds (single-class test set) are skipped
        summary[m_ + "_std"] = per_fold[m_].std()
    for m_, v in _scores(y, oof, threshold).items():
        summary["pooled_" + m_] = v
    return per_fold, summary
