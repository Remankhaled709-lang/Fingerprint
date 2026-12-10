"""Train + evaluate all models on features.csv (week10/11 protocol), save models + metrics.json.
Besides the team's evaluate() it measures: full metric suite, bias/variance (train vs test, learning curve),
person-level performance, bootstrap confidence intervals, permutation test, calibration, thresholds."""
import json, joblib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import (roc_curve, confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, matthews_corrcoef, cohen_kappa_score, balanced_accuracy_score)
from evaluate import evaluate
from features import FEATURES
from ml import model_defs, fname, MODELS_DIR, FINAL

CAP, RNG = 200, np.random.default_rng(42)


def load_data():
    df = pd.read_csv(Path(__file__).resolve().parent / "features.csv").replace([np.inf, -np.inf], np.nan).dropna()
    return df.groupby("user_id").head(CAP).reset_index(drop=True)


def suite(y, p, thr=.5):
    """Full classification metric suite at one threshold."""
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    d = lambda a, b: float(a / b) if b else 0.0
    pr, rc = d(tp, tp + fp), d(tp, tp + fn)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "accuracy": d(tp + tn, len(y)), "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
            "precision": pr, "recall": rc, "specificity": d(tn, tn + fp), "f1": d(2 * pr * rc, pr + rc),
            "fpr": d(fp, fp + tn), "fnr": d(fn, fn + tp), "npv": d(tn, tn + fn),
            "mcc": float(matthews_corrcoef(y, yh)), "kappa": float(cohen_kappa_score(y, yh)),
            "auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, pc))}


def rnd(o, n=4):
    if isinstance(o, dict): return {k: rnd(v, n) for k, v in o.items()}
    if isinstance(o, list): return [rnd(v, n) for v in o]
    return round(o, n) if isinstance(o, float) else o


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_data()
    X, y, g = df[FEATURES], df["label"].astype(int).to_numpy(), df["user_id"].to_numpy()
    users = np.unique(g)
    ulab = df.groupby("user_id")["label"].first().astype(int)
    grid = np.linspace(0, 1, 51)
    prev_w, prev_u = float(y.mean()), float(ulab.mean())
    metrics = {"dataset": {
        "users": int(len(users)), "users_parkinson": int(ulab.sum()), "users_control": int((1 - ulab).sum()),
        "windows": int(len(df)), "features": len(FEATURES), "cap_per_user": CAP, "folds": 5,
        "prevalence_windows": prev_w, "prevalence_users": prev_u},
        "baseline": {"majority_accuracy_windows": max(prev_w, 1 - prev_w), "majority_accuracy_users": max(prev_u, 1 - prev_u),
                     "always_positive_f1_windows": 2 * prev_w / (1 + prev_w), "random_auc": 0.5},
        "feature_means": {"all": df[FEATURES].mean().round(4).to_dict(),
                          "parkinson": df[df.label == 1][FEATURES].mean().round(4).to_dict(),
                          "control": df[df.label == 0][FEATURES].mean().round(4).to_dict()},
        "models": {}}
    folds = list(GroupKFold(n_splits=5).split(X, y, g))
    for name, model in model_defs().items():
        print("Training", name, flush=True)
        per_fold, s = evaluate(model, X, y, g, n_splits=5)       # the team's shared evaluate()
        oof, tr_auc, te_auc, lc = np.zeros(len(y)), [], [], {0.3: ([], []), 0.6: ([], [])}
        for tr, te in folds:                                      # out-of-fold probs + train/test gap + learning curve
            m = clone(model).fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            tr_auc.append(roc_auc_score(y[tr], m.predict_proba(X.iloc[tr])[:, 1])); te_auc.append(roc_auc_score(y[te], oof[te]))
            tu = np.unique(g[tr])
            for fr in lc:
                keep = np.isin(g[tr], RNG.choice(tu, int(len(tu) * fr), replace=False)); idx = tr[keep]
                if len(np.unique(y[idx])) < 2: continue
                ms = clone(model).fit(X.iloc[idx], y[idx])
                lc[fr][0].append(roc_auc_score(y[idx], ms.predict_proba(X.iloc[idx])[:, 1]))
                lc[fr][1].append(roc_auc_score(y[te], ms.predict_proba(X.iloc[te])[:, 1]))
        final = clone(model).fit(X, y)
        joblib.dump(final, MODELS_DIR / fname(name))

        # ---- window level (every 200-keystroke window is one prediction)
        W = suite(y, oof)
        fpr, tpr, _ = roc_curve(y, oof)
        # ---- person level (what matters in practice: average a person's windows)
        up = pd.Series(oof).groupby(g).median().reindex(users)   # median of a person's windows
        uy = ulab.reindex(users).to_numpy()
        U = suite(uy, up.to_numpy())
        # ---- uncertainty: cluster bootstrap over users + permutation test
        idx_by = {u: np.where(g == u)[0] for u in users}
        bw, bu = [], []
        for _ in range(300):
            pick = RNG.choice(len(users), len(users)); ii = np.concatenate([idx_by[users[k]] for k in pick])
            if len(np.unique(y[ii])) == 2: bw.append(roc_auc_score(y[ii], oof[ii]))
            if len(np.unique(uy[pick])) == 2: bu.append(roc_auc_score(uy[pick], up.to_numpy()[pick]))
        perm = np.array([roc_auc_score(RNG.permutation(uy), up.to_numpy()) for _ in range(2000)])
        # ---- calibration, thresholds, score distributions
        bins = np.minimum((oof * 10).astype(int), 9)
        calib = [{"p": float(oof[bins == b].mean()), "obs": float(y[bins == b].mean()), "n": int((bins == b).sum())} for b in range(10) if (bins == b).sum() >= 20]
        th = [{"t": round(float(t), 2), **{k: v for k, v in suite(y, oof, t).items() if k in ("recall", "specificity", "precision", "f1", "balanced_accuracy")}} for t in np.arange(.1, .91, .05)]
        hist = {c: np.histogram(oof[y == c], bins=20, range=(0, 1))[0].tolist() for c in (0, 1)}
        best_t = max(th, key=lambda r: r["recall"] + r["specificity"])
        gap = float(np.mean(tr_auc) - np.mean(te_auc))
        perf = {"window": W, "user": U, "train_auc": float(np.mean(tr_auc)), "test_auc": float(np.mean(te_auc)), "gap": gap,
                "fold_std_auc": float(np.std(te_auc, ddof=1)),
                "learning_curve": [{"frac": fr, "train": float(np.mean(v[0])), "test": float(np.mean(v[1]))} for fr, v in lc.items()] +
                                  [{"frac": 1.0, "train": float(np.mean(tr_auc)), "test": float(np.mean(te_auc))}],
                "ci_window_auc": [float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))],
                "ci_user_auc": [float(np.percentile(bu, 2.5)), float(np.percentile(bu, 97.5))],
                "perm_p_user_auc": float((1 + (perm >= U["auc"]).sum()) / (1 + len(perm))),
                "calibration": calib, "thresholds": th, "best_threshold": best_t, "score_hist": hist}
        entry = {"summary": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in s.items()},
                 "per_fold": json.loads(per_fold.round(4).to_json(orient="records")),
                 "roc": {"fpr": grid.round(2).tolist(), "tpr": np.interp(grid, fpr, tpr).round(4).tolist()},
                 "confusion": {k: W[k] for k in ("tn", "fp", "fn", "tp")}, "perf": rnd(perf)}
        est = final.steps[-1][1]
        if hasattr(est, "feature_importances_"):
            entry["importance"] = dict(zip(FEATURES, np.round(est.feature_importances_, 4).tolist()))
        elif hasattr(est, "coef_"):
            entry["importance"] = dict(zip(FEATURES, np.round(np.abs(est.coef_[0]), 4).tolist()))
        if name == FINAL:   # minimum-typing rule: people with at least MIN_W windows
            MIN_W = 20
            nwin = pd.Series(g).value_counts().reindex(users).to_numpy()
            k = nwin >= MIN_W
            auc_k = float(roc_auc_score(uy[k], up.to_numpy()[k]))
            perm_k = np.array([roc_auc_score(RNG.permutation(uy[k]), up.to_numpy()[k]) for _ in range(2000)])
            metrics["final_min_windows"] = {"min_windows": MIN_W, "users": int(k.sum()), "users_parkinson": int(uy[k].sum()),
                                            "person_auc": auc_k, "perm_p": float((1 + (perm_k >= auc_k).sum()) / 2001)}
            print(f"  people with >= {MIN_W} windows: {int(k.sum())} | person AUC {auc_k:.3f} | perm p {metrics['final_min_windows']['perm_p']:.3f}", flush=True)
        metrics["models"][name] = entry
        print(f"  CV AUC (fold avg, as in report) {s['auc']:.3f} | window AUC {W['auc']:.3f} | person AUC {U['auc']:.3f} acc {U['accuracy']:.3f} | train-test gap {gap:.3f} | perm p {perf['perm_p_user_auc']:.3f}", flush=True)
    # ---- nested cross-validation for the final model: C is chosen using training people only
    if FINAL in model_defs():
        print("Nested CV for", FINAL, flush=True)
        outer, chosen = [], []
        for tr, te in folds:
            gs = GridSearchCV(clone(model_defs()[FINAL]), {"logisticregression__C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]},
                              cv=GroupKFold(n_splits=5), scoring="roc_auc")
            gs.fit(X.iloc[tr], y[tr], groups=g[tr])
            chosen.append(gs.best_params_["logisticregression__C"])
            outer.append(roc_auc_score(y[te], gs.predict_proba(X.iloc[te])[:, 1]))
        metrics["nested_cv"] = {"model": FINAL, "auc": float(np.mean(outer)), "auc_std": float(np.std(outer)), "chosen_C": chosen}
        print(f"  nested CV AUC {np.mean(outer):.3f} +- {np.std(outer):.3f} (C chosen per fold: {chosen})", flush=True)
    metrics["final_model"] = FINAL
    (MODELS_DIR / "metrics.json").write_text(json.dumps(rnd(metrics)))
    print("Done. Saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
