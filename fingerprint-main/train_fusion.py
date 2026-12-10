"""Train the screening model (the 14 typing features + alternating finger tapping) and write fusion_model.json,
including the full performance report shown on the Performance page.

Usage:  python train_fusion.py /path/to/neuroQWERTY/data      (the folder holding MIT-CS1PD and MIT-CS2PD)
Data:   neuroQWERTY MIT-CSXPD, PhysioNet (ODC-By): https://physionet.org/content/nqmitcsxpd/1.0.0/

Each person = the 14 typing features pooled over all their windows (features.person_features), plus their tapping score.
Model = clip to the training range + StandardScaler + logistic regression; C is chosen by cross-validation inside
the training people only.
Honest score = nested cross-validation (outer 5-fold x 10 repeats; C, the cut-off and the "not sure" zone are chosen
on the outer-training people only, so every number is measured on people the model never saw).
"""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score, log_loss,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import FEATURES, events_to_frame, person_features, window_features

LEFT, RIGHT = set("qwertasdfgzxcvb12345"), set("yuiophjklnm67890")
RIGHT_NAMES = {"[65105]", "colon", "exclamdown", "ntilde", "comma", "period", "minus", "semicolon",
               "apostrophe", "slash", "dead_acute", "acute", "ccedilla", "dead_diaeresis"}
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
KEEP = 0.7          # answer the 70% of people farthest from the cut-off; the middle 30% get "not sure"
REPEATS = 10        # outer repeats of the nested cross-validation
PERMUTATIONS = 100  # label-shuffled re-runs of the whole pipeline (permutation test)
INPUTS = {"typing": ("14 typing features alone", FEATURES),
          "tapping": ("Tapping test alone", ["tapping"]),
          "both": ("14 typing features + tapping (the app's result)", FEATURES + ["tapping"])}


def hand(k):
    k = str(k).strip().strip('"')
    if k == "space":
        return "S"
    if len(k) == 1:
        return "L" if k.lower() in LEFT else "R" if k.lower() in RIGHT else None
    return "R" if k in RIGHT_NAMES else None


def people(root):
    rows = []
    for cs in ["MIT-CS1PD", "MIT-CS2PD"]:
        gt = pd.read_csv(root / cs / f"GT_DataPD_{cs}.csv")
        for _, r in gt.iterrows():
            ev = []
            for sess, fn in enumerate(r[c] for c in gt.columns if c.startswith("file_") and isinstance(r[c], str)):
                d = pd.read_csv(root / cs / f"data_{cs}" / fn, header=None, names=["key", "hold", "rel", "press"])
                ev += [{"h": hand(k), "d": p * 1000 + sess * 1e7, "u": u * 1000 + sess * 1e7}
                       for k, p, u in zip(d.key, d.press, d.rel) if hand(k)]
            rows.append((f"{cs[6]}_{r['pID']}", int(bool(r["gt"])), r["afTap"], window_features(events_to_frame(ev))))
    return rows


def youden(p, y):
    return max(np.unique(p), key=lambda t: ((p >= t) & (y == 1)).sum() / (y == 1).sum() + ((p < t) & (y == 0)).sum() / (y == 0).sum())


def band(p, y, keep=KEEP):
    """Best cut-off (Youden) and the "not sure" zone: the middle (1 - keep) of people around it."""
    t = youden(p, y); w = np.quantile(np.abs(p - t), 1 - keep); return t, (t - w, t + w)


class ClipToRange(BaseEstimator, TransformerMixin):
    """Clip each input to the range seen in the training people, so an unusual keyboard cannot push the model
    far outside the data it was fitted on (it changes nothing for values inside that range)."""
    def fit(self, X, y=None):
        self.low_, self.high_ = np.min(X, axis=0), np.max(X, axis=0); return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def pipe(C=1.0):
    return make_pipeline(ClipToRange(), StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def choose(X, y, seed):
    """Pick C by repeated 5-fold CV on these people only; return the fitted model, C, cut-off and "not sure" zone."""
    gs = GridSearchCV(pipe(), {"logisticregression__C": C_GRID}, scoring="roc_auc",
                      cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)).fit(X, y)
    C = gs.best_params_["logisticregression__C"]
    oof = cross_val_predict(pipe(C), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    t, zone = band(oof, y)   # from out-of-fold probabilities, not over-confident training ones
    return gs.best_estimator_, C, t, zone


def metrics(y, p, t):
    """Every metric on the Performance page; t = the cut-off for each person (chosen on training people)."""
    yhat = (p >= t).astype(int)
    tp, fp = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 1) & (y == 0)).sum())
    tn, fn = int(((yhat == 0) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    prec, npv = (tp / (tp + fp) if tp + fp else 0.0), (tn / (tn + fn) if tn + fn else 0.0)
    m = {"accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2, "precision": prec, "recall": sens,
         "specificity": spec, "npv": npv, "f1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0,
         "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "mcc": matthews_corrcoef(y, yhat),
         "kappa": cohen_kappa_score(y, yhat), "brier": brier_score_loss(y, p),
         "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "fpr": 1 - spec, "fnr": 1 - sens}
    return {**{k: round(float(v), 4) for k, v in m.items()}, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def run_repeat(X, y, s, frac=1.0):
    """One outer 5-fold run. frac < 1 trains on that share of each training fold (learning curve)."""
    p, t, lo, hi = (np.zeros(len(y)) for _ in range(4))
    folds, train_auc = [], []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)):
        if frac < 1:   # keep this share of each class of the training people
            rng = np.random.default_rng(s * 10 + k)
            a = np.sort(np.concatenate([rng.permutation(a[y[a] == c])[:max(5, round(frac * (y[a] == c).sum()))] for c in (0, 1)]))
        m, C, cut, (l, h) = choose(X[a], y[a], 100 + s)
        p[b], t[b], lo[b], hi[b] = m.predict_proba(X[b])[:, 1], cut, l, h
        train_auc.append(roc_auc_score(y[a], m.predict_proba(X[a])[:, 1]))
        folds.append({"fold": k + 1, "C": C, "test": b})
    return {"p": p, "t": t, "lo": lo, "hi": hi, "train_auc": float(np.mean(train_auc)), "folds": folds,
            "auc": float(roc_auc_score(y, p))}


def zone_stats(runs, y):
    d = np.concatenate([np.where(r["p"] >= r["hi"], 1, np.where(r["p"] < r["lo"], 0, -1)) for r in runs])
    yy = np.tile(y, len(runs)); k = d >= 0
    return {"answered": round(float(k.mean()), 3),
            "false_positive_rate": round(float(((d == 1) & (yy == 0)).sum() / (yy[k] == 0).sum()), 3),
            "false_negative_rate": round(float(((d == 0) & (yy == 1)).sum() / (yy[k] == 1).sum()), 3),
            "accuracy_when_answered": round(float((d[k] == yy[k]).mean()), 3)}


def roc_points(y, p):
    f, t, _ = roc_curve(y, p); return {"fpr": [round(float(v), 4) for v in f], "tpr": [round(float(v), 4) for v in t]}


def evaluate(X, y, label):
    runs = [run_repeat(X, y, s) for s in range(REPEATS)]
    aucs = np.array([r["auc"] for r in runs])
    typical = runs[int(np.argmin(np.abs(aucs - aucs.mean())))]   # the repeat closest to the average, for pictures
    per_repeat = [metrics(y, r["p"], r["t"]) for r in runs]
    mean = {k: round(float(np.mean([m[k] for m in per_repeat])), 4) for k in per_repeat[0] if k not in ("tp", "fp", "tn", "fn")}
    out = {"label": label, "auc": round(float(aucs.mean()), 3), "auc_std": round(float(aucs.std()), 3), "mean": mean,
           "train_auc": round(float(np.mean([r["train_auc"] for r in runs])), 3), "zone": zone_stats(runs, y),
           "C_chosen_most_often": float(pd.Series([f["C"] for r in runs for f in r["folds"]]).mode()[0]),
           "roc": roc_points(y, typical["p"]), "typical_auc": round(typical["auc"], 3)}
    out["gap"] = round(out["train_auc"] - out["auc"], 3)
    z = out["zone"]
    print(f"{label:<48} nested-CV AUC {out['auc']:.3f} ± {out['auc_std']:.3f} | train {out['train_auc']:.3f} | "
          f"answered {z['answered']:.0%} FP {z['false_positive_rate']:.0%} FN {z['false_negative_rate']:.0%} acc {z['accuracy_when_answered']:.0%}")
    return out, runs, typical


def shuffled_auc(X, y, seed):
    yp = np.random.default_rng(seed).permutation(y); return run_repeat(X, yp, 1000 + seed)["auc"]


def main(root):
    rows = [(pid, y, af, W) for pid, y, af, W in people(Path(root)) if len(W) and pd.notna(af)]
    P = pd.DataFrame([dict(pid=pid, y=y, tapping=af, windows=len(W), **person_features(W[FEATURES].to_numpy())) for pid, y, af, W in rows])
    y = P.y.to_numpy(); prev = float(y.mean())
    print(f"{len(P)} people ({int(y.sum())} Parkinson's), median {int(P.windows.median())} windows each")

    inputs, runs_both, typical = {}, None, None
    for key, (label, cols) in INPUTS.items():
        inputs[key], runs, typ = evaluate(P[cols].to_numpy(), y, label)
        if key == "both":
            runs_both, typical = runs, typ
    X = P[INPUTS["both"][1]].to_numpy(); B = inputs["both"]

    # learning curve: share of the training people used (5 repeats)
    lc = []
    for frac in [0.3, 0.45, 0.6, 0.8, 1.0]:
        rr = runs_both[:5] if frac == 1.0 else [run_repeat(X, y, s, frac) for s in range(5)]
        lc.append({"frac": frac, "train": round(float(np.mean([r["train_auc"] for r in rr])), 3),
                   "test": round(float(np.mean([r["auc"] for r in rr])), 3)})
        print(f"learning curve {frac:.0%} of training people: train {lc[-1]['train']:.3f} test {lc[-1]['test']:.3f}")

    # permutation test: the whole pipeline re-run on label-shuffled copies
    perm = np.array(Parallel(n_jobs=-1)(delayed(shuffled_auc)(X, y, i) for i in range(PERMUTATIONS)))
    perm_p = (1 + (perm >= B["auc"]).sum()) / (1 + PERMUTATIONS)
    print(f"permutation test: shuffled labels mean AUC {perm.mean():.3f} (max {perm.max():.3f}), p = {perm_p:.4f}")

    # pictures from the typical repeat: confusion matrix, metrics, bootstrap CI, thresholds, calibration, histograms
    p, t = typical["p"], typical["t"]
    user = metrics(y, p, t)
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            boot.append(roc_auc_score(y[i], p[i]))
    ths = []
    for c in np.round(np.arange(0.1, 0.91, 0.05), 2):
        m = metrics(y, p, c); ths.append({"t": float(c), **{k: m[k] for k in ("recall", "specificity", "precision", "f1")}})
    best = max(ths, key=lambda r: r["recall"] + r["specificity"])
    edges = np.linspace(0, 1, 6); cal = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if k.any():
            cal.append({"p": round(float(p[k].mean()), 3), "obs": round(float(y[k].mean()), 3), "n": int(k.sum())})
    hist = {str(c): np.histogram(p[y == c], bins=20, range=(0, 1))[0].tolist() for c in (0, 1)}
    per_fold = []
    for f in typical["folds"]:
        b = f["test"]; m = metrics(y[b], p[b], t[b])
        per_fold.append({"fold": f["fold"], "auc": m["auc"], "sensitivity": m["recall"], "specificity": m["specificity"],
                         "f1": m["f1"], "n_test_users": int(len(b)), "C": f["C"]})

    # the model the app uses: fitted on all the people
    model, C, cut, (lo, hi) = choose(X, y, 0)
    clip, sc, lr = model.named_steps["cliptorange"], model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    weights = dict(zip(INPUTS["both"][1], [round(float(v), 3) for v in lr.coef_[0]]))
    cv = {"people": int(len(y)), "parkinsons": int(y.sum()), "auc": B["auc"], "auc_std": B["auc_std"], "repeats": REPEATS,
          **B["zone"], "C_chosen_most_often": B["C_chosen_most_often"]}
    report = {
        "dataset": {"name": "neuroQWERTY MIT-CSXPD (PhysioNet), people with typing data and a tapping score",
                    "users": int(len(y)), "users_parkinson": int(y.sum()), "users_control": int(len(y) - y.sum()),
                    "windows": int(P.windows.sum()), "median_windows_per_person": int(P.windows.median()),
                    "features": len(INPUTS["both"][1]), "prevalence_users": round(prev, 4), "prevalence_windows": round(prev, 4)},
        "baseline": {"majority_accuracy_users": round(max(prev, 1 - prev), 4), "majority_accuracy_windows": round(max(prev, 1 - prev), 4),
                     "always_positive_f1_windows": round(2 * prev / (1 + prev), 4)},
        "group_medians": {name: P[P.y == c][INPUTS["both"][1]].median().round(4).to_dict() for name, c in (("control", 0), ("parkinson", 1))},
        "inputs": inputs,
        "perf": {"user": user, "window": user,
                 "ci_user_auc": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                 "train_auc": B["train_auc"], "test_auc": B["auc"], "gap": B["gap"],
                 "fold_std_auc": round(float(np.std([f["auc"] for f in per_fold])), 3), "learning_curve": lc,
                 "perm_p_user_auc": round(float(perm_p), 4), "n_permutations": PERMUTATIONS,
                 "perm_mean_auc": round(float(perm.mean()), 3), "perm_max_auc": round(float(perm.max()), 3),
                 "thresholds": ths, "best_threshold": best, "calibration": cal, "score_hist": hist,
                 "typical_repeat_auc": round(typical["auc"], 3)},
        "per_fold": per_fold, "weights": weights, "importance": {k: abs(v) for k, v in weights.items()}}
    report["perf"]["ci_window_auc"] = report["perf"]["ci_user_auc"]
    out = {"version": 2, "features": INPUTS["both"][1], "typing_features": FEATURES,
           "clip_low": clip.low_.tolist(), "clip_high": clip.high_.tolist(),
           "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
           "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "C": C, "cutoff": float(cut),
           "unsure_low": float(lo), "unsure_high": float(hi), "keep": KEEP, "cv": cv,
           "cv_compare": {"typing_features_alone": inputs["typing"]["auc"], "tapping_alone": inputs["tapping"]["auc"]},
           "trained_on": "neuroQWERTY MIT-CSXPD clinic patients with typing data and an alternating-finger-tapping score",
           "tapping_protocol": "alternately press two keys with one index finger, 60 s per hand; score = mean presses of both hands",
           "typing_input": "the 14 window features pooled over all the person's 200-keystroke windows (features.person_features)",
           "report": report}
    Path(__file__).resolve().parent.joinpath("fusion_model.json").write_text(json.dumps(out, indent=1))
    print(f"saved fusion_model.json (C = {C}, cut-off {cut:.3f}, not-sure zone {lo:.3f} to {hi:.3f}); "
          f"typical repeat AUC {typical['auc']:.3f}, bootstrap 95% CI {report['perf']['ci_user_auc']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "neuroqwerty")
