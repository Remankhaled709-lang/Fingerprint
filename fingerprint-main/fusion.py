"""Screening result = the 14 typing features + a 60-second-per-hand alternating finger-tapping test, with a "not sure" zone.

The model (logistic regression on 15 numbers: the 14 typing features pooled over all the person's windows by
features.person_features, plus the tapping score) was fitted on the 76 neuroQWERTY clinic patients who have both
typing data and an alternating-finger-tapping score; train_fusion.py rebuilds it. Nested cross-validation there
(5-fold x 10, C and the "not sure" zone chosen on training people only): AUC 0.97; it gives an answer for about 71%
of people, and for those false positives were 3% and false negatives 4% (96% accuracy). The rest get "not sure".

It is EXPERIMENTAL for this app: our keyboard keys are closer together than the clinic's buttons (~25 cm)
and home typing differs from clinic typing, so the thresholds have not been validated on app users.
"""
import json
import math
from pathlib import Path

MODEL = json.loads((Path(__file__).resolve().parent / "fusion_model.json").read_text())
TAP_SECONDS = 60          # per hand, as in the clinic test (inferred from the published counts)
MAX_PRESSES = 600         # 10 per second for a minute is already beyond human speed


def alternating_presses(events, seconds=TAP_SECONDS):
    """Count presses that alternate between the two keys within the test time.

    events: [{"k": "q" | "p", "t": milliseconds since the hand's start}]; repeats of the same key do not count.
    """
    count, last = 0, None
    for e in events or []:
        try:
            k, t = str(e["k"]).lower(), float(e["t"])
        except (KeyError, TypeError, ValueError):
            continue
        if k not in ("q", "p") or not 0 <= t <= seconds * 1000 + 500:
            continue
        if k != last:
            count += 1
            last = k
    return min(count, MAX_PRESSES)


def combined(typing_features, tapping_presses):
    """Return the probability and a verdict ("low", "unsure" or "high").

    typing_features: {feature name: value} for the 14 typing features, pooled over the person's windows
                     (features.person_features).
    """
    x = [float(typing_features[f]) for f in MODEL["typing_features"]] + [float(tapping_presses)]
    x = [min(max(v, lo), hi) for v, lo, hi in zip(x, MODEL["clip_low"], MODEL["clip_high"])]  # stay inside the training range
    z = MODEL["intercept"] + sum(c * (v - m) / s for c, v, m, s in
                                 zip(MODEL["coef"], x, MODEL["scaler_mean"], MODEL["scaler_scale"]))
    z = max(min(z, 50.0), -50.0)
    p = 1 / (1 + math.exp(-z))
    verdict = "high" if p >= MODEL["unsure_high"] else "low" if p < MODEL["unsure_low"] else "unsure"
    return {"probability": p, "verdict": verdict}
