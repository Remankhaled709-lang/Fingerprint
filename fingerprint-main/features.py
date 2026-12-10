"""Feature extraction: identical definitions to week9 (windows of 200 keystrokes)."""
import numpy as np, pandas as pd

WINDOW = 200
FEATURES = ["hold_mean", "hold_std", "hold_mean_L", "hold_mean_R", "hold_std_L", "hold_std_R",
            "space_hold", "asym_mean", "asym_std", "flight_LL", "flight_LR", "flight_RL",
            "flight_RR", "jitter"]
COLS = ["Hand", "HoldTime", "Direction", "FlightTime"]


def events_to_frame(events):
    """events: [{h:'L'|'R'|'S', d:press_ms, u:release_ms}] -> Tappy-style frame."""
    rows = []
    for e in events or []:
        try:
            h, d, u = str(e["h"]), float(e["d"]), float(e["u"])
        except (KeyError, TypeError, ValueError):
            continue
        if h in ("L", "R", "S") and 0 < u - d < 2000:
            rows.append((h, d, u))
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows, columns=["Hand", "d", "u"]).sort_values("d").reset_index(drop=True)
    df["HoldTime"] = df["u"] - df["d"]
    df["Direction"] = df["Hand"].shift(1) + df["Hand"]
    fl = df["d"] - df["u"].shift(1)
    df["FlightTime"] = fl.where((fl > 0) & (fl < 4000))
    return df[COLS]


def window_features(df):
    rows = []
    for w in range(len(df) // WINDOW):
        win = df.iloc[w * WINDOW:(w + 1) * WINDOW]
        left = win.loc[win["Hand"] == "L", "HoldTime"]
        right = win.loc[win["Hand"] == "R", "HoldTime"]
        space = win.loc[win["Hand"] == "S", "HoldTime"]
        if len(left) < 20 or len(right) < 20:
            continue
        lr = pd.concat([left, right])
        f = {"hold_mean": lr.mean(), "hold_std": lr.std(),
             "hold_mean_L": left.mean(), "hold_mean_R": right.mean(),
             "hold_std_L": left.std(), "hold_std_R": right.std(),
             "space_hold": space.mean(),
             "asym_mean": abs(np.log(left.mean() / right.mean())),
             "asym_std": abs(np.log(left.std() / right.std()))}
        for d in ["LL", "LR", "RL", "RR"]:
            f["flight_" + d] = win.loc[win["Direction"] == d, "FlightTime"].mean()
        f["jitter"] = np.diff(win["HoldTime"].to_numpy(dtype=float)).std()
        rows.append(f)
    out = pd.DataFrame(rows, columns=FEATURES).replace([np.inf, -np.inf], np.nan)
    return out.dropna().reset_index(drop=True)


def person_features(windows):
    """Pool a person's windows into one set of the 14 features, as if measured over all their keystrokes at once.

    windows: rows of the 14 features (in FEATURES order), one row per 200-keystroke window.
    Averages are averaged; spreads (hold_std*) combine the spread inside each window with how much the window
    averages move between windows; asymmetries are recomputed from the pooled values.
    """
    W = np.asarray(windows, dtype=float)
    i = {k: n for n, k in enumerate(FEATURES)}
    out = dict(zip(FEATURES, W.mean(axis=0)))
    for sd, mu in (("hold_std", "hold_mean"), ("hold_std_L", "hold_mean_L"), ("hold_std_R", "hold_mean_R")):
        out[sd] = np.sqrt((W[:, i[sd]] ** 2).mean() + W[:, i[mu]].var())
    out["asym_mean"] = abs(np.log(out["hold_mean_L"] / out["hold_mean_R"]))
    out["asym_std"] = abs(np.log(out["hold_std_L"] / out["hold_std_R"]))
    out["jitter"] = np.sqrt((W[:, i["jitter"]] ** 2).mean())
    return {k: float(out[k]) for k in FEATURES}
