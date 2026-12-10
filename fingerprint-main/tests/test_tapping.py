"""Finger-tapping test + the screening result (14 typing features + tapping) with a "not sure" zone."""
import random
import sqlite3


import app as fp
from conftest import typing
from fusion import MODEL, alternating_presses, combined
from secure import PREFIX


def taps(n, gap_ms=450, start="q"):
    keys = ["q", "p"] if start == "q" else ["p", "q"]
    return [{"k": keys[i % 2], "t": i * gap_ms} for i in range(n)]


def new_user(client):
    client.post("/api/logout", json={})
    client.post("/api/register", json={"name": "Tap User", "email": f"tap{random.random()}@t.io",
                                       "password": "secret123", "consent": True})


def test_only_alternating_presses_inside_the_minute_count():
    ev = [{"k": "q", "t": 0}, {"k": "q", "t": 100}, {"k": "p", "t": 200}, {"k": "P", "t": 300},
          {"k": "x", "t": 400}, {"k": "q", "t": 500}, {"k": "p", "t": 70_000}, {"t": 5}, "junk"]
    assert alternating_presses(ev) == 3          # q, p, q (repeat, wrong key, too late and junk ignored)


TYPICAL = dict(zip(MODEL["typing_features"], MODEL["scaler_mean"]))   # an average clinic person's typing
TAP_MEAN, TAP_SD = MODEL["scaler_mean"][-1], MODEL["scaler_scale"][-1]


def test_model_uses_the_14_typing_features_and_tapping():
    assert MODEL["version"] == 2 and len(MODEL["typing_features"]) == 14 and MODEL["features"][-1] == "tapping"
    assert len(MODEL["coef"]) == len(MODEL["scaler_mean"]) == len(MODEL["clip_low"]) == 15
    assert MODEL["cv"]["auc"] > max(MODEL["cv_compare"]["tapping_alone"], MODEL["cv_compare"]["typing_features_alone"])


def test_slower_tapping_means_higher_concern_and_verdict_follows_the_zone():
    slow, fast = combined(TYPICAL, TAP_MEAN - 2 * TAP_SD), combined(TYPICAL, TAP_MEAN + 2 * TAP_SD)
    assert slow["probability"] > fast["probability"] and fast["verdict"] == "low"
    seen = set()
    for presses in range(20, 300, 2):
        r = combined(TYPICAL, presses)
        want = "high" if r["probability"] >= MODEL["unsure_high"] else "low" if r["probability"] < MODEL["unsure_low"] else "unsure"
        assert r["verdict"] == want; seen.add(want)
    assert seen == {"low", "unsure", "high"}


def test_inputs_far_outside_the_training_data_stay_sane():
    for feats, presses in [({k: 0 for k in TYPICAL}, 0), ({k: 1e9 for k in TYPICAL}, 1e9), (TYPICAL, -5)]:
        r = combined(feats, presses)
        assert 0 <= r["probability"] <= 1 and r["verdict"] in ("low", "unsure", "high")
    assert combined(TYPICAL, 10_000) == combined(TYPICAL, MODEL["clip_high"][-1])     # clipped to the training range


def test_tapping_needs_login_both_hands_and_real_tapping(client):
    assert client.post("/api/tapping", json={"hands": {}}).status_code == 401
    new_user(client)
    assert client.post("/api/tapping", json={"hands": {"right": taps(100)}}).status_code == 422
    assert client.post("/api/tapping", json={"hands": {"right": taps(100), "left": taps(3)}}).status_code == 422
    r = client.post("/api/tapping", json={"hands": {"right": taps(120), "left": taps(100, start="p")}})
    assert r.status_code == 200 and r.get_json()["score"] == 110


def test_tapping_is_encrypted_exported_and_deleted(client):
    new_user(client)
    client.post("/api/tapping", json={"hands": {"right": taps(120), "left": taps(100)}})
    with sqlite3.connect(fp.DB_PATH) as c:
        row = c.execute("SELECT right_presses, left_presses, score FROM tapping ORDER BY id DESC LIMIT 1").fetchone()
    assert all(str(v).startswith(PREFIX) for v in row) and "110" not in "".join(row)
    export = client.get("/api/account/export").get_json()
    assert export["tapping_tests"][0]["score"] == 110
    client.post("/api/account/delete", json={"password": "secret123"})
    with sqlite3.connect(fp.DB_PATH) as c:
        assert c.execute("SELECT COUNT(*) FROM tapping WHERE score=?", (row[2],)).fetchone()[0] == 0


def test_result_needs_both_steps_typing_and_tapping(client):
    new_user(client)
    c = client.get("/api/combined").get_json()
    assert not c["ready"] and c["result"] is None and c["steps"] == {"typing": False, "tapping": False}
    r = client.post("/api/test", json={"events": typing(4400, 3), "seconds": 900}).get_json()
    assert r["person"]["ready"] and not r["screening"]["ready"]                        # 20+ windows but no tapping yet
    assert r["screening"]["steps"] == {"typing": True, "tapping": False} and r["screening"]["result"] is None
    assert not client.get("/api/history").get_json()["screening"]["ready"]
    t = client.post("/api/tapping", json={"hands": {"right": taps(120), "left": taps(110)}}).get_json()
    c = t["combined"]
    assert c["ready"] and c["result"]["verdict"] in ("low", "unsure", "high") and 0 <= c["result"]["probability"] <= 1
    assert c["model"]["cv"]["people"] == 76 and client.get("/api/history").get_json()["screening"] == c


def test_tapping_alone_is_not_enough(client):
    new_user(client)
    client.post("/api/tapping", json={"hands": {"right": taps(120), "left": taps(110)}})
    c = client.get("/api/combined").get_json()
    assert not c["ready"] and c["steps"] == {"typing": False, "tapping": True}


def test_result_pools_the_features_of_every_window(client):
    new_user(client)
    client.post("/api/test", json={"events": typing(2200, 11), "seconds": 400})
    client.post("/api/test", json={"events": typing(2200, 12), "seconds": 400})
    client.post("/api/tapping", json={"hands": {"right": taps(120), "left": taps(110)}})
    uid = client.get("/api/me").get_json()["user"]["id"]
    with fp.app.app_context():
        feats = fp.person_windows(uid)
        expected = combined(fp.person_features(feats), 115)
        assert len(feats) >= 20 and all(len(f) == 14 for f in feats)
    assert client.get("/api/combined").get_json()["result"] == expected
    with sqlite3.connect(fp.DB_PATH) as c:   # per-window features are stored encrypted
        assert all(str(v).startswith(PREFIX) for (v,) in c.execute("SELECT wfeats FROM tests WHERE user_id=?", (uid,)))


def test_metrics_page_reports_the_screening_model(client):
    s = client.get("/api/metrics").get_json()["screening_model"]
    assert s["cv"]["auc"] == MODEL["cv"]["auc"] and "tapping_alone" in s["cv_compare"]


def test_tapping_page_is_served(client):
    page = client.get("/tapping").get_data(as_text=True)
    assert "KeyQ" in page and "/api/tapping" in page
