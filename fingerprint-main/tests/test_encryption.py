"""Encryption at rest: health data is AES-256-GCM encrypted in the database file."""
import base64
import json
import random
import sqlite3

import pytest

import app as fp
from conftest import typing
from secure import PREFIX, TamperedError, Vault, load_key

KEY = bytes(range(32))


def raw(sql, *args):
    """Read the database file directly, the way an attacker with a stolen copy would."""
    with sqlite3.connect(fp.DB_PATH) as c:
        return c.execute(sql, args).fetchall()


def new_user(client, condition="parkinson"):
    client.post("/api/logout", json={})
    email = f"enc{random.random()}@t.io"
    client.post("/api/register", json={"name": "Enc User", "email": email, "password": "secret123",
                                       "condition": condition, "consent": True})
    return raw("SELECT id FROM users WHERE email=?", email)[0][0]


def test_same_value_encrypts_differently_and_round_trips():
    v = Vault(KEY)
    a, b = v.encrypt(0.73, "tests", "ensemble", 1), v.encrypt(0.73, "tests", "ensemble", 1)
    assert a != b and a.startswith(PREFIX)                  # random nonce: equal values never look equal
    assert v.decrypt(a, "tests", "ensemble", 1) == 0.73


def test_tampering_is_detected():
    v = Vault(KEY)
    s = v.encrypt({"hold_mean": 101.2}, "tests", "feats", 1)
    blob = bytearray(base64.b64decode(s[len(PREFIX):]))
    blob[20] ^= 1                                           # flip a single bit of the ciphertext
    with pytest.raises(TamperedError):
        v.decrypt(PREFIX + base64.b64encode(bytes(blob)).decode(), "tests", "feats", 1)


def test_ciphertext_cannot_be_moved_to_another_user_or_column():
    v = Vault(KEY)
    s = v.encrypt("parkinson", "users", "condition", 1)
    with pytest.raises(TamperedError):
        v.decrypt(s, "users", "condition", 2)               # copied into another user's row
    with pytest.raises(TamperedError):
        v.decrypt(s, "tests", "feats", 1)                   # copied into another column


def test_wrong_key_cannot_read():
    s = Vault(KEY).encrypt("parkinson", "users", "condition", 1)
    with pytest.raises(TamperedError):
        Vault(bytes(32)).decrypt(s, "users", "condition", 1)


def test_production_refuses_to_start_without_a_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FINGERPRINT_DATA_KEY", raising=False)
    with pytest.raises(RuntimeError):
        load_key(True, tmp_path / ".data_key")
    monkeypatch.setenv("FINGERPRINT_DATA_KEY", "too-short")
    with pytest.raises(RuntimeError):
        load_key(True, tmp_path / ".data_key")


def test_database_file_holds_no_readable_health_data(client):
    uid = new_user(client, "parkinson")
    r = client.post("/api/test", json={"events": typing(650, 7), "seconds": 180}).get_json()
    (cond,) = raw("SELECT condition FROM users WHERE id=?", uid)[0]
    feats, wfeats = raw("SELECT feats, wfeats FROM tests WHERE user_id=?", uid)[0]
    assert all(str(x).startswith(PREFIX) for x in (cond, feats, wfeats))
    dump = " ".join(map(str, (cond, feats, wfeats)))
    assert "parkinson" not in dump and "hold_mean" not in dump and str(r["features"]["hold_mean"]) not in dump
    # ...but the owner still sees everything normally
    assert client.get("/api/me").get_json()["user"]["condition"] == "parkinson"
    export = client.get("/api/account/export").get_json()
    assert export["profile"]["condition"] == "parkinson" and "hold_mean" in export["typing_tests"][0]["feats"]


def test_a_tampered_row_is_ignored_not_trusted(client):
    uid = new_user(client)
    client.post("/api/test", json={"events": typing(650, 8), "seconds": 180})
    client.post("/api/test", json={"events": typing(650, 9), "seconds": 180})
    tid, wf = raw("SELECT id, wfeats FROM tests WHERE user_id=? ORDER BY id LIMIT 1", uid)[0]
    blob = bytearray(base64.b64decode(wf[len(PREFIX):]))
    blob[-1] ^= 1
    with sqlite3.connect(fp.DB_PATH) as c:
        c.execute("UPDATE tests SET wfeats=? WHERE id=?", (PREFIX + base64.b64encode(bytes(blob)).decode(), tid))
    assert client.get("/api/combined").get_json()["typing"]["windows"] == 3   # only the untouched test's 3 windows count
    export = client.get("/api/account/export").get_json()["typing_tests"]
    assert len(export) == 1                                                 # the tampered row is left out


def test_old_plaintext_rows_are_encrypted_on_startup(client):
    uid = new_user(client)
    with sqlite3.connect(fp.DB_PATH) as c:                  # a row written before encryption existed
        c.execute("UPDATE users SET condition='control' WHERE id=?", (uid,))
        c.execute("INSERT INTO tests(user_id,created,seconds,n_keys,n_windows,ensemble,probs,feats,wprobs) "
                  "VALUES(?,0,60,400,2,0.42,?,?,?)", (uid, json.dumps({"m": 0.42}), json.dumps({"f": 1.0}), "[0.4, 0.44]"))
    fp.init_db()
    (cond,) = raw("SELECT condition FROM users WHERE id=?", uid)[0]
    ens, wprobs = raw("SELECT ensemble, wprobs FROM tests WHERE user_id=?", uid)[0]
    assert cond.startswith(PREFIX) and ens.startswith(PREFIX) and wprobs.startswith(PREFIX)
    assert client.get("/api/me").get_json()["user"]["condition"] == "control"
    assert client.get("/api/account/export").get_json()["typing_tests"][0]["ensemble"] == 0.42
