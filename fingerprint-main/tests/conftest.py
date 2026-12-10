"""Shared test setup. Run from the project folder:  python -m pytest -q"""
import os, random, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["FINGERPRINT_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")   # never touch the real database
os.environ.pop("PRODUCTION", None)
os.environ["FINGERPRINT_DATA_KEY"] = "dGVzdC1rZXktZm9yLXRlc3RzLW9ubHktMzItYnl0ZXM="  # 32-byte test key
os.environ["FINGERPRINT_NO_LLM"] = "1"   # tests never call Google Gemini, even if a .env key is present

import pytest  # noqa: E402
import app as fp  # noqa: E402


def typing(n, seed=0):
    """n realistic synthetic keystrokes: random hands, ~120-200 ms between presses, ~80-120 ms holds."""
    rnd, ev, t = random.Random(seed), [], 0.0
    for _ in range(n):
        x = rnd.random()
        h = "S" if x < .12 else ("L" if x < .56 else "R")
        d = t + 120 + rnd.random() * 80
        ev.append({"h": h, "d": d, "u": d + 80 + rnd.random() * 40})
        t = d
    return ev


@pytest.fixture
def client():
    fp.app.config.update(TESTING=True, RATELIMIT=False)
    fp._HITS.clear()
    with fp.app.test_client() as c:
        yield c


@pytest.fixture
def user(client):
    """A registered, logged-in user."""
    email = f"u{random.random()}@test.io"
    r = client.post("/api/register", json={"name": "Test User", "email": email, "password": "secret123", "consent": True})
    assert r.status_code == 200
    return {"email": email, "password": "secret123"}
