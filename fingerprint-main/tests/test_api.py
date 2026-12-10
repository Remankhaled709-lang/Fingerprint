"""Every API route: auth, consent, the typing step, privacy controls, security."""
import json
import random
import app as fp
from conftest import typing


# ---------- pages and health ----------
def test_pages_load(client):
    for p in ["/", "/login", "/register", "/performance", "/about", "/community", "/monitor", "/doctors", "/privacy", "/account"]:
        assert client.get(p).status_code == 200, p
    assert client.get("/nope").status_code == 404


def test_health(client):
    j = client.get("/healthz").get_json()
    assert j["ok"] and j["screening_model"] == 2


# ---------- security ----------
def test_security_headers(client):
    h = client.get("/").headers
    assert "default-src 'self'" in h["Content-Security-Policy"]
    assert h["X-Frame-Options"] == "DENY" and h["X-Content-Type-Options"] == "nosniff"
    assert client.get("/api/me").headers["Cache-Control"] == "no-store"


def test_writes_must_be_json(client):
    r = client.post("/api/login", data={"email": "a@b.c", "password": "x"})   # a cross-site HTML form would look like this
    assert r.status_code == 415


def test_login_is_rate_limited(client):
    fp.app.config["RATELIMIT"] = True
    codes = [client.post("/api/login", json={"email": "x@y.z", "password": "wrong-pass"}).status_code for _ in range(12)]
    fp.app.config["RATELIMIT"] = False
    assert codes[:10] == [401] * 10 and codes[-1] == 429


# ---------- accounts ----------
def test_register_needs_consent_and_strong_password(client):
    base = {"name": "A", "email": "a@test.io", "password": "secret123"}
    assert client.post("/api/register", json=base).status_code == 400                                   # no consent
    assert client.post("/api/register", json={**base, "password": "short", "consent": True}).status_code == 400
    assert client.post("/api/register", json={**base, "email": "not-an-email", "consent": True}).status_code == 400


def test_register_login_logout(client, user):
    assert client.get("/api/me").get_json()["user"]["email"] == user["email"]
    assert client.post("/api/register", json={**user, "name": "B", "consent": True}).status_code == 409   # duplicate email
    client.post("/api/logout", json={})
    assert client.get("/api/me").get_json()["user"] is None
    assert client.post("/api/login", json={**user, "password": "wrong-pass"}).status_code == 401
    assert client.post("/api/login", json=user).status_code == 200


def test_protected_routes_need_login(client):
    for path in ["/api/history", "/api/account/export", "/api/passive/summary", "/api/person"]:
        assert client.get(path).status_code == 401, path


# ---------- typing test (step 1 of the screening) ----------
def test_too_little_typing_is_rejected(client, user):
    assert client.post("/api/test", json={"events": typing(150), "seconds": 30}).status_code == 422
    r = client.post("/api/test", json={"events": typing(240), "seconds": 60})       # a full window, but under 250 keys
    assert r.status_code == 422 and "250 keystrokes" in r.get_json()["error"]
    assert client.post("/api/test", json={"events": typing(250), "seconds": 60}).status_code == 200


def test_one_handed_typing_is_rejected(client, user):
    one_hand = [{"h": "L", "d": i * 150.0, "u": i * 150.0 + 90} for i in range(300)]
    r = client.post("/api/test", json={"events": one_hand, "seconds": 60})
    assert r.status_code == 422 and "both hands" in r.get_json()["error"]


def test_typing_step_counts_windows_and_gives_no_typing_only_score(client, user):
    r = client.post("/api/test", json={"events": typing(650, 1), "seconds": 180}).get_json()
    assert r["n_windows"] == 3 and set(r["features"]) == set(fp.FEATURES)
    assert "ensemble" not in r and "models" not in r                                         # no typing-only model
    assert r["person"] == {"windows": 3, "needed": 20, "ready": False}                       # not enough data yet
    r = client.post("/api/test", json={"events": typing(4000, 2), "seconds": 900}).get_json()
    p = r["person"]
    assert p == {"windows": 23, "needed": 20, "ready": True} and not r["screening"]["ready"]  # tapping still missing
    h = client.get("/api/history").get_json()
    assert len(h["tests"]) == 2 and h["person"] == p and "ensemble" not in h["tests"][0]


def test_metrics_and_community_are_about_the_screening_model(client, user):
    m = client.get("/api/metrics").get_json()
    assert m["dataset"]["users"] == 76 and m["perf"]["user"]["auc"] > 0.85 and "models" not in m
    assert set(m["inputs"]) == {"typing", "tapping", "both"} and m["inputs"]["both"]["auc"] == m["screening_model"]["cv"]["auc"]
    client.post("/api/test", json={"events": typing(650, 6), "seconds": 180})
    c = client.get("/api/community").get_json()
    assert c["users"] >= 1 and set(c["features"]) == set(fp.FEATURES) and "mean" not in c


# ---------- privacy controls ----------
def test_export_contains_my_data_but_no_password(client, user):
    client.post("/api/test", json={"events": typing(650, 3), "seconds": 180})
    r = client.get("/api/account/export")
    assert "attachment" in r.headers["Content-Disposition"]
    data = r.get_json()
    assert data["profile"]["email"] == user["email"] and data["profile"]["consent_at"]
    assert len(data["typing_tests"]) == 1
    assert "pw" not in json.dumps(data["profile"]) and "secret123" not in r.get_data(as_text=True)


def test_delete_account_removes_everything(client, user):
    client.post("/api/test", json={"events": typing(650, 4), "seconds": 180})
    uid = client.get("/api/me").get_json()["user"]["id"]
    assert client.post("/api/account/delete", json={"password": "wrong-pass"}).status_code == 403
    assert client.post("/api/account/delete", json={"password": user["password"]}).status_code == 200
    assert client.get("/api/me").get_json()["user"] is None
    assert client.post("/api/login", json=user).status_code == 401
    with fp.app.app_context():
        for table, col in (("users", "id"), ("tests", "user_id"), ("passive", "user_id")):
            assert fp.db().execute(f"SELECT COUNT(*) FROM {table} WHERE {col}=?", (uid,)).fetchone()[0] == 0


# ---------- all-day monitoring agent ----------
def test_agent_flow(client, user):
    tok = client.post("/api/agent/token", json={}).get_json()["token"]
    bad = client.post("/api/agent/ingest", json={"events": typing(400)}, headers={"X-Agent-Token": "nope"})
    assert bad.status_code == 401
    r = client.post("/api/agent/ingest", json={"events": typing(420, 5)}, headers={"X-Agent-Token": tok}).get_json()
    assert r["windows"] == 2
    s = client.get("/api/passive/summary?since=0").get_json()
    assert s["windows"] == 2 and s["person"]["windows"] == 2


# ---------- find a doctor ----------
def test_places_validates_input(client):
    assert client.get("/api/places?lat=abc&lon=1").status_code == 400
    assert client.get("/api/places?lat=95&lon=1").status_code == 400


def test_places_falls_back_to_backup_server(client, monkeypatch):
    import io, urllib.error
    calls = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout=0):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 502, "busy", None, None)
        return Resp(json.dumps({"elements": [{"type": "node", "lat": 30.0, "lon": 31.0, "tags": {"name": "Neuro"}}]}).encode())

    monkeypatch.setattr(fp.urllib.request, "urlopen", fake)
    fp._PLACES_CACHE.clear()
    r = client.get("/api/places?lat=30.0&lon=31.0&r=5000")
    assert r.status_code == 200 and len(r.get_json()["elements"]) == 1 and len(calls) == 2
    client.get("/api/places?lat=30.0&lon=31.0&r=5000")
    assert len(calls) == 2                                      # second search served from the cache


def test_places_gives_browser_fallback_when_server_is_blocked(client, monkeypatch):
    import urllib.error

    def blocked(req, timeout=0):  # e.g. a free host whose proxy blocks the map servers
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", None, None)

    monkeypatch.setattr(fp.urllib.request, "urlopen", blocked)
    fp._PLACES_CACHE.clear()
    r = client.get("/api/places?lat=30.0&lon=31.0&r=5000")
    j = r.get_json()
    assert r.status_code == 503 and "out:json" in j["query"] and j["mirrors"] == fp.OVERPASS


# ---------------- stories ----------------
STORY = {"title": "My first signs", "body": "My typing got slower and my left finger shook a little.",
         "role": "parkinson", "agree": True}


def register(client, name):
    client.post("/api/logout", json={})
    r = client.post("/api/register", json={"name": name, "email": f"{name.replace(' ', '')}{random.random()}@t.io",
                                           "password": "secret123", "consent": True})
    assert r.status_code == 200


def test_stories_need_login_and_valid_input(client):
    assert client.get("/api/stories").status_code == 200            # anyone can read
    assert client.post("/api/stories", json=STORY).status_code == 401
    register(client, "Amal")
    assert client.post("/api/stories", json={**STORY, "body": "short"}).status_code == 422
    assert client.post("/api/stories", json={**STORY, "agree": False}).status_code == 422
    assert client.post("/api/stories", json=STORY).status_code == 200


def test_story_author_name_and_anonymous(client):
    register(client, "Mona Ali")
    client.post("/api/stories", json={**STORY, "title": "Named story"})
    client.post("/api/stories", json={**STORY, "title": "Hidden name", "anonymous": True})
    s = {x["title"]: x for x in client.get("/api/stories").get_json()["stories"]}
    assert s["Named story"]["author"] == "Mona" and s["Hidden name"]["author"] == "Anonymous"
    assert "user_id" not in s["Hidden name"] and "email" not in s["Hidden name"]   # no identity leaks


def test_only_owner_can_delete_story(client):
    register(client, "Owner")
    sid = client.post("/api/stories", json=STORY).get_json()["id"]
    register(client, "Other")
    assert client.post(f"/api/stories/{sid}/delete", json={}).status_code == 403
    register(client, "Owner2")
    sid2 = client.post("/api/stories", json=STORY).get_json()["id"]
    assert client.post(f"/api/stories/{sid2}/delete", json={}).status_code == 200


def test_three_reports_hide_a_story(client):
    register(client, "Writer")
    sid = client.post("/api/stories", json={**STORY, "title": "Reported one"}).get_json()["id"]
    for i in range(3):
        register(client, f"Reader{i}")
        client.post(f"/api/stories/{sid}/report", json={})
    titles = [x["title"] for x in client.get("/api/stories").get_json()["stories"]]
    assert "Reported one" not in titles


def test_story_html_is_stored_as_plain_text(client):
    register(client, "Hacker")
    client.post("/api/stories", json={**STORY, "title": "<script>alert(1)</script>"})
    s = client.get("/api/stories").get_json()["stories"][0]
    assert s["title"] == "<script>alert(1)</script>"   # kept as text; the page shows it with textContent
    page = client.get("/stories").get_data(as_text=True)
    assert "textContent" in page and "s.title" in page and "innerHTML=s" not in page
