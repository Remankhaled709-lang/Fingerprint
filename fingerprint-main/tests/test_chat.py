"""Help chat: the topic model and its API."""
from chatbot import top_intents


def test_chat_returns_two_topics(client):
    r = client.post("/api/chat", json={"text": "what are the symptoms"})
    assert r.status_code == 200 and "symptoms" in r.get_json()["intents"] and len(r.get_json()["intents"]) == 2


def test_chat_rejects_bad_input(client):
    assert client.post("/api/chat", json=[1]).status_code == 400
    assert client.post("/api/chat", json={"text": "   "}).status_code == 400
    assert client.post("/api/chat", data="text=hi").status_code == 415          # JSON only, like every write


def test_topics_make_sense():
    assert top_intents("is there a cure")[0] == "treatment"
    assert "diagnosis" in top_intents("how do doctors test for parkinsons")


def test_chat_page_is_served_and_linked(client):
    page = client.get("/chat").get_data(as_text=True)
    assert "/api/chat" in page and "123" in page                               # emergency number for urgent messages
    assert '"/chat"' in client.get("/static/common.js").get_data(as_text=True)


# ---------- smart answers (Google Gemini): opt-in only, and safe when unavailable ----------
import io

import app as fp
import chatbot


def test_gemini_is_never_called_in_tests_or_without_a_key():
    assert chatbot.ask_gemini("what is parkinsons") is None
    assert chatbot.ask_gemini_audio(b"abc") is None


def test_gemini_is_used_only_when_the_user_opts_in(client, monkeypatch):
    calls = []
    monkeypatch.setattr(fp, "ask_gemini", lambda text, history=None: calls.append((text, history)) or "A smart answer.")
    r = client.post("/api/chat", json={"text": "is there a cure"}).get_json()
    assert "reply" not in r and calls == [] and len(r["intents"]) == 2           # off by default: nothing leaves
    hist = [{"role": "user", "text": "hi"}, {"role": "model", "text": "Hello"}]
    r = client.post("/api/chat", json={"text": "is there a cure", "use_ai": True, "history": hist}).get_json()
    assert r["reply"] == "A smart answer." and calls == [("is there a cure", hist)] and r["intents"]


def test_chat_falls_back_to_topics_when_gemini_fails(client, monkeypatch):
    monkeypatch.setattr(fp, "ask_gemini", lambda text, history=None: None)
    r = client.post("/api/chat", json={"text": "what are the symptoms", "use_ai": True}).get_json()
    assert "reply" not in r and "symptoms" in r["intents"]


def _audio(client, headers=None, **form):
    data = {"audio": (io.BytesIO(b"fake-webm-bytes"), "q.webm", "audio/webm"), **form}
    return client.post("/api/chat/audio", data=data, content_type="multipart/form-data", headers=headers or {})


def test_voice_upload_needs_the_custom_header_and_the_opt_in(client, monkeypatch):
    monkeypatch.setattr(fp, "ask_gemini_audio", lambda b, mime_type="audio/webm", history=None: {"transcript": "is there a cure", "reply": "Treatments help."})
    assert _audio(client, use_ai="1").status_code == 403                          # no header: a cross-site form
    hdr = {"X-Requested-With": "fetch"}
    assert _audio(client, hdr).status_code == 400                                 # not opted in
    assert client.post("/api/chat/audio", data={"use_ai": "1"}, content_type="multipart/form-data", headers=hdr).status_code == 400
    r = _audio(client, hdr, use_ai="1")
    assert r.status_code == 200 and r.get_json()["reply"] == "Treatments help." and r.get_json()["intents"][0] == "treatment"
    monkeypatch.setattr(fp, "ask_gemini_audio", lambda *a, **k: None)
    assert _audio(client, hdr, use_ai="1").status_code == 503                     # Google unreachable: a clear error


def test_voice_and_chat_are_rate_limited():
    assert fp.LIMITS["/api/chat/audio"][0] <= 30 and fp.LIMITS["/api/chat"][0] <= 200


def test_chat_page_discloses_google_and_asks_first(client):
    page = client.get("/chat").get_data(as_text=True)
    assert 'id="ai"' in page and "Google" in page and "X-Requested-With" in page
