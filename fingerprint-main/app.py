"""Fingerprint backend: Flask + SQLite. Run:  python app.py  ->  http://127.0.0.1:5000
Production: gunicorn app:app (see Dockerfile / DEPLOY.md). Settings come from environment variables:
  PRODUCTION=1           secure cookies, HSTS, trust the hosting proxy
  FINGERPRINT_SECRET     session signing key (required in production)
  FINGERPRINT_DB         path of the SQLite database file
  FINGERPRINT_DATA_KEY   AES-256 key that encrypts health data at rest (required in production; see secure.py)
  GEMINI_API_KEY         optional: smart answers in the Ask chat (see chatbot.py)"""
import hashlib, json, os, re, secrets, sqlite3, time, urllib.parse, urllib.request
from collections import defaultdict, deque
from datetime import timedelta
from functools import wraps
from pathlib import Path
import numpy as np
from flask import Flask, g, jsonify, request, session, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from features import FEATURES, events_to_frame, person_features, window_features
from secure import TamperedError, Vault, load_key
from fusion import MODEL as FUSION, TAP_SECONDS, alternating_presses, combined
from chatbot import top_intents, ask_gemini, ask_gemini_audio

BASE = Path(__file__).resolve().parent
PRODUCTION = os.environ.get("PRODUCTION") == "1"
DB_PATH = Path(os.environ.get("FINGERPRINT_DB") or BASE / "fingerprint.db")
app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
secret = os.environ.get("FINGERPRINT_SECRET")
if not secret:
    if PRODUCTION:
        raise RuntimeError("Set the FINGERPRINT_SECRET environment variable in production.")
    key_file = BASE / ".secret_key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    secret = key_file.read_text()
app.secret_key = secret
# separate key for data encryption (key separation: the cookie-signing key never encrypts data)
VAULT = Vault(load_key(PRODUCTION, BASE / ".data_key"))
app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SECURE=PRODUCTION,
                  PERMANENT_SESSION_LIFETIME=timedelta(days=14), MAX_CONTENT_LENGTH=4_000_000, RATELIMIT=True)
if PRODUCTION:  # the hosting platform's proxy terminates HTTPS; trust its client-IP and scheme headers
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

# ---------------- security: JSON-only writes, rate limits, headers ----------------
LIMITS = {"/api/login": (10, 300), "/api/register": (5, 3600), "/api/test": (40, 3600),
          "/api/places": (30, 600), "/api/account/delete": (5, 3600), "/api/agent/token": (10, 3600),
          "/api/stories": (5, 3600), "/api/tapping": (10, 3600), "/api/chat": (200, 3600), "/api/chat/audio": (30, 3600),
          "/api/agent/ingest": (600, 3600), "/api/agent/ping": (600, 3600)}
POST_ONLY_LIMITS = {"/api/stories", "/api/tapping"}
_HITS = defaultdict(deque)
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self' https://nominatim.openstreetmap.org "
       "https://overpass-api.de https://overpass.kumi.systems https://overpass.private.coffee; "
       "frame-ancestors 'none'; base-uri 'self'; form-action 'self'")

@app.before_request
def guard():
    # Cross-site forms cannot send application/json without a CORS preflight, so this blocks CSRF on every write.
    # The one multipart upload (a voice question) must carry a custom header instead, which a cross-site form
    # cannot set either.
    if request.method == "POST" and request.path == "/api/chat/audio":
        if request.headers.get("X-Requested-With") != "fetch":
            return jsonify(error="Missing request header."), 403
    elif request.method == "POST" and request.path.startswith("/api/") and not request.is_json:
        return jsonify(error="Requests must be JSON."), 415
    lim = LIMITS.get(request.path)
    if request.path in POST_ONLY_LIMITS and request.method != "POST":
        lim = None  # reading stories is not limited, only posting them
    if lim and app.config["RATELIMIT"]:
        n, window = lim
        q, now = _HITS[(request.path, request.remote_addr)], time.time()
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= n:
            return jsonify(error="Too many attempts. Please wait a few minutes and try again."), 429
        q.append(now)

@app.after_request
def security_headers(r):
    h = r.headers
    h.setdefault("Content-Security-Policy", CSP)
    h["X-Content-Type-Options"] = "nosniff"
    h["X-Frame-Options"] = "DENY"
    h["Referrer-Policy"] = "strict-origin-when-cross-origin"
    h["Permissions-Policy"] = "geolocation=(self), camera=(), microphone=(self)"
    if PRODUCTION:
        h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.path.startswith("/api/"):
        h["Cache-Control"] = "no-store"
    return r

# ---------------- database ----------------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()

def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, pw TEXT,
            condition TEXT DEFAULT 'unknown', created REAL);
        CREATE TABLE IF NOT EXISTS tests(id INTEGER PRIMARY KEY, user_id INTEGER, created REAL, seconds REAL,
            n_keys INTEGER, n_windows INTEGER, ensemble REAL, probs TEXT, feats TEXT);
        CREATE TABLE IF NOT EXISTS agent_tokens(user_id INTEGER PRIMARY KEY, token_hash TEXT, created REAL, last_seen REAL, paused INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS passive(id INTEGER PRIMARY KEY, user_id INTEGER, created REAL, ensemble REAL, probs TEXT, feats TEXT);
        CREATE INDEX IF NOT EXISTS ix_passive ON passive(user_id, created);
        CREATE TABLE IF NOT EXISTS stories(id INTEGER PRIMARY KEY, user_id INTEGER, created REAL, title TEXT, body TEXT,
            role TEXT, anonymous INTEGER DEFAULT 0, hidden INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS story_reports(story_id INTEGER, user_id INTEGER, created REAL, PRIMARY KEY(story_id, user_id));
        CREATE TABLE IF NOT EXISTS tapping(id INTEGER PRIMARY KEY, user_id INTEGER, created REAL, right_presses TEXT,
            left_presses TEXT, score TEXT);""")
        if "consent_at" not in [r[1] for r in c.execute("PRAGMA table_info(users)")]:
            c.execute("ALTER TABLE users ADD COLUMN consent_at REAL")  # when the user accepted the privacy notice
        if "wprobs" not in [r[1] for r in c.execute("PRAGMA table_info(tests)")]:
            c.execute("ALTER TABLE tests ADD COLUMN wprobs TEXT")  # legacy: old typing-only model scores (no longer written)
        if "wfeats" not in [r[1] for r in c.execute("PRAGMA table_info(tests)")]:
            c.execute("ALTER TABLE tests ADD COLUMN wfeats TEXT")  # the 14 features of every window (screening model)
        encrypt_old_rows(c)

# ---------------- encryption at rest (AES-256-GCM, see secure.py) ----------------
ENC_COLS = {"users": ("condition",), "tests": ("ensemble", "probs", "feats", "wprobs", "wfeats"),
            "passive": ("ensemble", "probs", "feats"), "tapping": ("right_presses", "left_presses", "score")}
JSON_COLS = {"probs", "feats", "wprobs", "wfeats"}   # stored as JSON text before encryption existed
# ensemble / probs / wprobs hold scores of the old typing-only model: kept for existing rows (export), never written now

def owner_col(table):
    return "id" if table == "users" else "user_id"

def enc(value, table, col, uid):
    return VAULT.encrypt(value, table, col, uid)

def dec_row(r, table):
    """Row -> dict with its encrypted columns decrypted; None if any value fails its integrity check."""
    d = dict(r)
    uid = d.get(owner_col(table))
    try:
        for c in ENC_COLS[table]:
            if c in d:
                d[c] = VAULT.decrypt(d[c], table, c, uid)
    except TamperedError as e:
        app.logger.warning("Ignoring a %s row that failed decryption: %s", table, e)
        return None
    return d

def encrypt_old_rows(c):
    """One-time migration: encrypt any values that were written before encryption existed."""
    for table, cols in ENC_COLS.items():
        rows = c.execute(f"SELECT id, {owner_col(table)}, {', '.join(cols)} FROM {table}").fetchall()
        for rid, uid, *vals in rows:
            upd = {col: enc(json.loads(v) if col in JSON_COLS else v, table, col, uid)
                   for col, v in zip(cols, vals) if v is not None and not Vault.is_encrypted(v)}
            if upd:
                c.execute(f"UPDATE {table} SET {', '.join(k + '=?' for k in upd)} WHERE id=?", (*upd.values(), rid))

# ---------------- typing step: the 14 features of every window a person typed ----------------
MIN_WINDOWS = 20   # ~4,000 keystrokes; the screening model pools the features of all these windows

def person_windows(uid):
    """The 14 features of every typing window of this person (typing tests + all-day Monitor)."""
    feats = []
    for r in db().execute("SELECT user_id, n_windows, feats, wfeats FROM tests WHERE user_id=?", (uid,)):
        d = dec_row(r, "tests")
        if not d:
            continue
        if d["wfeats"]:
            feats += d["wfeats"]
        else:  # saved before per-window features were kept: use the test's average for each of its windows
            f = d["feats"] if isinstance(d["feats"], dict) else {}
            if all(k in f for k in FEATURES):
                feats += [[f[k] for k in FEATURES]] * int(d["n_windows"] or 0)
    for r in db().execute("SELECT user_id, feats FROM passive WHERE user_id=?", (uid,)):
        d = dec_row(r, "passive")
        if d and isinstance(d["feats"], dict) and all(k in d["feats"] for k in FEATURES):
            feats.append([d["feats"][k] for k in FEATURES])
    return feats

def person_score(uid, feats=None):
    """Progress of step 1 (typing)."""
    n = len(person_windows(uid) if feats is None else feats)
    return {"windows": n, "needed": MIN_WINDOWS, "ready": n >= MIN_WINDOWS}

@app.get("/api/person")
def person():
    if "uid" not in session:
        return jsonify(error="Please log in first."), 401
    return jsonify(person_score(session["uid"]))

# ---------------- auth ----------------
def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if "uid" not in session:
            return jsonify(error="Please log in first."), 401
        return f(*a, **k)
    return w

def me_row():
    r = db().execute("SELECT id,name,email,condition FROM users WHERE id=?", (session.get("uid"),)).fetchone()
    return dec_row(r, "users") if r else None

@app.post("/api/register")
def register():
    j = request.get_json(silent=True) or {}
    name, email, pw = (j.get("name") or "").strip(), (j.get("email") or "").strip().lower(), j.get("password") or ""
    cond = j.get("condition") if j.get("condition") in ("parkinson", "control", "unknown") else "unknown"
    if j.get("consent") is not True:
        return jsonify(error="Please confirm you are 18+ and accept the privacy notice."), 400
    if not name or len(email) > 254 or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email) or not 8 <= len(pw) <= 128:
        return jsonify(error="Enter a name, a valid email and a password of 8 to 128 characters."), 400
    try:
        cur = db().execute("INSERT INTO users(name,email,pw,condition,created,consent_at) VALUES(?,?,?,NULL,?,?)",
                           (name[:80], email, generate_password_hash(pw), time.time(), time.time()))
        # the diagnosis is encrypted with the new user's id as associated data, so it needs the id first
        db().execute("UPDATE users SET condition=? WHERE id=?", (enc(cond, "users", "condition", cur.lastrowid), cur.lastrowid))
        db().commit()
    except sqlite3.IntegrityError:
        return jsonify(error="This email is already registered."), 409
    session.clear()
    session.permanent = True
    session["uid"] = cur.lastrowid
    return jsonify(ok=True)

DUMMY_HASH = generate_password_hash(secrets.token_hex(16))   # checked when the email is unknown

@app.post("/api/login")
def login():
    j = request.get_json(silent=True) or {}
    r = db().execute("SELECT * FROM users WHERE email=?", ((j.get("email") or "").strip().lower(),)).fetchone()
    # always run one slow password check, so response time does not reveal whether an email is registered
    ok = check_password_hash(r["pw"] if r else DUMMY_HASH, (j.get("password") or "")[:128])
    if not r or not ok:
        return jsonify(error="Wrong email or password."), 401
    session.clear()
    session.permanent = True
    session["uid"] = r["id"]
    return jsonify(ok=True)

@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(ok=True)

@app.get("/api/me")
def me():
    r = me_row() if "uid" in session else None
    return jsonify(user=dict(r) if r else None)

# ---------------- your data: download it, delete it ----------------
@app.get("/api/account/export")
@login_required
def account_export():
    uid = session["uid"]
    rows = lambda q: [dict(r) for r in db().execute(q, (uid,)).fetchall()]

    def mine(q, table):  # decrypted for the owner, without internal ids
        out = [dec_row(r, table) for r in db().execute(q, (uid,)).fetchall()]
        return [{k: v for k, v in d.items() if k not in ("id", "user_id")} for d in out if d]
    data = {"exported_at": time.time(),
            "profile": mine("SELECT id,name,email,condition,created,consent_at FROM users WHERE id=?", "users")[0],
            "typing_tests": mine("SELECT user_id,created,seconds,n_keys,n_windows,ensemble,probs,feats,wprobs,wfeats FROM tests WHERE user_id=?", "tests"),
            "monitoring_windows": mine("SELECT user_id,created,ensemble,probs,feats FROM passive WHERE user_id=?", "passive"),
            "agent": rows("SELECT created,last_seen,paused FROM agent_tokens WHERE user_id=?"),
            "stories": rows("SELECT created,title,body,role,anonymous,hidden FROM stories WHERE user_id=?"),
            "tapping_tests": mine("SELECT user_id,created,right_presses,left_presses,score FROM tapping WHERE user_id=?", "tapping"),
            "screening_result": screening(uid),
            "note": "Only key timings and left/right/space were ever stored, never which keys you pressed."}
    r = jsonify(data)
    r.headers["Content-Disposition"] = "attachment; filename=fingerprint-my-data.json"
    return r

@app.post("/api/account/delete")
@login_required
def account_delete():
    uid = session["uid"]
    r = db().execute("SELECT pw FROM users WHERE id=?", (uid,)).fetchone()
    if not r or not check_password_hash(r["pw"], ((request.get_json(silent=True) or {}).get("password") or "")[:128]):
        return jsonify(error="Wrong password."), 403
    db().execute("DELETE FROM story_reports WHERE story_id IN (SELECT id FROM stories WHERE user_id=?)", (uid,))
    for table, col in (("tests", "user_id"), ("passive", "user_id"), ("agent_tokens", "user_id"), ("tapping", "user_id"),
                       ("stories", "user_id"), ("story_reports", "user_id"), ("users", "id")):
        db().execute(f"DELETE FROM {table} WHERE {col}=?", (uid,))
    db().commit()
    session.clear()
    return jsonify(ok=True)

@app.get("/healthz")
def healthz():
    return jsonify(ok=True, screening_model=FUSION.get("version"))

# ---------------- typing test (step 1 of the screening) ----------------
MIN_TEST_KEYS = 250   # the test page keeps Finish locked until this many keystrokes (same number in static/index.html)

@app.post("/api/test")
@login_required
def run_test():
    j = request.get_json(silent=True) or {}
    df = events_to_frame(j.get("events"))
    if len(df) < MIN_TEST_KEYS:
        return jsonify(error=f"Type at least {MIN_TEST_KEYS} keystrokes, then try again."), 422
    feats = window_features(df)
    if feats.empty:
        return jsonify(error="Not enough usable data. Use both hands and the space bar, then try again."), 422
    wf = feats[FEATURES].round(4).values.tolist()
    avg = {k: round(float(feats[k].mean()), 4) for k in FEATURES}
    secs = float(j.get("seconds") or 0)
    uid = session["uid"]
    cur = db().execute("INSERT INTO tests(user_id,created,seconds,n_keys,n_windows,feats,wfeats) VALUES(?,?,?,?,?,?,?)",
                       (uid, time.time(), secs, len(df), len(feats), enc(avg, "tests", "feats", uid), enc(wf, "tests", "wfeats", uid)))
    db().commit()
    scr = screening(uid)
    return jsonify(id=cur.lastrowid, features=avg, n_keys=len(df), n_windows=len(feats), person=scr["typing"], screening=scr)

@app.get("/api/history")
@login_required
def history():
    rows = db().execute("SELECT id,created,seconds,n_keys,n_windows FROM tests WHERE user_id=? ORDER BY created DESC LIMIT 50",
                        (session["uid"],)).fetchall()
    tests = [dict(r) for r in rows]
    scr = screening(session["uid"])
    return jsonify(tests=tests, person=scr["typing"], screening=scr)

@app.get("/api/metrics")
def metrics():
    """The screening model's evaluation (nested cross-validation), built by train_fusion.py."""
    keep = ("cv", "cv_compare", "trained_on", "typing_input", "tapping_protocol", "C", "keep", "cutoff", "unsure_low", "unsure_high")
    return jsonify({**FUSION["report"], "screening_model": {k: FUSION.get(k) for k in keep}})

# ---------------- stories (people share their experience with Parkinson's) ----------------
# Text is stored as plain text and always shown with textContent in the browser (never as HTML),
# so a story cannot inject scripts. Three reports from different users hide a story automatically.
STORY_ROLES = {"parkinson": "Lives with Parkinson's", "family": "Family member / carer",
               "worried": "Worried about symptoms", "other": "Other"}
REPORTS_TO_HIDE = 3

@app.get("/api/stories")
def stories_list():
    uid = session.get("uid")
    rows = db().execute("""SELECT s.id, s.user_id, s.created, s.title, s.body, s.role, s.anonymous, u.name
                           FROM stories s JOIN users u ON u.id = s.user_id
                           WHERE s.hidden = 0 ORDER BY s.created DESC LIMIT 200""").fetchall()
    out = [{"id": r["id"], "created": r["created"], "title": r["title"], "body": r["body"],
            "role": STORY_ROLES.get(r["role"], "Other"),
            "author": "Anonymous" if r["anonymous"] else ((r["name"] or "").split() or ["Member"])[0],
            "mine": uid == r["user_id"]} for r in rows]
    return jsonify(stories=out, logged_in=bool(uid))

@app.post("/api/stories")
@login_required
def stories_create():
    j = request.get_json(silent=True) or {}
    title = " ".join(str(j.get("title") or "").split())
    body = str(j.get("body") or "").strip().replace("\r\n", "\n")
    role = j.get("role") if j.get("role") in STORY_ROLES else "other"
    if not 3 <= len(title) <= 120:
        return jsonify(error="The title must be 3 to 120 characters."), 422
    if not 20 <= len(body) <= 3000:
        return jsonify(error="The story must be 20 to 3000 characters."), 422
    if j.get("agree") is not True:
        return jsonify(error="Please confirm the community guidelines."), 422
    cur = db().execute("INSERT INTO stories(user_id,created,title,body,role,anonymous) VALUES(?,?,?,?,?,?)",
                       (session["uid"], time.time(), title, body, role, 1 if j.get("anonymous") else 0))
    db().commit()
    return jsonify(ok=True, id=cur.lastrowid)

@app.post("/api/stories/<int:sid>/delete")
@login_required
def stories_delete(sid):
    n = db().execute("DELETE FROM stories WHERE id=? AND user_id=?", (sid, session["uid"])).rowcount
    db().execute("DELETE FROM story_reports WHERE story_id=?", (sid,))
    db().commit()
    return (jsonify(ok=True), 200) if n else (jsonify(error="Not your story."), 403)

@app.post("/api/stories/<int:sid>/report")
@login_required
def stories_report(sid):
    if not db().execute("SELECT 1 FROM stories WHERE id=?", (sid,)).fetchone():
        return jsonify(error="Story not found."), 404
    db().execute("INSERT OR IGNORE INTO story_reports VALUES(?,?,?)", (sid, session["uid"], time.time()))
    n = db().execute("SELECT COUNT(*) FROM story_reports WHERE story_id=?", (sid,)).fetchone()[0]
    if n >= REPORTS_TO_HIDE:
        db().execute("UPDATE stories SET hidden=1 WHERE id=?", (sid,))
    db().commit()
    return jsonify(ok=True)

# ---------------- help chat: local topic model + opt-in Google Gemini answers (chatbot.py, static/chat.html) ----------------
@app.post("/api/chat")
def chat_api():
    data = request.get_json(silent=True)
    text = str(data.get("text", ""))[:1000].strip() if isinstance(data, dict) else ""
    if not text:
        return jsonify(error="Type a question."), 400
    history = data.get("history")
    intents = top_intents(text)
    reply = ask_gemini(text, history=history) if data.get("use_ai") is True else None   # Google only if opted in
    payload = {"intents": intents}
    if reply:
        payload["reply"] = reply
    return jsonify(payload)   # the question is not stored or logged

@app.post("/api/chat/audio")
def chat_audio_api():
    if request.form.get("use_ai") != "1":   # a voice question always goes to Google, so it needs the opt-in
        return jsonify(error="Turn on smart answers to ask by voice."), 400
    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify(error="No audio recording received."), 400
    raw_bytes = audio_file.read()
    if not raw_bytes:
        return jsonify(error="Empty audio recording."), 400
    if len(raw_bytes) > 8_000_000:
        return jsonify(error="Audio recording is too large."), 413
    mime_type = (audio_file.mimetype or request.form.get("mime_type") or "audio/webm").split(";")[0].strip()
    if not mime_type.startswith("audio/"):
        mime_type = "audio/webm"
    raw_history = request.form.get("history", "")
    history = None
    if raw_history:
        try:
            parsed = json.loads(raw_history)
            if isinstance(parsed, list):
                history = parsed
        except Exception:
            history = None
    result = ask_gemini_audio(raw_bytes, mime_type=mime_type, history=history)
    if not result or not result.get("reply"):
        return jsonify(error="Could not process audio right now. Please try again or type your question."), 503
    transcript = result.get("transcript") or ""
    intents = top_intents(transcript) if transcript.strip() else []
    return jsonify(transcript=transcript, reply=result["reply"], intents=intents)

# ---------------- community (real users of this app) ----------------
@app.get("/api/community")
def community():
    """Group numbers from the people who used this app. The server decrypts in memory; each person counts once and
    nothing per person is returned."""
    ids = [r[0] for r in db().execute("SELECT user_id FROM tests UNION SELECT user_id FROM passive UNION SELECT user_id FROM tapping")]
    out = {"registered": db().execute("SELECT COUNT(*) FROM users").fetchone()[0],
           "tests": db().execute("SELECT COUNT(*) FROM tests").fetchone()[0], "users": 0, "complete": 0,
           "verdicts": {"low": 0, "unsure": 0, "high": 0}, "by_condition": {}}
    pooled, taps = [], []
    for uid in ids:
        r = db().execute("SELECT id, condition FROM users WHERE id=?", (uid,)).fetchone()
        if not r:
            continue
        u = dec_row(r, "users") or {}
        cond = u.get("condition") if u.get("condition") in ("parkinson", "control") else "unknown"
        feats, tap = person_windows(uid), latest_tapping(uid)
        out["users"] += 1
        if feats:
            pooled.append(person_features(feats))
        if tap:
            taps.append(tap["score"])
        if len(feats) >= MIN_WINDOWS and tap:
            v = combined(pooled[-1], tap["score"])["verdict"]
            out["complete"] += 1; out["verdicts"][v] += 1
            g = out["by_condition"].setdefault(cond, {"users": 0, "low": 0, "unsure": 0, "high": 0})
            g["users"] += 1; g[v] += 1
    if pooled:
        out["features"] = {k: round(float(np.mean([p[k] for p in pooled])), 4) for k in FEATURES}
    if taps:
        out["tapping"] = round(float(np.mean(taps)), 1)
    return jsonify(out)

# ---------------- background agent (passive, all-day monitoring) ----------------
def agent_user():
    tok = request.headers.get("X-Agent-Token", "")
    if not tok:
        return None
    return db().execute("SELECT user_id FROM agent_tokens WHERE token_hash=?",
                        (hashlib.sha256(tok.encode()).hexdigest(),)).fetchone()

@app.post("/api/agent/token")
@login_required
def agent_token():
    tok = secrets.token_urlsafe(24)
    db().execute("INSERT OR REPLACE INTO agent_tokens(user_id,token_hash,created,last_seen,paused) VALUES(?,?,?,NULL,0)",
                 (session["uid"], hashlib.sha256(tok.encode()).hexdigest(), time.time()))
    db().commit()
    return jsonify(token=tok)

@app.post("/api/agent/revoke")
@login_required
def agent_revoke():
    db().execute("DELETE FROM agent_tokens WHERE user_id=?", (session["uid"],))
    db().commit()
    return jsonify(ok=True)

@app.get("/api/agent/status")
@login_required
def agent_status():
    r = db().execute("SELECT created,last_seen,paused FROM agent_tokens WHERE user_id=?", (session["uid"],)).fetchone()
    if not r:
        return jsonify(connected=False)
    age = time.time() - r["last_seen"] if r["last_seen"] else None
    state = "offline" if age is None or age > 90 else ("paused" if r["paused"] else "running")
    return jsonify(connected=True, state=state, last_seen=r["last_seen"])

@app.post("/api/agent/ping")
def agent_ping():
    a = agent_user()
    if not a:
        return jsonify(error="Invalid agent token."), 401
    j = request.get_json(silent=True) or {}
    db().execute("UPDATE agent_tokens SET last_seen=?, paused=? WHERE user_id=?", (time.time(), int(bool(j.get("paused"))), a["user_id"]))
    db().commit()
    return jsonify(ok=True)

@app.post("/api/agent/ingest")
def agent_ingest():
    a = agent_user()
    if not a:
        return jsonify(error="Invalid agent token."), 401
    events = (request.get_json(silent=True) or {}).get("events") or []
    if not isinstance(events, list) or len(events) > 2000:
        return jsonify(error="Bad payload."), 400
    feats = window_features(events_to_frame(events))
    now = time.time()
    u = a["user_id"]
    for i in range(len(feats)):
        db().execute("INSERT INTO passive(user_id,created,feats) VALUES(?,?,?)",
                     (u, now, enc({k: round(float(feats[k].iloc[i]), 4) for k in FEATURES}, "passive", "feats", u)))
    db().execute("UPDATE agent_tokens SET last_seen=? WHERE user_id=?", (now, a["user_id"]))
    db().commit()
    return jsonify(ok=True, windows=int(len(feats)))

@app.get("/api/passive/summary")
@login_required
def passive_summary():
    now = time.time()
    try:
        since = float(request.args.get("since", now - 86400))
    except ValueError:
        since = now - 86400
    rows = [d for d in (dec_row(r, "passive") for r in db().execute(
        "SELECT user_id,created,feats FROM passive WHERE user_id=? AND created>=? ORDER BY created",
        (session["uid"], since)).fetchall()) if d and d["feats"]]
    out = {"windows": len(rows), "keys": len(rows) * 200, "screening": screening(session["uid"]),
           "all_time_windows": db().execute("SELECT COUNT(*) FROM passive WHERE user_id=?", (session["uid"],)).fetchone()[0]}
    out["person"] = out["screening"]["typing"]
    if rows:
        buckets = {}
        for r in rows:
            h = int((r["created"] - since) // 3600); buckets[h] = buckets.get(h, 0) + 1
        out.update(features={k: float(np.mean([r["feats"][k] for r in rows])) for k in FEATURES},
                   timeline=[{"h": h, "n": n} for h, n in sorted(buckets.items())],
                   recent=[{"t": r["created"]} for r in rows[-15:]][::-1])
    return jsonify(out)

@app.post("/api/passive/delete")
@login_required
def passive_delete():
    db().execute("DELETE FROM passive WHERE user_id=?", (session["uid"],))
    db().commit()
    return jsonify(ok=True)

# ---------- nearby doctors (OpenStreetMap via Overpass, fetched server-side) ----------
# Browsers often block these requests (missing CORS headers on busy servers, ad-blockers),
# so the server asks the map service instead. Nothing is stored except a 1-hour in-memory cache.
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
NEURO_NAMES = "neuro|أعصاب|اعصاب"
_PLACES_CACHE = {}

def places_query(lat, lon, r):
    a, h = f"(around:{r},{lat},{lon})", f"(around:{r // 2},{lat},{lon})"
    return (f'[out:json][timeout:20];(nwr["healthcare:speciality"~"neuro",i]{a};'
            f'nwr["healthcare"]["name"~"{NEURO_NAMES}",i]{a};'
            f'nwr["amenity"~"^(doctors|clinic)$"]["name"~"{NEURO_NAMES}",i]{a};'
            f'nwr["amenity"="hospital"]{a};nwr["healthcare"="hospital"]{a};'
            f'nwr["amenity"~"^(doctors|clinic)$"]{h};);out center 200;')

@app.get("/api/places")
def places():
    try:
        lat, lon = float(request.args["lat"]), float(request.args["lon"])
        r = max(1000, min(int(float(request.args.get("r", 10000))), 50000))
    except (KeyError, ValueError):
        return jsonify(error="Bad location."), 400
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return jsonify(error="Bad location."), 400
    key = (round(lat, 3), round(lon, 3), r)
    hit = _PLACES_CACHE.get(key)
    if hit and time.time() - hit[0] < 3600:
        return jsonify(elements=hit[1])
    data = urllib.parse.urlencode({"data": places_query(lat, lon, r)}).encode()
    last = ""
    for url in OVERPASS:
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "Fingerprint-student-project/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                els = json.loads(resp.read().decode("utf-8")).get("elements", [])
            if len(_PLACES_CACHE) > 500:   # bounded memory: drop the cache rather than grow forever
                _PLACES_CACHE.clear()
            _PLACES_CACHE[key] = (time.time(), els)
            return jsonify(elements=els)
        except Exception as e:  # busy server, timeout or network problem: try the next mirror
            last = getattr(e, "code", None) or type(e).__name__
    # `query` + `mirrors` let the browser try the map servers itself (needed on hosts that block
    # outgoing requests, e.g. PythonAnywhere's free plan)
    return jsonify(error=f"All map servers are busy right now ({last}). Try again in a minute, or use the Google Maps buttons below.",
                   query=places_query(lat, lon, r), mirrors=OVERPASS), 503

# ---------------- step 2: finger-tapping test, and the screening result (see fusion.py) ----------------
def latest_tapping(uid):
    r = db().execute("SELECT user_id, created, right_presses, left_presses, score FROM tapping WHERE user_id=? "
                     "ORDER BY created DESC LIMIT 1", (uid,)).fetchone()
    d = dec_row(r, "tapping") if r else None
    return {k: d[k] for k in ("created", "right_presses", "left_presses", "score")} if d else None

def screening(uid):
    """The app's one screening result. Both steps are required: typing (>= MIN_WINDOWS windows) AND a tapping test.
    Model: logistic regression on the 14 typing features pooled over all windows + tapping presses (fusion.py)."""
    feats = person_windows(uid)
    typing, tap = person_score(uid, feats), latest_tapping(uid)
    out = {"typing": typing, "tapping": tap, "ready": bool(typing["ready"] and tap), "result": None,
           "steps": {"typing": bool(typing["ready"]), "tapping": bool(tap)},
           "model": {"cv": FUSION["cv"], "cv_compare": FUSION.get("cv_compare"), "trained_on": FUSION["trained_on"],
                     "unsure_low": FUSION["unsure_low"], "unsure_high": FUSION["unsure_high"], "tap_seconds": TAP_SECONDS}}
    if out["ready"]:
        out["result"] = combined(person_features(feats), tap["score"])
    return out

@app.post("/api/tapping")
@login_required
def tapping_save():
    j = request.get_json(silent=True) or {}
    hands = j.get("hands") if isinstance(j.get("hands"), dict) else {}
    counts = {}
    for hand in ("right", "left"):
        ev = hands.get(hand)
        if not isinstance(ev, list) or len(ev) > 2000:
            return jsonify(error="Both hands are needed (right and left)."), 422
        counts[hand] = alternating_presses(ev)
    if min(counts.values()) < 10:
        return jsonify(error="Too few alternating presses. Tap Q and P one after the other for the whole minute."), 422
    uid = session["uid"]; score = (counts["right"] + counts["left"]) / 2
    db().execute("INSERT INTO tapping(user_id,created,right_presses,left_presses,score) VALUES(?,?,?,?,?)",
                 (uid, time.time(), enc(counts["right"], "tapping", "right_presses", uid),
                  enc(counts["left"], "tapping", "left_presses", uid), enc(score, "tapping", "score", uid)))
    db().commit()
    return jsonify(ok=True, right=counts["right"], left=counts["left"], score=score, combined=screening(uid))

@app.get("/api/combined")
@login_required
def combined_get():
    return jsonify(screening(session["uid"]))

# ---------------- pages ----------------
PAGES = {"": "index.html", "login": "login.html", "register": "register.html",
         "results": "performance.html", "performance": "performance.html", "about": "about.html",
         "community": "community.html", "monitor": "monitor.html", "doctors": "doctors.html",
         "privacy": "privacy.html", "account": "account.html", "stories": "stories.html",
         "tapping": "tapping.html", "chat": "chat.html"}

@app.get("/", defaults={"p": ""})
@app.get("/<p>")
def page(p):
    if p not in PAGES:
        return "Not found", 404
    return send_from_directory(str(BASE / "static"), PAGES[p])

init_db()
if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
