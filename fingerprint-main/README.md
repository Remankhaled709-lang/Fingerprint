# Fingerprint: keystroke-based Parkinson screening (Intro to AI project)

Flask backend + SQLite + plain HTML/CSS/JS frontend. One model gives every result: a logistic regression
on the 14 typing features (`features.py`, week9 definitions) plus a 2-minute finger-tapping test
(`fusion.py`, `fusion_model.json`, built by `train_fusion.py`). Nested-CV AUC 0.97 on 76 clinic patients.

## Run locally (Windows / Mac / Linux)
```
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                       # Mac: PORT=5001 python app.py  (AirPlay uses port 5000)
```
Open http://127.0.0.1:5000 (or :5001). The trained model ships in `fusion_model.json`, so the server
starts instantly; `python train_fusion.py <neuroQWERTY data folder>` rebuilds it (about 5 minutes).

## Put it online
Free, no card: **DEPLOY_PYTHONANYWHERE.md** (live at `https://<username>.pythonanywhere.com`).
After that, one command tests, commits, pushes to GitHub and updates the live site:
`python3 deploy.py "what changed"` (asks once for your PythonAnywhere API token; see `deploy.py`).
Any Docker host (Render, etc.): **DEPLOY.md**, Dockerfile and `render.yaml` included, production server = gunicorn.

## Tests
```
pip install -r requirements-dev.txt
python -m pytest
```
57 automated tests cover feature extraction and pooling, the 250-keystroke minimum, registration/consent, login, rate limiting, JSON-only writes,
security headers, encryption (tampering, wrong key, swapped values, old rows), the two-step screening result
(20 windows + tapping), data export, account deletion, the monitoring agent, the doctor search (backup map server
and cache) and the help chat (opt-in Gemini, voice upload protection). Tests never call Google.

## Security & privacy
- **Health data encrypted at rest with AES-256-GCM** (`secure.py`): diagnosis, typing features and tapping
  counts. Random 96-bit nonce per value; associated data binds each value to its table, column and owner,
  so tampering or moving a value to another user's row is detected. Key from `FINGERPRINT_DATA_KEY`, separate
  from the session key and never stored in the database. Old plaintext rows are encrypted automatically on startup.
  (Encryption at rest: protects a stolen database file or backup; the running server holds the key.)
- Passwords hashed with salted scrypt (Werkzeug), not plain SHA-256, which is too fast to resist guessing; 8-128 characters; sessions in signed, HTTP-only, SameSite cookies (Secure + HSTS in production).
- All writes must be JSON, which blocks cross-site form attacks (CSRF); the one voice upload needs a custom header
  instead. Login, register, tests, tapping, search, chat, voice and the agent are rate-limited; login takes the same
  time whether or not the email exists.
- Content-Security-Policy, X-Frame-Options, nosniff, Referrer-Policy and Permissions-Policy headers on every response.
- Consent (18+, privacy notice) required at sign-up and recorded. `/privacy` explains what is stored.
- `/account`: download all your data as JSON, or delete your account and every record permanently.
- Only key timings and left/right/space are stored, never which keys; locations are never saved.
- Help chat questions are not stored. Only with "smart answers" switched on do they (or a voice recording) go to
  Google Gemini, which on the free API tier may keep them to improve its products; the page says so.

## Pages
- `/`           Home + typing test (login required to run it)
- `/login`, `/register`   separate pages
- `/performance` Performance Lab for the typing + tapping model: 14 metrics explained (chance vs perfect),
                 confusion matrix, bias/variance + learning curve, bootstrap CI, permutation test, thresholds,
                 calibration, typing vs tapping vs both, per-fold results, model weights
- `/about`      Why Fingerprint: the problem, real stories, comparison with other approaches, sources
- `/community`  group totals from the people who really used this app (results, typing profile)
- `/monitor`    all-day passive monitoring (needs the background agent, see below)
- `/account`    your screening result and steps, download my data, delete my account
- `/privacy`    privacy notice
- `/stories`    community stories (share, report, delete; pinned cited story)
- `/tapping`    step 2 of the screening result: the 2-minute finger-tapping test
- `/chat`       Ask: help chat about Parkinson's. A small model (`chatbot.py`: TF-IDF character n-grams + Naive Bayes,
                trained on the hand-written `chat_intents.csv`) suggests the 2 closest topics with pre-written, cited answers
                (NINDS, Mayo Clinic). Opt-in "smart answers" (typed or voice) come from Google Gemini (`GEMINI_API_KEY`,
                model `gemini-3.5-flash-lite`); urgent messages (falls, self-harm) get emergency advice first; nothing is stored
- `/healthz`    health check used by the hosting platform
- `/doctors`    Find a doctor: warning signs worth checking, then nearby neurology services, hospitals and
                clinics ranked by specialty and distance (OpenStreetMap data fetched by the server via
                `/api/places`, with backup map servers and a 1-hour cache; locations are never saved), plus Google Maps searches as a fallback

## Files
- `app.py` API + pages + SQLite (`fingerprint.db` is created automatically)
- `features.py` (14 window features), `fusion.py` (the model), `train_fusion.py` + `fusion_model.json` (training + report)
- Development history, not used by the app: `train_models.py`, `ml.py`, `evaluate.py`, `features.csv`
  (the course's typing-only models on Tappy home typing, AUC ≈ 0.67; replaced by typing + tapping)
- `static/` frontend

## The screening result: typing + finger tapping (both steps required)
The app gives one result, and only when **both steps** are done:
1. **Typing**: at least 20 windows of 200 keystrokes (typing tests and/or the all-day Monitor).
2. **Tapping** (`/tapping`): press Q and P alternately with one index finger, 60 s per hand; score = mean presses of both hands.

`fusion.py` turns them into `low`, `unsure` or `high` with a logistic regression on 15 numbers: the 14
typing features pooled over all the person's windows (`features.person_features`: as if measured on all their
keystrokes at once), plus the tapping score (inputs are clipped
to the range seen in training). The middle "not sure" zone is where the model is unreliable, so it gives no
verdict there.

Fitted on the 76 neuroQWERTY clinic patients (37 Parkinson's) who have both typing data and a tapping score;
`python train_fusion.py <neuroQWERTY data folder>` rebuilds `fusion_model.json` (model + the Performance page's report)
and prints every number below.
Nested cross-validation (outer 5-fold x 10 repeats; C and the "not sure" zone chosen on the training people only):

| Inputs | AUC |
|---|---|
| 14 typing features alone | 0.768 |
| tapping alone | 0.811 |
| 14 typing features (median of windows) + tapping, previous version | 0.922 |
| **14 typing features (pooled over all windows) + tapping (the app's result)** | **0.969 ± 0.017** |

With the "not sure" zone it answers for 71% of people; for those, false positives 3%, false negatives 4%,
accuracy 96% (answering everyone: accuracy 88%, sensitivity 87%, specificity 89%).
Train AUC 0.999 vs test 0.969 (gap 0.03); the learning curve is still rising (0.85 with 30% of the training
people, 0.98 with all), so more people should help. Permutation test: 100 label-shuffled re-runs of the whole
pipeline average AUC 0.50 (p = 0.01). Bootstrap 95% CI of the AUC: 0.93 to 0.995.
Pooling replaced the median after comparing about 10 summaries of each person's typing (mean, median + spread,
100-key windows, all keystrokes at once...); all the "use more of each person's data" options scored 0.95-0.97. Not yet validated on app users: our Q/P keys are closer
together than the clinic's buttons (~25 cm) and home typing differs from clinic typing, so the thresholds may
shift. Per-window features and tapping counts are stored AES-encrypted.

## All-day monitoring (background agent)
A web page can only see keys typed inside itself, so system-wide monitoring uses a small local program:
1. Start the server (`python app.py`), login, open http://127.0.0.1:5000/monitor
2. Click **Generate agent token** (shown once) and copy the command it prints.
3. In a second terminal (same venv): `pip install -r agent/requirements.txt`, then paste the command, e.g.
   `python agent/typing_agent.py --server http://127.0.0.1:5000 --token <TOKEN>`
4. Type normally all day. Every 200 keystrokes become one window and count toward step 1 (20 windows).
   The Monitor page refreshes every 15 s (windows per hour, your two-step progress and result).

Privacy: the agent sends only press/release times + left/right/space (never which key), ignores shortcuts,
writes nothing to disk, pauses with Ctrl+Alt+P, never hides or auto-starts. Data can be deleted from the page.
macOS: allow Terminal under System Settings > Privacy & Security > Input Monitoring / Accessibility.
Linux: works on X11 (Wayland blocks global key listeners).

## Notes
- Browsers only expose keys typed inside the page's text box (not the whole keyboard).
- Research prototype, not a medical device. The model was trained and tested on clinic patients (neuroQWERTY);
  it has not yet been validated on this app's users, whose keyboards and home typing differ.
