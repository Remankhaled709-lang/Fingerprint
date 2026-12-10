# Put Fingerprint online for free with PythonAnywhere (no card)

You get a permanent link: `https://<username>.pythonanywhere.com`.
Free-plan limit: once every 3 months you press a "Run until 3 months from today" button on the Web tab
so it stays on. Accounts and results are kept between restarts.

## 1. Sign up
pythonanywhere.com → Pricing & signup → **Create a Beginner account** (free).
In these steps the username is `fingerprint`; if yours differs, use yours.

## 2. Get the code (one time)
Dashboard → **New console: Bash**, then run:

```bash
git clone https://github.com/HabibaSenousi/fingerprint.git
cd fingerprint
python3.12 -c "import flask, sklearn, pandas, numpy, joblib, cryptography; print('OK, flask', flask.__version__)"
python3.12 -c "import secrets; print(secrets.token_urlsafe(32))"
```
- The last line prints your **data encryption key**. Copy it for step 4, and keep a copy somewhere safe:
  if it is lost, the encrypted health data cannot be recovered.
- If the check line errors, or says flask 2.x, run `pip3.12 install --user "flask>=3.0"` (or the missing package) and repeat it.

## 3. Create the web app
**Web** tab → **Add a new web app** → Next → **Manual configuration** (not "Flask") → **Python 3.12** → Next.

## 4. Point it at the app
Still on the Web tab:
1. Click the **WSGI configuration file** link (`/var/www/fingerprint_pythonanywhere_com_wsgi.py`).
2. Delete everything in it and paste the contents of `pythonanywhere_wsgi.py` from this project.
3. Replace `PASTE-A-LONG-RANDOM-TEXT-HERE` with any long random text and `PASTE-THE-GENERATED-KEY-HERE`
   with the key from step 2 (keep the quotes) → **Save**.
4. Back on the Web tab, under **Security**, turn **Force HTTPS** on.
5. Press the big green **Reload** button.

Open `https://fingerprint.pythonanywhere.com`, and `/healthz` should show `"ok": true`.

## Optional: smart answers in the Ask chat (Google Gemini)
1. In a Bash console: `pip3.12 install --user google-genai`
2. In the WSGI file, un-comment the `GEMINI_API_KEY` line and paste your key (keep the quotes) → **Save** → **Reload**.
3. Check that the free plan can reach Google (free accounts can only reach allow-listed sites):
   ```bash
   cd ~/fingerprint && GEMINI_API_KEY=your-key python3.12 -c "from chatbot import ask_gemini; print(ask_gemini('What is Parkinson disease?'))"
   ```
   An answer = it works. `None` = the key is wrong or Google is not reachable from the free plan; the chat then keeps
   working with its local topic buttons (you can ask PythonAnywhere to allow-list `generativelanguage.googleapis.com`).

## Updating after a change
One command on your Mac, from the project folder:
```bash
python3 deploy.py "what changed"
```
It runs the tests, commits, pushes to GitHub, makes the PythonAnywhere copy match GitHub, reloads the web app and
checks `/healthz`. The first time it asks for your API token (Account page -> **API token** tab -> **Create**) and
keeps it in `.pa_token` (never committed). It uses an open Bash console on PythonAnywhere; if none is running it
uploads the changed files instead.

By hand instead: push to GitHub from your Mac, then in a PythonAnywhere Bash console:
```bash
cd ~/fingerprint && git pull
```
then **Reload** on the Web tab. The model ships in `fusion_model.json`, so nothing needs training.

## If something breaks
Web tab → **Error log** (bottom of the page). Copy the last lines.
