# PythonAnywhere WSGI file for Fingerprint.
# Copy ALL of this into the WSGI file that PythonAnywhere shows on the Web tab
# (/var/www/<username>_pythonanywhere_com_wsgi.py), replacing what is there.
import os
import sys

USERNAME = "fingerprint"                         # your PythonAnywhere username
PROJECT = f"/home/{USERNAME}/fingerprint"

os.environ["PRODUCTION"] = "1"
os.environ["FINGERPRINT_SECRET"] = "PASTE-A-LONG-RANDOM-TEXT-HERE"   # never put this on GitHub
# AES-256 key that encrypts health data. Make one with:
#   python3.12 -c "import secrets; print(secrets.token_urlsafe(32))"
# Keep a copy somewhere safe: if it is lost, the encrypted data cannot be recovered.
os.environ["FINGERPRINT_DATA_KEY"] = "PASTE-THE-GENERATED-KEY-HERE"
os.environ["FINGERPRINT_DB"] = f"{PROJECT}/fingerprint.db"
# Optional: smart answers in the Ask chat (Google Gemini). Leave commented out to keep the chat fully local.
# os.environ["GEMINI_API_KEY"] = "PASTE-YOUR-GEMINI-KEY-HERE"   # never put this on GitHub
# one thread for numpy/scikit-learn: their background threads can freeze PythonAnywhere's web workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from app import app as application  # noqa: E402
