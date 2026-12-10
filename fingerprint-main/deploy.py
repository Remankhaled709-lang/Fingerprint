"""One command: test, commit, push to GitHub, update the website on PythonAnywhere and reload it.

    python3 deploy.py "what changed"          (message optional; --no-tests skips the tests)

The first time it asks for your PythonAnywhere API token (Account page -> "API token" tab -> Create) and saves
it in .pa_token next to this file, readable only by you and never committed. Settings via environment variables:
PA_USER (default fingerprint), PA_HOST (www.pythonanywhere.com, or eu.pythonanywhere.com for EU accounts),
PA_DIR (default /home/<PA_USER>/fingerprint).

How the website is updated: a running Bash console on PythonAnywhere is told to fetch the new commit
(git fetch + reset to it, so the server copy always matches GitHub exactly). If no console is running, the
changed files are uploaded through the Files API instead. Then the web app is reloaded and /healthz is checked.
"""
import getpass, json, os, re, subprocess, sys, time, urllib.error, urllib.parse, urllib.request, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
USER = os.environ.get("PA_USER", "fingerprint")
HOST = os.environ.get("PA_HOST", "www.pythonanywhere.com")
DOMAIN = os.environ.get("PA_DOMAIN", f"{USER}.pythonanywhere.com")
PA_DIR = os.environ.get("PA_DIR", f"/home/{USER}/fingerprint")
TOKEN_FILE = ROOT / ".pa_token"
API = f"https://{HOST}/api/v0/user/{USER}/"
try:   # macOS Pythons often lack root certificates; certifi has them
    import certifi, ssl
    SSL = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL = None
NEVER_COMMIT = re.compile(r"(^|/)(\.pa_token|\.data_key|\.secret_key|\.env|[^/]*\.db|models/.*)$")


def run(*cmd, check=True, capture=False):
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=capture)
    if check and r.returncode:
        sys.exit(f"\n✗ failed: {' '.join(cmd)}\n{(r.stderr or '') if capture else ''}")
    return r.stdout.strip() if capture else r.returncode


def step(msg):
    print(f"\n▶ {msg}", flush=True)


def token():
    t = os.environ.get("PA_API_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "")
    if not t:
        print("PythonAnywhere API token needed once: pythonanywhere.com -> Account -> API token -> Create.")
        t = getpass.getpass("Paste it here (hidden): ").strip()
        if not t:
            sys.exit("No token: GitHub is updated, but the website was not.")
        TOKEN_FILE.write_text(t + "\n")
        TOKEN_FILE.chmod(0o600)
        print(f"Saved in {TOKEN_FILE.name} (only you can read it; git ignores it).")
    return t


def api(method, path, tok, data=None, files=None):
    """Small PythonAnywhere API client (standard library only)."""
    headers = {"Authorization": f"Token {tok}"}
    body = None
    if files:   # multipart upload: field "content"
        boundary = uuid.uuid4().hex
        name, content = files
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"content\"; filename=\"{name}\"\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60, context=SSL) as r:
            raw = r.read().decode() or "{}"
            return r.status, (json.loads(raw) if raw.lstrip().startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def update_with_console(tok, branch, sha):
    """Tell a running Bash console to move the server copy to exactly the pushed commit."""
    code, consoles = api("GET", "consoles/", tok)
    if code != 200 or not isinstance(consoles, list):
        return False
    marker = f"DEPLOYED-{sha[:10]}"
    cmd = (f"cd {PA_DIR} && git fetch -q origin && git reset -q --hard origin/{branch} && "
           f"echo {marker}-$(git rev-parse --short=10 HEAD)\n")
    for c in [c for c in consoles if "bash" in str(c.get("executable", ""))]:
        code, _ = api("POST", f"consoles/{c['id']}/send_input/", tok, {"input": cmd})
        if code != 200:
            continue   # not started in a browser yet, or stopped
        for _ in range(30):
            time.sleep(2)
            code, out = api("GET", f"consoles/{c['id']}/get_latest_output/", tok)
            text = out.get("output", "") if isinstance(out, dict) else str(out)
            i = text.rfind(f"echo {marker}")
            tail = text[i:] if i >= 0 else ""          # only what our command printed
            if f"{marker}-{sha[:10]}" in tail:
                print(f"  server copy is now at {sha[:10]} (via console {c['id']})")
                return True
            if "fatal:" in tail or "error:" in tail:
                print("  console reported an error:\n" + tail[-300:])
                return False
    return False


def update_with_upload(tok, before, sha):
    """Fallback: upload the files that changed since the previous GitHub commit."""
    if not before:
        print("  no previous commit to compare with; open a Bash console on PythonAnywhere once and re-run")
        return False
    changes = run("git", "diff", "--name-status", "--no-renames", before, sha, capture=True).splitlines()
    for line in changes:
        status, name = line.split("\t", 1)
        if NEVER_COMMIT.search(name):
            continue
        url = "files/path" + urllib.parse.quote(f"{PA_DIR}/{name}")
        if status == "D":
            code, _ = api("DELETE", url, tok)
        else:
            code, _ = api("POST", url, tok, files=(Path(name).name, (ROOT / name).read_bytes()))
        print(f"  {'deleted' if status == 'D' else 'uploaded'} {name} ({code})")
        if code not in (200, 201, 204):
            return False
        time.sleep(1.6)   # the API allows 40 requests a minute
    print("  note: the server's git copy now has uploaded changes; the next console update resets it to GitHub")
    return True


def main():
    venv = ROOT / "venv"
    if (venv / "bin" / "python").exists() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(str(venv / "bin" / "python"), [str(venv / "bin" / "python"), __file__, *sys.argv[1:]])   # use the project venv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    message = args[0] if args else "Update " + time.strftime("%Y-%m-%d %H:%M")

    if "--no-tests" not in sys.argv:
        step("Running the tests")
        if subprocess.run([sys.executable, "-c", "import pytest"], capture_output=True).returncode:
            print("  pytest is not installed here (pip install -r requirements-dev.txt); skipping tests")
        elif run(sys.executable, "-m", "pytest", "-q", check=False):
            sys.exit("\n✗ Tests failed: nothing was pushed. Fix them or run with --no-tests.")

    step("Committing")
    run("git", "add", "-A")
    staged = run("git", "diff", "--cached", "--name-only", capture=True).splitlines()
    bad = [f for f in staged if NEVER_COMMIT.search(f)]
    if bad:
        run("git", "reset", "-q", "--", *bad)
        sys.exit(f"\n✗ Refusing to commit secrets or data: {', '.join(bad)} (unstaged them). Add them to .gitignore.")
    if staged:
        run("git", "commit", "-q", "-m", message)
        print(f"  committed {len(staged)} file(s): {message}")
    else:
        print("  nothing new to commit")

    step("Pushing to GitHub")
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD", capture=True)
    run("git", "fetch", "-q", "origin", check=False)
    before = run("git", "rev-parse", "-q", "--verify", f"origin/{branch}", check=False, capture=True)
    run("git", "push", "origin", branch)
    sha = run("git", "rev-parse", "HEAD", capture=True)

    step(f"Updating the website ({DOMAIN})")
    tok = token()
    if not (update_with_console(tok, branch, sha) or update_with_upload(tok, before, sha)):
        sys.exit("\n✗ Could not update the server copy. GitHub is updated. On PythonAnywhere open a Bash console "
                 f"once (Consoles tab), then re-run; or run there: cd {PA_DIR} && git pull")
    code, out = api("POST", f"webapps/{DOMAIN}/reload/", tok)
    if code != 200:
        sys.exit(f"\n✗ Reload failed ({code}): {out}")
    print("  web app reloaded")

    step("Checking the live site")
    for _ in range(10):
        try:
            with urllib.request.urlopen(f"https://{DOMAIN}/healthz", timeout=30, context=SSL) as r:
                print(f"  https://{DOMAIN}/healthz -> {r.read().decode().strip()}")
                print(f"\n✓ Done: GitHub and https://{DOMAIN} are at {sha[:10]}")
                return
        except Exception as e:
            last = e
            time.sleep(3)
    sys.exit(f"\n✗ The site did not answer after the reload ({last}). Check the Error log on the Web tab.")


if __name__ == "__main__":
    main()
