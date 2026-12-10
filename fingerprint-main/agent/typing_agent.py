#!/usr/bin/env python3
"""
Fingerprint background typing agent.

Runs on YOUR laptop and measures how you type all day, in every app. It is started by you,
prints what it is doing, and stops when you press Ctrl+C or close the window.

PRIVACY BY DESIGN
  * It never stores or sends WHICH key you pressed, only: left hand / right hand / space,
    when the key went down and when it came up.  Your text cannot be reconstructed.
  * Nothing is written to disk. Data is sent to YOUR Fingerprint server in chunks of 200 keystrokes.
  * Keystrokes made while Ctrl / Alt / Win are held (shortcuts) are ignored.
  * Pause / resume anytime with  Ctrl+Alt+P  (use it before typing passwords).
"""
import argparse, json, os, queue, ssl, threading, time, urllib.error, urllib.request

try:  # Python from python.org on macOS ships without root certificates -> use certifi's bundle when available
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

CHUNK = 200                 # keystrokes per window (same as the model's training windows)
IDLE_RESET = 120.0          # seconds of inactivity after which an unfinished window is dropped
LEFT = set("qwertasdfgzxcvb12345")
RIGHT = set("yuiophjklnm67890,.;'/-")


def hand_of(ch):
    if ch == " ":
        return "S"
    return "L" if ch in LEFT else "R" if ch in RIGHT else None


class Collector:
    """Turns raw press/release callbacks into {h, d, u} events (timings in ms). Pure logic: testable."""

    def __init__(self, emit):
        self.emit, self.down, self.buf = emit, {}, []
        self.paused, self.mods, self.last_u = False, 0, 0.0
        self.lock = threading.Lock()

    def press(self, ident, ch, t):                 # ch: a-z, 0-9, punctuation or " "; t: seconds
        with self.lock:
            if self.paused or self.mods or ident in self.down:
                return
            h = hand_of(ch)
            if h:
                self.down[ident] = (t, h)

    def release(self, ident, t):
        with self.lock:
            d = self.down.pop(ident, None)
            if not d or not 0 < t - d[0] < 2.0:
                return
            if self.buf and d[0] - self.last_u > IDLE_RESET:
                self.buf.clear()                   # keep each window inside one continuous typing burst
            self.last_u = t
            self.buf.append({"h": d[1], "d": round(d[0] * 1000, 2), "u": round(t * 1000, 2)})
            if len(self.buf) >= CHUNK:
                chunk, self.buf = self.buf[:CHUNK], self.buf[CHUNK:]
                self.emit(chunk)

    def modifier(self, down):
        with self.lock:
            self.mods = max(0, self.mods + (1 if down else -1))


class Sender(threading.Thread):
    def __init__(self, server, token, collector):
        super().__init__(daemon=True)
        self.url, self.token, self.col, self.q, self.sent = server.rstrip("/"), token, collector, queue.Queue(maxsize=100), 0

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Agent-Token": self.token})
        with urllib.request.urlopen(req, timeout=15, context=SSL_CTX) as r:
            return json.loads(r.read())

    def submit(self, chunk):
        try:
            self.q.put_nowait(chunk)
        except queue.Full:
            print("  queue full, dropping oldest data")
            self.q.get_nowait(); self.q.put_nowait(chunk)

    def run(self):
        last_ping, pending = 0.0, None
        while True:
            try:
                if time.time() - last_ping > 30:
                    self.post("/api/agent/ping", {"paused": self.col.paused}); last_ping = time.time()
                if pending is None:
                    pending = self.q.get(timeout=2)
                r = self.post("/api/agent/ingest", {"events": pending})
                self.sent += 1
                print(f"  window #{self.sent} sent ({r.get('windows', 0)} usable) at {time.strftime('%H:%M:%S')}", flush=True)
                pending = None
            except queue.Empty:
                pass
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    print("!! The server rejected the token. Generate a new one on the Monitor page."); os._exit(1)
                print(f"  server error {e.code}, retrying…"); time.sleep(5)
            except Exception as e:
                why = getattr(e, "reason", e)
                print("  server unreachable, retrying…", type(e).__name__, "-", why)
                if "CERTIFICATE_VERIFY_FAILED" in str(why):
                    print("  -> fix: pip install certifi   (or run 'Install Certificates.command' in your Python folder)")
                time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description="Fingerprint background typing agent")
    ap.add_argument("--server", default=os.environ.get("FINGERPRINT_SERVER", "http://127.0.0.1:5000"))
    ap.add_argument("--token", default=os.environ.get("FINGERPRINT_TOKEN"))
    a = ap.parse_args()
    token = a.token or input("Paste your agent token (from the Monitor page): ").strip()
    from pynput import keyboard

    sender_box = {}
    col = Collector(lambda chunk: sender_box["s"].submit(chunk))
    sender = sender_box["s"] = Sender(a.server, token, col)
    sender.start()
    MODS = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r, keyboard.Key.alt, keyboard.Key.alt_l,
            keyboard.Key.alt_r, keyboard.Key.alt_gr, keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r}
    heldmods = set()

    def to_char(key):
        if key == keyboard.Key.space:
            return " "
        if isinstance(key, keyboard.KeyCode):
            vk = getattr(key, "vk", None)
            if os.name == "nt" and vk and (0x41 <= vk <= 0x5A or 0x30 <= vk <= 0x39):
                return chr(vk).lower()            # physical key, works with the Arabic layout too
            if key.char and key.char.isascii():
                return key.char.lower()
        return None

    def on_press(key):
        if key in MODS:
            if key not in heldmods:
                heldmods.add(key); col.modifier(True)
            return
        col.press(key, to_char(key), time.monotonic())

    def on_release(key):
        if key in MODS:
            if key in heldmods:
                heldmods.discard(key); col.modifier(False)
            return
        col.release(key, time.monotonic())

    def toggle():
        col.paused = not col.paused
        print("  ⏸  PAUSED" if col.paused else "  ▶  RECORDING", flush=True)

    print("=" * 62)
    print(" Fingerprint agent is RUNNING  ->", a.server)
    print(" Recording ONLY timing + left/right/space (never which key).")
    print(" Ctrl+Alt+P = pause/resume      Ctrl+C = quit")
    print("=" * 62)
    hk = keyboard.GlobalHotKeys({"<ctrl>+<alt>+p": toggle}); hk.start()
    with keyboard.Listener(on_press=on_press, on_release=on_release) as L:
        try:
            L.join()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
