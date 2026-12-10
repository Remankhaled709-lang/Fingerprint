"""Encryption at rest for Fingerprint's health data (AES-256-GCM).

What is encrypted: the self-reported diagnosis, the typing features of every test and monitoring window, the
tapping counts (and the scores of the old typing-only model in older rows). Names, emails and public stories are
not (login needs the email).

Design
- AES-256-GCM (authenticated encryption): confidentiality + tamper detection in one step.
- A fresh random 96-bit nonce for every value, so equal values never look equal in the database.
- Associated data binds each ciphertext to its table, column and owner ("tests.feats:user=7").
  Copying an encrypted value into another user's row (or another column) makes decryption fail.
- The 256-bit key comes from the FINGERPRINT_DATA_KEY environment variable and is never stored
  in the database, so a stolen database file or backup is unreadable without it.
- This protects data at rest. The running server holds the key, so it is not end-to-end encryption.

Stored format: "enc1:" + base64(nonce || ciphertext || 16-byte tag), ciphertext = AES-GCM(JSON(value)).
"""
import base64
import json
import os
import secrets
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PREFIX = "enc1:"


class TamperedError(ValueError):
    """The value was modified, moved to another row, or encrypted with a different key."""


def load_key(production, key_file):
    """32-byte key from FINGERPRINT_DATA_KEY (base64). In development a key file is created once."""
    k = os.environ.get("FINGERPRINT_DATA_KEY")
    if not k:
        if production:
            raise RuntimeError("Set the FINGERPRINT_DATA_KEY environment variable in production "
                               "(generate one with: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\").")
        key_file = Path(key_file)
        if not key_file.exists():
            key_file.write_text(secrets.token_urlsafe(32))
        k = key_file.read_text().strip()
    k = k.replace("-", "+").replace("_", "/")   # accept both URL-safe and standard base64
    try:
        key = base64.b64decode(k + "=" * (-len(k) % 4))
    except ValueError:
        key = b""
    if len(key) != 32:
        raise RuntimeError("FINGERPRINT_DATA_KEY must decode to exactly 32 bytes (AES-256).")
    return key


class Vault:
    def __init__(self, key: bytes):
        self._aes = AESGCM(key)

    @staticmethod
    def context(table, column, user_id):
        return f"{table}.{column}:user={user_id}".encode()

    def encrypt(self, value, table, column, user_id):
        if value is None:
            return None
        nonce = os.urandom(12)
        ct = self._aes.encrypt(nonce, json.dumps(value).encode(), self.context(table, column, user_id))
        return PREFIX + base64.b64encode(nonce + ct).decode()

    def decrypt(self, stored, table, column, user_id):
        if stored is None:
            return None
        if not (isinstance(stored, str) and stored.startswith(PREFIX)):
            raise TamperedError(f"{table}.{column} is not encrypted")
        raw = base64.b64decode(stored[len(PREFIX):])
        try:
            return json.loads(self._aes.decrypt(raw[:12], raw[12:], self.context(table, column, user_id)))
        except InvalidTag:
            raise TamperedError(f"{table}.{column} failed its integrity check") from None

    @staticmethod
    def is_encrypted(stored):
        return isinstance(stored, str) and stored.startswith(PREFIX)
