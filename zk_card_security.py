import base64
import hashlib
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def _derive_user_key(user_pin: str, salt: bytes) -> bytes:
    """Derives a 256-bit key ONLY from the user's secret PIN (never stored on server)."""
    return hashlib.pbkdf2_hmac("sha256", user_pin.encode("utf-8"), salt, 200_000, dklen=32)


def encrypt_card_zero_knowledge(card_number: str, exp_month: int, exp_year: int, user_pin: str) -> dict:
    """
    Encrypts card details using a key derived from the user's Vault PIN.
    - Company owner / DB admin CANNOT decrypt without the user's PIN.
    - CVV is NEVER accepted or stored.
    - Returns ciphertext for storage + one-way commitment hash for blockchain.
    """
    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = _derive_user_key(user_pin, salt)

    payload = f"{card_number}|{exp_month:02d}|{exp_year}".encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, payload, associated_data=None)

    # One-way commitment hash for blockchain (irreversible, tamper-evident)
    commitment = hashlib.sha256(salt + nonce + ciphertext).hexdigest()

    return {
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        "card_commitment": commitment,
        "last4": card_number[-4:],
    }


def decrypt_card_with_user_pin(salt_b64: str, nonce_b64: str, ciphertext_b64: str, user_pin: str) -> str:
    """Only succeeds if the user provides the exact Vault PIN."""
    salt = base64.b64decode(salt_b64)
    nonce = base64.b64decode(nonce_b64)
    ciphertext = base64.b64decode(ciphertext_b64)
    key = _derive_user_key(user_pin, salt)
    plaintext = AESGCM(key).decrypt(nonce, ciphertext, associated_data=None)
    return plaintext.decode("utf-8")
