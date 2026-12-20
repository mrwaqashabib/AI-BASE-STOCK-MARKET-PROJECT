import hashlib
import io
import os
import re
import secrets
import smtplib
import sqlite3
import time
from email.message import EmailMessage

import qrcode
import streamlit as st

from validators import normalise_email, safe_str

DB_PATH = os.getenv("USERS_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db"))

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
APP_URL = os.getenv("APP_URL", "http://localhost:8501")

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{3,32}$")
RESET_TTL_SECONDS = 900  # 15 minutes
_DB_READY = False


def init_db(force: bool = False):
    """Create tables/columns once per process (safe to call on every rerun)."""
    global _DB_READY
    if _DB_READY and not force:
        return
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            pw_hash TEXT NOT NULL,
            pw_salt TEXT NOT NULL,
            reset_code TEXT,
            reset_token TEXT,
            reset_expires REAL
        )
    """)
    # Ensure columns exist if DB was created earlier
    for col, col_type in [("reset_code", "TEXT"), ("reset_token", "TEXT"), ("reset_expires", "REAL")]:
        try:
            c.execute(f"ALTER TABLE users ADD COLUMN {col} {col_type}")
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()
    _DB_READY = True


def _hash_password(password: str, salt_hex: str | None = None):
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return dk.hex(), salt.hex()


def _verify_password(password: str, pw_hash: str, pw_salt: str) -> bool:
    try:
        dk_hex, _ = _hash_password(password, pw_salt)
        return secrets.compare_digest(dk_hex, pw_hash or "")
    except (ValueError, TypeError):
        return False


def _send_reset_email(to_email: str, code: str, token: str) -> tuple[bool, str]:
    reset_link = f"{APP_URL}/?reset_token={token}"
    if not SMTP_USER or not SMTP_PASS:
        return False, f"SMTP not configured. Dev Code: **{code}** | Link: {reset_link}"
    msg = EmailMessage()
    msg["Subject"] = "Your Account Recovery Code"
    msg["From"] = SMTP_USER
    msg["To"] = to_email
    msg.set_content(
        f"Your 6-digit recovery code is: {code}\n\n"
        f"Or open this link directly (valid 15 minutes):\n{reset_link}"
    )
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.send_message(msg)
        return True, "6-digit recovery code sent to your email."
    except Exception as e:
        return False, f"Email failed: {e} | Code: {code}"


def _make_qr_bytes(data: str) -> bytes:
    img = qrcode.make(data)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _lookup_reset_token(token: str):
    """Return (id, username) for a valid, unexpired reset token else None."""
    token = safe_str(token)
    if not token:
        return None
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, username, reset_expires FROM users WHERE reset_token=?", (token,))
        row = c.fetchone()
        conn.close()
    except sqlite3.Error:
        return None
    if not row or not row[2] or time.time() > float(row[2]):
        return None
    return int(row[0]), row[1]


def _clear_reset_query():
    try:
        st.query_params.clear()
    except Exception:
        pass


def render_auth_panel():
    """Renders Login / Sign Up / Forgot Password (Email Code + QR Barcode) ONLY when requested."""
    init_db()
    st.markdown("## Account Login & Sign Up")
    if st.button("← Back to Live Page"):
        st.session_state["show_auth"] = False
        st.session_state.pop("reset_token", None)
        _clear_reset_query()
        st.rerun()

    # --- SECURE RESET LINK FLOW (?reset_token=...) ---
    token = safe_str(st.session_state.get("reset_token")) or safe_str(st.query_params.get("reset_token"))
    if token:
        valid = _lookup_reset_token(token)
        if not valid:
            st.error("This reset link is invalid or has expired. Request a new code below.")
            st.session_state.pop("reset_token", None)
        else:
            user_id, username = valid
            st.markdown("### Reset Password (secure link)")
            st.caption(f"Resetting password for **{username}**.")
            rp1 = st.text_input("New Password * (min 8 chars)", type="password", key="rp_pw1")
            rp2 = st.text_input("Confirm New Password *", type="password", key="rp_pw2")
            if st.button("Save New Password & Sign In", type="primary", width="stretch"):
                if len(rp1) < 8:
                    st.error("Password must be at least 8 characters.")
                elif rp1 != rp2:
                    st.error("Passwords do not match.")
                else:
                    pw_hash, pw_salt = _hash_password(rp1)
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    c.execute(
                        "UPDATE users SET pw_hash=?, pw_salt=?, reset_code=NULL, reset_token=NULL, reset_expires=NULL WHERE id=?",
                        (pw_hash, pw_salt, user_id),
                    )
                    conn.commit()
                    conn.close()
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = username
                    st.session_state["show_auth"] = False
                    st.session_state.pop("reset_token", None)
                    _clear_reset_query()
                    st.rerun()
            st.divider()

    tabs = st.tabs(["Login", "Sign Up", "Forgot Password (Code & QR)"])

    # --- LOGIN (SFA / Password Only — NO 2FA) ---
    with tabs[0]:
        login_id = st.text_input("Username or Email *", key="login_id")
        pw = st.text_input("Password *", type="password", key="login_pw")
        if st.button("Login", type="primary", width="stretch"):
            ident = safe_str(login_id)
            if not ident or not pw:
                st.error("Username/Email * and Password * are required.")
            else:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute(
                    "SELECT username, pw_hash, pw_salt FROM users WHERE username=? OR email=?",
                    (ident, ident.lower()),
                )
                row = c.fetchone()
                conn.close()
                if not row or not _verify_password(pw, row[1], row[2]):
                    st.error("Invalid username/email or password.")
                else:
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = row[0]
                    st.session_state["show_auth"] = False
                    st.rerun()

    # --- SIGN UP ---
    with tabs[1]:
        su_user = st.text_input("Username * (3-32 chars, letters/numbers/._-)", key="su_user")
        su_email = st.text_input("Email *", key="su_email")
        su_pw = st.text_input("Password * (min 8 chars)", type="password", key="su_pw")
        if st.button("Create Account", type="primary", width="stretch"):
            username_clean = safe_str(su_user)
            email_clean = normalise_email(su_email)
            if not username_clean or not email_clean or not su_pw:
                st.error("Username *, Email *, and Password * are required.")
            elif not USERNAME_RE.match(username_clean):
                st.error("Username must be 3-32 characters: letters, numbers, dot, underscore or dash.")
            elif len(su_pw) < 8:
                st.error("Password must be at least 8 characters.")
            else:
                pw_hash, pw_salt = _hash_password(su_pw)
                conn = None
                try:
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    c.execute(
                        "INSERT INTO users (username, email, pw_hash, pw_salt) VALUES (?, ?, ?, ?)",
                        (username_clean, email_clean, pw_hash, pw_salt),
                    )
                    conn.commit()
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = username_clean
                    st.session_state["show_auth"] = False
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("Username or Email already exists.")
                finally:
                    if conn is not None:
                        conn.close()

    # --- FORGOT PASSWORD: EMAIL CODE + QR BARCODE ---
    with tabs[2]:
        fp_email = st.text_input("Enter Your Registered Email *", key="fp_email")
        if st.button("Send Email Code & Generate QR", type="primary"):
            email_clean = normalise_email(fp_email)
            if not email_clean:
                st.error("Enter a valid email address.")
            else:
                code = f"{secrets.randbelow(1_000_000):06d}"
                token_new = secrets.token_urlsafe(24)
                expires = time.time() + RESET_TTL_SECONDS
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute(
                    "UPDATE users SET reset_code=?, reset_token=?, reset_expires=? WHERE email=?",
                    (code, token_new, expires, email_clean),
                )
                updated = c.rowcount
                conn.commit()
                conn.close()
                if updated:
                    ok, msg = _send_reset_email(email_clean, code, token_new)
                    st.success(msg) if ok else st.warning(msg)
                    st.session_state["fp_active_email"] = email_clean
                    st.session_state["fp_qr_data"] = f"{APP_URL}/?reset_token={token_new}&code={code}"
                else:
                    st.error("No account found with that email.")

        if st.session_state.get("fp_qr_data"):
            st.markdown("#### Scan QR Code with Your App")
            st.image(_make_qr_bytes(st.session_state["fp_qr_data"]), width=220)
            st.caption("Scan this QR code or enter the 6-digit code from your email below to access your account.")

            verify_code = st.text_input("Enter 6-Digit Email Code *", max_chars=6, key="fp_code_in")
            new_pw = st.text_input("New Password (optional — leave blank to just sign in)", type="password", key="fp_new_pw")
            if st.button("Verify Code & Access Account", type="primary"):
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute(
                    "SELECT id, username, reset_code, reset_expires FROM users WHERE email=?",
                    (st.session_state.get("fp_active_email", ""),),
                )
                row = c.fetchone()
                if not row or time.time() > (row[3] or 0) or not secrets.compare_digest(safe_str(verify_code), row[2] or ""):
                    conn.close()
                    st.error("Invalid or expired code.")
                elif new_pw and len(new_pw) < 8:
                    conn.close()
                    st.error("New password must be at least 8 characters (or leave it blank).")
                else:
                    if new_pw:
                        pw_hash, pw_salt = _hash_password(new_pw)
                        c.execute(
                            "UPDATE users SET pw_hash=?, pw_salt=?, reset_code=NULL, reset_token=NULL, reset_expires=NULL WHERE id=?",
                            (pw_hash, pw_salt, row[0]),
                        )
                    else:
                        c.execute(
                            "UPDATE users SET reset_code=NULL, reset_token=NULL, reset_expires=NULL WHERE id=?",
                            (row[0],),
                        )
                    conn.commit()
                    conn.close()
                    st.session_state["authenticated"] = True
                    st.session_state["auth_user"] = row[1]
                    st.session_state["show_auth"] = False
                    st.session_state.pop("fp_qr_data", None)
                    _clear_reset_query()
                    st.rerun()


def auth_sidebar_controls():
    """Shows Login/Sign Up button on the live page without blocking it."""
    init_db()
    # Auto-open recovery if user scanned QR link (?reset_token=...)
    qp_token = safe_str(st.query_params.get("reset_token"))
    if qp_token and not st.session_state.get("authenticated"):
        st.session_state["show_auth"] = True
        st.session_state["reset_token"] = qp_token

    with st.sidebar:
        st.divider()
        if st.session_state.get("authenticated"):
            st.success(f"Logged in: **{st.session_state.get('auth_user')}**")
            if st.button("Logout", width="stretch"):
                for k in ("authenticated", "auth_user", "show_auth", "reset_token"):
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            if st.button("Login / Sign Up", type="primary", width="stretch"):
                st.session_state["show_auth"] = True
                st.rerun()

    if st.session_state.get("show_auth") and not st.session_state.get("authenticated"):
        render_auth_panel()
        st.stop()
