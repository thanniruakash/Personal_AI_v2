"""Firebase ID-token verification for protected API routes.

Design principles (Phase 1):
- Fail-closed: if Firebase is not configured (no service-account credential,
  or the `firebase-admin` package is missing) every protected request is
  rejected with 401. The server never trusts a token it cannot verify.
- Identity is derived exclusively from the verified Firebase `uid`.
  No client-supplied user id, email, or custom claim is ever trusted.
- The default verifier is lazily initialized so the app can boot without
  credentials; only an authenticated request that reaches verification fails.

Credential sources (first match wins, never logged or echoed):
1. `FIREBASE_SERVICE_ACCOUNT_JSON` — the raw service-account JSON content
   (recommended for Render, where you set it as a secret env var).
2. `GOOGLE_APPLICATION_CREDENTIALS` — a file path to the service-account JSON.

The verifier is injectable (`set_verifier`) so unit tests can exercise the
token-parsing and 401 paths without a real Firebase project or network call.
"""

import json
import os

from fastapi import Header, HTTPException

# Injected verifier used only by tests; None means use the real Firebase path.
_verifier = None


def _credential_from_env(credentials_mod=None):
    """Build a Firebase Admin credential from environment, or return None.

    Never writes a temp file: `firebase_admin.credentials.Certificate` accepts
    the parsed service-account dict directly. Credential contents are never
    logged or included in any exception detail.

    `credentials_mod` is injectable for tests; defaults to firebase_admin.
    """
    if credentials_mod is None:
        from firebase_admin import credentials as credentials_mod

    # 1) Raw JSON content (preferred on Render).
    raw_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")
    if raw_json and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
        except Exception:
            raise HTTPException(
                status_code=401,
                detail="Server authentication is not configured.",
            )
        if not isinstance(parsed, dict) or not parsed.get("project_id") or not parsed.get("private_key"):
            raise HTTPException(
                status_code=401,
                detail="Server authentication is not configured.",
            )
        try:
            return credentials_mod.Certificate(parsed)
        except Exception:
            raise HTTPException(
                status_code=401,
                detail="Server authentication is not configured.",
            )

    # 2) File-path fallback.
    cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")
    if cred_path and os.path.exists(cred_path):
        try:
            return credentials_mod.Certificate(cred_path)
        except Exception:
            raise HTTPException(
                status_code=401,
                detail="Server authentication is not configured.",
            )

    return None


def _default_verifier(token: str) -> str:
    """Verify a Firebase ID token and return the authenticated uid.

    Raises HTTPException(401) on any failure (fail-closed).
    """
    # Lazily import so the app boots even before the dependency is installed.
    try:
        import firebase_admin
        from firebase_admin import auth as fb_auth
    except Exception as exc:  # package missing
        raise HTTPException(
            status_code=401,
            detail="Server authentication is not configured.",
        ) from exc

    try:
        if not firebase_admin._apps:
            cred = _credential_from_env()
            if cred is None:
                raise HTTPException(
                    status_code=401,
                    detail="Server authentication is not configured.",
                )
            firebase_admin.initialize_app(cred)
        decoded = fb_auth.verify_id_token(token, check_revoked=True)
    except HTTPException:
        raise
    except Exception as exc:
        # Invalid signature, expired, revoked, malformed, or network failure.
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
        ) from exc

    uid = decoded.get("uid")
    if not uid:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
        )
    return uid


def set_verifier(verifier):
    """Override the token verifier. Pass None to restore the default.

    For tests only; production never calls this.
    """
    global _verifier
    _verifier = verifier


def get_verifier():
    return _verifier or _default_verifier


def get_current_user(authorization: str | None = Header(default=None)) -> str:
    """FastAPI dependency: extract the Bearer ID token and return the uid."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing authentication token.")

    token = authorization[len("Bearer "):].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing authentication token.")

    return get_verifier()(token)
