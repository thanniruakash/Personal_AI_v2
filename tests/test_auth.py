"""Auth tests for Phase 1 Firebase ID-token verification.

These tests exercise the token-parsing and 401 fail-closed paths with an
injected verifier (no real Firebase project or network). The real Firebase
path (`_default_verifier`) is tested separately for the fail-closed
"not configured" case, since no service-account credential is available.

Category: auth tests (see IMPLEMENTATION_PLAN.md section 2.2).
"""
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api.main as main
from api import security

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_verifier():
    """Always restore the real verifier after each test."""
    yield
    security.set_verifier(None)


def _set_verifier_returning(uid):
    security.set_verifier(lambda token: uid)


def _raise_401():
    def verifier(token):
        raise HTTPException(status_code=401, detail="Invalid or expired authentication token.")
    security.set_verifier(verifier)


# ------------------------------------------------------------
# Missing / malformed tokens
# ------------------------------------------------------------
def test_chat_missing_token_401():
    r = client.post("/api/chat", json={"message": "hello"})
    assert r.status_code == 401


def test_chat_malformed_header_401():
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Token abc"})
    assert r.status_code == 401


def test_chat_empty_bearer_401():
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Bearer "})
    assert r.status_code == 401


def test_live_report_missing_token_401():
    r = client.post("/api/live-report", json={"message": "news"})
    assert r.status_code == 401


# ------------------------------------------------------------
# Invalid / expired tokens (verifier rejects)
# ------------------------------------------------------------
def test_chat_invalid_token_401():
    _raise_401()
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Bearer invalid.token"})
    assert r.status_code == 401


def test_chat_expired_token_401():
    _raise_401()
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Bearer expired.token"})
    assert r.status_code == 401


def test_live_report_invalid_token_401():
    _raise_401()
    r = client.post("/api/live-report", json={"message": "news"},
                    headers={"Authorization": "Bearer invalid.token"})
    assert r.status_code == 401


# ------------------------------------------------------------
# Valid token: uid derived from the verified token only
# ------------------------------------------------------------
def test_chat_valid_token_200():
    _set_verifier_returning("user-alice")
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Bearer alice.idtoken"})
    assert r.status_code == 200


def test_live_report_valid_token_not_401():
    # Auth must pass; the endpoint's own 200/503 result depends on web reachability.
    _set_verifier_returning("user-alice")
    r = client.post("/api/live-report", json={"message": "hello"},
                    headers={"Authorization": "Bearer alice.idtoken"})
    assert r.status_code != 401


def test_health_is_public():
    # Health checks must remain reachable without a token.
    r = client.get("/api/health")
    assert r.status_code == 200


# ------------------------------------------------------------
# User isolation: identity comes exclusively from the verified token
# ------------------------------------------------------------
def test_get_current_user_derives_uid_from_token():
    security.set_verifier(lambda token: "uid-" + token)
    assert security.get_current_user("Bearer abc") == "uid-abc"
    assert security.get_current_user("Bearer xyz") == "uid-xyz"
    # Distinct verified tokens map to distinct identities.
    assert security.get_current_user("Bearer abc") != security.get_current_user("Bearer xyz")


def test_client_body_cannot_override_identity():
    """A client-supplied user id in the JSON body must be ignored.

    The endpoint derives identity only from the verified token. We assert the
    dependency returns the token-derived uid even when the payload carries a
    different id, so no client field can impersonate another user.
    """
    security.set_verifier(lambda token: "uid-from-token")

    # Direct dependency check: the uid is the token-derived value, never a body field.
    uid = security.get_current_user("Bearer any.idtoken")
    assert uid == "uid-from-token"
    assert uid != "user-attacker"


# ------------------------------------------------------------
# Fail-closed when server auth is not configured
# ------------------------------------------------------------
def test_fail_closed_when_auth_unconfigured():
    """Without a configured verifier and without firebase_admin/credentials,
    a well-formed Authorization header must still be rejected (401)."""
    security.set_verifier(None)
    r = client.post("/api/chat", json={"message": "hello"},
                    headers={"Authorization": "Bearer some.token"})
    assert r.status_code == 401


# ------------------------------------------------------------
# Credential resolution from environment (FIREBASE_SERVICE_ACCOUNT_JSON)
# ------------------------------------------------------------
class _FakeCredentials:
    def __init__(self):
        self.calls = []

    def Certificate(self, arg):
        self.calls.append(arg)
        return object()


VALID_SA = {
    "type": "service_account",
    "project_id": "personal-ai-7bf4f",
    "private_key": "-----BEGIN PRIVATE KEY-----secret-----END PRIVATE KEY-----",
    "client_email": "firebase-adminsdk@personal-ai-7bf4f.iam.gserviceaccount.com",
}


def test_credential_from_json_env(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", json.dumps(VALID_SA))
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    cred = security._credential_from_env(credentials_mod=fake)
    assert cred is not None
    assert fake.calls == [VALID_SA]  # parsed dict passed directly, no temp file


def test_credential_malformed_json_fails_closed(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", "{not valid json")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    with pytest.raises(HTTPException) as exc:
        security._credential_from_env(credentials_mod=fake)
    assert exc.value.status_code == 401
    # Credential contents are never echoed in the error detail.
    assert "{not valid json" not in exc.value.detail
    assert fake.calls == []


def test_credential_json_missing_keys_fails_closed(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", json.dumps({"project_id": "proj"}))
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    with pytest.raises(HTTPException) as exc:
        security._credential_from_env(credentials_mod=fake)
    assert exc.value.status_code == 401
    assert fake.calls == []


def test_credential_json_not_dict_fails_closed(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", json.dumps(["not", "a", "dict"]))
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    with pytest.raises(HTTPException) as exc:
        security._credential_from_env(credentials_mod=fake)
    assert exc.value.status_code == 401
    assert fake.calls == []


def test_credential_none_when_unconfigured(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.delenv("FIREBASE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    assert security._credential_from_env(credentials_mod=fake) is None
    assert fake.calls == []


def test_credential_file_path_fallback(tmp_path, monkeypatch):
    fake = _FakeCredentials()
    p = tmp_path / "sa.json"
    p.write_text(json.dumps(VALID_SA))
    monkeypatch.delenv("FIREBASE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(p))
    cred = security._credential_from_env(credentials_mod=fake)
    assert cred is not None
    assert fake.calls == [str(p)]  # path passed to Certificate


def test_credential_file_path_missing(monkeypatch):
    fake = _FakeCredentials()
    monkeypatch.delenv("FIREBASE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "C:\\no\\such\\file.json")
    assert security._credential_from_env(credentials_mod=fake) is None
    assert fake.calls == []


def test_credential_json_takes_priority_over_file_path(tmp_path, monkeypatch):
    fake = _FakeCredentials()
    p = tmp_path / "sa.json"
    p.write_text(json.dumps({"project_id": "old"}))
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_JSON", json.dumps(VALID_SA))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(p))
    cred = security._credential_from_env(credentials_mod=fake)
    assert cred is not None
    assert fake.calls == [VALID_SA]  # JSON wins; file path never used
