"""Phase 2: Powerful mode (FreeLLMAPI gateway) tests.

Covers the full contract of the powerful path:
  * successful gateway streaming (real freellm_stream + mocked urllib),
  * missing configuration (Render-safe) -> transparent Gemini fallback,
  * connection refused -> Gemini fallback,
  * HTTP 401 -> Gemini fallback,
  * mid-stream gateway failure -> partial answer kept, no restart,
  * both providers failing -> error event,
  * API-key secrecy (key travels only in the Authorization header and never
    appears in the request body, SSE events, or done payload),
  * get_freellm_config() resolution order (env var -> OpenCode auth store -> None).

All network interaction is mocked with in-test fakes. No live gateway, no
live API key, and no access to the real OpenCode auth file (OPENCODE_AUTH_FILE
is always redirected to a temp path in the resolver unit tests).
"""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from urllib.error import HTTPError, URLError

import api.main as main
from api import security

client = TestClient(main.app)

_ORIG_GEMINI_CLIENTS = main.gemini_clients

_FAKE_KEY = "FAKE-SECRET-KEY-DO-NOT-LEAK"
_FAKE_CONFIG = {
    "key": _FAKE_KEY,
    "base_url": "http://127.0.0.1:9/v1",
    "model": "auto",
    "timeout": 5,
}


@pytest.fixture(autouse=True)
def _reset_stream_state():
    """Auth on + pristine streaming state for every test; restore afterwards."""
    security.set_verifier(lambda token: "user-alice")
    main.gemini_clients = _ORIG_GEMINI_CLIENTS
    yield
    security.set_verifier(None)
    main.gemini_clients = _ORIG_GEMINI_CLIENTS


# ------------------------------------------------------------
# Fakes
# ------------------------------------------------------------
class _FakeStream:
    """Provider-like Gemini chunk iterator (same surface as test_streaming)."""

    def __init__(self, texts, raise_at=None):
        self.texts = list(texts)
        self.raise_at = raise_at

    def __iter__(self):
        i = 0
        while i < len(self.texts):
            if self.raise_at is not None and i + 1 == self.raise_at:
                raise RuntimeError("provider stream interrupted")
            yield SimpleNamespace(text=self.texts[i])
            i += 1


def _fake_gemini_client(stream):
    return SimpleNamespace(
        models=SimpleNamespace(
            generate_content_stream=lambda model=None, contents=None: stream
        )
    )


def _sse_lines(chunks, fail_after=None):
    """Build raw OpenAI-style SSE bytes for the gateway response body."""
    lines = [
        b'data: {"choices": [{"delta": {"content": '
        + json.dumps(c).encode("utf-8")
        + b"}}]}\n"
        for c in chunks
    ]
    lines.append(b"data: [DONE]\n")
    return lines


class _FakeGatewayResponse:
    """File-like iterator over SSE lines, like urllib's http.client response."""

    def __init__(self, lines, fail_after=None):
        self._lines = list(lines)
        self.fail_after = fail_after
        self.closed = False

    def __iter__(self):
        for i, line in enumerate(self._lines):
            yield line
            if self.fail_after is not None and i + 1 == self.fail_after:
                raise RuntimeError("gateway stream broken")

    def close(self):
        self.closed = True


def _sse_events(resp):
    events = []
    for block in resp.text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event = "message"
        data = ""
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if not data:
            continue
        events.append((event, json.loads(data)))
    return events


def _post_chat(payload):
    r = client.post("/api/chat", json=payload,
                    headers={"Authorization": "Bearer alice.idtoken"})
    assert r.status_code == 200
    return _sse_events(r)


# ------------------------------------------------------------
# Successful gateway streaming (mocked at the urllib boundary)
# ------------------------------------------------------------
def test_powerful_success_streams_chunks_in_provider_order():
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeGatewayResponse(_sse_lines(["Hi ", "there", "!"]))

    main.gemini_clients = []  # fallback must not be needed here

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    names = [e[0] for e in events]
    assert names[0] == "meta"
    assert events[0][1]["source"] == "powerful"
    assert names[1] == "status"
    assert events[1][1]["phase"] == "powerful-streaming"
    assert names[-1] == "done"
    assert names.count("done") == 1

    # Each provider chunk becomes its own SSE event, in order.
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["Hi ", "there", "!"]

    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["answer"] == "Hi there!"
    assert done["source"] == "powerful"
    assert done["fallback"] is False
    assert "gemini_key" not in done
    # No fallback phase was ever emitted.
    assert all(e[1].get("phase") != "gemini-fallback" for e in events if e[0] == "status")

    # Request shape: OpenAI-compatible streaming call to /chat/completions.
    req = captured["request"]
    assert str(req.full_url) == "http://127.0.0.1:9/v1/chat/completions"
    assert req.get_method() == "POST"
    assert captured["timeout"] == 5
    body = json.loads(req.data.decode("utf-8"))
    assert body["stream"] is True
    assert body["model"] == "auto"
    assert body["messages"][-1] == {"role": "user", "content": "hi"}
    assert body["messages"][0]["role"] == "system"


# ------------------------------------------------------------
# Missing configuration (e.g. Render): empty stream -> Gemini fallback
# ------------------------------------------------------------
def test_powerful_no_config_falls_back_to_gemini():
    main.gemini_clients = [
        ("FAKE", _fake_gemini_client(_FakeStream(["from gemini"])))
    ]

    with patch("api.main.get_freellm_config", return_value=None):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    statuses = [e[1] for e in events if e[0] == "status"]
    assert any(s.get("phase") == "gemini-fallback" for s in statuses)
    assert any(s.get("fallback") is True for s in statuses)

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["answer"] == "from gemini"
    assert done[0]["source"] == "gemini"
    assert done[0]["fallback"] is True
    assert done[0]["gemini_key"] == "FAKE"
    assert [e[0] for e in events].count("error") == 0


# ------------------------------------------------------------
# Connection refused (gateway not reachable) -> Gemini fallback
# ------------------------------------------------------------
def test_powerful_connection_refused_falls_back_to_gemini():
    main.gemini_clients = [
        ("FAKE", _fake_gemini_client(_FakeStream(["gemini rescue"])))
    ]

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen",
               side_effect=URLError("Connection refused")):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    # No gateway chunk reached the client before the fallback.
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["gemini rescue"]
    assert any(s.get("phase") == "gemini-fallback"
               for s in (e[1] for e in events if e[0] == "status"))

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["answer"] == "gemini rescue"
    assert done[0]["source"] == "gemini"
    assert done[0]["fallback"] is True


# ------------------------------------------------------------
# HTTP 401 (bad/expired key) -> Gemini fallback, no partial text
# ------------------------------------------------------------
def test_powerful_401_falls_back_to_gemini():
    main.gemini_clients = [
        ("FAKE", _fake_gemini_client(_FakeStream(["gemini after 401"])))
    ]

    def fake_urlopen(request, timeout=None):
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["gemini after 401"]

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["source"] == "gemini"
    assert done[0]["fallback"] is True
    assert [e[0] for e in events].count("error") == 0


# ------------------------------------------------------------
# Mid-stream gateway failure: partial answer is kept, no restart
# ------------------------------------------------------------
def test_powerful_mid_stream_failure_keeps_partial_answer():
    main.gemini_clients = []  # even if fallback were triggered, nothing there

    # Two chunks arrive, then the gateway connection breaks.
    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen",
               return_value=_FakeGatewayResponse(_sse_lines(["par", "tial"]),
                                                 fail_after=2)):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["par", "tial"]

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["answer"] == "partial"
    assert done[0]["source"] == "powerful"
    assert done[0]["fallback"] is False
    assert done[0].get("partial") is True
    # No Gemini fallback phase: a restart would duplicate the text already sent.
    assert all(s.get("phase") != "gemini-fallback"
               for s in (e[1] for e in events if e[0] == "status"))
    assert [e[0] for e in events].count("error") == 0


# ------------------------------------------------------------
# Both providers failing -> single error event
# ------------------------------------------------------------
def test_powerful_gateway_down_and_gemini_empty_emits_error():
    main.gemini_clients = []

    with patch("api.main.get_freellm_config", return_value=None), \
         patch("api.main.gemini_stream", lambda *a, **k: iter([])):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    errors = [e[1] for e in events if e[0] == "error"]
    assert len(errors) == 1
    assert [e[0] for e in events].count("done") == 0


# ------------------------------------------------------------
# API-key secrecy
# ------------------------------------------------------------
def test_powerful_key_stays_in_authorization_header_only():
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["request"] = request
        return _FakeGatewayResponse(_sse_lines(["safe"]))

    main.gemini_clients = []

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen", side_effect=fake_urlopen):
        events = _post_chat({"message": "hi", "mode": "powerful"})

    req = captured["request"]
    # The key is sent — and only sent — in the Authorization header.
    assert req.get_header("Authorization") == "Bearer " + _FAKE_KEY
    assert _FAKE_KEY not in req.data.decode("utf-8")
    # Key material never appears anywhere in the SSE stream the client sees.
    wire_text = json.dumps(events, ensure_ascii=False)
    assert _FAKE_KEY not in wire_text


# ------------------------------------------------------------
# get_freellm_config resolution order
# ------------------------------------------------------------
def _write_auth_file(path, key):
    path.write_text(
        json.dumps({"freellmapi": {"key": key}}), encoding="utf-8")
    return str(path)


def test_config_env_var_takes_priority(monkeypatch, tmp_path):
    auth = _write_auth_file(tmp_path / "auth.json", "file-key")
    monkeypatch.setenv("OPENCODE_AUTH_FILE", auth)
    monkeypatch.setenv("FREELLMAPI_API_KEY", "env-key")
    monkeypatch.delenv("FREELLMAPI_BASE_URL", raising=False)
    monkeypatch.delenv("FREELLMAPI_MODEL", raising=False)
    monkeypatch.delenv("FREELLMAPI_TIMEOUT", raising=False)

    cfg = main.get_freellm_config()
    assert cfg is not None
    assert cfg["key"] == "env-key"
    # Defaults for a local deployment.
    assert cfg["base_url"] == "http://127.0.0.1:31415/v1"
    assert cfg["model"] == "auto"
    assert cfg["timeout"] == 60


def test_config_falls_back_to_opencode_auth_file(monkeypatch, tmp_path):
    auth = _write_auth_file(tmp_path / "auth.json", "file-key")
    monkeypatch.setenv("OPENCODE_AUTH_FILE", auth)
    monkeypatch.delenv("FREELLMAPI_API_KEY", raising=False)

    cfg = main.get_freellm_config()
    assert cfg is not None
    assert cfg["key"] == "file-key"


def test_config_none_when_no_key_available(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENCODE_AUTH_FILE", str(tmp_path / "missing.json"))
    monkeypatch.delenv("FREELLMAPI_API_KEY", raising=False)

    assert main.get_freellm_config() is None


# ------------------------------------------------------------
# Provider isolation: Powerful must never consult local knowledge,
# the calculator, or the auto routing — even for messages that the
# clock/calculator intercepts would normally grab, and even when both
# providers fail.
# ------------------------------------------------------------
def test_powerful_never_calls_local_calculator_or_auto():
    """Regression: the production symptom was a strong local-knowledge match
    ("Explain Python loops…") returned with source 'local' for a powerful
    request. The powerful path must never reach local_answer(),
    calculation_answer(), or the auto routing block (which starts at
    local_answer and would otherwise stream via stream_auto)."""
    main.gemini_clients = []
    calls = {"local": 0, "calc": 0}

    def local_spy(message):
        calls["local"] += 1
        raise AssertionError("local_answer() was called inside a powerful request")

    def calc_spy(message):
        calls["calc"] += 1
        raise AssertionError("calculation_answer() was called inside a powerful request")

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen",
               return_value=_FakeGatewayResponse(_sse_lines(["loop answer"]))), \
         patch("api.main.local_answer", local_spy), \
         patch("api.main.calculation_answer", calc_spy):
        events = _post_chat(
            {"message": "Explain Python loops with an example.", "mode": "powerful"})

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["source"] == "powerful"
    assert done[0]["fallback"] is False
    assert calls == {"local": 0, "calc": 0}
    # No event in the stream may label a local answer as a Powerful response.
    assert all(p.get("source") != "local" for _, p in events)


def test_powerful_clock_like_message_is_not_intercepted_by_system_clock():
    # Precondition: the message WOULD be intercepted by the server-clock
    # path in any other mode.
    assert main.current_datetime_answer("What time is it right now?") is not None

    main.gemini_clients = []
    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen",
               return_value=_FakeGatewayResponse(_sse_lines(["gateway time answer"]))):
        r = client.post(
            "/api/chat",
            json={"message": "What time is it right now?", "mode": "powerful"},
            headers={"Authorization": "Bearer alice.idtoken"})

    assert r.status_code == 200
    # A system-clock intercept would return plain JSON; powerful must stream.
    assert "text/event-stream" in r.headers.get("content-type", "")
    events = _sse_events(r)
    assert events[0][0] == "meta" and events[0][1]["source"] == "powerful"
    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["source"] == "powerful"
    assert "system_clock" not in r.text


def test_powerful_calculator_message_is_not_intercepted_by_calculator():
    # Precondition: the message WOULD be intercepted by the calculator
    # path in any other mode.
    assert main.calculator.ask("2 + 2") is not None

    main.gemini_clients = []
    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen",
               return_value=_FakeGatewayResponse(_sse_lines(["gateway says 4"]))):
        r = client.post(
            "/api/chat",
            json={"message": "2 + 2", "mode": "powerful"},
            headers={"Authorization": "Bearer alice.idtoken"})

    assert r.status_code == 200
    assert "text/event-stream" in r.headers.get("content-type", "")
    events = _sse_events(r)
    assert events[0][0] == "meta" and events[0][1]["source"] == "powerful"
    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["source"] == "powerful"
    assert "calculator" not in r.text


def test_powerful_both_providers_fail_emits_error_without_local_fallback():
    main.gemini_clients = []

    def local_spy(message):
        raise AssertionError("local_answer() was called inside a powerful request")

    with patch("api.main.get_freellm_config", return_value=None), \
         patch("api.main.gemini_stream", lambda *a, **k: iter([])), \
         patch("api.main.local_answer", local_spy):
        events = _post_chat(
            {"message": "Explain Python loops with an example.", "mode": "powerful"})

    assert [e[0] for e in events].count("error") == 1
    assert [e[0] for e in events].count("done") == 0
    # A clear error, never a local-knowledge answer masquerading as Powerful.
    for _, payload in events:
        assert payload.get("source") != "local"


def test_powerful_provider_order_gateway_first_gemini_only_when_gateway_fails():
    order = []
    main.gemini_clients = []

    def gemini_spy(message, history, local_context=None):
        order.append("gemini")
        return iter([("gemini rescue", "FAKE")])

    # Case 1: healthy gateway -> Gemini must never be consulted.
    def ok_urlopen(request, timeout=None):
        order.append("gateway")
        return _FakeGatewayResponse(_sse_lines(["g"]))

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen", side_effect=ok_urlopen), \
         patch("api.main.gemini_stream", gemini_spy):
        events = _post_chat({"message": "hi", "mode": "powerful"})
    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["source"] == "powerful" and done["fallback"] is False
    assert order == ["gateway"]

    # Case 2: gateway refuses the connection -> gateway attempted first,
    # then Gemini (fallback), and only then.
    order.clear()

    def refused_urlopen(request, timeout=None):
        order.append("gateway")
        raise URLError("Connection refused")

    with patch("api.main.get_freellm_config", return_value=dict(_FAKE_CONFIG)), \
         patch("urllib.request.urlopen", side_effect=refused_urlopen), \
         patch("api.main.gemini_stream", gemini_spy):
        events = _post_chat({"message": "hi", "mode": "powerful"})
    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["source"] == "gemini" and done["fallback"] is True
    assert order == ["gateway", "gemini"]
