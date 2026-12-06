"""Phase 2 streaming tests: genuine incremental chunk delivery, activity
status events, final-answer normalization on `done`, and error/fallback
behavior.

All Gemini provider interaction is faked by replacing main.gemini_clients with
fake clients whose models.generate_content_stream yields provider-like objects
(the same surface the code uses: an iterator of items with a .text attribute).
No network and no real SDK required.

Category: streaming tests (see IMPLEMENTATION_PLAN.md Phase 2).
"""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as main
from api import security

client = TestClient(main.app)

_ORIG_GEMINI_CLIENTS = main.gemini_clients
_ORIG_LOCAL_ANSWER = main.local_answer


@pytest.fixture(autouse=True)
def _reset_stream_state():
    """Auth on + pristine streaming state for every test; restore afterwards."""
    security.set_verifier(lambda token: "user-alice")
    main.gemini_clients = _ORIG_GEMINI_CLIENTS
    main.local_answer = _ORIG_LOCAL_ANSWER
    yield
    security.set_verifier(None)
    main.gemini_clients = _ORIG_GEMINI_CLIENTS
    main.local_answer = _ORIG_LOCAL_ANSWER


# ------------------------------------------------------------
# Fakes
# ------------------------------------------------------------
class _FakeStream:
    """Provider-like chunk iterator.

    raise_at: 1-based index of the chunk that raises RuntimeError instead of
    yielding (None = clean completion). raise_at=1 fails before any chunk.
    """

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


def _fake_client(stream):
    return SimpleNamespace(
        models=SimpleNamespace(
            generate_content_stream=lambda model=None, contents=None: stream
        )
    )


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
# Multi-chunk ordering: chunks are delivered as they stream, not buffered
# ------------------------------------------------------------
def test_gemini_mode_streams_chunks_in_provider_order():
    main.gemini_clients = [("FAKE", _fake_client(_FakeStream(["Hi ", "there", "!"])))
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    names = [e[0] for e in events]

    # Each provider chunk becomes its own SSE event (old behavior: exactly one).
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["Hi ", "there", "!"]
    assert names.count("chunk") == 3

    # Event order: meta, then status, then chunks, then exactly one done.
    assert names[0] == "meta"
    assert names[1] == "status"
    assert names[-1] == "done"
    assert names.count("done") == 1

    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["answer"] == "Hi there!"
    assert done["gemini_key"] == "FAKE"
    assert done["source"] == "gemini"
    assert done["fallback"] is False


# ------------------------------------------------------------
# Activity status events (truthful backend-driven phases)
# ------------------------------------------------------------
def test_status_event_carries_phase_gemini_mode():
    main.gemini_clients = [
        ("FAKE", _fake_client(_FakeStream(["ok"])))
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    statuses = [e[1] for e in events if e[0] == "status"]
    assert len(statuses) == 1
    assert statuses[0]["phase"] == "gemini-streaming"
    assert "message" in statuses[0]
    # Status is emitted before the first chunk (the phase starts at stream open).
    first_chunk = next(i for i, e in enumerate(events) if e[0] == "chunk")
    first_status = next(i for i, e in enumerate(events) if e[0] == "status")
    assert first_status < first_chunk


def test_status_event_flags_local_fallback_in_auto_mode():
    main.gemini_clients = [
        ("FAKE", _fake_client(_FakeStream(["ans"])))
    ]
    main.local_answer = lambda msg: ("weak local", 100, "topic", [])

    events = _post_chat({"message": "hi", "mode": "auto"})
    statuses = [e[1] for e in events if e[0] == "status"]
    assert len(statuses) == 1
    assert statuses[0]["phase"] == "gemini-streaming"
    assert statuses[0]["fallback"] is True
    # Gemini answer still wins when it streams successfully.
    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["answer"] == "ans"
    assert done["source"] == "gemini"
    assert done["fallback"] is True


# ------------------------------------------------------------
# LaTeX split across chunks: raw chunks stream, normalization on `done`
# ------------------------------------------------------------
def test_latex_split_across_chunks_normalized_on_done():
    main.gemini_clients = [
        ("FAKE", _fake_client(_FakeStream(["A \\", "cup B"])))
    ]

    events = _post_chat({"message": "define union", "mode": "gemini"})
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    # Raw chunks pass through unbuffered and unnormalized.
    assert chunks == ["A \\", "cup B"]

    done = [e[1] for e in events if e[0] == "done"][0]
    # Full-answer normalization is preserved in the done event.
    assert done["answer"] == "A ∪ B"
    assert "\\cup" not in done["answer"]


# ------------------------------------------------------------
# Key rotation and fallback behavior (preserved from before Phase 2)
# ------------------------------------------------------------
def test_key_rotation_when_first_key_streams_nothing():
    main.gemini_clients = [
        ("KEY1", _fake_client(_FakeStream([]))),
        ("KEY2", _fake_client(_FakeStream(["from key2"])))
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["answer"] == "from key2"
    assert done["gemini_key"] == "KEY2"


def test_key_rotation_when_first_key_fails_before_chunks():
    main.gemini_clients = [
        ("KEY1", _fake_client(_FakeStream(["never"], raise_at=1))),
        ("KEY2", _fake_client(_FakeStream(["ok"])))
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["ok"]  # KEY1 never reached the wire
    done = [e[1] for e in events if e[0] == "done"][0]
    assert done["gemini_key"] == "KEY2"


def test_mid_stream_failure_stops_after_partial_chunks():
    """Once chunks have flowed to the client, no key rotation is possible:
    the partial answer is delivered as `done` (never silently dropped)."""
    main.gemini_clients = [
        ("KEY1", _fake_client(_FakeStream(["par", "tial"], raise_at=3))),
        ("KEY2", _fake_client(_FakeStream(["never used"])))
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    chunks = [e[1]["text"] for e in events if e[0] == "chunk"]
    assert chunks == ["par", "tial"]

    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["answer"] == "partial"
    # No error event: the partial answer is delivered, not discarded.
    assert [e[0] for e in events].count("error") == 0


def test_all_keys_fail_gemini_mode_emits_error():
    main.gemini_clients = [
        ("KEY1", _fake_client(_FakeStream(["never"], raise_at=1))),
        ("KEY2", _fake_client(_FakeStream([]))),
    ]

    events = _post_chat({"message": "hi", "mode": "gemini"})
    errors = [e[1] for e in events if e[0] == "error"]
    assert len(errors) == 1
    assert errors[0]["message"] == "Gemini is currently unavailable."
    assert [e[0] for e in events].count("done") == 0


# ------------------------------------------------------------
# Auto mode: local fallback when Gemini is unavailable
# ------------------------------------------------------------
def test_auto_mode_local_fallback_when_gemini_unavailable():
    main.gemini_clients = [
        ("KEY1", _fake_client(_FakeStream(["never"], raise_at=1)))
    ]
    main.local_answer = lambda msg: ("local answer", 100, "topic", [])

    events = _post_chat({"message": "hi", "mode": "auto"})
    done = [e[1] for e in events if e[0] == "done"]
    assert len(done) == 1
    assert done[0]["answer"] == "local answer"
    assert done[0]["source"] == "local"
    assert done[0]["fallback"] is True
    assert [e[0] for e in events].count("error") == 0


def test_auto_mode_confident_local_answer_stays_plain_json():
    """A confident local match must still short-circuit to JSON (not SSE),
    so offline fast path behavior is unchanged by streaming work."""
    main.local_answer = lambda msg: ("strong local", 4000, "topic", [])

    r = client.post("/api/chat", json={"message": "hi", "mode": "auto"},
                    headers={"Authorization": "Bearer alice.idtoken"})
    assert r.status_code == 200
    assert "text/event-stream" not in (r.headers.get("content-type") or "")
    data = r.json()
    assert data["answer"] == "strong local"
    assert data["source"] == "local"
    assert data["fallback"] is False
