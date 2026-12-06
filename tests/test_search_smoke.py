"""Smoke test for core/search.py after the concurrency fix.

Verifies that removing the shared mutable instance attribute `_domain_soft`
(now passed locally as `domain_soft` to `_compatible`) does not change search
results, and that concurrent searches do not interfere with each other.
"""
import sys
import os
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.search import KnowledgeSearch


KNOWLEDGE = [
    {
        "subject": "DSA",
        "section": "Basics",
        "topics": [
            {
                "topic": "Binary Search",
                "definition": "A divide and conquer algorithm to find an element in a sorted array.",
                "syntax": "binary_search(arr, target)",
                "example": "binary_search([1,3,5,7],5)",
                "output": "2",
                "tips": ["requires sorted array"],
            }
        ],
    },
    {
        "subject": "DBMS",
        "section": "Basics",
        "topics": [
            {
                "topic": "SQL Injection",
                "definition": "An attack that injects malicious SQL into queries.",
                "syntax": "SELECT * FROM users WHERE id = ?",
                "example": "SELECT * FROM users WHERE name='admin'--",
                "output": "rows",
                "tips": ["use parameterized queries"],
            }
        ],
    },
    {
        "subject": "Operating System",
        "section": "OS Basics",
        "topics": [
            {
                "topic": "Process",
                "definition": "A program in execution.",
                "syntax": "",
                "example": "",
                "output": "",
                "tips": [],
            }
        ],
    },
]


def _engine():
    return KnowledgeSearch(KNOWLEDGE)


def test_basic_queries():
    s = _engine()
    cases = {
        "what is binary search": "Binary Search",
        "binary search algorithm": "Binary Search",
        "SQL injection": "SQL Injection",
        "what is a process": "Process",
    }
    for q, expected in cases.items():
        results = s.search(q)
        assert results, f"no results for {q!r}"
        assert any(r["topic"] == expected for r in results), (
            f"expected {expected!r} in results for {q!r}: "
            f"{[r['topic'] for r in results]}"
        )


def test_concurrent_searches_do_not_interfere():
    """Concurrent searches on a shared engine must not cross-contaminate."""
    s = _engine()
    results = {}
    errors = []

    def worker(q, key):
        try:
            for _ in range(20):
                results[key] = [r["topic"] for r in s.search(q)]
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=("what is binary search", "bin")),
        threading.Thread(target=worker, args=("SQL injection", "sql")),
        threading.Thread(target=worker, args=("what is a process", "proc")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert "Binary Search" in results["bin"]
    assert "SQL Injection" in results["sql"]
    assert "Process" in results["proc"]
