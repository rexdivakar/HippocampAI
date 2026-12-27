"""Regression guards for Phase A baseline/CI hardening."""

from __future__ import annotations

import time

from hippocampai.retrieval.identifiers import extract_identifiers


def test_identifier_extraction_is_linear_and_bounded_on_pathological_input():
    pathological = "A" + "-" * 50000 + "B"
    quoted = '"' + "x" * 20000 + '"'
    started = time.perf_counter()
    identifiers = extract_identifiers(f"{pathological} {quoted} " + " ".join(["A-" * 1000] * 5))
    elapsed = time.perf_counter() - started
    # Linear scanner must finish comfortably fast and cap output size/length.
    assert elapsed < 0.5
    assert len(identifiers) <= 32
    assert all(len(item) <= 128 for item in identifiers)


def test_identifier_extraction_keeps_existing_forms():
    ids = extract_identifiers(
        'Find "INV-2026-0042" for user@example.com order 12345 by Amara Okafor'
    )
    assert "inv-2026-0042" in ids
    assert "user@example.com" in ids
    assert "12345" in ids
    assert "amara okafor" in ids
