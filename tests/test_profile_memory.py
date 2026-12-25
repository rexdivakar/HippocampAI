"""Regression tests for native profile argument forwarding."""

import sys

import pytest

from bench import profile_memory


def test_profile_forwards_profile_argument(monkeypatch, tmp_path):
    expected = ["--backend", "hippocampai", "--profile", "smoke"]

    def benchmark_main():
        assert sys.argv[1:] == expected

    monkeypatch.setattr(profile_memory.compare_memory, "main", benchmark_main)
    original = ["profile_memory", "--profile-dir", str(tmp_path), *expected]
    monkeypatch.setattr(sys, "argv", original)
    profile_memory.main()
    assert sys.argv == original


def test_profile_does_not_mask_argument_error(monkeypatch, tmp_path):
    def benchmark_main():
        raise SystemExit(2)

    monkeypatch.setattr(profile_memory.compare_memory, "main", benchmark_main)
    monkeypatch.setattr(sys, "argv", ["profile_memory", "--profile-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        profile_memory.main()
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_failed_rerun_removes_previous_phase_artifacts(monkeypatch, tmp_path):
    for label in ("ingest", "recall"):
        for extension in ("prof", "txt"):
            (tmp_path / f"{label}.{extension}").write_text("old")

    def benchmark_main():
        raise SystemExit(2)

    monkeypatch.setattr(profile_memory.compare_memory, "main", benchmark_main)
    monkeypatch.setattr(sys, "argv", ["profile_memory", "--profile-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        profile_memory.main()
    assert not list(tmp_path.iterdir())
