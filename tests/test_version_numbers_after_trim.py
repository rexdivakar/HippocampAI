"""Version numbers must keep increasing after old versions are trimmed."""

from __future__ import annotations

from hippocampai.versioning.memory_versioning import MemoryVersionControl


def _fill(vc: MemoryVersionControl, count: int) -> None:
    for i in range(1, count + 1):
        vc.create_version("m1", {"text": f"text {i}"})


def test_version_numbers_stay_unique_after_trim() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=3)
    _fill(vc, 6)

    history = vc.get_version_history("m1")
    assert [v.version_number for v in history] == [4, 5, 6]
    assert [v.data["text"] for v in history] == ["text 4", "text 5", "text 6"]


def test_get_version_and_rollback_find_the_right_version_after_trim() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=3)
    _fill(vc, 6)

    assert vc.get_version("m1", 6).data["text"] == "text 6"  # type: ignore[union-attr]
    assert vc.get_version("m1").data["text"] == "text 6"  # type: ignore[union-attr]
    assert vc.rollback("m1", 5) == {"text": "text 5"}
    # Trimmed versions are gone rather than answered by a newer one.
    assert vc.get_version("m1", 2) is None


def test_compare_versions_after_trim() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=2)
    _fill(vc, 5)

    diff = vc.compare_versions("m1", 4, 5)
    assert diff is not None
    assert diff["changed"]["text"] == {"old": "text 4", "new": "text 5"}


def test_numbering_before_trim_is_unchanged() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=10)
    _fill(vc, 3)
    assert [v.version_number for v in vc.get_version_history("m1")] == [1, 2, 3]


def test_numbering_restarts_after_purge() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=2)
    _fill(vc, 4)
    assert vc.purge_memory("m1") == 2
    vc.create_version("m1", {"text": "new"})
    assert [v.version_number for v in vc.get_version_history("m1")] == [1]


def test_numbers_follow_highest_kept_version_not_list_order() -> None:
    vc = MemoryVersionControl(max_versions_per_memory=5)
    _fill(vc, 3)
    # Put the newest version first, as a reload or merge could.
    vc._versions["m1"].reverse()

    version = vc.create_version("m1", {"text": "text 4"})
    assert version.version_number == 4


def test_concurrent_saves_get_unique_numbers() -> None:
    import threading

    vc = MemoryVersionControl(max_versions_per_memory=1000)
    start = threading.Barrier(8)

    def save(worker: int) -> None:
        start.wait()
        for i in range(50):
            vc.create_version("m1", {"text": f"{worker}-{i}"})

    threads = [threading.Thread(target=save, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    numbers = [v.version_number for v in vc.get_version_history("m1")]
    assert len(numbers) == 400
    assert sorted(numbers) == list(range(1, 401))
