"""Profile native HippocampAI ingestion and retrieval outside published timings."""

import argparse
import cProfile
import io
import pstats
import sys
from pathlib import Path

from bench import compare_memory


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--profile-dir", required=True, type=Path)
    options, remaining = parser.parse_known_args()
    options.profile_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must never leave profiles from a previous invocation.
    for label in ("ingest", "recall"):
        for extension in ("prof", "txt"):
            (options.profile_dir / f"{label}.{extension}").unlink(missing_ok=True)

    ingestion = cProfile.Profile()
    recall = cProfile.Profile()
    original_add = compare_memory.Hippocamp.add
    original_search = compare_memory.Hippocamp.search

    def add(self, user, text):
        return ingestion.runcall(original_add, self, user, text)

    def search(self, user, query, k):
        return recall.runcall(original_search, self, user, query, k)

    previous_argv = sys.argv
    compare_memory.Hippocamp.add = add
    compare_memory.Hippocamp.search = search
    try:
        sys.argv = [previous_argv[0], *remaining]
        compare_memory.main()
    finally:
        sys.argv = previous_argv
        compare_memory.Hippocamp.add = original_add
        compare_memory.Hippocamp.search = original_search
        for label, profile in (("ingest", ingestion), ("recall", recall)):
            # Preserve the original failure if the benchmark never reached this phase.
            if not profile.getstats():
                continue
            profile.dump_stats(str(options.profile_dir / f"{label}.prof"))
            report = io.StringIO()
            stats = pstats.Stats(profile, stream=report).strip_dirs()
            stats.sort_stats("cumulative").print_stats(40)
            stats.sort_stats("tottime").print_stats(40)
            (options.profile_dir / f"{label}.txt").write_text(report.getvalue())
            print(f"Profile saved: {label}", flush=True)


if __name__ == "__main__":
    main()
