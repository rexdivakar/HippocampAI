# Memory Provenance and Lineage Guide

Memory provenance is exposed through the SDK/API methods documented in
[API_REFERENCE.md](API_REFERENCE.md) and [bi_temporal.md](bi_temporal.md)
(`track_memory_provenance`, `get_memory_provenance`,
`invalidate_derived_memories`). Provenance metadata records source memory IDs,
generation/version identifiers, lineage status and bitemporal validity where
configured; forget/retention workflows scrub content and derived references.

Historical engineering reports and prior benchmark evidence are preserved in the
[Engineering history index](ENGINEERING_HISTORY.md) and are not current status
claims. Current benchmark results, limitations and gate outcomes are in
[Benchmarks](benchmarks.md).