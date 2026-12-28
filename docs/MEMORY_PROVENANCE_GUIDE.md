# Memory Provenance and Lineage Guide

Memory provenance is exposed through the SDK/API methods documented in
[API_REFERENCE.md](API_REFERENCE.md) and [bi_temporal.md](bi_temporal.md)
(`track_memory_provenance`, `get_memory_provenance`,
`invalidate_derived_memories`). Provenance metadata records source memory IDs,
generation/version identifiers, lineage status and bitemporal validity where
configured; forget/retention workflows scrub content and derived references.

The historical Phase 38/46–60 reports are archived under
[archive/phases/](archive/phases/); see
[PHASE62_70_CERTIFICATION.md](PHASE62_70_CERTIFICATION.md) for current
certification status and [GAP_REGISTER.md](GAP_REGISTER.md) for limitations.
