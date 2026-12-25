# Qdrant write path

Payload schemas are initialized once per store instance and collection under a
thread lock, or explicitly refreshed via `ensure_collection()`. Writes no longer
repeat nine index creation requests and a collection-create request for every
point. New collections are initialized on their first write; a failed index
setup is not cached as ready.

If an already initialized collection becomes unavailable, the write fails.
Do not recreate an empty collection to hide a storage failure. Restore the
collection from backup or explicitly revalidate its schema before retrying.
No Qdrant data or schema migration is required to adopt this change.

The performance profile preceding this change showed 675 index creation calls
for 75 memory writes. This change removes those calls from the steady-state
upsert path. Hosted benchmarking must quantify its end-to-end effects.
