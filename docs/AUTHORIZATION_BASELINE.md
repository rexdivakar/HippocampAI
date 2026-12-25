# Core HTTP tenant authorization

The authenticated core memory endpoints bind the supplied user ID to the API
key's authenticated owner and enforce the key's read/write scope. ID-based
reads, updates, deletes and batches check ownership before operating on a
record, and return the same 404 for missing and inaccessible records. Batch
ownership is validated before writes. Authenticated callers must specify their
own user ID for expiration; global cleanup is limited to trusted local mode.

Explicitly configured local mode retains its existing SDK and REST behavior.
The key principal is the tenant identifier in authenticated mode; do not use
arbitrary end-user IDs with another account's API key.

This is **not a public multi-tenant production certification**. Secondary
routers, background operations, Socket.IO, session credentials, administrative
authorization, and provider-specific data handling must be audited before
public exposure. Keep existing deployments and databases private; no migrations
or production access changes are part of this PR.
