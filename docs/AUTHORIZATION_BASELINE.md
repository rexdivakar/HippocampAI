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

When `USER_AUTH_ENABLED=true`, `AuthMiddleware` requires API-key authentication
for every non-public route, fails closed (HTTP 503) if the auth backend is not
available, enforces the key's read/write scope, and binds any declared `user_id`
query, path, body, filter, or batch-item identifier to the authenticated API-key
principal. This tenant guard covers the secondary REST routers and inline async
routes, not only the core memory endpoints.

Administrative prefixes (`/admin`, `/api/admin`, `/v1/admin`) require a verified
administrator account. Session-management mutations (soft-delete, wipe, restore,
list-deleted and Qdrant sync) require admin access; session reads are restricted
to the owning principal or an admin. ID-only endpoints verify record ownership
before returning prospective intents, trigger history, feedback scores, or
updating procedural rules. Socket.IO connections validate an API key when auth
is enabled and can subscribe only to the authenticated principal's user room;
local mode preserves the legacy client-provided identity behavior.

This is **not yet a public multi-tenant production certification**. Remaining
audit items include collaboration-space and agent room membership validation,
background worker execution, legacy session/credential flows, provider-specific
data handling, and administrative session-login flow. Keep existing deployments
and databases private until those paths are hardened and tested.
