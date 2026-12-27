DROP TABLE IF EXISTS memory_batches;
ALTER TABLE memory_entity_versions DROP COLUMN IF EXISTS committed_result;
DROP INDEX IF EXISTS idx_memory_mutations_memory_status;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS batch_id;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS fencing_token;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS lease_expires_at;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS lease_owner;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS reserved_version;
ALTER TABLE memory_mutations DROP COLUMN IF EXISTS expected_version;
