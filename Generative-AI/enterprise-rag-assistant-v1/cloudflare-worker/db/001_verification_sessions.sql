-- Add only the bounded human-verification session store. Existing chunks and FTS5 remain untouched.
CREATE TABLE IF NOT EXISTS rag_verification_sessions (
  token_hash TEXT PRIMARY KEY,
  expires_at INTEGER NOT NULL,
  remaining INTEGER NOT NULL CHECK (remaining BETWEEN 0 AND 5),
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rag_sessions_expiry ON rag_verification_sessions(expires_at);
