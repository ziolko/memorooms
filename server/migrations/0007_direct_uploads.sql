-- Uploads go to R2 directly (presigned URLs): an upload started (POST /upload) and not yet finished (POST /upload/<id>), with the
-- sizes its URLs take. Not finished within an hour: deleted with its files (cron).
CREATE TABLE pending (
  id TEXT PRIMARY KEY,
  uploader TEXT NOT NULL,
  size INTEGER NOT NULL,
  thumb_size INTEGER NOT NULL,
  at INTEGER NOT NULL          -- unix seconds
);
CREATE INDEX pending_at ON pending (at);
