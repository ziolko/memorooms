-- Upload attempts with their size (Content-Length): the hourly limits of all devices together (count and bytes).
ALTER TABLE uploads ADD COLUMN size INTEGER NOT NULL DEFAULT 0;
CREATE INDEX uploads_at ON uploads (at);
