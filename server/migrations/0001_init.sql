-- Shared splats: one row per file in R2 (s/<id>.sog). owner: SHA-256 (hex) of the token that may delete it.
CREATE TABLE splats (
  id TEXT PRIMARY KEY,
  size INTEGER NOT NULL,
  created INTEGER NOT NULL,   -- unix seconds
  device TEXT NOT NULL,
  owner TEXT NOT NULL
);
CREATE INDEX splats_created ON splats (created);

-- Upload attempts per device (the hourly limit); kept for an hour.
CREATE TABLE uploads (
  device TEXT NOT NULL,
  at INTEGER NOT NULL         -- unix seconds
);
CREATE INDEX uploads_device_at ON uploads (device, at);
