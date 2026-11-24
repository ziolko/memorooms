-- Reports of shared memories (the viewer's Report form; README: reading and acting on them). reporter: SHA-256 (hex) of the reporter's
-- IP address and the day - for the per-reporter limit, not who they are; contact: an address they chose to give, if any.
CREATE TABLE reports (
  splat TEXT NOT NULL,
  reason TEXT NOT NULL,
  details TEXT NOT NULL DEFAULT '',
  contact TEXT NOT NULL DEFAULT '',
  reporter TEXT NOT NULL,
  at INTEGER NOT NULL          -- unix seconds
);
CREATE INDEX reports_at ON reports (at);
CREATE INDEX reports_reporter ON reports (reporter, at);
