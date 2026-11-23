-- Accounts: Sign in with Apple. id: SHA-256 (hex) of Apple's user identifier (sub) - the identifier itself is not stored, and signing
-- in again after deleting the account gives the same id (the hourly limit and a block stay). refresh_token: Apple's, the one thing
-- that can revoke the app's access when the account is deleted (null in local development).
CREATE TABLE users (
  id TEXT PRIMARY KEY,
  created INTEGER NOT NULL,   -- unix seconds
  refresh_token TEXT
);

-- Signed-in apps: SHA-256 (hex) of the token the app keeps in the Keychain; the newest few per user are kept.
CREATE TABLE sessions (
  hash TEXT PRIMARY KEY,
  user TEXT NOT NULL,
  created INTEGER NOT NULL
);
CREATE INDEX sessions_user ON sessions (user, created);

-- Uploaders not allowed to share (set by hand after a report: README); kept when the account is deleted.
CREATE TABLE blocked (
  uploader TEXT PRIMARY KEY,
  at INTEGER NOT NULL
);

-- Who uploaded: 'user:<users.id>' (or 'dev:<id>' in local development), for the hourly limit and deleting an account's splats.
ALTER TABLE splats RENAME COLUMN device TO uploader;
ALTER TABLE uploads RENAME COLUMN device TO uploader;
CREATE INDEX splats_uploader ON splats (uploader);
