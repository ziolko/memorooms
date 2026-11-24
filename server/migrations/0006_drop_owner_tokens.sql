-- A shared splat belongs to the account that uploaded it (uploader): deleting it and adding its thumbnail need that account's
-- sign-in, not a token of its own.
ALTER TABLE splats DROP COLUMN owner;
