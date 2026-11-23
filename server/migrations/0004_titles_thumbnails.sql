-- For link previews (the /m/<id> page's title and image in messengers): the memory's title from its meta.json, and whether the
-- owner added a thumbnail (R2 t/<id>.jpg).
ALTER TABLE splats ADD COLUMN title TEXT NOT NULL DEFAULT '';
ALTER TABLE splats ADD COLUMN thumb INTEGER NOT NULL DEFAULT 0;
