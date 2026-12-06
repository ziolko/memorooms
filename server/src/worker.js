// Memorooms sharing service (Cloudflare Worker): the Mac app shares a splat (SOG file) as a public link that works for at most
// LIFETIME_SECONDS. Files never pass through the Worker: the app uploads to R2 with presigned URLs (s3.js), the viewer page
// (website/view, the Worker's static files - wrangler.toml [assets]; only the paths below run this code) downloads from the bucket's
// public domain (FILES_URL). R2 keys: u/<id>.sog, u/<id>.jpg uploaded, not yet checked (not public: README, WAF rule);
// s/<id>.sog, t/<id>.jpg shared (public). Records in D1 (migrations/).
//
//   POST   /auth/apple  JSON {identityToken, authorizationCode} from Sign in with Apple (apple.js)
//                       200 {token}: the app keeps it (Keychain) and sends it as Authorization: Bearer <token> | 401 | 403 blocked
//   DELETE /session     Bearer <token>: logs this app out (the token stops working); the last sign-in of an account takes the account
//                       record with it (not Apple's access: revoking it makes Apple e-mail the user) - links stay until they expire
//                       -> 204 | 401
//   DELETE /account     Bearer <token>: the account, its sign-ins and its splats are deleted, Apple's access revoked -> 204 | 401
//   POST   /auth/apple/notifications  from Apple (server-to-server, set in developer.apple.com): when a user stops using Sign in
//                       with Apple for the app or deletes the Apple Account, the account is deleted the same way -> 200 | 400
//   POST   /upload      Bearer <token>; JSON {size, thumbSize?}: the SOG file's and the link preview's (JPEG) sizes in bytes
//                       200 {id, file, thumb?}: URLs to PUT them to (exactly that many bytes, within UPLOAD_SECONDS) | 400 | 401
//                       | 403 blocked | 413 too large | 429 the account's hourly limit (uploads or bytes) | 503 the hourly limit of all
//                       accounts (both with Retry-After) | 503 sharing not open (SHARING_OPEN is not "true"; local development headers
//                       are let through)
//   POST   /upload/<id> Bearer <token>, after the PUTs: the files are checked (checkSog, the JPEG) and shared
//                       201 {id, url, expires} | 400 not a SOG / not a JPEG / incomplete | 401 | 403 | 404 no such upload
//   DELETE /s/<id>      Bearer <token> of the account that shared it (also after signing in again) -> 204 | 401 | 403 | 404
//   POST   /report      JSON (Content-Type: application/json) {id, reason, details?, contact?} from the viewer's Report form
//                       -> 204 | 400 | 404 | 429 (per reporter, an
//                       hour) | 503 (all reporters, an hour); kept in D1 (reports, a year) for the operator (README) and e-mailed to
//                       REPORT_TO from REPORT_EMAIL (binding MAIL)
//   GET    /<id>        the link: the viewer page (website/view) with the file's URL and, for link previews (Open Graph), the
//                       memory's title and thumbnail | the same page with 404 when the splat is gone or expired (it shows that)
//
// Limits, all over a rolling hour and counting attempts (also unfinished ones, by their declared sizes - the presigned URLs take
// exactly those): UPLOADS_PER_HOUR and ACCOUNT_BYTES_PER_HOUR per account (an Apple ID: costly to make again), and for all accounts
// together GLOBAL_UPLOADS_PER_HOUR and GLOBAL_BYTES_PER_HOUR (the bound when someone has many). MAX_FILE_BYTES per file; all shared files
// together STORE_CAP_BYTES - after an upload is shared, the oldest other ones are deleted until the total fits again (first in,
// first out). Expired links: the link page says so at once; their files are deleted every 10 minutes (cron), as are uploads not
// finished within an hour. A file the Worker never got to delete (killed in between) goes by the bucket's lifecycle rules (README).
// Uploads are checked before they are shared: exactly the layout the app writes (checkSog) - the store holds splats, not other files.
// An upload's URL can be written to again while it works, so the check and the copy into the public part name the one version they
// mean (its ETag): a file put there in between is not shared.
// A sign-in works for SESSION_SECONDS; after that the app signs in again.

import { EmailMessage } from 'cloudflare:email';
import { verifyIdentityToken, verifyNotification, keyConfigured, exchangeCode, revoke } from './apple.js';
import { presignPut, copyObject } from './s3.js';

// MAX_GAUSSIANS: above what the app trains (6 M), with room for larger seed splats; the viewer has to run on phones too
const MAX_GAUSSIANS = 8_000_000, MAX_META_BYTES = 64 << 10;
// A splat's id: 12 characters of Crockford's base32 (digits and lower-case letters without i, l, o, u), 60 random bits - easy to
// type from a screen or say aloud, and too many to guess one of the live links (with 10,000 of them, a billion tries find one with
// a chance of about 1 in 100,000). Read leniently (linkId): any case, hyphens anywhere (memorooms.app/k7q2-x9mf-h3dr), o for 0 and
// i or l for 1.
const ID_ALPHABET = '0123456789abcdefghjkmnpqrstvwxyz', ID = /^[0-9a-hjkmnp-tv-z]{12}$/;
const REPORT_REASONS = ['illegal', 'privacy', 'harmful', 'other'], REPORTS_PER_HOUR = 10, ALL_REPORTS_PER_HOUR = 500;
const SESSIONS_PER_USER = 10, MAX_SIGN_IN_BYTES = 16 << 10, MAX_THUMB_BYTES = 512 << 10, MAX_THUMB_SIDE = 1200, MAX_TITLE = 120;
// splats deleted per query (D1 binds at most 100 values); expiry deletes at most EXPIRE_ROUNDS × DROP_CHUNK per run (the next run
// goes on), keeping a run within the queries one invocation may make
const DROP_CHUNK = 100, EXPIRE_ROUNDS = 20;
// an upload's presigned URLs work this long; it must be finished within UPLOAD_SECONDS + a margin, or it is deleted
const UPLOAD_SECONDS = 1800, UNFINISHED_SECONDS = 3600;
/** How long a report is kept (the privacy policy says a year). */
const REPORT_SECONDS = 365 * 86400;
/** How long a sign-in works. */
const SESSION_SECONDS = 365 * 86400;
// every response of the Worker (the static files' are in website/_headers)
const SECURITY_HEADERS = { 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'strict-origin-when-cross-origin',
  'Strict-Transport-Security': 'max-age=31536000' };
const PUBLIC_CACHE = 'public, max-age=300';                         // shared files: a deleted one may be cached this long

export default {
  async fetch(request, env, ctx) {
    try {
      const url = new URL(request.url), path = url.pathname;
      if (path === '/upload' && request.method === 'POST') return await startUpload(request, env);
      const finishing = path.match(/^\/upload\/([^/]+)$/), finishId = finishing && linkId(finishing[1]);
      if (finishId && request.method === 'POST') return await finishUpload(finishId, request, env);
      const local = path.match(/^\/dev-r2\/([a-z]\/[0-9a-z]{12}\.(?:sog|jpg))$/);
      if (local && env.LOCAL_R2 === 'true' && env.DEV_SECRET) return await localR2(local[1], request, env, url);
      if (path === '/auth/apple' && request.method === 'POST') return await signIn(request, env);
      if (path === '/session' && request.method === 'DELETE') return await logOut(request, env);
      if (path === '/account' && request.method === 'DELETE') return await deleteAccount(request, env);
      if (path === '/auth/apple/notifications' && request.method === 'POST') return await appleNotification(request, env);
      if (path === '/report' && request.method === 'POST') return await report(request, env, ctx);
      const file = path.match(/^\/s\/([^/]+)$/), fileId = file && linkId(file[1]);
      if (fileId && request.method === 'DELETE') return await remove(fileId, request, env);
      // the link (the website's own files are served before the Worker runs, so any other path that reads as an id is a link)
      const pageId = linkId(path.slice(1));
      if (pageId && (request.method === 'GET' || request.method === 'HEAD')) return await linkPage(pageId, request, env);
      return error(404, 'not found');
    } catch (e) {
      console.error(e);
      return error(500, 'server error');
    }
  },

  async scheduled(_event, env) {
    await expire(env);
  }
};

const now = () => Math.floor(Date.now() / 1000);
const num = (env, name) => Number(env[name]);

function json(status, body, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...SECURITY_HEADERS, ...headers } });
}
const error = (status, message, headers) => json(status, { error: message }, headers);

/** A new splat id (ID): 32 letters is a whole divisor of 256, so each byte's low 5 bits pick one evenly. */
function newLinkId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => ID_ALPHABET[b & 31]).join('');
}

/** The id a link's text means (the same in the viewer: website/view), or null when it isn't one. */
function linkId(text) {
  const id = text.toLowerCase().replace(/-/g, '').replace(/o/g, '0').replace(/[il]/g, '1');
  return ID.test(id) ? id : null;
}

function randomId(bytes) {
  const b = crypto.getRandomValues(new Uint8Array(bytes));
  return btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

async function sha256(text) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** Equal strings, in time independent of where they differ. */
function same(a, b) {
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Accounts

/** The signed-in user's id (Authorization: Bearer <token from /auth/apple>), or null. */
async function sessionUser(request, env) {
  const token = (request.headers.get('Authorization') ?? '').replace(/^Bearer\s+/i, '');
  if (!/^[A-Za-z0-9_-]{43}$/.test(token)) return null;
  return (await env.DB.prepare('SELECT user FROM sessions WHERE hash = ? AND created > ?').bind(await sha256(token), now() - SESSION_SECONDS)
    .first())?.user ?? null;
}

/** Who uploads: 'user:<id>' for a signed-in user; in local development (only while DEV_SECRET is set) also X-Memorooms-Dev =
 *  DEV_SECRET with X-Memorooms-Device = any id: 'dev:<id>'. Null when neither. */
async function uploader(request, env) {
  const user = await sessionUser(request, env);
  if (user) return `user:${user}`;
  const secret = env.DEV_SECRET, given = request.headers.get('X-Memorooms-Dev') ?? '', id = request.headers.get('X-Memorooms-Device') ?? '';
  if (!secret || !same(given, secret) || !/^[A-Za-z0-9_.:-]{1,128}$/.test(id)) return null;
  return `dev:${id}`;
}
/** The request's JSON body, or undefined when it isn't JSON or is longer than MAX_SIGN_IN_BYTES (read with that bound, so a body
 *  without Content-Length can't be large either). */
async function smallJson(request) {
  if (!request.body || Number(request.headers.get('Content-Length')) > MAX_SIGN_IN_BYTES) return undefined;
  const reader = request.body.getReader(), parts = [];
  let length = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    length += value.length;
    if (length > MAX_SIGN_IN_BYTES) { await reader.cancel(); return undefined; }
    parts.push(value);
  }
  const all = new Uint8Array(length);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  try { return JSON.parse(new TextDecoder().decode(all)); } catch { return undefined; }
}

const isBlocked = async (env, who) => Boolean(await env.DB.prepare('SELECT 1 AS b FROM blocked WHERE uploader = ?').bind(who).first());

async function signIn(request, env) {
  const body = await smallJson(request);
  if (body === undefined) return error(400, 'small JSON body expected');
  const sub = typeof body?.identityToken === 'string' ? await verifyIdentityToken(env, body.identityToken) : null;
  if (!sub) return error(401, 'Sign in with Apple not accepted');
  const user = await sha256(sub);
  if (await isBlocked(env, `user:${user}`)) return error(403, 'this account may not share');
  let refresh = null;
  if (!keyConfigured(env) && !env.DEV_SECRET) return error(503, 'Sign in with Apple is not set up');   // production needs the key
  if (keyConfigured(env)) {
    if (typeof body.authorizationCode !== 'string' || !body.authorizationCode) return error(400, 'authorizationCode required');
    refresh = await exchangeCode(env, body.authorizationCode, sub);   // the code must be this same user's
    if (!refresh) return error(401, 'Sign in with Apple not accepted');
  }
  const t = now(), token = randomId(32);
  await env.DB.batch([
    env.DB.prepare('INSERT INTO users (id, created, refresh_token) VALUES (?1, ?2, ?3) ON CONFLICT (id) DO UPDATE SET refresh_token = COALESCE(?3, refresh_token)')
      .bind(user, t, refresh),
    env.DB.prepare('INSERT INTO sessions (hash, user, created) VALUES (?, ?, ?)').bind(await sha256(token), user, t),
    env.DB.prepare('DELETE FROM sessions WHERE user = ?1 AND hash NOT IN (SELECT hash FROM sessions WHERE user = ?1 ORDER BY created DESC, rowid DESC LIMIT ?2)')
      .bind(user, SESSIONS_PER_USER)
  ]);
  return json(200, { token });
}

async function logOut(request, env) {
  const token = (request.headers.get('Authorization') ?? '').replace(/^Bearer\s+/i, '');
  const user = await sessionUser(request, env);
  if (!user) return error(401, 'not signed in');
  // the session, and the account record when no other sign-in is left (one statement each, in one batch). Apple's access stays:
  // revoking it would make Apple e-mail the user that the app stopped using Sign in with Apple - for a log-out
  await env.DB.batch([
    env.DB.prepare('DELETE FROM sessions WHERE hash = ?').bind(await sha256(token)),
    env.DB.prepare('DELETE FROM users WHERE id = ?1 AND NOT EXISTS (SELECT 1 FROM sessions WHERE user = ?1)').bind(user)
  ]);
  return new Response(null, { status: 204 });
}

async function deleteAccount(request, env) {
  const user = await sessionUser(request, env);
  if (!user) return error(401, 'not signed in');
  await deleteUser(env, user, true);
  return new Response(null, { status: 204 });
}

async function appleNotification(request, env) {
  const body = await smallJson(request);
  if (body === undefined) return error(400, 'small JSON body expected');
  const event = await verifyNotification(env, body?.payload);
  if (!event) return error(400, 'not a notification from Apple');
  if (event.type === 'consent-revoked' || event.type === 'account-delete') await deleteUser(env, await sha256(event.sub), false);
  return json(200, {});
}

/** An account and everything of it: splats (files first), sign-ins, the record; with `revokeApple` also the app's access at Apple
 *  (not when Apple itself said the access or the Apple Account is gone). Nothing when there is no such account. */
async function deleteUser(env, user, revokeApple) {
  // the record and sign-ins first: an upload still arriving finds no account when it is done and removes its splat (upload)
  const [row] = (await env.DB.batch([
    env.DB.prepare('DELETE FROM users WHERE id = ? RETURNING refresh_token').bind(user),
    env.DB.prepare('DELETE FROM sessions WHERE user = ?').bind(user)
  ]))[0].results;
  for (;;) {
    const { results } = await env.DB.prepare('SELECT id FROM splats WHERE uploader = ? LIMIT ?').bind(`user:${user}`, DROP_CHUNK).all();
    if (!results.length) break;
    await drop(env, results.map((r) => r.id));
  }
  if (revokeApple && row?.refresh_token && keyConfigured(env)) await revoke(env, row.refresh_token);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Splats

/** Starts an upload: limits, then URLs the app PUTs the files to (directly to R2, at most UPLOAD_SECONDS). */
async function startUpload(request, env) {
  const who = await uploader(request, env);
  if (!who) return error(401, 'not signed in');
  if (env.SHARING_OPEN !== 'true' && !who.startsWith('dev:')) return error(503, 'sharing is not open yet');
  if (await isBlocked(env, who)) return error(403, 'this account may not share');
  const body = await smallJson(request), size = body?.size, thumbSize = body?.thumbSize ?? 0;
  if (!Number.isInteger(size) || !Number.isInteger(thumbSize) || thumbSize < 0) return error(400, 'size expected');
  if (size > num(env, 'MAX_FILE_BYTES')) return error(413, `file larger than ${num(env, 'MAX_FILE_BYTES')} bytes`);
  if (thumbSize > MAX_THUMB_BYTES) return error(413, `thumbnail larger than ${MAX_THUMB_BYTES} bytes`);
  if (size < 22) return error(400, 'not a SOG file');

  // the hourly limits: the attempt is recorded only while it keeps the uploader and everyone together within them (one statement -
  // D1 runs writes one at a time, so parallel uploads can't both slip under a limit). The sizes are what the presigned URLs take.
  const t = now(), limit = num(env, 'UPLOADS_PER_HOUR'), ownBytes = num(env, 'ACCOUNT_BYTES_PER_HOUR'), bytes = size + thumbSize;
  const attempt = await env.DB.prepare(
    `INSERT INTO uploads (uploader, at, size) SELECT ?1, ?2, ?3
     WHERE (SELECT COUNT(*) FROM uploads WHERE uploader = ?1 AND at > ?2 - 3600) < ?4
       AND (SELECT COALESCE(SUM(size), 0) FROM uploads WHERE uploader = ?1 AND at > ?2 - 3600) + ?3 <= ?7
       AND (SELECT COUNT(*) FROM uploads WHERE at > ?2 - 3600) < ?5
       AND (SELECT COALESCE(SUM(size), 0) FROM uploads WHERE at > ?2 - 3600) + ?3 <= ?6
     RETURNING rowid AS row`
  ).bind(who, t, bytes, limit, num(env, 'GLOBAL_UPLOADS_PER_HOUR'), num(env, 'GLOBAL_BYTES_PER_HOUR'), ownBytes).first();
  if (!attempt) {
    // which limit: the uploader's own (429), else the shared one (503). The uploader's own: wait until so many of its attempts,
    // oldest first, have left the hour that this upload fits both the count and the bytes - then it goes through.
    const { results: mine } = await env.DB.prepare('SELECT at, size FROM uploads WHERE uploader = ? AND at > ? ORDER BY at, rowid').bind(who, t - 3600).all();
    let left = mine.length, sum = mine.reduce((total, r) => total + r.size, 0), free = 0;
    for (const r of mine) {
      if (left < limit && sum + bytes <= ownBytes) break;
      left--; sum -= r.size; free = r.at + 3600;
    }
    if (free) {
      return error(429, mine.length >= limit ? `at most ${limit} uploads an hour` : `at most ${ownBytes} bytes an hour`,
        { 'Retry-After': String(Math.max(1, free - t)) });
    }
    // the shared one: until the oldest attempt in it leaves the hour (for the byte limit possibly longer, then the next attempt
    // tells again)
    const oldest = await env.DB.prepare('SELECT MIN(at) AS at FROM uploads WHERE at > ?').bind(t - 3600).first();
    return error(503, 'sharing is busy, try again later', { 'Retry-After': String(Math.max(1, (oldest?.at ?? t) + 3600 - t)) });
  }
  const id = newLinkId();
  await env.DB.prepare('INSERT INTO pending (id, uploader, size, thumb_size, at) VALUES (?, ?, ?, ?, ?)').bind(id, who, size, thumbSize, t).run();
  return json(200, { id, file: await putUrl(env, `u/${id}.sog`, size), thumb: thumbSize ? await putUrl(env, `u/${id}.jpg`, thumbSize) : null });
}

/** Finishes an upload: the files the app PUT are checked, copied to the public part (s/, t/) and recorded - the link works. */
async function finishUpload(id, request, env) {
  const who = await uploader(request, env);
  if (!who) return error(401, 'not signed in');
  if (await isBlocked(env, who)) return error(403, 'this account may not share');
  // taken over by this request (deleted at once: a second finish of the same upload finds nothing)
  const upload = await env.DB.prepare('DELETE FROM pending WHERE id = ? AND uploader = ? AND at > ? RETURNING size, thumb_size')
    .bind(id, who, now() - UNFINISHED_SECONDS).first();
  if (!upload) return error(404, 'no such upload');
  const started = Date.now(), file = `u/${id}.sog`, thumb = `u/${id}.jpg`;
  let copied = false, recorded = false;
  try {
    // the version checked is the version shared: every read and the copy name its ETag (the upload URL still takes other files)
    const stored = await env.SPLATS.head(file);
    const checked = stored?.size !== upload.size ? { problem: 'upload incomplete' } : await checkSog(env.SPLATS, file, upload.size, stored.etag);
    if (checked.problem) return error(400, checked.problem);
    let thumbVersion = null;
    if (upload.thumb_size) {
      const object = await env.SPLATS.get(thumb);
      const bytes = object?.size === upload.thumb_size ? new Uint8Array(await object.arrayBuffer()) : null;
      const problem = thumbProblem(bytes, upload.thumb_size);
      if (problem) return error(400, problem);
      thumbVersion = object;
    }
    const hasThumb = Boolean(thumbVersion);
    copied = true;
    if (!await copy(env, file, stored, `s/${id}.sog`, 'application/octet-stream') ||
        (hasThumb && !await copy(env, thumb, thumbVersion, `t/${id}.jpg`, 'image/jpeg'))) return error(400, 'the upload changed while it was checked');
    const t = now();
    await env.DB.prepare('INSERT INTO splats (id, size, created, uploader, title, thumb) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(id, upload.size, t, who, checked.title, hasThumb ? 1 : 0).run();
    recorded = true;
    // the account may have been deleted meanwhile (deleteUser removes the record first, then the splats): its splat must not stay
    if (who.startsWith('user:') && !await env.DB.prepare('SELECT 1 AS u FROM users WHERE id = ?').bind(who.slice(5)).first()) {
      await drop(env, [id]);
      return error(401, 'not signed in');
    }
    try { await evict(env, id); } catch (e) { console.error('evict', e); }   // shared either way; the next one evicts
    console.log(`upload ${(upload.size / 1e6).toFixed(1)} MB finished in ${Date.now() - started} ms`);
    return json(201, { id, url: `${env.VIEWER_URL}${id}`, expires: t + num(env, 'LIFETIME_SECONDS') });
  } finally {
    // the uploads, and what was copied when the link didn't come to be (a copy without a record)
    await env.SPLATS.delete([file, thumb, ...(copied && !recorded ? [`s/${id}.sog`, `t/${id}.jpg`] : [])]);
  }
}

/** What is wrong with a link preview picture, or null: a JPEG (start and end of image markers) of `size` bytes, at most
 *  MAX_THUMB_SIDE pixels a side (its frame header). */
function thumbProblem(bytes, size) {
  const n = bytes?.length;
  const dims = n === size && bytes[n - 2] === 0xff && bytes[n - 1] === 0xd9 ? jpegSize(bytes) : null;
  if (!dims) return 'a JPEG thumbnail expected';
  if (dims.w > MAX_THUMB_SIDE || dims.h > MAX_THUMB_SIDE) return `thumbnail at most ${MAX_THUMB_SIDE} pixels a side`;
  return null;
}

// R2 for uploads and copies; in local development (LOCAL_R2, with DEV_SECRET; FILES_URL <this Worker>/dev-r2/) the Worker stands in
// for R2's S3 API and public domain - `wrangler dev` simulates the bucket binding only

async function putUrl(env, key, size) {
  if (env.LOCAL_R2 !== 'true') return presignPut(env, key, size, UPLOAD_SECONDS);
  const exp = now() + UPLOAD_SECONDS;
  return `${env.FILES_URL}${key}?size=${size}&exp=${exp}&sig=${await sha256(`${env.DEV_SECRET}|${key}|${size}|${exp}`)}`;
}

/** Copies the version `version` (an R2 object: its ETag) of `from` to `to`. False when `from` is no longer that version. */
async function copy(env, from, version, to, contentType) {
  if (env.LOCAL_R2 !== 'true') return copyObject(env, from, version.httpEtag, to, contentType, PUBLIC_CACHE);
  const object = await env.SPLATS.get(from, { onlyIf: { etagMatches: version.etag } });
  if (!object?.body) return false;
  await env.SPLATS.put(to, await object.arrayBuffer(), { httpMetadata: { contentType, cacheControl: PUBLIC_CACHE } });
  return true;
}

/** Local development's R2: a presigned PUT of u/ (putUrl), and GET/HEAD of the public part (s/, t/) like the bucket's domain. */
async function localR2(key, request, env, url) {
  if (request.method === 'PUT' && key.startsWith('u/')) {
    const size = Number(url.searchParams.get('size')), exp = Number(url.searchParams.get('exp'));
    if (url.searchParams.get('sig') !== await sha256(`${env.DEV_SECRET}|${key}|${size}|${exp}`) || exp < now()) return error(403, 'bad signature');
    if (Number(request.headers.get('Content-Length')) !== size) return error(403, 'Content-Length is signed');
    await env.SPLATS.put(key, await request.arrayBuffer());
    return new Response(null, { status: 200 });
  }
  if ((request.method === 'GET' || request.method === 'HEAD') && !key.startsWith('u/')) {
    const object = await env.SPLATS.get(key);
    if (!object) return error(404, 'not found');
    return new Response(request.method === 'HEAD' ? null : object.body, { headers: {
      'Content-Type': object.httpMetadata?.contentType ?? 'application/octet-stream', 'Content-Length': String(object.size) } });
  }
  return error(404, 'not found');
}

/** First in, first out: while all files together are over STORE_CAP_BYTES, the oldest ones except `keep` are deleted. */
async function evict(env, keep) {
  const cap = num(env, 'STORE_CAP_BYTES');
  let total = (await env.DB.prepare('SELECT COALESCE(SUM(size), 0) AS total FROM splats').first()).total;
  while (total > cap) {
    const { results } = await env.DB.prepare('SELECT id, size FROM splats WHERE id != ? ORDER BY created, rowid LIMIT ?').bind(keep, DROP_CHUNK).all();
    if (!results.length) break;
    const gone = [];
    for (const r of results) {
      if (total <= cap) break;
      gone.push(r.id); total -= r.size;
    }
    await drop(env, gone);
  }
}

/** Deletes splats (at most DROP_CHUNK) and their thumbnails: files first (a record without its file is harmless, a file without its record would only
 *  go by the bucket's lifecycle rule). One R2 call and one query. */
async function drop(env, ids) {
  if (!ids.length) return;
  await env.SPLATS.delete(ids.flatMap((id) => [`s/${id}.sog`, `t/${id}.jpg`]));
  await env.DB.prepare(`DELETE FROM splats WHERE id IN (${ids.map(() => '?').join(', ')})`).bind(...ids).run();
}

async function expire(env) {
  const t = now(), before = t - num(env, 'LIFETIME_SECONDS');
  for (let round = 0; round < EXPIRE_ROUNDS; round++) {
    const { results } = await env.DB.prepare('SELECT id FROM splats WHERE created <= ? LIMIT ?').bind(before, DROP_CHUNK).all();
    if (!results.length) break;
    await drop(env, results.map((r) => r.id));
  }
  // uploads not finished in time: their files (if any came) and records
  for (let round = 0; round < EXPIRE_ROUNDS; round++) {
    const { results } = await env.DB.prepare('SELECT id FROM pending WHERE at <= ? LIMIT ?').bind(t - UNFINISHED_SECONDS, DROP_CHUNK).all();
    if (!results.length) break;
    const ids = results.map((r) => r.id);
    await env.SPLATS.delete(ids.flatMap((id) => [`u/${id}.sog`, `u/${id}.jpg`]));
    await env.DB.prepare(`DELETE FROM pending WHERE id IN (${ids.map(() => '?').join(', ')})`).bind(...ids).run();
  }
  await env.DB.prepare('DELETE FROM uploads WHERE at <= ?').bind(t - 3600).run();
  await env.DB.prepare('DELETE FROM sessions WHERE created <= ?').bind(t - SESSION_SECONDS).run();
  await env.DB.prepare('DELETE FROM reports WHERE at <= ?').bind(t - REPORT_SECONDS).run();
}

async function remove(id, request, env) {
  const who = await uploader(request, env);
  if (!who) return error(401, 'sign in first');
  const row = await env.DB.prepare('SELECT uploader FROM splats WHERE id = ?').bind(id).first();
  if (!row) return error(404, 'not found');
  if (row.uploader !== who) return error(403, 'not yours');
  await drop(env, [id]);
  return new Response(null, { status: 204 });
}

/** A report of a shared memory (the viewer's Report form): kept for the operator. Limited per reporter (IP address, hashed with the
 *  day - not kept as such; network) and for everyone together, so the table can't be flooded. The memory must exist (or have existed: a
 *  record, even expired). */
async function report(request, env, ctx) {
  // JSON by its Content-Type: a form on another website can't send that, so reports come from the viewer, not from its visitors
  if (!/^application\/json\b/i.test(request.headers.get('Content-Type') ?? '')) return error(400, 'JSON expected');
  const body = await smallJson(request);
  const text = (value, max) => typeof value === 'string' ? value.replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, '').trim().slice(0, max) : '';
  const id = typeof body?.id === 'string' ? linkId(body.id) : null;
  if (!id || !REPORT_REASONS.includes(body.reason)) return error(400, 'id and reason expected');
  if (!await env.DB.prepare('SELECT 1 AS s FROM splats WHERE id = ?').bind(id).first()) return error(404, 'not found');
  const t = now(), day = Math.floor(t / 86400);
  const reporter = await sha256(`${network(request.headers.get('CF-Connecting-IP') ?? '')}|${day}`);
  const stored = await env.DB.prepare(
    `INSERT INTO reports (splat, reason, details, contact, reporter, at) SELECT ?1, ?2, ?3, ?4, ?5, ?6
     WHERE (SELECT COUNT(*) FROM reports WHERE reporter = ?5 AND at > ?6 - 3600) < ?7
       AND (SELECT COUNT(*) FROM reports WHERE at > ?6 - 3600) < ?8`
  ).bind(id, body.reason, text(body.details, 2000), text(body.contact, 200), reporter, t, REPORTS_PER_HOUR, ALL_REPORTS_PER_HOUR).run();
  if (!stored.meta.changes) {
    const mine = await env.DB.prepare('SELECT COUNT(*) AS n FROM reports WHERE reporter = ? AND at > ?').bind(reporter, t - 3600).first();
    return mine.n >= REPORTS_PER_HOUR ? error(429, 'too many reports, try again later') : error(503, 'try again later');
  }
  console.log(`report: ${body.reason} for ${id}`);
  ctx.waitUntil(mailReport(env, id, body.reason, text(body.details, 2000), text(body.contact, 200)));
  return new Response(null, { status: 204 });
}

/** What a per-reporter limit counts an IP address as: itself, or for IPv6 its /64 (one connection has all of those addresses). */
function network(ip) {
  if (!ip.includes(':')) return ip;
  const [head, tail] = ip.split('::'), first = head ? head.split(':') : [], last = tail ? tail.split(':') : [];
  const groups = tail === undefined ? first : [...first, ...Array(Math.max(0, 8 - first.length - last.length)).fill('0'), ...last];
  return groups.slice(0, 4).map((group) => parseInt(group, 16).toString(16)).join(':');
}

/** A report as a plain-text e-mail from REPORT_EMAIL to REPORT_TO, a verified mailbox (Email Routing sends nowhere else; the report is in D1 whether or not it is sent). The reporter's words go
 *  only into the base64 body: the headers hold the reason and id, both checked against fixed sets. */
async function mailReport(env, id, reason, details, contact) {
  if (!env.MAIL || !env.REPORT_EMAIL || !env.REPORT_TO) return;
  try {
    const row = await env.DB.prepare('SELECT title, uploader FROM splats WHERE id = ?').bind(id).first();
    const body = [
      `Reason: ${reason}`,
      `Memory: ${env.VIEWER_URL}${id}`,
      `Title: ${row?.title || '(none)'}`,
      `Uploader: ${row?.uploader ?? '(gone)'}`,
      `Contact: ${contact || '(none)'}`,
      '',
      details || '(no details)',
      '',
      'Take it down or block the uploader: server/README.md, "Reports".',
    ].join('\r\n');
    const bytes = new TextEncoder().encode(body);
    let binary = '';
    for (const b of bytes) binary += String.fromCharCode(b);
    const domain = env.REPORT_EMAIL.split('@')[1];
    const raw = [
      `From: Memorooms <${env.REPORT_EMAIL}>`,
      `To: ${env.REPORT_TO}`,
      `Subject: Report (${reason}): ${id}`,
      `Message-ID: <${crypto.randomUUID()}@${domain}>`,
      `Date: ${new Date().toUTCString()}`,
      'MIME-Version: 1.0',
      'Content-Type: text/plain; charset=utf-8',
      'Content-Transfer-Encoding: base64',
      '',
      btoa(binary).replace(/.{76}/g, '$&\r\n'),
    ].join('\r\n');
    await env.MAIL.send(new EmailMessage(env.REPORT_EMAIL, env.REPORT_TO, raw));
  } catch (e) {
    console.log(`report e-mail failed: ${e.message}`);
  }
}

/** The splat's record while it is shared (not expired), else null. */
async function liveSplat(env, id) {
  const row = await env.DB.prepare('SELECT created, uploader, title, thumb FROM splats WHERE id = ?').bind(id).first();
  return row && row.created + num(env, 'LIFETIME_SECONDS') > now() ? row : null;
}

/** Width and height of a JPEG from its first frame header (SOFn), or null when it isn't one. */
function jpegSize(b) {
  if (b[0] !== 0xff || b[1] !== 0xd8) return null;
  for (let o = 2; o + 9 < b.length;) {
    if (b[o] !== 0xff) return null;
    const marker = b[o + 1], length = (b[o + 2] << 8) | b[o + 3];
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      const h = (b[o + 5] << 8) | b[o + 6], w = (b[o + 7] << 8) | b[o + 8];
      return w > 0 && h > 0 ? { w, h } : null;
    }
    if (marker === 0xda || length < 2) return null;                  // image data before any frame header
    o += 2 + length;
  }
  return null;
}


/** The viewer page for a link, with the file's URL (meta memorooms:file - the page loads it) and the memory's title and thumbnail
 *  (Open Graph: messengers' link previews) in its head. Gone or expired: the same page, status 404, without them (the page tells). */
async function linkPage(id, request, env) {
  const page = await env.ASSETS.fetch(new Request(new URL('/view/', request.url)));
  const row = await liveSplat(env, id);
  const title = row?.title || 'A memory';
  const tags = [['og:title', title], ['og:site_name', 'Memorooms'], ['og:type', 'website'], ['og:url', `${env.VIEWER_URL}${id}`],
    ['og:description', 'Walk through this place in your browser.']];
  if (row?.thumb) tags.push(['og:image', `${env.FILES_URL}t/${id}.jpg`], ['twitter:card', 'summary_large_image']);
  const rewritten = new HTMLRewriter()
    .on('head', { element(head) {
      if (!row) return;
      // the values come from uploads: escaped (escapeHtml) before they go into the page's HTML
      for (const [property, content] of tags) {
        head.append(`<meta property="${property}" content="${escapeHtml(content)}">`, { html: true });
      }
      head.append(`<meta name="memorooms:file" content="${escapeHtml(`${env.FILES_URL}s/${id}.sog`)}">`, { html: true });
    } })
    .on('title', { element(element) { if (row?.title) element.setInnerContent(`${row.title} – Memorooms`); } })
    .transform(page);
  return new Response(rewritten.body, {
    status: row ? 200 : 404,
    headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', ...SECURITY_HEADERS }
  });
}

const escapeHtml = (text) => text.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

// ---------------------------------------------------------------------------------------------------------------------------------
// SOG check, from ranges of the stored file (it is not read whole). Shared files are written by the Memorooms app, so the check takes
// exactly its layout (Zip.swift, SOG.swift) and nothing else; nothing is decompressed.
//   ZIP: stored entries only, back to back from offset 0, no extra fields or comments, the central directory right after them, the end
//        record in the last 22 bytes; the entries are exactly meta.json and the files it names.
//   meta.json: version 3, 1..MAX_GAUSSIANS gaussians; means (2 files), scales, quats, sh0 (1 file each), optionally shN (2 files).
//   textures: lossless WebP (RIFF / VP8L chunk only); per-gaussian textures hold count texels (at most 4 rows and 4 columns of
//   padding), the SH palette (shN centroids) 64 entries per row; a texture is at most its pixels' raw size (+1/8, + 4 KB) - lossless
//   WebP never grows much past that.
// What this leaves: the pixels and meta.json can hold anything (a file is only decoded by the viewer), but no more than a splat of
// that many gaussians would; data can't be added beside the splat or inflate it.

async function range(file, offset, length) {
  const object = await file.bucket.get(file.key, { range: { offset, length }, onlyIf: { etagMatches: file.etag } });
  if (!object?.body) throw new Error('missing, or another version');
  const bytes = new Uint8Array(await object.arrayBuffer());
  if (bytes.length !== length) throw new Error('short read');
  return bytes;
}

const MAX_DIR_BYTES = 4096, MAX_SH_PALETTE = 262144, SH_COEFFICIENTS = [0, 3, 8, 15];

/** {title} when the stored file (its version `etag`) is a SOG written by the app (its memory's title, for link previews), else
 *  {problem}. */
async function checkSog(bucket, key, size, etag) {
  const problem = await checkLayout({ bucket, key, etag }, size);
  return typeof problem === 'string' ? { problem } : problem;
}

/** The title when the file is a SOG written by the app, else what is wrong (a string). */
async function checkLayout(file, size) {
  try {
    const tailLength = Math.min(size, 22 + MAX_DIR_BYTES), tailStart = size - tailLength;
    const tail = await range(file, tailStart, tailLength), tv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
    const end = tailLength - 22;
    if (tv.getUint32(end, true) !== 0x06054b50) return 'not a SOG file (not a ZIP, or a ZIP comment)';
    const count = tv.getUint16(end + 10, true), dirSize = tv.getUint32(end + 12, true), dirOffset = tv.getUint32(end + 16, true);
    if (tv.getUint32(end + 4, true) !== 0 || tv.getUint16(end + 8, true) !== count || tv.getUint16(end + 20, true) !== 0 ||
        count < 6 || count > 8 || dirSize > MAX_DIR_BYTES || dirOffset + dirSize !== size - 22) return 'not a SOG file (ZIP directory)';
    const dir = tail.subarray(dirOffset - tailStart, dirOffset - tailStart + dirSize), dv = new DataView(dir.buffer, dir.byteOffset, dir.byteLength);
    const entries = new Map();
    let o = 0, next = 0;
    for (let i = 0; i < count; i++) {
      if (o + 46 > dir.length || dv.getUint32(o, true) !== 0x02014b50) return 'not a SOG file (ZIP entry)';
      const method = dv.getUint16(o + 10, true), stored = dv.getUint32(o + 20, true), raw = dv.getUint32(o + 24, true);
      const nameLength = dv.getUint16(o + 28, true), local = dv.getUint32(o + 42, true);
      if (method !== 0 || stored !== raw || dv.getUint16(o + 30, true) || dv.getUint16(o + 32, true) || local !== next ||
          o + 46 + nameLength > dir.length) return 'not a SOG file (ZIP entry)';
      const name = new TextDecoder().decode(dir.subarray(o + 46, o + 46 + nameLength));
      if (entries.has(name)) return 'not a SOG file (ZIP entry)';
      entries.set(name, { local, nameBytes: dir.subarray(o + 46, o + 46 + nameLength), start: local + 30 + nameLength, size: stored });
      o += 46 + nameLength; next = local + 30 + nameLength + stored;
    }
    if (o !== dir.length || next !== dirOffset) return 'not a SOG file (ZIP layout)';

    // the local header of an entry (stored, sizes in it - no data descriptor -, the same name, no extra field) and the first
    // `length` bytes of its data
    const opened = async (e, length) => {
      const b = await range(file, e.local, 30 + e.nameBytes.length + length), v = new DataView(b.buffer, b.byteOffset, b.byteLength);
      if (v.getUint32(0, true) !== 0x04034b50 || (v.getUint16(6, true) & 8) || v.getUint16(8, true) !== 0 || v.getUint32(18, true) !== e.size ||
          v.getUint32(22, true) !== e.size || v.getUint16(26, true) !== e.nameBytes.length || v.getUint16(28, true) !== 0 ||
          e.nameBytes.some((c, k) => b[30 + k] !== c)) return null;
      return b.subarray(30 + e.nameBytes.length);
    };

    const m = entries.get('meta.json');
    if (!m || m.size > MAX_META_BYTES) return 'not a SOG file (no meta.json)';
    // meta.json and the start of every other entry (a texture's WebP header) read at once: one round trip to R2 instead of one each
    const names = [...entries.keys()].filter((name) => name !== 'meta.json');
    const [metaBytes, ...heads] = await Promise.all([opened(m, m.size),
      ...names.map((name) => entries.get(name).size >= 25 ? opened(entries.get(name), 25) : null)]);
    const head = new Map(names.map((name, i) => [name, heads[i]]));
    if (!metaBytes) return 'not a SOG file (ZIP entry)';
    const meta = JSON.parse(new TextDecoder().decode(metaBytes));
    if (meta.version !== 3) return 'unsupported SOG version';
    const n = meta.count;
    if (!Number.isInteger(n) || n < 1 || n > MAX_GAUSSIANS) return 'not a SOG file (gaussian count)';
    const textures = new Map();                                       // file name -> whether a width × height fits it
    const perGaussian = (w, h) => w * h >= n && w * h < n + 4 * (w + h);
    const parts = [['means', 2], ['scales', 1], ['quats', 1], ['sh0', 1]];
    for (const [part, files] of parts) {
      const f = meta[part]?.files;
      if (!Array.isArray(f) || f.length !== files) return `not a SOG file (${part})`;
      for (const name of f) textures.set(name, perGaussian);
    }
    if (meta.shN !== undefined) {
      const { files: f, count: k, bands } = meta.shN;
      if (!Array.isArray(f) || f.length !== 2 || !Number.isInteger(k) || k < 1 || k > MAX_SH_PALETTE || ![1, 2, 3].includes(bands)) return 'not a SOG file (shN)';
      textures.set(f[0], (w, h) => w === 64 * SH_COEFFICIENTS[bands] && h === Math.ceil(k / 64));
      textures.set(f[1], perGaussian);
    }
    if (textures.size + 1 !== entries.size || [...textures.keys()].some((name) => name === 'meta.json' || !entries.has(name))) {
      return 'not a SOG file (files)';
    }
    for (const [name, fits] of textures) {
      const e = entries.get(name), b = head.get(name);
      if (!b) return `not a SOG file (${name})`;
      const v = new DataView(b.buffer, b.byteOffset, b.byteLength), tag = (o) => String.fromCharCode(...b.subarray(o, o + 4));
      const chunk = v.getUint32(16, true), bits = v.getUint32(21, true), w = (bits & 0x3fff) + 1, h = ((bits >>> 14) & 0x3fff) + 1;
      if (tag(0) !== 'RIFF' || v.getUint32(4, true) + 8 !== e.size || tag(8) !== 'WEBP' || tag(12) !== 'VP8L' || b[20] !== 0x2f ||
          20 + chunk + (chunk & 1) !== e.size || !fits(w, h) || e.size > w * h * 4.5 + 4096) return `not a SOG file (${name})`;
    }
    const title = meta.extras?.memorooms?.title;
    return { title: typeof title === 'string' ? title.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, MAX_TITLE) : '' };
  } catch {
    return 'not a SOG file';
  }
}
