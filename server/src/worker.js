// Memorooms sharing service (Cloudflare Worker): the Mac app uploads a splat (SOG file) and gets a public link that works for
// at most LIFETIME_SECONDS; anyone with the link downloads it (the viewer page, website/view, served by the same Worker as static
// files - see wrangler.toml [assets]; only the paths below run this code). Files in R2 (s/<id>.sog), records in D1 (migrations/).
//
//   POST   /auth/apple  JSON {identityToken, authorizationCode} from Sign in with Apple (apple.js)
//                       200 {token}: the app keeps it (Keychain) and sends it as Authorization: Bearer <token> | 401 | 403 blocked
//   DELETE /session     Bearer <token>: logs this app out (the token stops working); the last sign-in of an account takes the account
//                       record with it (not Apple's access: revoking it makes Apple e-mail the user) - links stay until they expire
//                       -> 204 | 401
//   DELETE /account     Bearer <token>: the account, its sign-ins and its splats are deleted, Apple's access revoked -> 204 | 401
//   POST   /auth/apple/notifications  from Apple (server-to-server, set in developer.apple.com): when a user stops using Sign in
//                       with Apple for the app or deletes the Apple Account, the account is deleted the same way -> 200 | 400
//   POST   /upload      Bearer <token>; body: the SOG file (Content-Length required)
//                       201 {id, url, ownerToken, expires} | 400 not a SOG | 401 | 403 blocked | 411 | 413 too large
//                       | 429 the account's hourly limit | 503 the hourly limit of all accounts (both with Retry-After)
//                       | 503 sharing not open (SHARING_OPEN is not "true"; local development headers are let through)
//   GET    /s/<id>      the file (CORS: ALLOWED_ORIGIN only), X-Memorooms-Expires: unix seconds | 404 gone or expired   (also HEAD)
//   DELETE /s/<id>      Authorization: Bearer <ownerToken> -> 204 | 403 | 404
//   PUT    /s/<id>/thumb.jpg  Bearer <ownerToken>; body: a JPEG of at most MAX_THUMB_BYTES and MAX_THUMB_SIDE pixels a side, once
//                       per splat (writes are not free)
//                       -> 204 | 400 | 403 | 404 | 409 already there | 413
//   GET    /s/<id>/thumb.jpg  the thumbnail (link previews) | 404
//   POST   /report      JSON {id, reason, details?, contact?} from the viewer's Report form -> 204 | 400 | 404 | 429 (per reporter, an
//                       hour) | 503 (all reporters, an hour); kept in D1 (reports) for the operator (README) and e-mailed to
//                       REPORT_TO from REPORT_EMAIL (binding MAIL)
//   GET    /m/<id>      the link: the viewer page (website/view) with the memory's title and thumbnail for link previews (Open
//                       Graph) | the same page with 404 when the splat is gone (it shows that)
//
// Limits, all over a rolling hour and counting attempts (also failed ones, by their Content-Length): UPLOADS_PER_HOUR per account
// (an Apple ID: costly to make again), and for all accounts together GLOBAL_UPLOADS_PER_HOUR and GLOBAL_BYTES_PER_HOUR (the bound
// when someone has many). MAX_FILE_BYTES per file; all files together STORE_CAP_BYTES - after an
// upload is stored, the oldest other files are deleted until the total fits again (first in, first out), so the store peaks at
// STORE_CAP_BYTES + MAX_FILE_BYTES. Expired files: refused on GET at once, deleted hourly (cron); a file the Worker stored but never
// recorded (killed in between) is deleted by the bucket's lifecycle rule (README).
// Uploads are checked before they are kept: exactly the layout the app writes (checkSog) - the store holds splats, not other files.

import { EmailMessage } from 'cloudflare:email';
import { verifyIdentityToken, verifyNotification, keyConfigured, exchangeCode, revoke } from './apple.js';

// MAX_GAUSSIANS: above what the app trains (6 M), with room for larger seed splats; the viewer has to run on phones too
const MAX_GAUSSIANS = 8_000_000, MAX_META_BYTES = 64 << 10;
const ID = /^[A-Za-z0-9_-]{22}$/;
const REPORT_REASONS = ['illegal', 'privacy', 'harmful', 'other'], REPORTS_PER_HOUR = 10, ALL_REPORTS_PER_HOUR = 500;
const SESSIONS_PER_USER = 10, MAX_SIGN_IN_BYTES = 16 << 10, MAX_THUMB_BYTES = 512 << 10, MAX_THUMB_SIDE = 1200, MAX_TITLE = 120;
// splats deleted per query (D1 binds at most 100 values); expiry deletes at most EXPIRE_ROUNDS × DROP_CHUNK per run (the next run
// goes on), keeping a run within the queries one invocation may make
const DROP_CHUNK = 100, EXPIRE_ROUNDS = 20;

export default {
  async fetch(request, env, ctx) {
    try {
      const url = new URL(request.url), path = url.pathname;
      if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors(env) });
      if (path === '/upload' && request.method === 'POST') return await upload(request, env);
      if (path === '/auth/apple' && request.method === 'POST') return await signIn(request, env);
      if (path === '/session' && request.method === 'DELETE') return await logOut(request, env);
      if (path === '/account' && request.method === 'DELETE') return await deleteAccount(request, env);
      if (path === '/auth/apple/notifications' && request.method === 'POST') return await appleNotification(request, env);
      if (path === '/report' && request.method === 'POST') return await report(request, env, ctx);
      const match = path.match(/^\/s\/([^/]+)$/);
      if (match) {
        if (!ID.test(match[1])) return error(404, 'not found');
        if (request.method === 'GET' || request.method === 'HEAD') return await download(match[1], request, env);
        if (request.method === 'DELETE') return await remove(match[1], request, env);
      }
      const thumb = path.match(/^\/s\/([A-Za-z0-9_-]{22})\/thumb\.jpg$/);
      if (thumb && (request.method === 'GET' || request.method === 'HEAD')) return await getThumb(thumb[1], request, env);
      if (thumb && request.method === 'PUT') return await putThumb(thumb[1], request, env);
      const page = path.match(/^\/m\/([A-Za-z0-9_-]{22})$/);
      if (page && (request.method === 'GET' || request.method === 'HEAD')) return await linkPage(page[1], request, env);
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

/** Downloads may be read by the viewer page only (its origin: ALLOWED_ORIGIN), not by other sites; apps are not affected. */
function cors(env) {
  return {
    'Access-Control-Allow-Origin': env.ALLOWED_ORIGIN, 'Access-Control-Allow-Methods': 'GET, HEAD', 'Access-Control-Max-Age': '86400',
    'Access-Control-Expose-Headers': 'X-Memorooms-Expires, Content-Length'
  };
}

function json(status, body, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });
}
const error = (status, message, headers) => json(status, { error: message }, headers);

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
  return (await env.DB.prepare('SELECT user FROM sessions WHERE hash = ?').bind(await sha256(token)).first())?.user ?? null;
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

async function upload(request, env) {
  const who = await uploader(request, env);
  if (!who) return error(401, 'not signed in');
  if (env.SHARING_OPEN !== 'true' && !who.startsWith('dev:')) return error(503, 'sharing is not open yet');
  if (await isBlocked(env, who)) return error(403, 'this account may not share');
  const length = Number(request.headers.get('Content-Length'));
  if (!Number.isInteger(length) || length <= 0 || !request.body) return error(411, 'Content-Length required');
  if (length > num(env, 'MAX_FILE_BYTES')) return error(413, `file larger than ${num(env, 'MAX_FILE_BYTES')} bytes`);
  if (length < 22) return error(400, 'not a SOG file');

  // the hourly limits: the attempt is recorded only while it keeps the uploader and everyone together within them (one statement -
  // D1 runs writes one at a time, so parallel uploads can't both slip under a count limit). Bytes count once they are stored (the row
  // gets its size after the body arrived): a claimed Content-Length whose body never comes uses up an attempt, not everyone's bytes;
  // uploads still arriving at the same time can together pass the byte limit by what they carry.
  const t = now(), limit = num(env, 'UPLOADS_PER_HOUR');
  const attempt = await env.DB.prepare(
    `INSERT INTO uploads (uploader, at, size) SELECT ?1, ?2, 0
     WHERE (SELECT COUNT(*) FROM uploads WHERE uploader = ?1 AND at > ?2 - 3600) < ?4
       AND (SELECT COUNT(*) FROM uploads WHERE at > ?2 - 3600) < ?5
       AND (SELECT COALESCE(SUM(size), 0) FROM uploads WHERE at > ?2 - 3600) + ?3 <= ?6
     RETURNING rowid AS row`
  ).bind(who, t, length, limit, num(env, 'GLOBAL_UPLOADS_PER_HOUR'), num(env, 'GLOBAL_BYTES_PER_HOUR')).first();
  if (!attempt) {
    // which limit: the uploader's own, else the shared one; wait until the oldest attempt in it leaves the hour (for the byte
    // limit possibly longer, then the next attempt tells again)
    const mine = await env.DB.prepare('SELECT COUNT(*) AS n, MIN(at) AS at FROM uploads WHERE uploader = ? AND at > ?').bind(who, t - 3600).first();
    const own = mine.n >= limit;
    const oldest = own ? mine : await env.DB.prepare('SELECT MIN(at) AS at FROM uploads WHERE at > ?').bind(t - 3600).first();
    const wait = String(Math.max(1, (oldest?.at ?? t) + 3600 - t));
    return own ? error(429, `at most ${limit} uploads an hour`, { 'Retry-After': wait })
      : error(503, 'sharing is busy, try again later', { 'Retry-After': wait });
  }

  // how long each part takes (Workers' clock moves on during I/O): logged for `wrangler tail`
  const phases = [], started = Date.now();
  let lap = started;
  const mark = (name) => { const t2 = Date.now(); phases.push(`${name} ${t2 - lap} ms`); lap = t2; };
  mark('checks and limits');
  const id = randomId(16), key = `s/${id}.sog`;
  const object = await env.SPLATS.put(key, request.body, { httpMetadata: { contentType: 'application/octet-stream' } });
  mark('stored');
  if (object) await env.DB.prepare('UPDATE uploads SET size = ? WHERE rowid = ?').bind(object.size, attempt.row).run();
  const checked = object?.size !== length ? { problem: 'upload incomplete' } : await checkSog(env.SPLATS, key, length);
  const problem = checked.problem;
  mark('checked');
  if (problem) {
    await env.SPLATS.delete(key);
    return error(400, problem);
  }
  const ownerToken = randomId(32);
  await env.DB.prepare('INSERT INTO splats (id, size, created, uploader, owner, title) VALUES (?, ?, ?, ?, ?, ?)')
    .bind(id, length, t, who, await sha256(ownerToken), checked.title).run();
  // the account may have been deleted while the file was arriving (deleteUser removes the record first, then the splats): its
  // splat must not stay
  if (who.startsWith('user:') && !await env.DB.prepare('SELECT 1 AS u FROM users WHERE id = ?').bind(who.slice(5)).first()) {
    await drop(env, [id]);
    return error(401, 'not signed in');
  }
  mark('recorded');
  try { await evict(env, id); } catch (e) { console.error('evict', e); }   // the upload is done either way; the next one evicts
  mark('evicted');
  console.log(`upload ${(length / 1e6).toFixed(1)} MB in ${Date.now() - started} ms: ${phases.join(', ')}`);
  const expires = t + num(env, 'LIFETIME_SECONDS');
  return json(201, { id, url: `${env.VIEWER_URL}${id}`, ownerToken, expires });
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
  await env.DB.prepare('DELETE FROM uploads WHERE at <= ?').bind(t - 3600).run();
}

async function download(id, request, env) {
  const row = await env.DB.prepare('SELECT created FROM splats WHERE id = ?').bind(id).first();
  const expires = row ? row.created + num(env, 'LIFETIME_SECONDS') : 0;
  if (!row || expires <= now()) return error(404, 'not found', cors(env));
  const object = request.method === 'HEAD' ? await env.SPLATS.head(`s/${id}.sog`) : await env.SPLATS.get(`s/${id}.sog`);
  if (!object) return error(404, 'not found', cors(env));
  const headers = {
    ...cors(env), 'Content-Type': 'application/octet-stream', 'Content-Length': String(object.size), 'X-Content-Type-Options': 'nosniff',
    'Content-Disposition': `attachment; filename="${id}.sog"`, 'Cache-Control': 'public, max-age=300', 'X-Memorooms-Expires': String(expires)
  };
  return new Response(request.method === 'HEAD' ? null : object.body, { headers });
}

async function remove(id, request, env) {
  const token = (request.headers.get('Authorization') ?? '').replace(/^Bearer\s+/i, '');
  const row = await env.DB.prepare('SELECT owner FROM splats WHERE id = ?').bind(id).first();
  if (!row) return error(404, 'not found');
  if (!token || !same(await sha256(token), row.owner)) return error(403, 'not the owner');
  await drop(env, [id]);
  return new Response(null, { status: 204 });
}

/** A report of a shared memory (the viewer's Report form): kept for the operator. Limited per reporter (IP address, hashed with the
 *  day - not kept as such) and for everyone together, so the table can't be flooded. The memory must exist (or have existed: a
 *  record, even expired). */
async function report(request, env, ctx) {
  const body = await smallJson(request);
  const text = (value, max) => typeof value === 'string' ? value.replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, '').trim().slice(0, max) : '';
  if (!body || !ID.test(body.id ?? '') || !REPORT_REASONS.includes(body.reason)) return error(400, 'id and reason expected');
  if (!await env.DB.prepare('SELECT 1 AS s FROM splats WHERE id = ?').bind(body.id).first()) return error(404, 'not found');
  const t = now(), day = Math.floor(t / 86400);
  const reporter = await sha256(`${request.headers.get('CF-Connecting-IP') ?? ''}|${day}`);
  const stored = await env.DB.prepare(
    `INSERT INTO reports (splat, reason, details, contact, reporter, at) SELECT ?1, ?2, ?3, ?4, ?5, ?6
     WHERE (SELECT COUNT(*) FROM reports WHERE reporter = ?5 AND at > ?6 - 3600) < ?7
       AND (SELECT COUNT(*) FROM reports WHERE at > ?6 - 3600) < ?8`
  ).bind(body.id, body.reason, text(body.details, 2000), text(body.contact, 200), reporter, t, REPORTS_PER_HOUR, ALL_REPORTS_PER_HOUR).run();
  if (!stored.meta.changes) {
    const mine = await env.DB.prepare('SELECT COUNT(*) AS n FROM reports WHERE reporter = ? AND at > ?').bind(reporter, t - 3600).first();
    return mine.n >= REPORTS_PER_HOUR ? error(429, 'too many reports, try again later') : error(503, 'try again later');
  }
  console.log(`report: ${body.reason} for ${body.id}`);
  ctx.waitUntil(mailReport(env, body.id, body.reason, text(body.details, 2000), text(body.contact, 200)));
  return new Response(null, { status: 204 });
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
  const row = await env.DB.prepare('SELECT created, owner, title, thumb FROM splats WHERE id = ?').bind(id).first();
  return row && row.created + num(env, 'LIFETIME_SECONDS') > now() ? row : null;
}

async function putThumb(id, request, env) {
  const row = await liveSplat(env, id);
  if (!row) return error(404, 'not found');
  const token = (request.headers.get('Authorization') ?? '').replace(/^Bearer\s+/i, '');
  if (!token || !same(await sha256(token), row.owner)) return error(403, 'not the owner');
  if (row.thumb) return error(409, 'the thumbnail is already there');
  const length = Number(request.headers.get('Content-Length'));
  if (!Number.isInteger(length) || length <= 0 || !request.body) return error(411, 'Content-Length required');
  if (length > MAX_THUMB_BYTES) return error(413, `thumbnail larger than ${MAX_THUMB_BYTES} bytes`);
  const bytes = new Uint8Array(await request.arrayBuffer());
  // a JPEG (start and end of image markers) of a link preview's size: its frame header's width and height
  const size = bytes.length === length && bytes[length - 2] === 0xff && bytes[length - 1] === 0xd9 ? jpegSize(bytes) : null;
  if (!size) return error(400, 'a JPEG image expected');
  if (size.w > MAX_THUMB_SIDE || size.h > MAX_THUMB_SIDE) return error(400, `at most ${MAX_THUMB_SIDE} pixels a side`);
  await env.SPLATS.put(`t/${id}.jpg`, bytes, { httpMetadata: { contentType: 'image/jpeg' } });
  await env.DB.prepare('UPDATE splats SET thumb = 1 WHERE id = ?').bind(id).run();
  return new Response(null, { status: 204 });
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

async function getThumb(id, request, env) {
  const row = await liveSplat(env, id);
  const object = row?.thumb ? (request.method === 'HEAD' ? await env.SPLATS.head(`t/${id}.jpg`) : await env.SPLATS.get(`t/${id}.jpg`)) : null;
  if (!object) return error(404, 'not found');
  return new Response(request.method === 'HEAD' ? null : object.body, { headers: {
    'Content-Type': 'image/jpeg', 'Content-Length': String(object.size), 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'public, max-age=300'
  } });
}

/** The viewer page for a link, with the memory's title and thumbnail in its head (Open Graph: messengers' link previews). The page
 *  finds the id in its own path. Gone or expired: the same page, status 404, without them (the page tells). */
async function linkPage(id, request, env) {
  const page = await env.ASSETS.fetch(new Request(new URL('/view/', request.url)));
  const row = await liveSplat(env, id);
  const title = row?.title || 'A memory';
  const tags = [['og:title', title], ['og:site_name', 'Memorooms'], ['og:type', 'website'], ['og:url', `${env.VIEWER_URL}${id}`],
    ['og:description', 'Walk through this place in your browser.']];
  if (row?.thumb) tags.push(['og:image', new URL(`/s/${id}/thumb.jpg`, env.VIEWER_URL).href], ['twitter:card', 'summary_large_image']);
  const rewritten = new HTMLRewriter()
    .on('head', { element(head) {
      if (!row) return;
      // the values come from uploads: escaped (escapeHtml) before they go into the page's HTML
      for (const [property, content] of tags) {
        head.append(`<meta property="${property}" content="${escapeHtml(content)}">`, { html: true });
      }
    } })
    .on('title', { element(element) { if (row?.title) element.setInnerContent(`${row.title} – Memorooms`); } })
    .transform(page);
  return new Response(rewritten.body, {
    status: row ? 200 : 404,
    headers: { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' }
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

async function range(bucket, key, offset, length) {
  const object = await bucket.get(key, { range: { offset, length } });
  if (!object) throw new Error('missing');
  const bytes = new Uint8Array(await object.arrayBuffer());
  if (bytes.length !== length) throw new Error('short read');
  return bytes;
}

const MAX_DIR_BYTES = 4096, MAX_SH_PALETTE = 262144, SH_COEFFICIENTS = [0, 3, 8, 15];

/** {title} when the stored file is a SOG written by the app (its memory's title, for link previews), else {problem}. */
async function checkSog(bucket, key, size) {
  const problem = await checkLayout(bucket, key, size);
  return typeof problem === 'string' ? { problem } : problem;
}

/** The title when the file is a SOG written by the app, else what is wrong (a string). */
async function checkLayout(bucket, key, size) {
  try {
    const tailLength = Math.min(size, 22 + MAX_DIR_BYTES), tailStart = size - tailLength;
    const tail = await range(bucket, key, tailStart, tailLength), tv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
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
      const b = await range(bucket, key, e.local, 30 + e.nameBytes.length + length), v = new DataView(b.buffer, b.byteOffset, b.byteLength);
      if (v.getUint32(0, true) !== 0x04034b50 || (v.getUint16(6, true) & 8) || v.getUint16(8, true) !== 0 || v.getUint32(18, true) !== e.size ||
          v.getUint32(22, true) !== e.size || v.getUint16(26, true) !== e.nameBytes.length || v.getUint16(28, true) !== 0 ||
          e.nameBytes.some((c, k) => b[30 + k] !== c)) return null;
      return b.subarray(30 + e.nameBytes.length);
    };

    const m = entries.get('meta.json');
    if (!m || m.size > MAX_META_BYTES) return 'not a SOG file (no meta.json)';
    const metaBytes = await opened(m, m.size);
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
      const e = entries.get(name), b = e.size >= 25 ? await opened(e, 25) : null;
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
