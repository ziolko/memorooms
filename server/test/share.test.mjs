// End-to-end test of the sharing service against `wrangler dev` (R2 and D1 simulated locally, fresh state in a temporary folder,
// small limits so they can be hit): node test/share.test.mjs
import { spawn, execFileSync } from 'node:child_process';
import { createServer } from 'node:http';
import { generateKeyPairSync, sign, verify, createHash } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const PORT = 8799, BASE = `http://127.0.0.1:${PORT}`, SECRET = 'test-secret';
const LIMITS = { MAX_FILE_BYTES: 3_000_000, STORE_CAP_BYTES: 2_500_000, UPLOADS_PER_HOUR: 3, ACCOUNT_BYTES_PER_HOUR: 5_000_000, GLOBAL_UPLOADS_PER_HOUR: 1000, GLOBAL_BYTES_PER_HOUR: 9_000_000, LIFETIME_SECONDS: 30,
  SHARING_OPEN: 'true', VIEWER_URL: 'https://memorooms.app/', LOCAL_R2: 'true', FILES_URL: `${BASE}/dev-r2/` };   // over .dev.vars
const state = mkdtempSync(join(tmpdir(), 'memorooms-share-'));
const wrangler = join(import.meta.dirname, '..', 'node_modules', '.bin', 'wrangler');

// --- SOGs as the app writes them (Zip.swift: stored entries back to back; WebP headers with the right sizes - pixel data doesn't
// matter to the server), and variants of the layout the server must refuse ---
function crc32(bytes) {
  let c = ~0;
  for (const b of bytes) { c ^= b; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; }
  return ~c >>> 0;
}
function zip(files, { method = 0, comment = '', gap = 0 } = {}) {
  const parts = [], dir = [];
  let offset = 0;
  for (const [name, data] of files) {
    const n = Buffer.from(name), crc = crc32(data), h = Buffer.alloc(30), c = Buffer.alloc(46);
    h.writeUInt32LE(0x04034b50, 0); h.writeUInt16LE(20, 4); h.writeUInt16LE(method, 8); h.writeUInt32LE(crc, 14); h.writeUInt32LE(data.length, 18); h.writeUInt32LE(data.length, 22); h.writeUInt16LE(n.length, 26);
    c.writeUInt32LE(0x02014b50, 0); c.writeUInt16LE(20, 4); c.writeUInt16LE(20, 6); c.writeUInt16LE(method, 10); c.writeUInt32LE(crc, 16); c.writeUInt32LE(data.length, 20); c.writeUInt32LE(data.length, 24);
    c.writeUInt16LE(n.length, 28); c.writeUInt32LE(offset, 42);
    parts.push(h, n, data, Buffer.alloc(gap)); dir.push(c, n); offset += 30 + n.length + data.length + gap;
  }
  const central = Buffer.concat(dir), end = Buffer.alloc(22), note = Buffer.from(comment);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(files.length, 8); end.writeUInt16LE(files.length, 10);
  end.writeUInt32LE(central.length, 12); end.writeUInt32LE(offset, 16); end.writeUInt16LE(note.length, 20);
  return Buffer.concat([...parts, central, end, note]);
}
/** A lossless WebP header for a width × height image, then `bytes` of (dummy) image data, then `junk` after the image. */
function webp(w, h, bytes = 16, junk = 0) {
  const body = Buffer.alloc(5 + bytes, 1);
  body[0] = 0x2f; body.writeUInt32LE((w - 1) | ((h - 1) << 14), 1);
  const pad = body.length & 1, out = Buffer.alloc(20 + body.length + pad + junk);
  out.write('RIFF', 0); out.writeUInt32LE(out.length - 8, 4); out.write('WEBPVP8L', 8); out.writeUInt32LE(body.length, 16); body.copy(out, 20);
  return out;
}
const COUNT = 1000, SIDE = 32;                                         // the app's texture size for COUNT gaussians: 32 × 32
/** The app's texture size for n gaussians (SOG.swift). */
function sideFor(n) { const w = Math.ceil(Math.sqrt(n) / 4) * 4; return [w, Math.ceil(n / w / 4) * 4]; }
/** A SOG whose first texture has `padding` bytes of image data: as many gaussians as make that a plausible size. */
function sogFiles(padding = 1_000_000, meta = {}, size) {
  const n = meta.count ?? Math.max(COUNT, Math.ceil(padding / 4)), dims = size ?? sideFor(n);
  const names = ['means_l.webp', 'means_u.webp', 'quats.webp', 'scales.webp', 'sh0.webp'];
  const m = { version: 3, count: n, means: { files: names.slice(0, 2) }, quats: { files: [names[2]] }, scales: { files: [names[3]] }, sh0: { files: [names[4]] }, ...meta };
  return [...names.map((name, i) => [name, webp(...dims, i === 0 ? padding : 16)]), ['meta.json', Buffer.from(JSON.stringify(m))]];
}
const sog = (padding, meta, options) => zip(sogFiles(padding, meta), options);

// --- a stand-in for Apple's Sign in with Apple server: its signing key (identity tokens), the team's key (client secrets), the
// authorization codes it accepts and the refresh tokens it revoked ---
const APPLE_PORT = 8798, CLIENT_ID = 'com.memorooms.test', TEAM_ID = 'TEAMID1234', KEY_ID = 'KEY123';
const appleKey = generateKeyPairSync('rsa', { modulusLength: 2048 }), teamKey = generateKeyPairSync('ec', { namedCurve: 'P-256' });
const b64url = (b) => Buffer.from(b).toString('base64url');
function identityToken(claims = {}, key = appleKey.privateKey, kid = 'apple1') {
  const t = Math.floor(Date.now() / 1000);
  const data = `${b64url(JSON.stringify({ alg: 'RS256', kid }))}.${b64url(JSON.stringify({ iss: 'https://appleid.apple.com', aud: CLIENT_ID, iat: t, exp: t + 600, sub: '001234.abcdef', ...claims }))}`;
  return `${data}.${b64url(sign('sha256', Buffer.from(data), key))}`;
}
const revoked = [];
const apple = createServer(async (req, res) => {
  let body = '';
  for await (const chunk of req) body += chunk;
  const send = (status, value) => { res.writeHead(status, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(value)); };
  if (req.url === '/auth/keys') return send(200, { keys: [{ ...appleKey.publicKey.export({ format: 'jwk' }), kid: 'apple1', alg: 'RS256', use: 'sig' }] });
  const f = new URLSearchParams(body), [h, c, sig] = (f.get('client_secret') ?? '').split('.');
  const claims = c ? JSON.parse(Buffer.from(c, 'base64url')) : {};
  const secretOk = sig && JSON.parse(Buffer.from(h, 'base64url')).kid === KEY_ID && claims.iss === TEAM_ID && claims.sub === CLIENT_ID &&
    claims.aud === 'https://appleid.apple.com' && verify('sha256', Buffer.from(`${h}.${c}`), { key: teamKey.publicKey, dsaEncoding: 'ieee-p1363' }, Buffer.from(sig, 'base64url'));
  if (!secretOk || f.get('client_id') !== CLIENT_ID) return send(400, { error: 'invalid_client' });
  if (req.url === '/auth/token') {                                     // code "good-..." is valid; "...for:<sub>" names its user
    const code = f.get('code') ?? '', sub = code.split('for:')[1] ?? '001234.abcdef';
    return code.startsWith('good') ? send(200, { refresh_token: `refresh-${code}`, id_token: identityToken({ sub }) }) : send(400, { error: 'invalid_grant' });
  }
  if (req.url === '/auth/revoke') { revoked.push(f.get('token')); return send(200, {}); }
  send(404, {});
}).listen(APPLE_PORT, '127.0.0.1');
const APPLE = { APPLE_AUTH_URL: `http://127.0.0.1:${APPLE_PORT}`, APPLE_CLIENT_ID: CLIENT_ID, APPLE_TEAM_ID: TEAM_ID, APPLE_KEY_ID: KEY_ID,
  APPLE_PRIVATE_KEY: teamKey.privateKey.export({ format: 'der', type: 'pkcs8' }).toString('base64') };

// --- requests ---
const dev = (device) => ({ 'X-Memorooms-Dev': SECRET, 'X-Memorooms-Device': device });
/** The app's upload: started with the sizes, the files PUT to the URLs it gave (here the Worker's local stand-in for R2), finished.
 *  -> the response that ended it (the start's when refused). */
async function share(body, auth, thumb) {
  const start = await fetch(`${BASE}/upload`, { method: 'POST', headers: { ...auth, 'Content-Type': 'application/json' },
    body: JSON.stringify({ size: body.length, thumbSize: thumb?.length ?? 0 }) });
  if (start.status !== 200) return start;
  const urls = await start.json();
  assert.equal((await fetch(urls.file, { method: 'PUT', body })).status, 200);
  if (thumb) assert.equal((await fetch(urls.thumb, { method: 'PUT', body: thumb })).status, 200);
  return fetch(`${BASE}/upload/${urls.id}`, { method: 'POST', headers: auth });
}
const up = (body, deviceId = 'a', thumb) => share(body, dev(deviceId), thumb);
const get = (id) => fetch(`${BASE}/dev-r2/s/${id}.sog`);                // the shared file, as from the bucket's public domain
const subOf = (token) => JSON.parse(Buffer.from(token.split('.')[1], 'base64url')).sub;
const signIn = (identity, code = `good-1-for:${subOf(identity.includes('.') ? identity : 'a.e30.c')}`) => fetch(`${BASE}/auth/apple`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ identityToken: identity, authorizationCode: code })
});
const upAs = (body, token) => share(body, { Authorization: `Bearer ${token}` });
async function upOk(body, deviceId, thumb) {
  const r = await up(body, deviceId, thumb);
  assert.equal(r.status, 201, await r.clone().text());
  return r.json();
}

// --- server ---
execFileSync(wrangler, ['d1', 'migrations', 'apply', 'DB', '--local', '--persist-to', state], { stdio: 'ignore', env: { ...process.env, CI: '1' } });
const server = spawn(wrangler, ['dev', '--port', String(PORT), '--persist-to', state, '--test-scheduled', '--show-interactive-dev-session=false',
  '--var', `DEV_SECRET:${SECRET}`, ...Object.entries({ ...LIMITS, ...APPLE }).flatMap(([k, v]) => ['--var', `${k}:${v}`])], { stdio: 'ignore' });
const sql = (command) => execFileSync(wrangler, ['d1', 'execute', 'DB', '--local', '--persist-to', state, '--command', command], { stdio: 'ignore', env: { ...process.env, CI: '1' } });
let passed = 0;
const test = async (name, f) => { await f(); passed++; console.log(`ok - ${name}`); };
try {
  for (let i = 0; ; i++) {
    try { await fetch(`${BASE}/`); break; } catch { if (i > 100) throw new Error('wrangler dev did not start'); await new Promise((r) => setTimeout(r, 300)); }
  }

  await test('website: static files served, ignored files not, vendor files cached long', async () => {
    for (const path of ['/', '/privacy/', '/view/']) {
      const r = await fetch(`${BASE}${path}`);
      assert.equal(r.status, 200, path);
      assert.match(r.headers.get('content-type'), /text\/html/, path);
    }
    for (const path of ['/', '/view/', '/aaaaaaaaaaaa', '/upload']) {       // static files, a link page, the service's JSON
      const r = await fetch(`${BASE}${path}`);
      assert.equal(r.headers.get('x-content-type-options'), 'nosniff', path);
      assert.match(r.headers.get('strict-transport-security'), /max-age=\d+/, path);
      await r.arrayBuffer();
    }
    assert.equal((await fetch(`${BASE}/.assetsignore`)).status, 404);
    const engine = await fetch(`${BASE}/view/vendor/playcanvas-2.24.2.min.mjs`);
    assert.equal(engine.status, 200);
    assert.match(engine.headers.get('cache-control'), /immutable/);
    await engine.arrayBuffer();
  });

  await test('upload without signing in is refused', async () => {
    assert.equal((await fetch(`${BASE}/upload`, { method: 'POST', body: JSON.stringify({ size: 1000 }) })).status, 401);
    assert.equal((await upAs(sog(10), 'x'.repeat(43))).status, 401);
  });

  await test('Sign in with Apple: only valid identity tokens for this app; the code exchanged with the team key', async () => {
    const other = generateKeyPairSync('rsa', { modulusLength: 2048 }).privateKey, t = Math.floor(Date.now() / 1000);
    const refused = {
      'not a token': 'abc',
      'signed by someone else': identityToken({}, other),
      'unknown key id': identityToken({}, other, 'apple9'),
      'another app': identityToken({ aud: 'com.example.other' }),
      'another issuer': identityToken({ iss: 'https://example.com' }),
      'expired': identityToken({ exp: t - 1 })
    };
    for (const [name, token] of Object.entries(refused)) assert.equal((await signIn(token)).status, 401, name);
    assert.equal((await signIn(identityToken(), 'bad-code')).status, 401, 'code Apple refuses');
    assert.equal((await signIn(identityToken({ sub: 'victim' }), 'good-x-for:attacker')).status, 401, 'code of another user');
    const big = await fetch(`${BASE}/auth/apple`, { method: 'POST', body: new ReadableStream({ start(c) { c.enqueue(new Uint8Array(100_000).fill(32)); c.close(); } }), duplex: 'half' });
    assert.equal(big.status, 400, 'large body without Content-Length');
    const r = await signIn(identityToken());
    assert.equal(r.status, 200);
    assert.match((await r.json()).token, /^[A-Za-z0-9_-]{43}$/);
  });

  await test('signed in: uploads; the hourly limit is per Apple account, across sign-ins', async () => {
    const user = { sub: 'limit.user' }, one = (await (await signIn(identityToken(user))).json()).token, two = (await (await signIn(identityToken(user), 'good-2-for:limit.user')).json()).token;
    for (let i = 0; i < LIMITS.UPLOADS_PER_HOUR; i++) assert.equal((await upAs(sog(10), i % 2 ? one : two)).status, 201);
    assert.equal((await upAs(sog(10), one)).status, 429);
    const other = (await (await signIn(identityToken({ sub: 'someone.else' }))).json()).token;
    assert.equal((await upAs(sog(10), other)).status, 201);
  });

  await test('delete account: splats gone, sign-ins invalid, Apple access revoked; signing in again works', async () => {
    const user = { sub: 'leaving.user' }, token = (await (await signIn(identityToken(user), 'good-leaving-for:leaving.user')).json()).token;
    const shared = await (await upAs(sog(10), token)).json();
    assert.equal((await get(shared.id)).status, 200);
    assert.equal((await fetch(`${BASE}/account`, { method: 'DELETE', headers: { Authorization: 'Bearer nope' } })).status, 401);
    assert.equal((await fetch(`${BASE}/account`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } })).status, 204);
    assert.equal((await get(shared.id)).status, 404);
    assert.equal((await upAs(sog(10), token)).status, 401);
    assert.deepEqual(revoked, ['refresh-good-leaving-for:leaving.user']);
    assert.equal((await signIn(identityToken(user), 'good-back-for:leaving.user')).status, 200);
  });

  await test('log out: that sign-in stops working; the last one takes the account record (no revocation at Apple), links stay', async () => {
    const user = { sub: 'logout.user' }, out = (token) => fetch(`${BASE}/session`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } });
    const one = (await (await signIn(identityToken(user), 'good-o1-for:logout.user')).json()).token;
    const two = (await (await signIn(identityToken(user), 'good-o2-for:logout.user')).json()).token;
    const shared = await (await upAs(sog(10), one)).json();
    const before = revoked.length;
    assert.equal((await out(one)).status, 204);
    assert.equal((await upAs(sog(10), one)).status, 401, 'logged out');
    assert.equal((await upAs(sog(10), two)).status, 201, 'the other sign-in still works');
    assert.equal(revoked.length, before, 'account kept while signed in elsewhere');
    assert.equal((await out(two)).status, 204);
    assert.equal(revoked.length, before, 'no revocation at Apple (it would e-mail the user)');
    const left = execFileSync(wrangler, ['d1', 'execute', 'DB', '--local', '--persist-to', state, '--json', '--command',
      `SELECT COUNT(*) AS n FROM users WHERE id = '${createHash('sha256').update(user.sub).digest('hex')}'`], { env: { ...process.env, CI: '1' } });
    assert.equal(JSON.parse(left)[0].results[0].n, 0, 'last sign-in: the account record is gone');
    assert.equal((await out(two)).status, 401);
    assert.equal((await get(shared.id)).status, 200, 'links stay until they expire');
    // signed in again: the same account, its link is still its own to stop
    const back = (await (await signIn(identityToken(user), 'good-o3-for:logout.user')).json()).token;
    const other = (await (await signIn(identityToken({ sub: 'logout.other' }), 'good-o4-for:logout.other')).json()).token;
    const stop = (token) => fetch(`${BASE}/s/${shared.id}`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } });
    assert.equal((await stop(two)).status, 401, 'logged out');
    assert.equal((await stop(other)).status, 403, 'another account');
    assert.equal((await stop(back)).status, 204);
    assert.equal((await get(shared.id)).status, 404);
  });

  await test('notifications from Apple: consent revoked / Apple Account deleted -> the account goes; forged ones refused', async () => {
    const notify = (events, key, claims = {}) => {
      const t = Math.floor(Date.now() / 1000);
      const data = `${b64url(JSON.stringify({ alg: 'RS256', kid: 'apple1' }))}.${b64url(JSON.stringify({ iss: 'https://appleid.apple.com', aud: CLIENT_ID, iat: t, jti: 'n1', events: JSON.stringify(events), ...claims }))}`;
      return fetch(`${BASE}/auth/apple/notifications`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ payload: `${data}.${b64url(sign('sha256', Buffer.from(data), key ?? appleKey.privateKey))}` }) });
    };
    const revokedBefore = revoked.length;
    for (const type of ['consent-revoked', 'account-delete']) {
      const user = { sub: `notified.${type}` }, token = (await (await signIn(identityToken(user))).json()).token;
      const shared = await (await upAs(sog(10), token)).json();
      const other = generateKeyPairSync('rsa', { modulusLength: 2048 }).privateKey;
      assert.equal((await notify({ type, sub: user.sub, event_time: Date.now() }, other)).status, 400, 'forged');
      assert.equal((await notify({ type, sub: user.sub }, null, { aud: 'com.example.other' })).status, 400, 'another app');
      assert.equal((await notify({ type, sub: user.sub }, null, { iat: Math.floor(Date.now() / 1000) - 2 * 86400 })).status, 400, 'stale (replayed)');
      assert.equal((await get(shared.id)).status, 200);
      assert.equal((await notify({ type: 'email-disabled', sub: user.sub })).status, 200);
      assert.equal((await upAs(sog(10), token)).status, 201, 'other events change nothing');
      assert.equal((await notify({ type, sub: user.sub, event_time: Date.now() })).status, 200);
      assert.equal((await get(shared.id)).status, 404, type);
      assert.equal((await upAs(sog(10), token)).status, 401, type);
    }
    assert.equal(revoked.length, revokedBefore, 'no revocation for accounts Apple said are gone');
  });

  await test('blocked account: no sign-in, no uploads (also with a sign-in from before), also after deleting the account', async () => {
    const user = { sub: 'blocked.user' }, token = (await (await signIn(identityToken(user))).json()).token;
    const shared = await (await upAs(sog(10), token)).json();
    sql(`INSERT INTO blocked (uploader, at) SELECT uploader, 0 FROM splats WHERE id = '${shared.id}'`);   // README: block by a splat's id
    assert.equal((await upAs(sog(10), token)).status, 403);
    assert.equal((await signIn(identityToken(user))).status, 403);
    assert.equal((await fetch(`${BASE}/account`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } })).status, 204);
    assert.equal((await signIn(identityToken(user))).status, 403);
  });

  const file = sog(1_000_000);
  let first;
  await test('upload, link, download (same bytes; the link page names the file)', async () => {
    first = await upOk(file, 'a');
    assert.match(first.id, /^[0-9a-hjkmnp-tv-z]{12}$/);
    assert.equal(first.url, `https://memorooms.app/${first.id}`);
    const r = await get(first.id);
    assert.equal(r.status, 200);
    assert.ok(Buffer.from(await r.arrayBuffer()).equals(file));
    assert.ok((await (await fetch(`${BASE}/${first.id}`)).text()).includes(`<meta name="memorooms:file" content="${BASE}/dev-r2/s/${first.id}.sog">`));
  });

  await test('uploads: finished once, by their uploader, complete; unchecked files are not public', async () => {
    const start = async (device, size) => (await fetch(`${BASE}/upload`, { method: 'POST', headers: dev(device), body: JSON.stringify({ size }) })).json();
    const finish = (id, device) => fetch(`${BASE}/upload/${id}`, { method: 'POST', headers: dev(device) });
    const body = sog(10), started = await start('h', body.length);
    assert.equal((await fetch(started.file, { method: 'PUT', body: Buffer.concat([body, Buffer.alloc(1)]) })).status, 403, 'size is signed');
    assert.equal((await fetch(started.file.replace(/sig=\w+/, 'sig=0'), { method: 'PUT', body })).status, 403, 'signature');
    assert.equal((await fetch(started.file, { method: 'PUT', body })).status, 200);
    assert.equal((await fetch(`${BASE}/dev-r2/u/${started.id}.sog`)).status, 404, 'not public before the check');
    assert.equal((await finish(started.id, 'not-h')).status, 404, 'another uploader');
    assert.equal((await finish(started.id, 'h')).status, 201);
    assert.equal((await finish(started.id, 'h')).status, 404, 'finished once');
    const empty = await start('h', body.length);
    assert.equal((await finish(empty.id, 'h')).status, 400, 'nothing uploaded');
    assert.equal((await fetch(`${BASE}/${empty.id}`)).status, 404);
  });

  await test('link page /<id>: the viewer with the title (escaped) and thumbnail for link previews; gone -> 404', async () => {
    let own = await upOk(sog(10, { extras: { memorooms: { title: 'Kitchen <b>"2"</b> & co' } } }), 'page');
    let r = await fetch(`${BASE}/${own.id}`), html = await r.text();
    assert.equal(r.status, 200);
    assert.match(html, /<canvas/, 'the viewer page');
    assert.ok(html.includes('content="Kitchen &lt;b&gt;&quot;2&quot;&lt;/b&gt; &amp; co"'), 'og:title escaped');
    assert.ok(html.includes('<title>Kitchen &lt;b&gt;"2"&lt;/b&gt; &amp; co – Memorooms</title>'), 'title escaped');
    assert.ok(!html.includes('<b>"2"</b>'), 'no raw HTML from the upload');
    assert.ok(!html.includes('<meta property="og:image"'), 'no thumbnail');   // the tag: the viewer's own script names og:image too
    // typed by hand: any case, hyphens, o for 0, i or l for 1 - the same link
    const typed = own.id.toUpperCase().replace(/0/g, 'O').replace(/1/g, 'l').replace(/^(.{4})(.{4})/, '$1-$2-');
    assert.ok((await (await fetch(`${BASE}/${typed}`)).text()).includes('og:title'), typed);
    assert.equal((await fetch(`${BASE}/${typed}`, { method: 'HEAD' })).status, 200, typed);
    // a JPEG-shaped file: start, an APP0 segment, a frame header (SOF0) of w × h, filler, end
    const fakeJpeg = (w, h) => Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 16]), Buffer.alloc(14, 1),
      Buffer.from([0xff, 0xc0, 0, 17, 8, h >> 8, h & 255, w >> 8, w & 255, 3]), Buffer.alloc(9, 1), Buffer.alloc(1000, 3), Buffer.from([0xff, 0xd9])]);
    const jpeg = fakeJpeg(1200, 630);
    const refused = { 'not a JPEG': [Buffer.from('<svg onload=alert(1)>'), 400], 'larger than a link preview': [fakeJpeg(4000, 3000), 400],
      'no frame header': [Buffer.concat([Buffer.from([0xff, 0xd8]), Buffer.alloc(100, 5), Buffer.from([0xff, 0xd9])]), 400],
      'too many bytes': [Buffer.alloc(600 << 10, 0xff), 413] };
    for (const [name, [thumb, status]] of Object.entries(refused)) {
      assert.equal((await up(sog(10), `thumb-${name.replace(/\W+/g, '-')}`, thumb)).status, status, name);
    }
    own = await upOk(sog(10), 'page', jpeg);
    r = await fetch(`${BASE}/dev-r2/t/${own.id}.jpg`);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get('content-type'), 'image/jpeg');
    assert.ok(Buffer.from(await r.arrayBuffer()).equals(jpeg));
    html = await (await fetch(`${BASE}/${own.id}`)).text();
    assert.ok(html.includes(`property="og:image" content="${BASE}/dev-r2/t/${own.id}.jpg"`));
    assert.equal((await fetch(`${BASE}/s/${own.id}`, { method: 'DELETE', headers: dev('page') })).status, 204);
    assert.equal((await fetch(`${BASE}/dev-r2/t/${own.id}.jpg`)).status, 404, 'thumbnail goes with the splat');
    r = await fetch(`${BASE}/${own.id}`);
    assert.equal(r.status, 404);
    assert.ok(!(await r.text()).includes('og:title'));
    for (const path of ['/not-an-id', '/m/' + own.id, '/' + own.id + 'x', '/u' + own.id.slice(1)]) assert.equal((await fetch(BASE + path)).status, 404, path);
  });

  await test('report: kept for the operator, validated, limited per reporter', async () => {
    const own = await upOk(sog(10), 'reported');
    const send = (body) => fetch(`${BASE}/report`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    assert.equal((await send({ id: own.id, reason: 'privacy', details: 'This is my flat', contact: 'me@example.com' })).status, 204);
    assert.equal((await send({ id: own.id, reason: 'nonsense' })).status, 400, 'unknown reason');
    // as a form on another website would send it (no preflight): not taken
    assert.equal((await fetch(`${BASE}/report`, { method: 'POST', headers: { 'Content-Type': 'text/plain' },
      body: JSON.stringify({ id: own.id, reason: 'other' }) })).status, 400, 'not JSON by its Content-Type');
    assert.equal((await send({ id: 'aaaaaaaaaaaa', reason: 'other' })).status, 404, 'no such memory');
    const rows = JSON.parse(execFileSync(wrangler, ['d1', 'execute', 'DB', '--local', '--persist-to', state, '--json', '--command',
      `SELECT reason, details, contact FROM reports WHERE splat = '${own.id}'`], { env: { ...process.env, CI: '1' } }))[0].results;
    assert.deepEqual(rows, [{ reason: 'privacy', details: 'This is my flat', contact: 'me@example.com' }]);
    let last;
    for (let i = 0; i < 10; i++) last = await send({ id: own.id, reason: 'other' });
    assert.equal(last.status, 429, 'per reporter, an hour');
  });

  await test('only the layout the app writes is kept (no room for other data)', async () => {
    const refused = {
      'random bytes': Buffer.alloc(5000, 7),
      'ZIP without meta.json': zip([['hello.txt', Buffer.from('hi')]]),
      'too many gaussians': zip(sogFiles(10, { count: 9_000_000 }, [3000, 3000])),
      'version 2': sog(10, { version: 2 }),
      'gaps between entries': sog(10, {}, { gap: 16 }),
      'ZIP comment': sog(10, {}, { comment: 'extra data' }),
      'compressed entries': sog(10, {}, { method: 8 }),
      'a file meta.json does not name': zip([...sogFiles(10), ['notes.txt', Buffer.from('hi')]]),
      'a named file missing': zip(sogFiles(10).filter(([n]) => n !== 'sh0.webp')),
      'data after the image': zip(sogFiles(10).map(([n, d]) => [n, n === 'sh0.webp' ? webp(SIDE, SIDE, 16, 64) : d])),
      'texture far larger than the count': zip(sogFiles(10, {}, [256, 256])),
      'texture data far past its pixels': zip(sogFiles(10).map(([n, d]) => [n, n === 'quats.webp' ? webp(SIDE, SIDE, 100_000) : d])),
      'not a WebP': zip(sogFiles(10).map(([n, d]) => [n, n === 'quats.webp' ? Buffer.alloc(d.length, 9) : d]))
    };
    for (const [name, body] of Object.entries(refused)) {
      const r = await up(body, `bad-${name.replace(/\W+/g, '-')}`);
      assert.equal(r.status, 400, name);
    }
  });

  await test('hourly limit per device (failed attempts count too), other devices unaffected', async () => {
    for (let i = 0; i < LIMITS.UPLOADS_PER_HOUR; i++) assert.equal((await up(Buffer.alloc(100, 7), 'b')).status, 400);
    const r = await up(sog(10), 'b');
    assert.equal(r.status, 429);
    assert.ok(Number(r.headers.get('retry-after')) > 3500);
    await upOk(sog(10), 'c');
  });

  await test('too large is refused', async () => {
    assert.equal((await up(Buffer.alloc(LIMITS.MAX_FILE_BYTES + 1), 'd')).status, 413);
  });

  await test('over the store cap: the oldest are deleted after the new file is stored', async () => {
    const second = await upOk(sog(1_000_000), 'e');                      // ~2.0 MB stored: under the cap
    assert.equal((await get(first.id)).status, 200);
    const third = await upOk(sog(1_000_000), 'e');                       // ~3.0 MB: the oldest (first) goes
    assert.equal((await get(first.id)).status, 404);
    assert.equal((await get(second.id)).status, 200);
    assert.equal((await get(third.id)).status, 200);
  });

  await test('delete: only by the account that shared it', async () => {
    const own = await upOk(sog(10), 'f');
    const del = (headers) => fetch(`${BASE}/s/${own.id}`, { method: 'DELETE', headers });
    assert.equal((await del({ Authorization: 'Bearer nope' })).status, 401);
    assert.equal((await del({ 'X-Memorooms-Dev': SECRET, 'X-Memorooms-Device': 'not-f' })).status, 403);
    assert.equal((await get(own.id)).status, 200);
    assert.equal((await del({ 'X-Memorooms-Dev': SECRET, 'X-Memorooms-Device': 'f' })).status, 204);
    assert.equal((await get(own.id)).status, 404);
  });

  await test('expired: the link page at once, the file by the scheduled job', async () => {
    const old = await upOk(sog(10), 'g');
    await new Promise((r) => setTimeout(r, (LIMITS.LIFETIME_SECONDS + 1) * 1000));
    assert.equal((await fetch(`${BASE}/${old.id}`)).status, 404);
    assert.equal((await fetch(`${BASE}/__scheduled`)).status, 200);
    assert.equal((await get(old.id)).status, 404);
    const after = await up(sog(10), 'g');                                // the store is empty again: nothing to evict, upload works
    assert.equal(after.status, 201);
  });

  await test('sign-ins end after a year', async () => {
    const { token } = await (await signIn(identityToken({ sub: 'old.session' }))).json();
    const del = () => fetch(`${BASE}/s/aaaaaaaaaaaa`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } });
    assert.equal((await del()).status, 404, 'signed in: no such splat');
    sql(`UPDATE sessions SET created = created - 366 * 86400 WHERE user = '${createHash('sha256').update('old.session').digest('hex')}'`);
    assert.equal((await del()).status, 401);
  });

  await test('hourly limit per device in bytes (declared sizes): 429 until enough of them leave the hour, smaller uploads go on', async () => {
    const start = (size) => fetch(`${BASE}/upload`, { method: 'POST', headers: dev('bytes'), body: JSON.stringify({ size }) });
    assert.equal((await start(2_400_000)).status, 200);
    sql("UPDATE uploads SET at = at - 1800 WHERE uploader = 'dev:bytes'");   // the first one leaves the hour in half an hour
    assert.equal((await start(2_400_000)).status, 200);
    const r = await start(2_400_000);                                    // 7.2 MB of 5 MB an hour; fits when the first one has left
    assert.equal(r.status, 429);
    const wait = Number(r.headers.get('retry-after'));
    assert.ok(wait > 1700 && wait <= 1800, `Retry-After ${wait}`);
    assert.equal((await start(100_000)).status, 200);
    sql("DELETE FROM uploads WHERE uploader = 'dev:bytes'");               // the next test counts everyone's attempts by their time
  });

  await test('hourly limit of all devices together (bytes): busy for everyone, with Retry-After', async () => {
    let r;
    for (let i = 0; i < 4; i++) {                                         // ~3.2 MB so far; 9 MB an hour for all devices
      r = await up(sog(2_500_000), `many-${i}`);
      if (r.status !== 201) break;
    }
    assert.equal(r.status, 503);
    assert.ok(Number(r.headers.get('retry-after')) > 3000);
  });

  console.log(`${passed} passed`);
} finally {
  server.kill();
  apple.close();
  rmSync(state, { recursive: true, force: true });
}
