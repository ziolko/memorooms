// Sign in with Apple on the server. The app signs in (the system sheet) and sends two things:
//   - the identity token: a JWT signed by Apple (RS256, public keys at <APPLE_AUTH_URL>/auth/keys) naming the user (sub), stable for
//     this developer team, for this app (aud = APPLE_CLIENT_ID);
//   - the authorization code: exchanged here for a refresh token, the one thing that can revoke the app's access when the user deletes
//     the account (an App Store rule). The exchange and the revocation authenticate with a client secret: a JWT signed (ES256) with the
//     team's Sign in with Apple key (secrets APPLE_KEY_ID, APPLE_PRIVATE_KEY; without them both are skipped - local development).
// APPLE_AUTH_URL is Apple's (https://appleid.apple.com) except in the tests.

const ISSUER = 'https://appleid.apple.com';
const base = (env) => env.APPLE_AUTH_URL || ISSUER;

const bytes = (text) => new TextEncoder().encode(text);
function fromB64url(s) {
  const b = atob(s.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (s.length % 4)) % 4));
  return Uint8Array.from(b, (c) => c.charCodeAt(0));
}
function toB64url(data) {
  const b = typeof data === 'string' ? bytes(data) : data;
  return btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

// Apple's public keys, per isolate: fetched again after an hour, or for a key id not seen yet (at most once a minute, so tokens with
// made-up key ids can't make every request fetch them)
let keys = [], keysAt = 0;
async function appleKey(env, kid) {
  const age = Date.now() - keysAt;
  if (age > 3600_000 || (!keys.some((k) => k.kid === kid) && age > 60_000)) {
    const r = await fetch(`${base(env)}/auth/keys`);
    if (r.ok) { keys = (await r.json()).keys ?? []; keysAt = Date.now(); }
  }
  return keys.find((k) => k.kid === kid && k.kty === 'RSA');
}

/** The claims of a JWT signed by Apple for this app (iss, aud, not expired), else null. */
async function verifyAppleJwt(env, token) {
  try {
    const parts = token.split('.');
    if (parts.length !== 3) return null;
    const header = JSON.parse(new TextDecoder().decode(fromB64url(parts[0])));
    const claims = JSON.parse(new TextDecoder().decode(fromB64url(parts[1])));
    if (header.alg !== 'RS256') return null;
    const jwk = await appleKey(env, header.kid);
    if (!jwk) return null;
    const key = await crypto.subtle.importKey('jwk', { kty: jwk.kty, n: jwk.n, e: jwk.e, alg: 'RS256', ext: true },
      { name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256' }, false, ['verify']);
    if (!await crypto.subtle.verify('RSASSA-PKCS1-v1_5', key, fromB64url(parts[2]), bytes(`${parts[0]}.${parts[1]}`))) return null;
    const t = Math.floor(Date.now() / 1000);
    if (claims.iss !== ISSUER || claims.aud !== env.APPLE_CLIENT_ID || !(claims.iat <= t + 300)) return null;
    if (claims.exp !== undefined && !(claims.exp > t)) return null;
    return claims;
  } catch {
    return null;
  }
}

/** Apple's user identifier (sub) from a valid identity token for this app, else null. */
export async function verifyIdentityToken(env, token) {
  const claims = await verifyAppleJwt(env, token);
  return claims && claims.exp !== undefined && typeof claims.sub === 'string' && claims.sub ? claims.sub : null;
}

/** A server-to-server notification (Apple POSTs {"payload": <JWT>} to the endpoint set for the app in developer.apple.com):
 *  {type, sub} - type: consent-revoked (the user stopped using Sign in with Apple for the app), account-delete (the Apple Account
 *  is gone), email-disabled / email-enabled (mail forwarding; no e-mail is asked here). Null when not valid. */
export async function verifyNotification(env, payload) {
  const claims = typeof payload === 'string' ? await verifyAppleJwt(env, payload) : null;
  // fresh only (a day, for Apple's retries): a notification seen once can't be sent again later, e.g. after the user signed in again
  if (!claims || !(claims.iat > Date.now() / 1000 - 86400)) return null;
  try {
    const event = typeof claims.events === 'string' ? JSON.parse(claims.events) : claims.events;
    return typeof event?.type === 'string' && typeof event?.sub === 'string' && event.sub ? { type: event.type, sub: event.sub } : null;
  } catch {
    return null;
  }
}

/** Whether the team's Sign in with Apple key is set (production): the code exchange and the revocation need it. */
export const keyConfigured = (env) => Boolean(env.APPLE_KEY_ID && env.APPLE_PRIVATE_KEY);

async function clientSecret(env) {
  const der = fromB64url(env.APPLE_PRIVATE_KEY.replace(/-----[^-]+-----/g, '').replace(/\s+/g, ''));   // the .p8 file (PEM) or its base64
  const key = await crypto.subtle.importKey('pkcs8', der, { name: 'ECDSA', namedCurve: 'P-256' }, false, ['sign']);
  const t = Math.floor(Date.now() / 1000);
  const data = `${toB64url(JSON.stringify({ alg: 'ES256', kid: env.APPLE_KEY_ID }))}.${toB64url(JSON.stringify({
    iss: env.APPLE_TEAM_ID, iat: t, exp: t + 300, aud: ISSUER, sub: env.APPLE_CLIENT_ID
  }))}`;
  const signature = new Uint8Array(await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, key, bytes(data)));   // r || s, as JWS wants
  return `${data}.${toB64url(signature)}`;
}

function form(fields) {
  return { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams(fields).toString() };
}

/** The refresh token for an authorization code of user `sub`, or null when Apple refuses the code or it is another user's (Apple's
 *  answer names the user in its own identity token - a code from one sign-in can't be paired with another user's identity token). */
export async function exchangeCode(env, code, sub) {
  const r = await fetch(`${base(env)}/auth/token`, form({
    client_id: env.APPLE_CLIENT_ID, client_secret: await clientSecret(env), code, grant_type: 'authorization_code'
  }));
  if (!r.ok) { console.error('Apple code exchange', r.status, await r.text()); return null; }
  const answer = await r.json();
  if (typeof answer.refresh_token !== 'string' || typeof answer.id_token !== 'string') return null;
  return await verifyIdentityToken(env, answer.id_token) === sub ? answer.refresh_token : null;
}

/** Revokes the app's access for this user (account deleted). Whether Apple accepted it. */
export async function revoke(env, refreshToken) {
  const r = await fetch(`${base(env)}/auth/revoke`, form({
    client_id: env.APPLE_CLIENT_ID, client_secret: await clientSecret(env), token: refreshToken, token_type_hint: 'refresh_token'
  }));
  if (!r.ok) console.error('Apple revoke', r.status, await r.text());
  return r.ok;
}
