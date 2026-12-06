// R2's S3 API, for what the Worker's R2 binding can't do: a URL the app uploads to directly (presigned PUT - the file never passes
// through the Worker), and copying an object inside the bucket (the checked upload into the public part). AWS Signature Version 4
// (docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-authenticating-requests.html); test/s3.test.mjs checks it against AWS's examples.
// The keys (R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY: an R2 API token with Object Read & Write on the bucket) are Worker secrets.

const encoder = new TextEncoder();

async function hmac(key, data) {
  const k = await crypto.subtle.importKey('raw', typeof key === 'string' ? encoder.encode(key) : key, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return new Uint8Array(await crypto.subtle.sign('HMAC', k, encoder.encode(data)));
}
const hex = (bytes) => [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('');
const sha256Hex = async (text) => hex(new Uint8Array(await crypto.subtle.digest('SHA-256', encoder.encode(text))));
/** URI encoding as SigV4 wants it: everything but A-Z a-z 0-9 - _ . ~ */
const encode = (text) => encodeURIComponent(text).replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);

/**
 * A signed request: `presign` (seconds) - the signature in the URL's query, valid that long (signed headers must then come with the
 * request unchanged); else in an Authorization header (x-amz-date added). `headers` are all signed (host is added); `payload` is the
 * body's SHA-256 (hex) or UNSIGNED-PAYLOAD. -> {url, headers}: the headers to send (without host).
 */
export async function sigV4({ method, endpoint, path, query = {}, headers = {}, accessKey, secret, region, date = new Date(), presign = 0,
                               payload = 'UNSIGNED-PAYLOAD' }) {
  const url = new URL(endpoint), stamp = date.toISOString().replace(/[-:]|\.\d{3}/g, ''), day = stamp.slice(0, 8);
  const scope = `${day}/${region}/s3/aws4_request`;
  const h = Object.fromEntries(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), String(v).trim()]));
  h.host = url.host;
  if (!presign) h['x-amz-date'] = stamp;
  const names = Object.keys(h).sort(), signed = names.join(';');
  const q = { ...query };
  if (presign) {
    Object.assign(q, { 'X-Amz-Algorithm': 'AWS4-HMAC-SHA256', 'X-Amz-Credential': `${accessKey}/${scope}`, 'X-Amz-Date': stamp,
      'X-Amz-Expires': String(presign), 'X-Amz-SignedHeaders': signed });
  }
  const canonicalPath = path.split('/').map(encode).join('/');
  const canonicalQuery = Object.entries(q).map(([k, v]) => [encode(k), encode(v)]).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `${k}=${v}`).join('&');
  const canonical = [method, canonicalPath, canonicalQuery, names.map((n) => `${n}:${h[n]}\n`).join(''), signed, payload].join('\n');
  const toSign = ['AWS4-HMAC-SHA256', stamp, scope, await sha256Hex(canonical)].join('\n');
  let key = await hmac(`AWS4${secret}`, day);
  for (const part of [region, 's3', 'aws4_request']) key = await hmac(key, part);
  const signature = hex(await hmac(key, toSign));
  const base = `${url.origin}${canonicalPath}`;
  delete h.host;
  if (presign) return { url: `${base}?${canonicalQuery}&X-Amz-Signature=${signature}`, headers: h };
  h.authorization = `AWS4-HMAC-SHA256 Credential=${accessKey}/${scope}, SignedHeaders=${signed}, Signature=${signature}`;
  return { url: canonicalQuery ? `${base}?${canonicalQuery}` : base, headers: h };
}

const r2 = (env) => ({ endpoint: `https://${env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com`, accessKey: env.R2_ACCESS_KEY_ID,
  secret: env.R2_SECRET_ACCESS_KEY, region: 'auto' });

/** A URL that uploads `key` with a PUT of exactly `size` bytes (Content-Length is signed), for `seconds`. */
export async function presignPut(env, key, size, seconds) {
  return (await sigV4({ ...r2(env), method: 'PUT', path: `/${env.R2_BUCKET}/${key}`, headers: { 'content-length': size }, presign: seconds })).url;
}

/** Copies `from`, while its ETag is `etag` (quoted, as in HTTP), to `to` inside the bucket (on R2: no bytes through the Worker),
 *  with the copy's Content-Type and Cache-Control. False when `from` has another ETag by now (nothing copied). */
export async function copyObject(env, from, etag, to, contentType, cacheControl) {
  const { url, headers } = await sigV4({ ...r2(env), method: 'PUT', path: `/${env.R2_BUCKET}/${to}`, headers: {
    'x-amz-copy-source': `/${env.R2_BUCKET}/${from}`.split('/').map(encode).join('/'), 'x-amz-copy-source-if-match': etag,
    'x-amz-metadata-directive': 'REPLACE', 'content-type': contentType, 'cache-control': cacheControl,
    'x-amz-content-sha256': 'UNSIGNED-PAYLOAD' } });
  const response = await fetch(url, { method: 'PUT', headers });
  const text = await response.text();
  if (response.status === 412) return false;
  // S3 may answer a failed copy with 200 and an error document
  if (!response.ok || text.includes('<Error>')) throw new Error(`copy ${from} -> ${to}: ${response.status} ${text.slice(0, 300)}`);
  return true;
}
