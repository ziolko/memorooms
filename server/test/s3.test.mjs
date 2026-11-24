// The S3 signatures (src/s3.js) against AWS's worked examples (docs.aws.amazon.com/AmazonS3/latest/API/sigv4-query-string-auth.html
// and sig-v4-header-based-auth.html): node test/s3.test.mjs
import assert from 'node:assert/strict';
import { sigV4 } from '../src/s3.js';

const example = { endpoint: 'https://examplebucket.s3.amazonaws.com', accessKey: 'AKIAIOSFODNN7EXAMPLE',
  secret: 'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY', region: 'us-east-1', date: new Date('2013-05-24T00:00:00Z') };

const presigned = await sigV4({ ...example, method: 'GET', path: '/test.txt', presign: 86400 });
assert.match(presigned.url, /&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404$/, presigned.url);
console.log('ok - presigned URL (query string)');

const empty = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855';
const header = await sigV4({ ...example, method: 'GET', path: '/test.txt', headers: { range: 'bytes=0-9', 'x-amz-content-sha256': empty }, payload: empty });
assert.match(header.headers.authorization, /SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41$/);
console.log('ok - Authorization header');
