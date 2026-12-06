# memorooms.app: website and sharing service

One Cloudflare Worker serves both:
- the website: static files in website/ (the home page, privacy/, the splat viewer view/); headers in website/_headers, files not
  served in website/.assetsignore;
- short-lived public links to splats: the Mac app uploads a memory's SOG file, gets `https://memorooms.app/<id>`, and anyone
  with the link walks through it in the browser (website/view). src/worker.js, with the records in D1 (migrations/) and the
  files in R2 - uploaded there directly (presigned URLs: src/s3.js) and downloaded from the bucket's public domain
  share.memorooms.app, never through the Worker. Endpoints and limits: the header comment of src/worker.js; values:
  wrangler.toml `[vars]`.

## Local development

    npm install
    printf "DEV_SECRET=$(openssl rand -hex 16)\nVIEWER_URL=http://127.0.0.1:8787/\nLOCAL_R2=true\nFILES_URL=http://127.0.0.1:8787/dev-r2/\n" > .dev.vars
    npx wrangler d1 migrations apply DB --local
    npm run dev                        # http://127.0.0.1:8787: the website and the service, R2 and D1 simulated in .wrangler/state
    npm test                           # end-to-end against a fresh local instance with small limits

Locally the Worker stands in for R2's S3 API and public domain (LOCAL_R2: /dev-r2/). Sharing by hand, like the app:
`mac/Memorooms.app/Contents/MacOS/Memorooms share memory.sog -ShareServer http://127.0.0.1:8787 -ShareDevSecret <DEV_SECRET>`;
the viewer opens the printed link.

Uploads need an account: Sign in with Apple in the app (src/apple.js). The device headers are the development stand-in (local
service, or an app built without the App Store signature - Sharing.swift) and work only while `DEV_SECRET` is set.

## Deployment (Cloudflare account)

    npx wrangler login
    npx wrangler r2 bucket create memorooms-splats
    npx wrangler d1 create memorooms-share          # the printed database_id goes into wrangler.toml
    npx wrangler r2 bucket lifecycle add memorooms-splats expire-shared-splats s/ --expire-days 8
    npx wrangler r2 bucket lifecycle add memorooms-splats expire-shared-thumbnails t/ --expire-days 8
    npx wrangler r2 bucket lifecycle add memorooms-splats expire-unfinished-uploads u/ --expire-days 1
    npx wrangler r2 bucket cors set memorooms-splats --file r2-cors.json       # the viewer (memorooms.app) may read the files
    npx wrangler r2 bucket domain add memorooms-splats --domain share.memorooms.app --zone-id <memorooms.app's zone id>
    npx wrangler d1 migrations apply DB --remote
    npx wrangler secret put APPLE_KEY_ID           # Sign in with Apple key (below)
    npx wrangler secret put APPLE_PRIVATE_KEY      # its .p8 file's contents
    npx wrangler secret put R2_ACCESS_KEY_ID       # R2 API token (below)
    npx wrangler secret put R2_SECRET_ACCESS_KEY
    npx wrangler deploy

R2 API token (dashboard: R2 → Manage API tokens → Create): Object Read & Write, only the bucket memorooms-splats; its Access Key
ID and Secret Access Key are the two secrets. The Worker signs upload URLs and copies checked uploads with it.

Unchecked uploads (u/) must not be public - the bucket's domain serves every key. A WAF custom rule (memorooms.app → Security →
WAF → Custom rules), Block, expression:
`(http.host eq "share.memorooms.app" and not starts_with(http.request.uri.path, "/s/") and not starts_with(http.request.uri.path, "/t/"))`

Shared files are data, never pages: memorooms.app → Rules → Transform Rules → Modify Response Header, hostname equals
`share.memorooms.app` → set `X-Content-Type-Options: nosniff` (R2's public domain doesn't send it; the website's own headers are in
website/_headers and src/worker.js).

Shared files from Cloudflare's cache (Cloudflare caches no .sog by default; every view would read R2): memorooms.app → Caching →
Cache Rules, hostname equals `share.memorooms.app` → Eligible for cache, Edge TTL: use the Cache-Control header (the Worker gives
shared files `max-age=300`: a stopped or deleted link's file may be served from the cache for 5 more minutes).

Then the Worker's custom domain memorooms.app (the domain's DNS on Cloudflare; the viewer finds the service on its own origin).
No DEV_SECRET in production.

The lifecycle rules delete any shared file (s/) and thumbnail (t/) a day after it expired, and uploads (u/) after a day - also
ones the Worker never got to delete (stopped in between); the Worker's own clean-up (every 10 minutes) only sees recorded files.

In the Cloudflare dashboard (memorooms.app → Security → WAF → Rate limiting rules; the free plan has one rule): requests whose
path starts with `/upload`, `/auth/` or `/report`, per IP, 30 a minute, block for 10 seconds. Without it one script can use up the Workers
free plan's 100,000 requests a day and stop sharing until midnight UTC (the website's static files don't count).

Sign in with Apple, once in developer.apple.com (Certificates, Identifiers & Profiles):
- Identifiers → com.memorooms.ios → Sign In with Apple enabled (the app's signature asks for it: mac/make_app.sh), as a primary
  App ID, Server-to-Server Notification Endpoint `https://memorooms.app/auth/apple/notifications` (a user who stops using Sign in
  with Apple for the app or deletes the Apple Account loses the account here too);
- Keys → a new key with Sign In with Apple for that app: its Key ID is APPLE_KEY_ID, the downloaded .p8 file APPLE_PRIVATE_KEY.
Without the key the service can't revoke the app's access when someone deletes the account (an App Store rule).

Uploads stay closed (503) until `SHARING_OPEN = "true"` in wrangler.toml - once reporting a link and the privacy policy are in place.

Each report is e-mailed from report@memorooms.app (REPORT_EMAIL) to REPORT_TO (`npx wrangler secret put REPORT_TO`: one of
Email Routing's verified destination addresses - a Worker can't send to a routed address); a failed e-mail only shows in the Worker's log. All reports
are in D1, the newest, with the memory's link and its title -

    npx wrangler d1 execute DB --remote --command "SELECT r.at, r.reason, r.details, r.contact, 'https://memorooms.app/' || r.splat AS link, s.title FROM reports r LEFT JOIN splats s ON s.id = r.splat ORDER BY r.at DESC LIMIT 20"

Taking a memory down (its file, thumbnail and record), by its id - block its account first if needed (that looks the account up by the
memory's record):

    npx wrangler r2 object delete memorooms-splats/s/<id>.sog --remote; npx wrangler r2 object delete memorooms-splats/t/<id>.jpg --remote
    npx wrangler d1 execute DB --remote --command "DELETE FROM splats WHERE id = '<id>'"

Blocking an account after a report (it can't sign in or upload any more, also after deleting the account), by a link's id:

    npx wrangler d1 execute DB --remote --command "INSERT INTO blocked (uploader, at) SELECT uploader, unixepoch() FROM splats WHERE id = '<id>'"
