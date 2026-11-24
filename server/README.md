# memorooms.app: website and sharing service

One Cloudflare Worker serves both:
- the website: static files in website/ (the home page, privacy/, the splat viewer view/); headers in website/_headers, files not
  served in website/.assetsignore;
- short-lived public links to splats: the Mac app uploads a memory's SOG file, gets `https://memorooms.app/m/<id>`, and anyone
  with the link walks through it in the browser (website/view). src/worker.js, with the files in R2 and the records in D1
  (migrations/). Endpoints and limits: the header comment of src/worker.js; values: wrangler.toml `[vars]`.

## Local development

    npm install
    echo "DEV_SECRET=$(openssl rand -hex 16)" > .dev.vars
    npx wrangler d1 migrations apply DB --local
    npm run dev                        # http://127.0.0.1:8787: the website and the service, R2 and D1 simulated in .wrangler/state
    npm test                           # end-to-end against a fresh local instance with small limits

Uploading by hand: `curl -X POST --data-binary @memory.sog -H "X-Memorooms-Dev: <DEV_SECRET>" -H "X-Memorooms-Device: <any id>"
http://127.0.0.1:8787/upload`; the viewer opens it with `http://127.0.0.1:8787/m/<id>`.

Uploads need an account: Sign in with Apple in the app (src/apple.js). The device headers are the development stand-in (local
service, or an app built without the App Store signature - Sharing.swift) and work only while `DEV_SECRET` is set.

## Deployment (Cloudflare account)

    npx wrangler login
    npx wrangler r2 bucket create memorooms-splats
    npx wrangler d1 create memorooms-share          # the printed database_id goes into wrangler.toml
    npx wrangler r2 bucket lifecycle add memorooms-splats expire-shared-splats s/ --expire-days 8
    npx wrangler r2 bucket lifecycle add memorooms-splats expire-shared-thumbnails t/ --expire-days 8
    npx wrangler d1 migrations apply DB --remote
    npx wrangler secret put APPLE_KEY_ID           # Sign in with Apple key (below)
    npx wrangler secret put APPLE_PRIVATE_KEY      # its .p8 file's contents
    npx wrangler deploy

Then the Worker's custom domain memorooms.app (the domain's DNS on Cloudflare; the viewer finds the service on its own origin).
No DEV_SECRET in production.

The lifecycle rules delete any shared file (s/) and thumbnail (t/) a day after it expired, also one the Worker stored but never recorded (stopped in
between) - the Worker's own clean-up only sees recorded files.

In the Cloudflare dashboard (memorooms.app → Security → WAF → Rate limiting rules; the free plan has one rule): requests whose
path starts with `/s/` or is `/upload`, per IP, 30 a minute, block for 10 seconds. Without it one script can use up the Workers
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

    npx wrangler d1 execute DB --remote --command "SELECT r.at, r.reason, r.details, r.contact, 'https://memorooms.app/m/' || r.splat AS link, s.title FROM reports r LEFT JOIN splats s ON s.id = r.splat ORDER BY r.at DESC LIMIT 20"

Taking a memory down (its file, thumbnail and record), by its id - block its account first if needed (that looks the account up by the
memory's record):

    npx wrangler r2 object delete memorooms-splats/s/<id>.sog --remote; npx wrangler r2 object delete memorooms-splats/t/<id>.jpg --remote
    npx wrangler d1 execute DB --remote --command "DELETE FROM splats WHERE id = '<id>'"

Blocking an account after a report (it can't sign in or upload any more, also after deleting the account), by a link's id:

    npx wrangler d1 execute DB --remote --command "INSERT INTO blocked (uploader, at) SELECT uploader, unixepoch() FROM splats WHERE id = '<id>'"
