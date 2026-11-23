# Vendored libraries of the viewer

Served next to the page (no CDN).

| File | Library | Version | Source | License |
|---|---|---|---|---|
| playcanvas-2.24.2.min.mjs | PlayCanvas engine (ES module build) | 2.24.2 | npm `playcanvas@2.24.2`, `build/playcanvas.min.mjs` | MIT, playcanvas-LICENSE.txt |

SHA-256 of playcanvas-2.24.2.min.mjs: `78d9ec4e3e9ee9dc494e2c882a07a43c5694f2ad94328bc846a2dafb59cc419b`

To update: `npm pack playcanvas@<version>`, copy `package/build/playcanvas.min.mjs` here under the new version's name, update the
import in ../index.html, this table and the hash.
