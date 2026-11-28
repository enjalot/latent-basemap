# The three tiers, measured (hunt tiles plan, steps 4 to 6)

**Measured 2026-11-22, 12:00 to 12:50 PM Eastern, on studio:** Mac Studio M2 Max, headless Chrome on Metal through Playwright, gsv's :8800 tunnelled over ssh.

**Nothing here was measured on a phone.** "Phone emulation" means:

- a 412 × 915 viewport at DPR 2.625, with touch and the mobile flag;
- CPU throttled 4×;
- the network shaped to 9 Mb/s down with 150 ms latency.

The GPU is still studio's M2 Max, so frame rate and GPU memory in emulation say nothing about a phone's GPU.

How the numbers were taken:

- **Runner:** `proto/cluster/tiles-measure.cjs`, plus `tiles-descend.cjs` for the mobile tier's second level.
- **Bytes:** every response body from CDP, with the cache disabled.
- **The flight:** "after a minute" is a fixed route that stops 5 s at each of 12 clusters spread across the world.
- **GPU memory:** the page's own count of tile textures (`tilesStats.gpuBytes`). It is not a driver figure, and it leaves out shells and signs.

JSON: `gsv:/data2/hunt-lab/cluster/work/tiles/m-*.json`. Shots: `gsv:/data2/hunt-lab/cluster/shots/tiles/`.

## Builds

| tier | world | link | tiles |
| --- | --- | --- | --- |
| web workhorse | `world-monet-v1-leaf16-tiles` (flat 2,049, precomputed layout) | http://gsv.local:8800/hunt-lab/tiles-proto-web/ | far 0.58 MB; mid 8 pages, 13.7 MB (7,360 × 7,200, 25 pictures per cluster at 32 px, ETC1S); near 144 pictures at 48 px per cluster, 258 MB on the server |
| mobile | `world-monet-v1-leaf16-b98` (98 containers › 2,049 sub-containers › leaves; E2 cut) | http://gsv.local:8800/hunt-lab/tiles-proto-mobile/ | per world (top and 98 sub-worlds): far 32 px; mid 16 pictures at 32 px; near 64 pictures at 64 px; ETC1S; 4,096 px cap; 240 MB on the server in all |
| desktop | `world-monet-v1-leaf16-tiles` | http://gsv.local:8800/hunt-lab/tiles-proto-desktop/ (the same renderer the bundle runs) | far 0.58 MB; mid 12 pages, 305 MB (16,192 × 15,840, 121 pictures per cluster at 32 px, UASTC); near 256 pictures at 64 px per cluster, 609 MB (ETC1S) |

## Results

| | web, desktop size | web, phone emulation | mobile, phone emulation | mobile, desktop size | desktop tier, desktop size |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready (page usable) | 0.8 s | 7.9 s | 4.9 s | 0.8 s | 3.1 s |
| **bytes before flight** (at ready) | **5.96 MB** | **5.97 MB** | **2.77 MB** | 3.12 MB | 170 MB (all local in the bundle) |
| bytes 5 s later | 26.2 MB | 6.8 MB | 3.4 MB | 3.9 MB | 317 MB |
| **bytes after a minute of flying** | **41.7 MB** | **41.7 MB** | **8.2 MB** | 8.2 MB | 395 MB |
| mid pages in / near strips | 8 of 8 / 113 | 8 of 8 / 113 | 2 / 29 (top) | 2 / 29 | 12 of 12 / 254 |
| tile GPU memory, after the flight | 61.7 MB | 61.7 MB | 6.4 MB | 6.4 MB | 521 MB (343 MB of it the mid atlas) |
| GPU format chosen by the loader | ETC2 RGB | ETC2 RGB | ETC2 RGB | ETC2 RGB | ASTC 4×4 (UASTC mid) |
| frame rate in flight: min / median | 58 / 60 | 60 / 60 | 60 / 60 | 60 / 60 | 58 / 60 |
| page transcode, median | 25 ms | 743 ms (CPU 4× throttled) | 3–6 ms | | 264–467 ms per 27 MB page |

The plan's targets:

- **web:** about 8 MB before flight (measured 5.96) and about 100 MB in all (41.7 MB after a minute, under its 100 MB cap);
- **mobile:** under 10 MB before flight (2.77) and about 60 MB held (8.2 after a minute at the top level);
- **desktop:** everything local, about 1 GB (the bundle is 1.18 GB of assets).

Mobile, second level (phone emulation), entering the largest container (9, "Furnished living room interiors", 43 sub-containers):

- in 1.4 s;
- +1.5 MB to enter;
- +1.0 MB more after 24 s among its sub-containers;
- tile GPU memory 3.8 MB;
- 60 fps.

The only 404 left is `favicon.ico`.

For comparison, today's flat world (no tiles) loads 25.7 MB before flight, with its 11.7 MB WebP atlas (about 180 MB on the GPU).

## Not measured (owner, on a phone)

Nothing above ran on a Pixel 10 Pro or an iPhone. The emulation shows bytes and timing on a shaped network, not a phone's GPU, memory limits, thermal throttling or Safari's KTX2 path. The phone checklist is in the report (`README.md`).

## Desktop bundle (step 6)

- **Tool: Electron 45.4.1, packaged with `@electron/packager` 20.3.0.** Why:
  - it runs the same Chromium WebGL2 path the web tiers were measured on (ASTC / ETC2 / BC7 through KTX2), so there is no second renderer;
  - it builds macOS and Linux apps from gsv.

  Tauri was not chosen: it renders in the system webview (WebKit on macOS, WebKitGTK on Linux), which is a different WebGL and compressed-texture path from the one measured. A game engine was not chosen either, per the plan, until a measured wall appears.
- **How it serves:** a `hunt://` scheme reads every path from `resources/site/` on disk. Paths not in the bundle go to the LAN server at the same path (`HUNT_REMOTE`, default `http://gsv.local:8800`). Those are the 773 GB thumbnail store, the interior picture atlases and the refs, which are needed only when a cluster is opened, as the plan's "opening a leaf fetches from the server in every tier".
- **Size:**

  | part | size |
  | --- | ---: |
  | assets | 1.181 GB |
  | desktop tiles | 0.88 GB |
  | interiors | 0.20 GB |
  | mosaics | 34 MB |
  | shells, names, map | 11 MB |
  | the app (Electron runtime) | 260 to 274 MB |

  `BUNDLE_INTERIORS=1` adds the interior atlases and refs (+0.42 GB) for a bundle that needs the server only for leaf thumbnails.
- **Builds** (assets are hard links into `/data2/hunt-lab/cluster`, so no second copy is on disk):
  - `gsv:/data2/hunt-lab/bundle/out/hunt-desktop-linux-x64/hunt-desktop`
  - `gsv:/data2/hunt-lab/bundle/out/hunt-desktop-darwin-arm64/hunt-desktop.app` (unsigned)
- **Checked:**
  - **The Linux bundle on gsv:** run headless with software GL (SwiftShader, so gsv's GPU was not touched). 46 requests, all served from disk, none from the server. SwiftShader is too slow to finish the opening scene in 98 s, so it shows that the bundle loads, not how it renders.
  - **Rendering:** the same renderer and assets were measured on studio's GPU through the web deploy (desktop-tier column above).
  - **Not done:** the macOS app has not been opened on studio. It was not copied there, because nothing leaves gsv and the LAN server without the owner.
- **Run it:**
  - **On gsv:** `env -u ELECTRON_RUN_AS_NODE /data2/hunt-lab/bundle/out/hunt-desktop-linux-x64/hunt-desktop` in a desktop session.
  - **On a Mac:** copy the folder with `rsync -aH gsv:/data2/hunt-lab/bundle/out/hunt-desktop-darwin-arm64/ <dest>/` (`-H` keeps the hard links), then open `hunt-desktop.app`. Run `xattr -dr com.apple.quarantine` first if macOS refuses it.
- **Rebuild:** `bash ~/code/latent-hunt-lab-tiles/proto/bundle/build-bundle.sh linux-x64 darwin-arm64`.

## Skipped in step 6

- **"Containers as regions you can see into":** sub-clusters visible through the glass from outside, in the flat desktop world. Not built. The desktop tier draws the flat 2,049 with higher picture counts. Drawing the E2 containers as regions is the next step if the owner wants it, using `world-monet-v1-leaf16-b98`'s cut, which nests over the same 2,049.
- **16 pictures per cluster in the far ring:** the desktop far ring is 1 picture. The mid ring (121) loads in the first 5 s, so the far ring is seen only for a moment.
