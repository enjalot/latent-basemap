# Hunt tiles: one world, three delivery tiers (report)

> **Correction (2026-11-22).** The E2 finding below, "box fill is capped near 3% by the map's geometry", is wrong. E1/E2 cut
> node sets (sub-containers, 2^16 centroids) that do not line up with the map: 8 to 12% of their images sit more than a
> container spacing from the node. A cut over the map itself reaches 4.7 to 4.9% fill with 40 to 47% of containers in one piece.
> The numbers stand; the interpretation does not. The corrected story and the new cuts are in [e3-c18-cuts.md](e3-c18-cuts.md);
> the note at the top of [e1-e2-regroup.md](e1-e2-regroup.md) explains the error.

**Run 2026-11-22, about 10 AM to 12:50 PM Eastern, on gsv (CPU only) and studio (measurements).**

Plan: `latent-labs/guides/plan-hunt-tiles-three-tiers-20261122.md`. It was run start to finish without stopping for the owner; the Hold line was lifted.

Code is on branch `tiles-20261122` in the worktree `gsv:~/code/latent-hunt-lab-tiles`. It is not merged and not pushed. Commits: 7d84204, f7af7dc, 6851e83, 2c0ea5b.

Nothing was published or uploaded. The live prototype (`cluster-proto`), its world list and `hub/hub.json` are unchanged.

## Pages

| step | page |
| --- | --- |
| 1. E1, then E2 | [e1-e2-regroup.md](e1-e2-regroup.md) (table, curve `e2-curve.png`, the names read) |
| 2. 3D Tiles or our own manifest | [tile-format.md](tile-format.md) |
| 3. KTX2 for one atlas | [ktx2-atlas.md](ktx2-atlas.md) |
| 4 to 6. the tiers and the bundle | [tiers-measured.md](tiers-measured.md) |

## Results in brief

- **E1 fails its line.** About 300 containers made every shape number worse:
  - fill 2.23% → 1.85% (the line asked for 4.46%);
  - one piece 1.4% → 1.1% (the line asked for 25%);
  - true-15 −2.3 points (inside the limit).
- **E2: no cut gets near the E1 shape line.** The map's own geometry, images on sheets and strands, holds fill at 2 to 3% for any cut, even map-only k-means.
  - **Highest fill within 3 points of true-15:** arm B (map-position graph, a = 1) over the 65,536 centroids. Fill 3.33%, true-15 89.89, but only 59 containers, and it does not nest the existing sub-containers.
  - **Built instead:** the same arm over the 2,049 sub-containers. 98 containers: fill 2.50%, true-15 89.47, home 75.9 (from 67.3), wrap 4.09. World `world-monet-v1-leaf16-b98`.
  - **Names:** 98 containers named for $0.051. About one in fifteen reads as two subjects, where the map puts unrelated material side by side.
- **Tile format: our own manifest,** using 3D Tiles' scheduling ideas. A 3D Tiles tile is glTF content, and our tiles are atlas pages for instanced shells.
- **KTX2:** ETC1S q 255 is 26% smaller than today's WebP and about 8× smaller on the GPU. UASTC is used for the desktop mid atlas.
- **Tiers, measured on studio and in phone emulation:**

  | tier | before flight | after a minute | tile GPU memory | fps (min / median) |
  | --- | ---: | ---: | ---: | --- |
  | web | 5.96 MB | 41.7 MB | 61.7 MB | 58 / 60 |
  | mobile (emulated) | 2.77 MB | 8.2 MB | 6.4 MB | 60 / 60 |
  | desktop | 170 MB, local in the bundle | 395 MB | 521 MB | 58 / 60 |

  None of this was measured on a phone.
- **Desktop bundle:** Electron, 1.18 GB of assets plus a 0.27 GB runtime, for Linux and macOS (unsigned). Assets are read from disk; opening a cluster fetches its pictures from the LAN server.

## Links

- web: http://gsv.local:8800/hunt-lab/tiles-proto-web/
- mobile: http://gsv.local:8800/hunt-lab/tiles-proto-mobile/
- desktop tier in the browser: http://gsv.local:8800/hunt-lab/tiles-proto-desktop/
- bundle: `gsv:/data2/hunt-lab/bundle/out/hunt-desktop-{linux-x64,darwin-arm64}/` (how to run it is in [tiers-measured.md](tiers-measured.md))

Any tier can open another world with `#world=<name>`, for example the mobile tier on the flat world: `tiles-proto-mobile/#world=world-monet-v1-leaf16-tiles`. Mobile tiles exist only for `world-monet-v1-leaf16-b98`; other worlds fall back to the untiled path.

## Phone checklist for the owner

Open the mobile link on the Pixel 10 Pro or the iPhone, on mobile data if you can:

1. Does it load, and how long until you can fly? Emulation said 4.9 s at 9 Mb/s.
2. Do the cluster faces show pictures, not flat colour? On iOS, KTX2 should transcode to ASTC.
3. Is the frame rate smooth at the top level, and inside the largest container ("Furnished living room interiors")?
4. Do the near faces sharpen as you approach? They are 64 pictures at 64 px each.
5. Do the container names read as one subject each? See the list in [e1-e2-regroup.md](e1-e2-regroup.md).
6. Does the phone get hot or reload the tab after a few minutes?
7. The same checks on the web link, which is the flat 2,049, about 42 MB after a minute.

## Decisions waiting for the owner

1. **The container cut.**
   - Built: B a = 1 over the sub-containers, 98 containers.
   - Option: the rule's literal winner, 59 containers over the centroids, which needs re-cut sub-containers.
   - Option: D map only at 150 over the sub-containers, which hits the mobile 150 to 300 count at fill 2.26 and true-15 87.65.

   Each rebuild of the nesting cuts takes about 3 minutes.
2. **Whether to stop chasing box fill.** The map's shape caps it near 3%. Home agreement (+8 to 14 points) and wrap are what the map graph actually improves.
3. **Desktop "containers as regions you can see into".** Not built. Should the flat desktop tier draw the E2 containers?
4. **Bundle contents.**
   - Should the interior atlases and refs go in (+0.42 GB)? Then only leaf thumbnails come from the server.
   - Should the mid atlas be ETC1S instead of UASTC? That saves about 250 MB at lower quality.
5. **Signing.** The macOS app is unsigned. Distributing it beyond studio needs a signing decision.
6. **Merging the branch.** Should the tiles path (it is off unless a tier is set) merge into master, or stay on its branch?

## Ceilings

| | used | ceiling |
| --- | ---: | ---: |
| CPU | about 15 core-hours (E1/E2 6.2, of which c16 Leiden 5.6; tile builds 6.5, web 2.0, desktop 4.2 including a stopped first run, mobile 1.0; world build, naming and misc about 0.5) | 60 |
| GPU | 0 (nothing ran on gsv's GPU; the bundle smoke test used SwiftShader) | 0.5 h |
| disk, new on `/data2` | about 3.0 GiB (tiles 1.45, bundle runtimes and build 0.6, b98 world and sidecars 0.5, cuts 0.28, KTX experiment 0.18, caches 0.15); bundle assets are hard links | 15 GiB |
| `/data2` free | 206 GiB at the end (floor 150) | |
| dollars | $0.0512 (OpenRouter, `anthropic/claude-haiku-5.5`, 98 captions + 98 names) | $1 |

Nothing is still running.

## Topic log entries to add (not edited here)

- **`logs/topics/infra.md`:** the tiles path on branch `tiles-20261122` (KTX2 rings, tiers, gzip sidecars, the precomputed layout); the Electron desktop bundle and its `hunt://` scheme.
- **`logs/topics/basemap.md` (or a hunt-lab topic):** E1 fails; E2 finds box fill capped near 3% by the map's geometry; the map graph raises home agreement 67 → 76–82 at no true-15 cost at k of about 100; world `world-monet-v1-leaf16-b98`.
