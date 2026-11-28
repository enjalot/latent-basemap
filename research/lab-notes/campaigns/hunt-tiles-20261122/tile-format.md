# Tile format: 3D Tiles or our own manifest (hunt tiles plan, step 2)

**Decided 2026-11-22: our own manifest, using 3D Tiles' scheduling ideas.** Implemented on branch `tiles-20261122`:

- the builder: `proto/cluster/build_tiles.py`;
- the client: `proto/cluster/tiles.js`.

## What was checked (current documentation, 2026-11-22)

The plan listed these claims as "from memory and not checked". Each was checked against the current documentation:

| claim | what the documentation says |
| --- | --- |
| A 3D Tiles renderer exists for three.js | Yes: NASA-AMMOS `3DTilesRendererJS`, Apache-2.0, needs three ≥ 0.167. It has an `errorTarget` (default 16 px), an LRU cache with byte caps (`lruCache.maxBytesSize`, about 430 MB by default, with hard limits) and a plugin API (`registerPlugin`, with plugins for implicit tiling, KTX2 / Draco loaders, and others). Tile content is glTF / b3dm / i3dm / pnts. The plugin-hook reference (`PLUGINS.md`) returned 404 at the time of reading. Non-georeferenced scenes are not documented, though nothing in the format needs a globe. |
| Cesium ships plugins for Unreal and Unity | Yes: Cesium for Unreal and Cesium for Unity, Apache-2.0. Their documentation shows streaming from Cesium ion or a URL, georeferenced through `CesiumGeoreference`. Nothing shows a local, non-georeferenced tileset of billboards and atlases, so this would be a project of its own. |
| CesiumJS is globe-first and not a fit | Holds: it is built around the WGS84 globe, the camera and the terrain. |
| KTX2 tooling | basisu 2.50 (local, `~/.local/bin/basisu`) and KTX-Software 4.4.2 / 5.0.0-rc2 (`ktx create`) both write KTX2 with Basis Universal ETC1S / UASTC. three.js's `KTX2Loader` transcodes on the client to ETC2, ASTC or BC7 depending on the GPU. |

## Can a tile be "an atlas page and some instances"?

**In 3D Tiles: only by forcing it.**

- **What a tile is:** a tile's content is a glTF model with a bounding volume and a geometric error. Our clusters are instanced shells with per-cluster uniforms drawn by one shader (`containers.js` VOX_FRAG). A cluster's pictures are cells of one shared atlas, not textures owned by a mesh.
- **What forcing it costs:** to use 3D Tiles we would either export every cluster's shell as glTF, which breaks our instancing and the one-draw-call shell, or write a plugin whose "content" is a KTX2 strip pushed into a shared atlas. That second option is our scheduler written against an undocumented hook.
- **Where the format helps:** scheduling by error. That is the part we can copy in a few dozen lines.

## Why our own manifest

1. **The tree is already ours.** World → container → sub-container → leaf, with positions, counts, names and shells in `top.json` and the sidecars. A tileset.json would duplicate that tree and need its bounding volumes kept in sync.
2. **What streams is pictures.** Geometry does not stream. The manifest names:
   - one far atlas;
   - mid strip pages, copied into one GPU atlas with `compressedTexSubImage2D`;
   - near strips per cluster.

   Three ring files with a slot per cluster are simpler than tile content.
3. **The same build feeds every tier.** A tier is a manifest with different picture counts and caps, built from one script, which is the plan's "one world, three budgets".
4. **The engine path stays open.** If a measurement later shows we need Unreal or Unity, a tileset.json can be generated from the manifest then. Nothing in the manifest blocks it.

## What we copied from 3D Tiles

- **Nearest first:** fetch order is set by distance to the camera, a stand-in for screen-space error. A page or strip loads when its clusters are near enough that the next ring would show.
- **Byte caps per tier:** mobile 60 MB, web 100 MB, desktop unlimited (local). The queue stops at the cap.
- **A small root:** the manifest, far atlas and layout come first. Everything else is background.
- **A precomputed layout:** `tilesLayout` in `top.json` takes the spaced layout off the page; it had taken 3.3 s there.

## Manifest (as built)

`proto-aux/tiles/<world>/<tier>/manifest.json` contains:

- `tier`, `world`, `format: ktx2`, `codec`, `maxTexture`;
- `slot[cluster index]`: the cluster's block in the atlases, in Morton order of map position, so a mid page is roughly a region;
- `far`: `{ file, cols, blockPx, width, height, bytes }`;
- `mid`: `{ cols, blockPx, cells, tilePx, width, height, levels, pages: [{ file, y, h, bytes, blocks }] }`;
- `near`: `{ pattern: 'near/{slot}.ktx2', cells, tilePx, blockPx, bytes }`.
