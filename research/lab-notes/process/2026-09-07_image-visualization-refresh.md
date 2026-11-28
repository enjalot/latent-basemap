# Latest MONET image visualization pages

**Machine:** gsv
**Assets:** comparison `http://gsv.local:8800/basemap-maps/latest-images/`; builder `gsv:/home/enjalot/code/latent-basemap/experiments/build_image_comparison.py`.

The owner requested current 2D visualizations for full-corpus DINO versus CLIP and the DINO ladders. Added a side-by-side page with independently selectable, pannable and zoomable density maps, plus individual pages and a link from the existing recent-experiment gallery. These are exact-count density views, without thumbnail inspection. The existing CLIP image browser remains at `http://gsv.local:5300/?dataset=monet-clip-basemap-full-4m-512`.

## Available comparisons

- Full corpus: `http://gsv.local:8800/basemap-maps/latest-images/` — both maps contain 103,816,750 rows. DINO uses the 2,008,321-row-trained D1536 head; CLIP uses the 4M-row-trained D512 head. The source projections are `gsv:/data/latent-basemap/sandbox/fullcorpus-dino-2d/coords.f32.npy` and `gsv:/data/latent-basemap/sandbox/monet-clip-fullcorpus-proj-4m-20260905/coords.f32.npy`.
- DINO compression: `http://gsv.local:8800/basemap-maps/latest-images/?left=dino-6m&right=dino-6m-pca768` — same 6M training draw, full D1536 versus PCA D768. Own-truth v2 FFR is 0.87323 / 0.87608; held-out reception is 0.8485 / 0.8512. Source receipts: `gsv:/data/latent-basemap/sandbox/monet-random-dino-6m/ladder-score.json` and `gsv:/data/latent-basemap/sandbox/monet-random-dino-6m-pca768/ladder-score.json`.
- DINO growth: `http://gsv.local:8800/basemap-maps/latest-images/?left=dino-2m&right=dino-6m` — training-map populations, not common-population projection comparison. The 2M own-truth v2 FFR is 0.8554, replacing the older page's legacy score. PCA changes high-dimensional truth; the 0.1% inspection budget grows with reference size. Frames are not aligned.

At refresh, the 6M heads have no completed full-corpus projection and no completed 12M DINO rung was found. The pages explicitly distinguish these from the existing 2M-head full-corpus DINO export. No GPU job or queue was changed.

## Verification

All coordinates were checked for finiteness in bounded CPU batches. All seven density-grid levels conserve each source's exact row count. Manifests record coordinate path, size, mtime, and a copied score/projection receipt with SHA-256. Browser checks cover five individual pages, comparison presets, persistent deep links, zoom/pan and mobile layout, with no JavaScript or HTTP errors. The comparison uses a more detailed initial density grid than the older gallery viewer; it has an isolated asset directory so other map viewers retain their settings.

Rebuild with `gsv:/home/enjalot/code/latent-basemap/.venv/bin/python experiments/build_image_comparison.py` from the runtime repository. Sources remain read-only; served pages are refreshed under `gsv:/home/enjalot/.agent/basemap-maps/`.
