# Research history (`research/`)

This directory holds the experimental campaigns, earlier manuscripts, documentation, prototype viewers,
and audited lab notes behind `latent-basemap` (May to November 2026). The canonical implementation
itself lives in [`basemap/recipe/`](../basemap/recipe/) and is described in the root
[`README.md`](../README.md).

## Contents

| Path | Era | What is inside |
| --- | --- | --- |
| [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md) | Active | Open research and engineering directions left after the canonical recipe (chained `nested-4m` + surgery, 1B+ LAION scale, Round 6 validation, network-free top, 2D clumping, encoder swaps). |
| [`lab-notes/`](lab-notes/README.md) | May–Nov 2026 | Open-sourced, sanitized basemap research logs, campaign reports, plans, and reviews copied from the companion `latent-labs` notebook (markdown only). |
| [`campaigns/2026-11_recipe/`](campaigns/2026-11_recipe/) | Nov 2026 | Campaign scripts that produced the chained 2D/3D recipe and Recipe v2 validation: `recipe_v2_20261129` (Stages S1–S6 validation, external baselines, and `build_v2_tables.py`), `ruler_20261109` (103.6M build), `local_surgery_20261123` (rounds 1–6 updates, including Round 6 far-novel outskirts), `map2d_20261128` (2D plane + Round 6 surgery test), `centroid_trainers_20261121`, `local_placement_20261121`, `lance_maps_20261119`, `openalex_search_20261122`, `static_embeddings_20261119`, and `recipe_canonical_20261127` (equivalence checks). |
| [`campaigns/2026-11_encoder_swaps/`](campaigns/2026-11_encoder_swaps/) | Nov 2026 | Encoder-swap and cross-modal docking campaigns (`plato_20261126`, `embedding_push_20261126`, `midlayer_bridge_20261126`; not adopted into `basemap.recipe`). |
| [`campaigns/2026-10_architecture/`](campaigns/2026-10_architecture/) | Oct 2026 | Structured basemaps, universality/capacity studies, tiled zoom, OpenAlex window studies, and 2M/4M benchmarks. |
| [`campaigns/2026-07_09_parametric/`](campaigns/2026-07_09_parametric/) | Jul–Sep 2026 | 2D/3D Parametric UMAP scaling rounds (`round0001`–`round0268`), `sandbox/` treatment selection, `mappack/` static tile packer, and `metrics/`. |
| [`paper-2026-08/`](paper-2026-08/paper.md) | Aug 2026 | Draft manuscript and [`REVIEWER_GUIDE.md`](paper-2026-08/REVIEWER_GUIDE.md) for the earlier 2D 100M MiniLM Parametric UMAP head. |
| [`docs-2026-10/`](docs-2026-10/README-2026-10.md) | Oct 2026 | Previous repository README (`README-2026-10.md`) and stored-embedding lens / projector / reference-codec reports. |
| [`viewer-2026-08/`](viewer-2026-08/) | Aug–Sep 2026 | Earlier 2D static map pack browser viewer (`mapviewer/`), prototype web UI (`web/`), benchmark diagnostics (`tools/`), and experiment cards (`cards/`). |

## Timeline of the research arc

1. **May–Aug 2026 (2D Parametric UMAP at 100M):** Trained an 11.8M-parameter residual bottleneck MLP with fog-targeted negative reweighting (`fneg`) and host-int8 storage up to 100M MiniLM chunks. Code: [`basemap/legacy/pumap/`](../basemap/legacy/pumap/), [`basemap/legacy/rounds/`](../basemap/legacy/rounds/), [`campaigns/2026-07_09_parametric/`](campaigns/2026-07_09_parametric/). Notes: [`lab-notes/basemap-100m/`](lab-notes/basemap-100m/) and [`paper-2026-08/paper.md`](paper-2026-08/paper.md).
2. **Sep–Oct 2026 (Stored-embedding lenses, zoom, and capacity limits):** Tested direct 2D/3D neural projections, retrieval projectors, tiled zoom, and architecture variants; found that a single neural head loses local precision at 15–400 neighbours at tens of millions of rows. Code: [`basemap/legacy/lens/`](../basemap/legacy/lens/), [`basemap/legacy/coarse/`](../basemap/legacy/coarse/), [`campaigns/2026-10_architecture/`](campaigns/2026-10_architecture/). Notes: [`docs-2026-10/EMBEDDING_LENS_RESULTS.md`](docs-2026-10/EMBEDDING_LENS_RESULTS.md) and [`lab-notes/campaigns/`](lab-notes/campaigns/).
3. **Nov 2026 (Chained 3D recipe, E3 rooms, and local surgery):** Replaced single-head fine placement with spherical e-means centroid chains + anchored local ridge placement (`micro_source10`), built and scored the 103.6M MONET map (`c20-18-15`), designed the E3 hierarchical room cut (`e3dbal`), and developed local surgery to add new batches with 0.0% displacement of existing rows. Promoted to [`basemap/recipe/`](../basemap/recipe/).
4. **Late Nov 2026 (Encoder swaps, negative/mixed results):** Tested swapping encoders while keeping a fixed map layout (`plato`, `embedding_push`, `midlayer_bridge`); preserved in [`campaigns/2026-11_encoder_swaps/`](campaigns/2026-11_encoder_swaps/) and [`lab-notes/campaigns/`](lab-notes/campaigns/), not promoted.
5. **Nov 29–30, 2026 (Recipe v2 validation & promotion):** Replaced the 3-hour neural top network with `DREAMS-openTSNE` (2D FFT / 3D Barnes-Hut, `18–35 s` CPU), hardened local surgery (scale-invariant outskirts, mutual-5NN per-component routing, hubness-aware detection, `overload_factor=2.0` child splitting, bitwise-deterministic GPU k-means), added `client`/`query` (`pq64-d50` + `nested-4m`) and `score` diagnostics, ran 1:1 external static/incremental baselines and a sealed 103.65M -> 106.03M 2D/3D CLI confirmation matrix under locked `FROZEN_RECIPE_V2_SHA256`. Code: [`campaigns/2026-11_recipe/recipe_v2_20261129/`](campaigns/2026-11_recipe/recipe_v2_20261129/). Full report: [`lab-notes/campaigns/recipe-v2-20261129/report.md`](lab-notes/campaigns/recipe-v2-20261129/report.md).

Historical scripts under `campaigns/` are preserved as-run for provenance; they reference their original repository paths (`experiments/...`, `basemap/...`) and workstation artifact directories (`/data2/...`).
