# Lab notes (`research/lab-notes/`)

This directory is an open-sourced, markdown-only export of the basemap research notebook from the
`latent-labs` companion repository (May to November 2026). Every claim in the root
[`README.md`](../../README.md) traces back to a report here.

Non-basemap topics (SAE/ColBERT work, personal infrastructure logs, literature summaries) and private
network addresses (Tailscale tailnet URLs, internal preview domains, LAN IPs) were excluded or
redacted during export. Workstation provenance prefixes (`gsv:`, `/data2/...`) are kept as written in
the original notebook so asset paths remain legible.

## Layout

| Path | Contents |
| --- | --- |
| [`basemap-log.md`](basemap-log.md) | Chronological topic log (newest entries on top) covering May–Nov 2026. |
| [`campaigns/`](campaigns/) | Per-campaign reports and learning logs: |
| | • [`campaigns/recipe-v2-20261129/`](campaigns/recipe-v2-20261129/report.md) — **Recipe v2 validation campaign (Stages S1–S6):** metrology overhaul & 1,536-d/OOS audits (`s1`), `DREAMS-openTSNE` 2D/3D top benchmark (`s2`), surgery hardening & `Gate G1` freeze (`s3`), strict 1:1 external static/incremental baselines (`s4`), sealed multi-seed vision/text/104M-CLI confirmation matrix (`s5`). |
| | • [`campaigns/basemap-ruler-20261109/`](campaigns/basemap-ruler-20261109/) — the chained 3D recipe, 103.6M MONET build (`n1-monet-104m-learning.md`), placement-rule comparisons (`t6-local-placement-learning.md`), Q25 and UMAP-top ablations. |
| | • [`campaigns/local-surgery-20261123/`](campaigns/local-surgery-20261123/) — local surgery rounds 1–5 (`report.md`, `r2-report.md`, `r3-report.md`, `r4-report.md`, `r5-interiors-learning.md`). |
| | • [`campaigns/hunt-tiles-20261122/`](campaigns/hunt-tiles-20261122/) — E3 hierarchical container and room cuts (`e3-c18-cuts.md`, `e3-worlds.md`). |
| | • [`campaigns/plato-20261126/`](campaigns/plato-20261126/), [`embedding-push-20261126/`](campaigns/embedding-push-20261126/), [`midlayer-bridge-20261126/`](campaigns/midlayer-bridge-20261126/) — encoder-swap and cross-modal studies (not promoted to `basemap.recipe`). |
| | • Earlier Oct–Nov campaigns (`basemap-architecture-20261030`, `basemap-universality-capacity`, `basemap-structured-20261031`, `basemap-seams-20261105`, `basemap-coarse-20261109`, `lance-maps-20261119`, `openalex-search-20261122`, etc.). |
| [`guides/`](guides/) | Pre-registered experiment plans, specifications, and architectural reviews. |
| [`reviews/`](reviews/) | Independent literature, metric, and source-audit reviews. |
| [`basemap-100m/`](basemap-100m/) | Preregistered round records (`result-0001` through `result-0268`), campaign summaries, and audits from the Jul–Aug 100M MiniLM program. |
| [`process/`](process/) | Detailed one-off run reports, incident postmortems, and diagnostic writeups. |
