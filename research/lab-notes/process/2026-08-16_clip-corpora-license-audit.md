# CLIP demo corpora — license & terms audit

**Machine:** GSV (research subagent, web audit)
**Date:** 2026-08-16
**Context:** `guides/plan-clip-basemap.md` §3 Layer-2 — per-corpus verdicts for
(a) bulk download, (b) publishing embeddings/coords, (c) PUBLIC thumbnail
display on the gh-pages demo. Verified against live license/terms pages.

## Summary table

| Corpus | (a) download | (b) embeddings | (c) public thumbnails | Attribution | Display-usable scale |
|---|---|---|---|---|---|
| WIT / Commons | OK (TSV ~25 GB + crawl) | OK (captions BY-SA) | OK-w-attr; rehost, don't hotlink | per-image author+license+link (join via Commons API extmetadata; WIT TSVs carry no license field) | ≤11.5M (PD+CC-BY subset) |
| Met Open Access | OK | OK | OK (CC0) | none | ~406K+ |
| Rijksmuseum | OK | OK | OK (CC0/PDM) | "Rijksmuseum Collection" if via API | ~700–800K |
| Smithsonian OA | OK (S3 no-sign) | OK | OK (CC0) | none | 2.8–4.5M+ (GitHub repo archived 2026-05; use bucket + api.si.edu) |
| Art Institute of Chicago | OK (nightly dumps + IIIF) | OK | OK (PD-flagged; CORS-enabled IIIF) | courtesy | ~50–60K |
| Unsplash Full | OK (NC, request-gated) | unclear/restricted | **RESTRICTED — no display without written permission** (no-publish clause + replica-service prohibition) | — | 0 for display |
| iNaturalist open data | OK (public S3, pre-sized 100/240/500px thumbs) | OK | OK-w-attr ("© observer, license"); ~70% of bucket is NC — filter to CC0+CC-BY (~30%) unless demo stays strictly NC | mandatory except CC0 | tens of M (CC0+CC-BY) |
| ABO | OK | OK (NC context) | OK-w-attr, **CC BY-NC 4.0** (verified NC, not BY) | "© Amazon.com, CC BY-NC 4.0" | 398K |
| DiffusionDB (prompts) | OK | OK | OK (CC0 text; taste filter needed) | none | 1.8M unique prompts |

## Key rulings folded into the plan

- Display tiers: T1 CC0/PD (museums + Smithsonian + DiffusionDB text,
  ~4–5.7M, zero attribution machinery); T2 credit-tooltip (iNat CC0+CC-BY,
  WIT PD+CC-BY, >20M); T3 non-commercial-only (ABO, iNat NC) — include only
  with NC status accepted, pack-droppable.
- Unsplash DROPPED from display entirely.
- Attribution is a pack-format feature: sidecar carries per-image
  {author, license, source URL} so viewer tooltips render credits
  mechanically.

Full per-corpus evidence links preserved in the plan-review conversation;
primary sources: dataset GitHub repos, AWS open-data registry entries,
museum API terms pages, Unsplash TERMS.md, iNat license-stats blog post.
