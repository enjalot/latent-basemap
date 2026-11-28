# Pre-publication prior-art sweep — basemap paper novelty check

**Machine:** GSV (3 parallel research subagents, arXiv + web, 2026-08-18)
**Context:** owner-directed sweep before "Latent Basemap: Learning Large UMAPs"
solidifies novelty claims; ~80 candidates checked against the 199-entry
`research/markdowns/` collection.

## Verdict

**The core combination appears unclaimed:** nobody trains a parametric
DR head at 10–100M rows (largest published parametric evaluations ≤~10M;
largest public non-parametric map 21M); no draws-per-edge budget currency;
no int8 host-resident DR training; no pre-registered per-family calibrated
gates; no client-side projection against a shared large map (~80 MB
encoder+head bundle). BUT each pillar individually has close neighbors that
the paper must cite and differentiate, and three artifacts come close enough
to need explicit paragraphs.

## The three closest competitors (differentiation paragraphs required)

1. **NOMAD Projection** (Duderstadt, Nussbaum, van der Maaten 2025,
   arXiv:2505.15511) — multi-GPU neighbor embedding, "first complete data
   map of Multilingual Wikipedia" (100M+ points). Threatens the scale
   headline. Delta: non-parametric (no projection of new data), multi-GPU
   vs one consumer card, no instruments/gates. READ CLOSELY before
   submission.
2. **OpenAlex Mapper** (Noichl 2024–25) — a literal "fixed basemap +
   project new documents onto stable coordinates" system (250K docs,
   server-side, non-parametric transform). The basemap CONCEPT exists
   here; delta = scale ×200, parametric ms-latency head, client-side, open
   pack format, gates.
3. **Hackerverse** (Wilson Lin 2024, blog) — 40M HN posts, binary LOD point
   tiles on static/CDN storage, semantic fly-to (server-embedded). Closest
   distribution story; delta = in-browser projection, open reusable pack
   format + range requests, quality instruments, reusable-frame framing.

## Other HIGH-priority differentiations

- **"Basemap" terminology**: scientometrics has used the word for fixed
  science maps with overlays since 2009 (Klavans & Boyack consensus map;
  Rafols/Porter/Leydesdorff overlay maps, arXiv:0912.3882; OpenAlex overlay
  maps arXiv:2404.02732). Acknowledge the lineage; ours is document-level,
  embedding-native, parametric.
- **Single-cell reference atlases** (Symphony, scArches, Azimuth) —
  genomics operationalized "frozen reference frame + fast query projection
  + label transfer" years ago. Frame as cross-domain precedent.
- **PubMed landscape** (González-Márquez … Kobak, Patterns 2024) — 21M
  public t-SNE atlas, reused by downstream studies; non-parametric, one-off.
- **Parametric-DR lineage beyond Sainburg**: NNP (Espadoto 2019 — claimed
  train-once/stability at small scale), ParamRepulsor (NeurIPS 2024 — SOTA;
  its lost-local-structure diagnosis ≈ our collapse/fog concern), LOO-map
  (arXiv:2410.16608 — artifact taxonomy cousin), On OOS Embedding in UMAP
  (arXiv:2606.04451 — peripheral drift of projected points).
- **Instrument precedents**: scDEED (Nat Commun 2024) + EMBEDR (Patterns
  2022) — null-calibrated per-point embedding gating (vs our global,
  held-out, pre-registered family gates); Gap Index (arXiv:2607.28324) —
  empty-region distortion, fog's published cousin; Steadiness/Cohesiveness
  (arXiv:2107.07859); ZADU battery (arXiv:2308.00282); Dagstuhl review
  (arXiv:2508.15929) — check gates against its best-practices list.
- **fneg's theory neighborhood**: Damrich/Kobak contrastive-NE
  (arXiv:2206.01816), Böhm attraction-repulsion spectrum (arXiv:2007.08902,
  = lit 0198), hard-negative weighting (Robinson arXiv:2010.04592),
  PaCMAP's distance-class weights (lit 0027), SCE (arXiv:2108.08003,
  repulsion tuned to fix a visual artifact), Shape of Attraction
  (arXiv:2503.09101). Position fneg as band-limited + artifact-targeted
  (fog) + guardrailed (collapse) — the combination none has.
- **Pack-format mechanism prior art**: PMTiles (range-request tile archives
  for geo), COPC/Potree (Morton-ordered point clouds over range requests),
  WizMap (static density summaries, arXiv:2306.09328), Embedding Atlas
  (Apple, arXiv:2505.06386), Kyrix-S (DB-backed counterpoint,
  arXiv:2007.15904), deepscatter/Atlas (lit 0068). Position map packs as
  "PMTiles/COPC for embedding spaces" + client-side projection.
- **Teleport interaction precedents**: AEye (arXiv:2408.04072), WizMap,
  Atlas, Hackerverse — interaction well-precedented; serverless is not.
  Semantic Galaxy (webml-community) embeds client-side but has no shared
  large stable map.

## Add-to-collection queue (next numbers 0201+; ~24 papers, priority order)

0201 ParamRepulsor 2411.15894 · 0202 NOMAD 2505.15511 · 0203 PubMed
landscape (Patterns 2024) · 0204 OOS-in-UMAP 2606.04451 · 0205 LOO-map
2410.16608 · 0206 scDEED · 0207 EMBEDR · 0208 Gap Index 2607.28324 ·
0209 Damrich contrastive 2206.01816 · 0210 hard negatives 2010.04592 ·
0211 NNP 1902.07958 · 0212 science overlay maps 0912.3882 (+Klavans&Boyack)
· 0213 Symphony/scArches/Azimuth (one combined note) · 0214 WizMap
2306.09328 · 0215 Embedding Atlas 2505.06386 · 0216 Dagstuhl review
2508.15929 · 0217 Steadiness/Cohesiveness 2107.07859 · 0218 ZADU 2308.00282
· 0219 SCE 2108.08003 · 0220 Shape of Attraction 2503.09101 · 0221 NCVis
2001.11411 · 0222 AlignedUMAP/Dadu · 0223 Reichmann out-of-core OOS
2408.04129 · 0224 t-SimCNE 2210.09879. (Systems without papers — Hackerverse,
OpenAlex Mapper, PMTiles, COPC, Semantic Galaxy — cite as software/web in
the paper; no lit entries.)

Full agent reports preserved in the session transcript; paper actions
tracked in latent-basemap paper/ TODOs.
