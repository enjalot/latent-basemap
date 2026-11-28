# Card: exp-2d — Relational joint map (rank-composed stratified kNN)

**Status:** owner-APPROVED (overseer 2026-09-06); numeric prereg below; queue slot: exp-2c → DINO-2M-3D → **exp-2d** → drain. Sent for a quick look before running; otherwise runs with these constraints, receipt reviewed after.

## Hypothesis

The modality gap is a **gauge artifact on a shared relational kernel**: cross-modal *distances* are biased (the gap), but cross-modal *rankings* are valid (SigLIP2 text→image recall@1 = 0.883). UMAP consumes only a kNN graph with per-point local normalization (ρ_i / σ_i), so if we build the graph from **ranks** — stratified per modality — the per-point fuzzy normalization should absorb the gauge and interleave the modalities without collapsing intra-modality structure. This **generalizes exp-2c** (which injected 1 pair edge per node) to *k semantic cross edges* per node (no pair supervision in the edges). Framing: `research/markdowns/0231-*`, `0232-*`.

**Falsifiable:** if per-point normalization CANNOT absorb the gauge, crossmodal frac@k15 stays <0.05 (modalities stay islanded even with rank-composed cross edges) — we learn the gap infects rank-composed graphs too. Either outcome is publishable next to exp-2c.

## Design

- **Substrate — SigLIP2 space, 500K joint:** rows [0,250K) = the 250K pair-images' existing SigLIP2 embeddings; rows [250K,500K) = the 250K MONET captions embedded through the **SigLIP2 TEXT tower** (pin model + processor revision; **byte-verify** a few caption vectors against the earlier 1K queryability-demo vectors before the bulk embed). modality.npy + pair_id.npy provenance (row i image ↔ row 250K+i caption), as exp-2.
- **Stratified kNN (the core):** per node, **k/2 = 8 nearest WITHIN its modality + k/2 = 8 nearest CROSS-modality** (exact cosine ranks both — 250K×250K is cheap on GPU). Assemble one k=16 neighbor list per node → standard umap-learn fuzzy build (per-point ρ/σ does the gauge absorption — the hypothesis under test). Then champion train (md000/dose4/champion recipe, rankneg 25% of 500K = 125K).
- **Held-out-pair variant (cleaner than 2c):** build the stratified graph EXCLUDING 10% of pairs' CROSS edges. NOTE: the stratified cross-kNN edges are SEMANTIC, not pair-based — so held-out-pairs here tests whether matched pairs end up adjacent WITHOUT any of their own cross edges (pure generalization of the relational kernel), a cleaner test than exp-2c's injected-edge holdout.

## Scoring (same metric set as exp-2/2b/2c)

crossmodal frac@k15 (2D), matched_partner@k15 (all + held-out split), pair-dist ratio (2D), within-modality FFR per modality vs each modality's own-truth (quality guard = intra-modality structure cost).

## Prereg predictions (numeric)

- crossmodal frac@k15 **≥ 0.15** (vs 0.001 raw/centered — genuine interleaving).
- matched_partner@k15 **≥ 0.05** (vs 0.0).
- within-modality image FFR cost **≤ 0.10** vs the image-only baseline.

## Cost

Caption embed ~minutes (250K short texts, SigLIP2 text tower); stratified exact kNN ~minutes (GPU); champion train ~40-60min (500K). Isolated dir `sandbox/monet-neomme-2d-relational/`; separate receipt.
