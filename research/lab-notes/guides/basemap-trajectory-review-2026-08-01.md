# Basemap trajectory review — 2026-08-01

**Scope:** full review of latent-basemap research + latent-labs progress, and a recommended
research trajectory. Sources: `basemap-100m/` rounds 0001–0138 (results + reviews),
`logs/topics/basemap.md`, July process logs, `plan-basemap-100m.md` and its predecessor plans,
the three July reviews (07-13, 07-15, 07-19), the latent-basemap codebase, and `/data` inventory.

---

## 1. Where the program stands (2026-08-01)

**Mechanically healthy, scientifically stalled on the deliverable.** Everything through R0138 is
accepted, the GPU is idle, and there is **no issued successor round**. All four staged drafts
(0121, 0123, 0135, 0136) are dead — their activation conditions were falsified by the rounds they
depended on. This is an explicit owner decision point.

**The deliverable is blocked.** The 25M diverse-Jina atlas fails its native density-v2 floor
(0.17589) at all three seeds — 0.136 / 0.136 / 0.125 native (matched-FineWeb calibration
0.1563 / 0.1189 / 0.1134) — while passing everything else (FFR ≈ 0.64, recall ordering, 19/19
languages, Polish OOD retention ≈ 0.96). No atlas-quality capability has ever been released.

**The causal hunt failed to localize.** An 8-round chain (0119 → 0122 → 0124 → 0125 → 0129 →
0134 → 0137 → 0138) established:

- The failure is **not unique to 25M** — current 2M raw maps also fail (0.156 / 0.161) while
  historical 2M controls still pass (0.205 / 0.219) (R0119).
- It **predates R0115** — already present in the R0104 fp16 control (R0122).
- Graph degree (k15): inconclusive at both seeds (R0124/0129). Device runtime path: not
  sufficient (R0125). High-recall graph: **regresses** the control (R0137). Device sampler:
  **regresses** the control (R0138).
- **R0134 is the sharpest fact: the early-July historical recipe (R0037/R0038 era) beats the
  current recipe on all five functional metrics** (FFR, purity k256/k1024, projection FFR,
  held-out recall@10). This blocks density-v3 recalibration and means the problem is a real
  functional regression, not a miscalibrated gate.

**Secondary results this window:** Document-prompt map transfer is confirmed negative at two
seeds (R0115/0117). 12.5M-vs-25M scale policy is discordant across seeds (R0132/0133) — there is
currently no evidence 25M beats 12.5M. Meanwhile the data-production stream is cleanly advancing:
~14.1M canonical `Document: `-prompted jina rows embedded (FineWeb+RPJ 5.73M, Pile 3.40M,
arb/ces/cmn + deu/ell/fra 2.51M each) toward the future production corpus.

**Calendar:** the one-month plan ends ~2026-08-10. The MiniLM scale proof is done (ladder
reviewed non-inferior 30M → 45M → 60M → 90M → 120M → 150M; 150M = 2.47M updates, 5.76 GPU-h on
one 5090). The flagship jina atlas — the month's stated deliverable — has been trained but never
passed quality.

## 2. What the program has genuinely established (the science that holds)

These results survived the correctness resets and are backed by accepted receipts:

- **Fidelity scaling law.** Parametric 2D local recall@10 ≈ 1.96e4 · N^−0.99 (R² = 0.9999,
  200k → 8M). But **fixed-fraction recall is flat** (~0.51–0.57 across the whole ladder, 500×
  random) and **exact global density rises monotonically** with N (0.41 → 0.75). The 1/N decay is
  largely map-resolution: true neighbors stay within the nearest 0.1%·N. Local detail erodes
  predictably; the global map holds or improves.
- **Projection fidelity does not degrade with training N** — held-out proj FFR 0.426 (200k) →
  0.521 (8M). Coverage helps, scale doesn't hurt. This is the core of the universal-projector
  thesis and it points the right way.
- **Capacity is the lever, compute saturates.** Above the matched ~3.6M-batch budget, recall ~
  compute^0.14; 2× width buys +20% recall at 2M (+11.8% at 4M) at unchanged compute. h2048
  adopted.
- **Recipe:** `legacy_lp` kernel (deliberately kept after A/B vs corrected UMAP kernels), nomn,
  fuzzy weighted graph + binary positive targets, pos_ratio rebalance, bf16 required ≥30M, 2D
  output. The fuzzy-weights recall benefit decays with N (+55% @200k → +8% @2M); the repulsion
  (pos_ratio) lever owns density.
- **Duplicate policy:** one geometry rep per exact nonzero vector; multiplicity is product
  metadata. All-row density is a multiplicity diagnostic, not geometry (20 anchors drove 98% of
  the covariance at 150M).
- **Dimensionality tax is recoverable:** 3D output reaches ~2.9× the 2D recall (88% of the 2D
  nonparametric ceiling) — frozen out of scope this cycle but a standing lever.
- **Scale engineering:** 150M rows train on one 32 GB 5090 in ~5.8 GPU-h (per-batch edge
  sampling; ~107–123 upd/s). Dead ends ruled out with receipts: matryoshka/384d truncation,
  mxbai-64d substrate, mid-near band, standard-UMAP kernels, source-exposure re-weighting,
  sparse-anchor self-growth (O2), CPU graph builds.
- **OOD is domain-dependent** (R0102, MiniLM-150M map): science passes (FFR 0.52, retention
  0.884), code/jokes amber, **TREC-COVID (0.16/0.249) and Latin (0.082/0.147) fail** with strong
  matched controls. Anisotropy alone does not explain it.

## 3. Strategic gaps vs the north star

The north star ("a universal 2D projector per embedding model, shipped in latent-scope") requires
two things the program still hasn't proven, per the 07-19 review — both remain open:

1. **OOD/universality evidence** — R0102 is a real start but on the non-product MiniLM substrate,
   and it found substantive failures without a mechanism. The Q1 universality panel on the jina
   atlas has not run. Common Corpus OOD probes are already on disk.
2. **Lifecycle stability** — anchored growth has no valid positive evidence (O2 negative;
   the "5% anchor hold" turned out to be whole-teacher distillation); landmark pinning was
   deferred to "next month," which is now.

Also still open from the reviews: the **NUMAP/aUMAP baseline** (the single most-recommended
un-done item across every planning doc — required before any method claim), **inference cost /
ONNX export** (never measured), and the **prompt-convention debt** (production publish requires
the `Document: ` corpus — now actively being embedded).

One structural observation: the atlas KPI priority is **purity ≥ ffr > density**, yet the gate
that has blocked every release is density — the *lowest-priority* KPI. R0134 justifies keeping it
for now (the regression is functional, not just density), but once the regression is fixed, the
gate stack should be re-derived from the KPI priority rather than inherited.

## 4. Recommended trajectory

### Phase 1 (now → ~Aug 4): resolve the regression by subsystem bisection, not more single-factor bridges

Eight bounded single-factor bridges have failed; the delta is interactional or lives in something
not yet swapped. Run the classic 2×2 at 2M (~1.3 GPU-h/cell, two new cells — the diagonals exist):

- **Cell A:** historical graph artifact + current trainer.
- **Cell B:** current graph + historical (pinned-checkout) trainer.

Decision rule: A passes → the graph build changed; B passes → trainer/sampler/runtime changed;
neither passes → interaction, bisect within the full historical reproduction; both pass →
re-examine eval drift (unlikely — R0119 re-scored historical artifacts under the current panel
and they pass). One preregistered round, definitive localization.

**In parallel, hedge with a wholesale revert:** reproduce the historical R0037/38 recipe
end-to-end at 2M with pinned code (verify it still passes on today's data), then retrain the 25M
atlas with it (~3.5 GPU-h). The program's goal is a shippable atlas, not defending the current
pipeline; R0134 already showed the historical recipe is functionally better. If it clears the
floors, the deliverable ships and the forensics become background work.

### Phase 2 (by ~Aug 10): ship a v1 atlas and close the month

- Publish the passing rung as `hf:enjalot/basemap-jina-v5-nano-diverse-{12.5m|25m}` with the
  honest model card (per-N fidelity, FFR-flat framing, OOD caveats, seed stability). If
  12.5M-vs-25M stays discordant, ship the rung that passes — 12.5M is a defensible v1.
- Publish the 150M MiniLM map + the scaling-law story as the moonshine article ("150M on a
  desk"). This is publishable **now**, independent of the atlas gate, and it's the strongest
  result the program owns.
- Wire the new map viewer (map_registry/map_tiles, built Aug 1) into the release: browsable
  atlas + comparison pages at gsv.local:8800 are the inspection story the 07-19 review asked for.

### Phase 3 (August research frontier): pivot from "pass the gate" to the two unproven claims

Ranked extensions, highest leverage first:

1. **OOD prediction science — "what predicts projection loss?"** Run the universality panel on
   the jina atlas (probes on disk: Common Corpus 8 collections, BEIR, dadabase, code). Then model
   retention as a function of candidate predictors: local intrinsic dimension, hubness, distance
   to training support, anisotropy (already ruled out alone). This converts "universal projector"
   from a hope into a measurable, publishable claim — and yields a practical per-query confidence
   score for latent-scope.
2. **Hierarchical atlas as the product shape.** The 1/N law + flat-FFR finding *is* the argument:
   a single flat 2D map mathematically cannot hold local detail at 100M, but a global map +
   per-region re-projection can (P1.3 local re-projection; atlas §9.4 already calls this "likely
   the right product shape regardless"). The tile viewer is the natural delivery vehicle; ties
   directly into latent-scope #81/#27.
3. **NUMAP/aUMAP baseline table.** Cheap (small-N, CPU-friendly), repeatedly recommended, never
   done. Required before any external method claim; also the most defensible publishable
   comparison.
4. **Lifecycle stability via landmark pinning.** The versioned-atlas product contract (R10) plus
   the deferred landmark-pinning experiment. Without this, "stable basemap" is marketing.
5. **Prompted-corpus convergence (already underway).** Finish the `Document: ` tranches; retrain
   basemap + SAE on the same canonical corpus; that resolves the prompt debt, unifies the two
   programs' substrates, and enables SAE-feature-colored basemaps and token-level maps
   (latent-scope PR #160) as the flagship latent-scope 1.0 demo.
6. **Later / opportunistic:** 3D-train-2D-display (2.9× recall recovery), cross-model
   local-structure transfer (vec2vec-style), per-token ColBERT atlas (deferred until the atlas
   design exists — 1.16B token vectors already on disk).

### Process notes (small, worth adopting)

- **CPU smoke-test the full eval/report path before every GPU train.** R0113 burned 1.34 GPU-h
  then died on a `NameError`; R0134 took five queue attempts. A tiny-N dry run of the exact node
  graph would have caught both pre-CUDA. Recent-window waste from typo-class failures is ~9 GPU-h.
- **Stop staging narrowly-conditioned drafts.** All four current drafts died because their
  activation branches were falsified. Issue rounds after results, or preregister both branches.
- The verification economy is fixed (v2/v2.1 works; keep it). The correctness-reset discipline —
  claims only from immutable receipts, independent review — is the program's biggest asset and
  the reason the negative results above are trustworthy.

## 5. One-paragraph verdict

The program has produced real, well-defended science — the fidelity scaling law, the
capacity-over-compute result, projection fidelity that improves with coverage, a 150M-row map
trained on a desk — and a research process that catches its own errors. What it has not produced
is the deliverable, and the last two weeks of rigorous negatives show the current recipe is the
obstacle: it is functionally worse than its own early-July ancestor and no single-factor bridge
explains why. The highest-value move is a subsystem-level 2×2 bisection plus a wholesale
historical-recipe revert of the 25M atlas (ship whichever passes), followed by a deliberate pivot
of the research frontier from gate-passing to the two claims the north star actually rests on:
OOD universality and lifecycle stability — with the hierarchical atlas as the product shape the
scaling law has been pointing at all along.
