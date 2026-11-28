# 2026-07-14 — Program paused: correctness reset (review verified, plan amended)

**Machine:** GSV
**Review:** `guides/basemap-research-review-2026-07-13.md`
**Plan amendment:** `guides/plan-basemap-100m.md` ★ PROGRAM STATUS 2026-07-14
**Assets:** `gsv:/data/latent-basemap/track1/minilm_results.json` (15M host probe)

- Owner-side verification confirmed every checkable P0 in the code: kernel is
  `1/(1+a·r)` with an Lp twist (`core.py:856-859`), NOT UMAP's `1/(1+a·r²)`;
  LR=0 past `total_steps_estimate=500k` → 82–90% of large-run loop work did no
  learning; A3 "ffr" gate computed recall@10; legacy host path ignores
  `weighted_edge_sampling`; "5% hold" is whole-teacher distillation; balanced
  N/3 matrices don't share node IDs with the 150M graph; zero-weight
  correlation computed every batch; co-tenant GPU scheduling observed.
- 15M host run relabeled: ffr 0.468 / purity 1.12/0.99 under uniform sampling,
  ~500k effective steps, density missing — engineering probe, not a Gate B
  pass. 15M hybrid killed at ~00:40Z (weights frozen at the 500k horizon since
  ~23:02Z; ~9h of zero-LR remained). 15M host-vs-hybrid A/B invalid (P0.9);
  the valid equivalence design is resident-vs-hybrid at 2M, both weighted —
  re-run post-fixes.
- Favorable nuance: the legacy kernel is a legitimate monotone objective →
  existing results stand relabeled as legacy graph-layout evidence.
- **CORRECTION (2026-07-14, owner R0 review):** this log originally also
  claimed "all runs shared the 500k horizon → accidentally matched active
  updates." FALSE for the scale ladder — measured horizons: 200k→500k,
  500k→916k, 2M→366k, 4M→500k, 8M→500k (up to 2.5× mismatch). Within-N
  comparisons (A2/A3/A4/E2) did share horizons and stay matched; the cross-N
  E3 ffr ladder is observational only. R1 adds a matched-active-update
  ladder (200k/2M + 8M bridge) before the "ffr flat" headline returns.
- Owner decisions: kill hybrid now; R1 rebaseline at SLIM scope (kNN-regressor
  OOS + cuML reference; NUMAP deferred); 200k prompt-transfer pilot now,
  re-embed stays deferred; next scale rung on resume = 30M aligned (not 50M).
- Next: R0 correctness freeze (stop-at-horizon, kernel switch + tests, A3
  rescore, versioned panel v2, graph manifests, single GPU controller, claims
  ledger correction), then R1. Phases B/C/D on hold until exit gates pass.
