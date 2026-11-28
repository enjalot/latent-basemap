# 2026-07-14 — R0 correctness freeze (post-review reset)

> **⚠️ REOPENED (2026-07-14, later same day).** The "R0 COMPLETE — exit-gate"
> claims below were an IMPLEMENTATION-TRANCHE-complete state, not a passed exit
> gate. A second review — `guides/basemap-r0-implementation-review-2026-07-14.md`
> — found the exit gate was NOT met and reopened R0 as **R0.1** (items P0-A…P0-F).
> Read the correction entry at the top of `logs/topics/basemap.md`
> (`2026-07-14 — R0.1 …`) for what each "DONE" line below actually delivered vs.
> what R0.1 finished. Do not treat the "9 of 9 / R0 COMPLETE" summary as the gate.

**Machine:** GSV. Driver: `guides/basemap-research-review-2026-07-13.md` +
plan-basemap-100m.md PROGRAM STATUS block (owner PROGRAM PAUSE 85b5f64).
Program Phases B/C/D ON HOLD until R0/R1 exit gates pass. R0 = correctness
freeze, mostly CPU. Assets: `gsv:/data/latent-basemap/track1/`.

## R0a — A3 rescore with corrected ffr (P0.4) — DONE; nomn CONFIRMED

**Bug (P0.4):** `score_a3_gate.py:66` computed ffr as
`|hi[:10] ∩ lo[:10]|/10` = **recall@10**, not `|hi[:10] ∩ lo[:k_frac]|/10`.
Every A3 "ffr" (~0.004–0.005) was recall@10 mislabeled; the "full panel,
3 seeds" ffr claim was false (only E3 seed-42 had a correct coarse score).

**Corrected rescore** (`score_a3_rescore.py`, coords frozen — no retraining;
each score now stamps metric/formula/anchor-hash/N/k_frac/code-rev):

| recipe (3-seed mean) | ffr (corrected) | ffr (buggy=recall@10) | purity k256 | purity k1024 |
| --- | --- | --- | --- | --- |
| **nomn** | **0.5633** | 0.0051 | 0.994 | 0.755 |
| mn4 | 0.5032 | 0.0044 | 0.812 | 0.621 |

- **nomn CONFIRMED**: leads ffr by **+0.060** and purity_k1024 by **+0.134**
  across all 3 seeds. The pre-registered priority (purity ≥ ffr > density)
  still selects nomn — now with genuine 3-seed fixed-fraction evidence, not
  recall@10. The recipe-freeze decision stands; only its *evidence label* was
  wrong.
- **Guard added** (review requirement): synthetic case where recall@10 = 0 but
  ffr = 1.0 (true 10-NN sit in the tail of the top-k_frac 2D set) — the two
  metrics can no longer be silently interchanged. PASSES.
- Result: `gsv:/data/latent-basemap/track1/a3_rescore.json`.

## R0b — low_dim_kernel switch (P0.1) — DONE (ac832ea)

**Bug (P0.1):** `core.py:856` shipped `1/(1 + a·‖Δ‖_{2b})` — the p=2b vector
norm, an Lp/quasi-norm radial curve — NOT UMAP's `1/(1 + a·‖Δ‖²^b)`. At
a=b=1 the trained similarity was `1/(1+a·r)`, UMAP is `1/(1+a·r²)`.

- **`low_dim_kernel: legacy_lp | umap` switch** added (config + constructor +
  `_low_dim_qs` helper replacing the inline computation). `legacy_lp` is the
  default so nothing changes silently.
- **Checkpoints:** save stamps `low_dim_kernel`; load defaults missing field
  to `legacy_lp` (old models keep their trained semantics, never upgraded).
  Verified: an 8M nomn checkpoint loads as `legacy_lp`; a `umap` model
  round-trips.
- **Tests** (`tests/test_low_dim_kernel.py`, 5 pass): values at b=1
  (legacy 1/6 vs umap 1/26 — they differ), b=0.895 (Lp vs r²^b, differ),
  zero distance (q=1, finite grad both), large distance (q→0, finite grad),
  and umap gradient matches analytic autograd. End-to-end umap-kernel
  training smoke: clean (coords saved, no non-finite).
- **Labeling:** existing maps/results are the "legacy graph-layout objective";
  the UMAP-kernel rebaseline (legacy vs umap, 200k×3 + 2M confirm) is R1.

## R0 (P0.2, P0.3, R6) — DONE (ddfc820 + passport)

- **P0.2 stop-at-horizon + accounting:** training now stops when `global_step`
  reaches the cosine LR horizon (`total_steps_estimate`); past it LR=0 so
  weights don't change. Removes ~82–90% of loop wall time with identical
  weights. Persists optimizer_steps / planned_loop_iters / lr_horizon /
  nonfinite_skips / final_lr; warns when planned loop ≫ horizon. Test: a toy
  config (horizon 100, planned 31,250) stops at 99 optimizer steps.
- **P0.3 zero-weight correlation skip:** the correlation branch (two 384-D
  distance vectors + sync-forcing Pearson, and the `0*NaN=NaN` batch-skip
  hazard) is bypassed entirely when `correlation_weight==0`; on-device scalar
  0 for logging. Test: zero-weight run yields finite coords.
- **R6 MiniLM passport PCA fix:** top-2 PC var corrected **0.28 → 0.0453**
  (the bug used the top-10 singular values as the denominator, not total
  variance over all 384 dims). **MiniLM is near-isotropic (4.5%), like jina-en
  (4.7%)** — my earlier "stronger dominant axes / more determined layout"
  claim was an artifact of the bug and is RETRACTED; anchoring is as necessary
  for MiniLM as for jina.

## R0 (P0.10, P0.8, P0.5) — DONE; R0 COMPLETE

- **P0.10 GPU run-controller (e71c12f):** `basemap/run_controller.py` — one
  idempotent controller with an atomic `flock` GPU lease (2nd acquirer fails
  fast; crash auto-frees), jobs idempotent via `done_marker` (two triggers
  can't double-launch), every launch snapshots free-VRAM/util/power/co-tenant
  PIDs into the manifest. 4 tests. Directly fixes the overlapping-orchestrator
  contention. Replaces the shell watchers.
- **P0.8 graph/data validation (740d45e):** `basemap/graph_validation.py` —
  rejects n_nodes<n_train, ANN −1 sentinels, out-of-range ids, and (critically)
  prefix-filtering a larger graph onto a balanced/sampled matrix (the 50M-vs-
  150M silent cross-corpus corruption) unless explicitly opted-in for a
  verified prefix. Endpoint-cosine fail-fast + `graph_manifest` with data
  fingerprint. Replaces the unsafe `source<n_train` mask that let −1 pass.
  8 tests. Wired into `_prepare_edge_list_training`.
- **P0.5/P0.6 panel-v2 evaluator (6f01986):** `basemap/panel_v2.py` — the
  versioned in-repo decision panel (ffr / purity@{256,1024} / density / proj),
  formula-versioned, bounded-memory (tiles anchors+corpus; scales to 150M),
  all coord dims + ls_index/row_id + raw-headerless loader. **Validated EQUAL
  to exact `gpu_score` at 200k** (ffr 0.5642, purity 0.99/0.94, density 0.4114).
  Fixed a G1-class bug on the way: the matmul distance expansion cancels for
  near-duplicate high-D rows (true dist ~1e-4 → 0) → spurious `log(0)`
  density outlier; radii now recomputed by exact gather. 5 tests incl. the
  near-dup density regression.

## R0 COMPLETE — exit-gate summary

All 9 Phase-0 items done, 27 tests passing: P0.1 kernel switch, P0.2
stop-at-horizon+accounting, P0.3 correlation-skip, P0.4 A3 ffr rescore (nomn
confirmed), P0.5/P0.6 panel-v2 evaluator, P0.8 graph validation, P0.10
run-controller, R6 passport fix, claims-ledger corrected. Commits ff34502…
6f01986. **Next: R1 slim rebaseline** (legacy-vs-umap kernel at 200k×3 + 2M
confirm; kNN-regressor OOS baseline; 2×2 mid-near×weighting ablation; 200k
prompt pilot; sparse-anchor self-growth pilot) — the first R1 item is the
kernel rebaseline, now that the switch + evaluator exist.
