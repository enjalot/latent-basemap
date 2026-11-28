# 2026-09-08 — Efficiency-experiment tranche (A/B/C/D) executed

**Machine:** gsv
**Assets:** plan `guides/plan-global-map-efficiency-experiments.md`; sealed instruments `gsv:/data2/monet/eval-common/` (v1) + `gsv:/data2/monet/eval-common-v2/`; scripts + receipts `gsv:/data/latent-basemap/sandbox/` (`exp_a_train.py`, `exp_b_compress.py`, `exp_c_verify.py`/`exp_c_microbench.py`/`exp_c_quality.py`, `exp_d_residual.py`, `eval_common.py`, `eval_seal.py`/`eval_seal_v2.py`, `rescore_c_v2.py`/`rescore_b_v2.py`); commits on `basemap-100m/round-0115`.

Executed the four capped efficiency pilots from the 2026-09-08 program review, on the RTX 5090, one training pilot at a time under the shared flock. The running 12M PCA-DINO rung was checkpoint-preempted at the epoch-2 boundary (0 epochs lost) to give the pilots the GPU, then resumed on its ORIGINAL recipe.

## Durable instruments built first (the gate)

- **Common evaluator** (`eval_common.py`): recall@k15 at FIXED B=250 and B=2000 over a sealed 250K reference, ORIGINAL full-D (1536) truth (arm-independent, so compression is judged fairly), micro + per-provenance cohort + worst-cohort + bootstrap query-level 95% CI; self-contained trustworthiness/continuity@15 on a fixed diagnostic; movement metrics for updates. Scores + deploys `f_theta`, never the free `Z`. Reads `EVAL_SEAL_DIR` so a saved head rescroes against any seal version.
- **Sealed set v1** (`eval_seal.py`): train 500K / ref 250K / val+test 5K, disjoint, provenance-stratified over pool-20m's 9 sources; exact original-D truth. Verified end-to-end on the 6M DINO head (B2000 0.874, T@15 0.915).
- **Sealed set v2** (`eval_seal_v2.py`, INSTRUMENT CORRECTION): v1 train/ref/diagnostic/truth UNCHANGED; validation re-drawn to ~1200/source (min ≥1060, laion capped) so every cohort can resolve the preregistered 0.01 worst-cohort gate. v1 preserved. Motivated by C (below).

## Verdicts (all on the common evaluator, original-D truth)

- **A — alternating coordinates + head (STOP).** Full horizon 20000 on the 500K train + its full-D graph, 3 arms same init/sampler: direct head **0.8596** >> fixed-teacher (free-Z→regress) **0.5825** >> alternating **0.2067**. Head-vs-Z discrepancy small (0.085–0.112) → the head faithfully delivers whatever Z is; the free-coordinate LAYOUT is the ceiling and it sits ~0.28 below the direct head. The neural head's inductive bias provides recall that free coordinates under our graph-loss don't recover; cheap-coords-then-fit does not retain quality. (First run's free-Z collapsed from a tight `normal(0.1)` init + tying Z to an untrained head; fixed with PCA-2D spread init before the fair verdict.)
- **B — input compression (PCA768 PRESERVES; PCA384 stop).** full-1536 / PCA768 / PCA384 head inputs, all trained against the SAME original-D graph, PCA fit on train only. pca768 Δ −0.0032 (v1) / −0.0008 (v2) vs full, no cohort loss; pca384 Δ −0.0093 (>0.005). RESOLVES the confound: a 768-d input recovers original-D neighborhoods essentially as well as 1536-d. But wall-time saving is only ~8% (not the ≥20% promote bar — the residual_bottleneck hidden 2048 dominates, not the first layer), reproducing the review's prior 7.50%. Value is RESIDENCY (768-int8 fits at scale), not speed.
- **C — endpoint reuse + grouped negatives (PROMOTE).** (1) CPU gradient-identity vs the EXACT production loss (umap kernel + BCE + neg_tanh + rankneg-scale + fneg-band + total-weight norm): unique-endpoint dedup preserves the gradient to 6.66e-16. (2) GPU microbenchmark: plain unique dedup ~0.98× (uniform negatives don't repeat), but GROUPED 4-tails/source = **1.42× throughput + lower peak memory** (dedup 1.54× ≈ the plan's 1.51× bound). (3) Quality run: grouped vs uniform, same init/seed/horizon → global recall preserved (Δ +0.0016), worst-cohort 0.0058 on v2. **Adopt grouped negatives for every future fresh run.**
- **D — frozen-f0 gated local residual (STOP).** f(x)=f0(x)+g(f0(x))·r_phi(x), tested a diffuse worst-cohort region (commoncatalog, σ16.6) and a compact dense region (σ2.2). Gate isolation was perfect (global_loss ~0, outside coords unchanged), but region-local recall did not improve (+0.0003 diffuse; −0.0044 compact — the residual drifts from f0's already-good placement) and moving it enough broke the halo tolerance (p99 0.021 / 0.015 > 0.005). The residual optimizes the region's GRAPH while the evaluator measures original-D truth f0 already captures. Does not beat no-update.

## C instrument-correction trail (recorded verbatim, no gate-shopping)

C's quality run on v1 first tripped a **mechanical STOP**: grouped's worst-cohort loss 0.0357 on `diffusion-aesthetic-4k` — which had only **99** val queries, whose bootstrap SD (~0.036) cannot resolve a 0.01 gate at any confidence. The GATE was left unchanged; the INSTRUMENT was corrected (seal-v2, val ≥1060/source). Re-running C with head persistence and rescoring on v2 (`rescore_c_v2.py`) reproduced the v1 STOP bit-for-bit (validation) and PROMOTED on v2. B was rescored on v2 too (`rescore_b_v2.py`, deterministic-eigh PCA refit self-validated) — verdict robust; A stays on v1 (its 0.28–0.65 margin dwarfs any instrument noise).

## Standing instruments + rules (adopt going forward)

- `eval-common` seal-v2 + `eval_common.py` = the standing common decision instrument for basemap pilots.
- **Persist heads + coords every pilot** (never score only in-process) — an in-process score turned a free CPU rescore into a GPU retrain this tranche.
- **Grouped-negatives (4 tails/source)** = default sampler for NEW fresh runs (1.42× + less memory + quality-neutral). NOT retrofitted mid-run.
- **PCA768 input** is geometry-safe for the residency argument at scale (not a training speedup).

## 12M rung

Checkpoint-preempted at epoch 2 (0 lost) for the tranche; RESUMED afterward from `ckpt-epoch2.pt` on its ORIGINAL champion recipe (rankneg 3M, device_int8, NO grouped negatives — preserves comparability with the 6M rung and the 2M→6M→12M ladder). Will score on both the old (own-truth v2 FFR) and new (common-evaluator) instruments when it completes.

- **Next:** 12M completes → score both evaluators → relay + update the ladder tracker.
