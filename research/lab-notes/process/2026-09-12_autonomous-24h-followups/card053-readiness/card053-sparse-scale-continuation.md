# Card053 — reduce the sparse-region cost of local-scale preservation

Registered 2026-09-12 21:53:58 UTC, under the existing autonomous window ending 2026-09-13 01:52:44 UTC. Preparation is CPU-only. GPU admission follows Card052's terminal state, requires all three unchanged doses to fit measured costs, both leases, global VRAM below 30 GiB and RSS below 48 GiB. Card cap 4500 seconds including preparation, retries and controller; per-arm cap 1350 seconds. No dose truncation. Root owns execution and scoring.

## Motivation

Card033's 4M half-strength 3D map passed development gates, but fresh Card037 failed sparse-region recall guards while retaining a positive density-fidelity gain. Test whether reducing the existing scale intervention can improve that tradeoff. This is an engineering continuation of our local-scale kernel, not a novel literature claim. No new graph, embeddings, support selection or core loss implementation.

## Three matched continuations

Start all three arms from the exact Card033 actual3d 800K endpoint, with a new optimizer and constant LR 0.0001, seed42, original 4M graph and all original graph/sampler settings including rank-negative window 1M. Exactly 40,000 successful positive-LR updates per arm. Keep inference snapshots and resumable step checkpoints at 10K, 20K, 40K plus genuine epoch checkpoints. All replay/anchor/derivative/global/normalizer interventions off.

Let r be the original positive Card033 radius array (before its half-strength square root). Freeze the training-only empirical midrank percentile p of r; ties receive the same percentile. Define u=clip((p-0.7)/0.3,0,1), w=1-3u^2+2u^3. The existing kernel divides squared map distance by the product of its two supplied radii.

- unchanged_half: supply r^0.5, identical to the parent intervention.
- quarter: supply r^0.25 everywhere.
- sparse_taper: supply r^(0.5*w). This equals the half correction through the first 70% of training radii and fades smoothly toward one at the sparse end.

These are radius-conditioned changes to both positive and negative pairs. They are not selectively applying a force to heldout points. The taper reduces absolute log-radius magnitude; for r above one it also moves toward one. Sparse training percentile is not identical to evaluation decile membership. Persist exact input radii, percentiles and three output arrays; check the algebra, monotonic attenuation, ties, endpoint limits and actual kernel divergence before training. Quarter distinguishes broad weakening from the sparse taper, but no causal superiority is assumed.

## Prospective evaluation and selection

Use the original 250K reference and 10,660 development queries, original encoder-neighbor truth, fixed original radius deciles and 1,800 continuity panel. Score original parent, unchanged continuation, quarter and sparse taper with identical FP32 input/forward and exact tie-aware retrieval. Card037 fresh queries are already opened and are not reused as fresh confirmation or selection data.

Each of the two candidates must improve pooled sparse-decile 8–10 B250 recall by at least 0.005 versus unchanged_half, with a positive source-stratified paired 97.5% bootstrap interval (2,000 draws, seed53053; two prespecified candidates). Preserve all source/decile counts and paired arrays. This primary interval is conditional on the existing query panel and training seed.

AND all practical guards against BOTH unchanged_half and the original parent: equal-nine B250/B2000 loss at most 0.005, every source loss at most 0.01, sparse aggregate loss at most 0.005 and every sparse decile loss at most 0.01, continuity loss at most 0.005, radius Spearman loss at most 0.01. Report candidate-versus-candidate differences and ordinary Card033's earlier scores descriptively. If both pass, select the simpler quarter law; no endpoint or coefficient selection beyond this rule. A pass licenses later fresh confirmation, not a demo replacement or an unseen-stability guarantee.

## Engineering and accounting

Detached runtime and loaded-file hashes, exact common warm weights and independent optimizer reset. Real device step/epoch resume twins for all three radius arrays, mismatched radius/arm/LR rejection, attempted sampler stream controls and finite outputs. Full 4M timing at 500 and 3500 steps includes actual step checkpoint work; because 3500 does not span this graph's full epoch, separately measure serialization and reserve the production epoch checkpoint cost. Production 40K must include a genuine epoch checkpoint. Admission never assumes the mini-graph epoch count is the 4M count. Preserve all failed attempts and charge occupancy to Card053 and the sole rolling ledger. CPU quality scoring/auditing does not consume GPU allocation.

### Implementation clarification before GPU admission

Card033 stores the already square-rooted half radius. The unchanged control hardlinks those exact bytes; quarter takes their square root, and the taper exponentiates those stored values by w, preserving exact bytes through percentile0.7. Midranks use the original raw/p95 radii. This avoids rounding-induced changes to the control. The launcher requires at least2700s remaining before the mandatory measured-cost preflight;4500s remains the maximum, not a requested window extension.
