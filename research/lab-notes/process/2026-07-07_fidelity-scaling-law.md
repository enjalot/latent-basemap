# 2026-07-06/08 — The uniform-weight discovery → a measured fidelity-vs-N scaling law

**Machine:** GSV (multi-day autonomous block; final ~38h on the scaling law after
two owner budget extensions). All data: `gsv:/data/latent-basemap/scaling_law.json`,
`fuzzy_findings.json`, `renders/scaling_ladder.png`. Nested testbeds
`gsv:/data/latent-basemap/jina-en-{1,2,4,8}M-nested/` + `jina-en-6M-nested/`.
Triggered by the owner's cuML question and reframed by "scale >2M is paramount;
the goal is a global map, so make the local-fidelity/N tradeoff measurable."

## Part 1 — the cuML question exposed a foundational pipeline bug

Chasing the 2M local-fidelity cliff (G1: distill+hold recall 26% of ceiling at 2M
vs 112% at 200k), no single lever helped (epochs HURT past 30; batch/pos_ratio
null; capacity 2× only +27%). The weighted-edge-sampling probe (inspired by how
cuML/umap-learn concentrate attraction on strong edges) read null — **but was
vacuous**: every edge weight in every testbed was uniform `1/k`. `build_testbed.py`
builds exact-kNN edges and **discards the UMAP fuzzy membership strengths**. We had
been training on uniform-weight kNN graphs, not fuzzy simplicial sets, the entire
time — plausibly why mid-near was needed to fix collapse, and why the old
binary-target fix worked (probability targets were ≈0 with uniform weights).

## Part 2 — fuzzy weights + rebalanced repulsion; a clean two-lever decomposition

Rebuilt graphs with umap-learn's `fuzzy_simplicial_set` (real weight variation,
med 0.075). Naive port OVER-ATTRACTS → micro-collapse (recall 0.18 looked like a
2.4× breakthrough; caught as artifact by recall@50<recall@10 + collapse_nn_ratio +
render). Rebalanced repulsion (pos_ratio 0.05) fixed it. Isolation controls at 200k
cleanly separated the two levers onto **different metrics**:

| 200k recipe | recall@10 | density | spearman |
| --- | --- | --- | --- |
| uniform, pos_ratio 0.20 (old) | 0.083 | 0.24 | 0.325 |
| uniform, pos_ratio 0.05 | 0.068 | 0.533 | 0.359 |
| **fuzzy, pos_ratio 0.05** | **0.106** | 0.544 | 0.360 |

- **Density/global win = pos_ratio (repulsion)**, not fuzzy (0.24→0.533 from
  pr05 alone). Earlier density attribution to fuzzy was WRONG.
- **Recall win = fuzzy weights** (+55% at matched repulsion: 0.068→0.106).
- The fuzzy-weight recall benefit **DECAYS with N**: +55% @200k → +8% @2M.

## Part 3 — the measured fidelity-vs-N scaling law (nested same-points ladder)

Nested 8M shard (fineweb-edu+RPJ+pile), prefixes = clean N-ladder. fuzzy+pr05,
matched-compute (~3.6M batches/scale). Honest full-corpus recall:

| N | parametric recall@10 | density (global) | cuML ceiling | param/ceiling |
| --- | --- | --- | --- | --- |
| 200k | 0.106 | 0.544 | 0.0759 | 140% |
| 500k | 0.0435 | 0.517 | 0.0599 | 73% |
| 2M | 0.0106 | 0.406 | 0.0347 | 31% |
| 4M | 0.0055 | 0.403 | 0.0137 | 40% |

- **Parametric 2D local recall ~ 1.96e4 · N^(−0.99), R²=0.9999** — clean 1/N.
  Corpus doubling halves local fidelity, predictably. 4M landed at 0.0055 vs the
  1/N prediction 0.0053 (the mixed-corpus 4M point falls on the fineweb line — the
  law is distribution-robust).
- **Global density ~ N^(−0.11), FLAT at scale** (2M→4M 0.406→0.403 while recall
  halved). The global atlas holds; only local detail erodes.
- **Ceiling ~ N^(−0.53)** (steepens at scale). Parametric BEATS the well-tuned
  cuML ceiling at ≤200k, falls to ~30–40% at 2–4M (scale-dependent parametric
  deficiency).
- Render `scaling_ladder.png`: 200k→4M maps share the same coherent global
  texture — visual confirmation that global structure is scale-invariant.

## Part 4 — the dimensionality tax (most of the 2D cost is recoverable)

Same 2M fuzzy recipe, output dim varied (true N-D recovered via
`ParametricUMAP.load` + `transform`; the run coords export truncates >2D to x,y):

| output dim | 2M recall@10 | vs 2D |
| --- | --- | --- |
| 2D | 0.0106 | 1× |
| **3D** | **0.0307** | **2.9×** |
| 5D | 0.0495 | 4.7× |
| 2D umap-learn ceiling | 0.0347 | — |

**One extra dimension recovers most of the crowding loss** (2D→3D = 2.9×;
3D→5D only 1.6×), and **3D already reaches ~88% of the 2D nonparametric ceiling**.
Design lever: train 3D, project to 2D for display → ~3× local recall at scale.

## Part 5 — the single-GPU hardware wall

6M and 8M OOM the fast-path fuzzy recipe on the 32 GB 5090: X(fp16, 12.3 GB @8M) +
edges + ~13 GB framework overhead + the n_pos perm + the end transform exceed 32 GB.
cuML nonparametric UMAP also OOMs at 8M. **A single 32 GB GPU caps both methods at
~4–6M** — true 8M+ needs multi-GPU, edge streaming, or lower k. Code changes landed
to push the limit: `weighted_edge_sampling` (inverse-CDF sampling ∝ membership) and
int32 edge indices (halves edge memory).

## Headline

**At scale, local detail erodes predictably as 1/N while the global map holds
(density flat).** A global atlas at 8M+ is viable with a *measured, predictable*
local-fidelity cost — and most of the 2D-specific loss is recoverable by training
one extra output dimension. cuML is a validated fast teacher (init=random +
n_epochs≈2000; not a faithful umap-learn clone; density degrades at scale).

## Next

- Push past 4M: per-batch randint (drop the perm) + int32 throughout, or
  multi-GPU / streaming edges; re-run the ladder at 8M/16M to confirm 1/N holds.
- 3D-output atlas as a product variant (train 3D, display 2D).
- Fold the fuzzy graph + pos_ratio-tuned recipe into the frozen atlas recipe
  (replaces the mid-near band-aid; better density/global at every scale).

---

## 2026-07-09 addendum — reached 8M on one GPU (the "Next" above, executed)

**The 4M VRAM wall was `torch.randperm`.** Diagnosed step-by-step: X(fp16) 12.3 GB
+ edges(int32) 4.8 GB = 17.1 GB resident, but `randperm(605M)` needs ~13 GB of
transient argsort workspace → 30 GB → OOM at `iter()`. Not a stray X copy.

**Fix: per-batch edge sampling** (`edge_list_dataset.py`, commit `0b78f23`). Above
`PER_BATCH_EDGE_THRESHOLD` (default 400M edges) the sampler draws each batch's
positive indices on the fly — `randint` (uniform) or inverse-CDF `searchsorted`
(weighted) — instead of a full-epoch permutation. O(batch) memory, ~0 compute,
statistically equivalent for SGD. Small-N runs keep the perm (exact ladder
reproducibility). CPU-unit-tested (weighted draws ∝ weight, edge0 0.901 vs 0.9).

**★ 8M-node UMAP trained on the single 32 GB 5090** (3.0h, fuzzy+weighted+pr05,
per-batch, no-mn): recall@10 **0.0041**, recall@50 0.0106 (r50>r10, valid),
density 0.042.

**1/N law confirmed to 8M (40× range).** A 200k control on the *exact 8M recipe*
(per-batch + no-mn) gave recall 0.1431 / density 0.104. So:
- no-mn 1/N predicts 8M = 0.1431/40 = 0.0036; observed 0.0041 (slope N^−0.96 vs
  the mn4 ladder's N^−0.99). Local recall ∝ 1/N on both recipes, 200k→8M.
- **Mid-near = the local↔global dial**: no-mn is +35% recall / −80% density vs
  mn4. A *global* atlas (high density) needs mid-near.

**Two remaining engineering facts:**
- Mid-near **hard-crashes at 8M** (no Python traceback → CUDA-level; not an
  obvious OOB from the code — its per-batch allocation is tiny). Blocks a proper
  8M *global* atlas. Pinpoint with `CUDA_LAUNCH_BLOCKING=1`.
- int32 edges + dropping the CDF (weighted) trade memory for headroom; the end
  transform is light once training frees activations.

**Cost answers (owner Qs):** per-batch sampling = ~0 compute (unblocks 8M alone,
no streaming/multi-GPU); 3D-output atlas = same compute as 2D at any scale
(8M-3D trained via `n_components=3`, recall via `ParametricUMAP.load`+transform);
streamed edges only needed at 16M+ (X = 24.6 GB there). Next: fix mid-near @8M;
16M via streamed edges (X-resident + CPU edge sampling).
