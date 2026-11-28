# 2026-07-03 — Night shift: distill+hold solves stability; projection fidelity measured; 500k/2M rungs

**Machine:** GSV (8h window post-SAE-Day-1; all runs on the frozen mn4 recipe
+ fast path, 29 min/200k run)
**Assets:** testbeds `gsv:/data/latent-basemap/jina-en-{500k,2m}/` (samples,
k=50 edges — 500k kNN in 3.5s, 2M in ~1 min; umap-learn ceilings);
ladder + projection results `gsv:/data/latent-basemap/jina-en-200k/eval/
{anchor_ladder_results,projection_fidelity_mn4s42}.json`; scale results
`gsv:/data/latent-basemap/scale_rung_results.json`; run dirs
`experiments/results/jina_en_{200k_k50-L*,500k*,2m*}`.

## Result 1 — the anchoring ladder: HOLDING is everything, INIT is nothing

All rungs on mn4 (frozen recipe), seeds 42/43, teacher = the 200k umap-learn
ceiling layout (`anchored_init=file` + optional `anchor_hold_weight`,
commit `e38d85b`):

| rung | recall@10 | density | occup | cross-seed disparity / overlap | vs-teacher disparity / overlap |
| --- | --- | --- | --- | --- | --- |
| mn4 (no anchor) | 0.083 | 0.24 | 0.82 | 0.057 / 0.055 | — |
| + PCA init | 0.079/0.082 | 0.18/0.31 | 0.83 | 0.057 / 0.056 | 0.46 / 0.018 |
| + distill init | 0.082/0.079 | 0.20/0.19 | 0.82 | 0.067 / 0.053 | 0.46 / 0.019 |
| **+ distill + hold (w=10, 5%)** | **0.066** | **0.49** | **0.889** | **0.00006 / 0.253** | **0.000 / 0.33** |

- **Init-only anchoring is erased by training**: after 60 epochs both
  init rungs sit at disparity 0.46 from their own teacher (overlap 0.019).
  This retro-explains the 07-02 anchored-init result.
- **Distill+hold produces the same map every retrain**: cross-seed
  disparity 6e-5, local anchor overlap 0.055 → **0.253** (4.6×), occupancy
  exactly at ceiling (0.889), density preservation 0.49 (best measured,
  2× the ceiling's own 0.238).
- **Cost**: recall@10 0.083 → 0.066 (141% → 112% of ceiling), Spearman
  pinned at the teacher's 0.271. `anchor_hold_weight` is the explicit
  stability↔fidelity dial (§4.4's λ frontier — sweep next).
- **Design conclusion (plan §4.3 validated):** the atlas is the teacher
  artifact; the parametric net is a projector held to it. Retraining = same
  map by construction. Version the teacher, not the seed.

## Result 2 — first projection-fidelity numbers (product metric, family B)

Frozen mn4 s42 map; 10k queries/set projected by forward pass; true NN among
the 200k training corpus (full-corpus FAISS):

| query set | recall@10 | recall@50 | note |
| --- | --- | --- | --- |
| fineweb-edu held-out (in-domain) | 0.049 | 0.149 | 84% of the transductive ceiling's 0.059 |
| pile (OOD English) | 0.028 | 0.096 | |
| RedPajama (OOD English) | 0.027 | 0.091 | |
| fineweb2-deu (cross-lingual) | 0.023 | 0.079 | ≈ English OOD — jina multilinguality carries it |
| fineweb2-cmn (cross-lingual) | **0.008** | 0.030 | the passport-flagged outlier, confirmed downstream |

New in-domain points genuinely land near their neighbors; English OOD
degrades ~2×; German transfers; **Chinese must be in the training mix**
(passport predicted it: cone +0.34, hub skew 4.0).

## Result 3 — scale rungs 500k / 2M: the parametric edge erodes with n, as note 179 predicts

500k×2 seeds @60ep, 500k @24ep matched-compute (= 200k@60ep total samples),
2M @6ep matched, 2M @30ep — all on the unanchored mn4 recipe, fast path
(2M×768 fp16 = 3 GB, comfortably GPU-resident). Ceilings: 500k umap-learn
541s, 2M 2753s. Full numbers `gsv:/data/latent-basemap/scale_rung_results.json`
+ `frontier_results.json` (2M ceiling).

| n | run | recall@10 | %-of-matched-ceiling | density | occup | ceiling recall@10 / density |
| --- | --- | --- | --- | --- | --- | --- |
| 200k | 60ep s42/s43 | 0.0829/0.0835 | **141%** | 0.222/0.257 | 0.82 | 0.0588 / 0.238 |
| 500k | 24ep matched | 0.0476 | **100%** | 0.148 | 0.819 | 0.0475 / 0.340 |
| 500k | 60ep s42/s43 | 0.0605/0.0571 | 127%/120% | 0.127 | 0.819 | |
| 2M | 6ep matched | 0.0146 | **41%** | 0.109 | 0.819 | 0.0351 / 0.211 |
| 2M | 30ep | 0.0188 | 54% | 0.117 | 0.812 | |

- **Matched-compute erosion is steep and monotone: 141% → 100% → 41% of
  ceiling as n goes 200k → 500k → 2M.** With more compute the gap narrows
  (2M 6→30ep: 41→54%, still climbing — undertrained) but the note-179
  Θ(log n) erosion story fits: report curves, not points.
- **Unanchored mid-near density degrades at scale** (0.24 → 0.13 → 0.12
  while the ceiling sits at 0.21–0.34): the fixed mn dose that matched
  ceiling density at 200k does not scale with n. Occupancy is flat ~0.82
  at every n (same residual clumpiness gap).
- Spearman is scale-invariant (~0.329 everywhere, ceiling 0.261) —
  global shape survives; it's the local/mid budget that erodes.

## Result 4 — the anchor_hold_weight λ frontier: teacher adherence is nearly free

w ∈ {2,5,20,50} at 200k (distill init + hold on 5% of batch rows, s42),
bracketing yesterday's w=10 pair. Teacher = 200k umap-learn ceiling.
Numbers `gsv:/data/latent-basemap/frontier_results.json`; renders verified
(all four visually match the teacher's silhouette + texture).

| w | recall@10 (%ceil) | density | occup | Spearman | vs-teacher overlap / disparity |
| --- | --- | --- | --- | --- | --- |
| 0 (mn4) | 0.083 (141%) | 0.24 | 0.82 | 0.325 | — (unrelated gauge) |
| 2 | 0.0673 (114%) | 0.290 | 0.891 | 0.271 | 0.115 / 0.0003 |
| 5 | 0.0678 (115%) | 0.466 | 0.889 | 0.271 | 0.218 / 0.0001 |
| 10 (ref) | 0.0661/0.0665 (112%) | 0.49 | 0.889 | 0.271 | 0.330 / 0.000 |
| 20 | 0.0639 (109%) | 0.449 | 0.889 | 0.271 | 0.439 / 0.000 |
| 50 | 0.0620 (105%) | 0.401 | 0.889 | 0.271 | 0.557 / 0.000 |

- **The frontier is nearly vertical.** Local teacher adherence rises ~5×
  (0.115 → 0.557, not yet saturated at w=50) while recall@10 drops only
  114% → 105% of ceiling. Once you pay the one-time distill+hold toll
  (0.083 → ~0.067), extra holding is almost free.
- **Global gauge locks at ANY w ≥ 2** (disparity ≤ 3e-4). w buys *local*
  neighborhood agreement with the teacher, not the global arrangement —
  that's already pinned.
- Occupancy is at ceiling (0.889) and Spearman pinned to the teacher's
  0.271 for every w. Density peaks at w = 5–10 (~0.47–0.49); w=2 inherits
  too little teacher texture, w=50 slightly over-constrains (0.40).
- Sanity: the sweep passes smoothly through the independently-run w=10
  ladder pair from last night — two experiments, one curve.
- **Recommendation: w=10–20 default** (density peak, overlap 0.33–0.44);
  use w≥50 when maximum layout persistence matters — still 105% of
  ceiling recall. A w=100 point would locate saturation.

### 500k distill+hold w=10 — the atlas recipe is also the scale recipe

Trained against a 500k umap-learn teacher (the first scale test of the
anchored design):

| map | recall@10 (%ceil) | density | occup | vs-teacher overlap / disparity |
| --- | --- | --- | --- | --- |
| 500k unanchored mn4 60ep | 0.0605 (127%) | 0.127 | 0.819 | — |
| **500k distill+hold w10** | 0.0543 (**114%**) | **0.262** | **0.898** | 0.308 / 0.000 |

Distill+hold at 500k **doubles density (0.13 → 0.26), restores occupancy
to ceiling, and keeps recall at 114% of ceiling** — it cures exactly the
density-erosion problem Result 3 found in the unanchored recipe, with the
same teacher adherence as at 200k (0.31 vs 0.33). Render vs teacher:
near-identical. The open scale question is now only the teacher's own
cost curve (2M umap-learn = 46 min; 8M+ needs GPU UMAP or landmark
teachers).

## Ops

- Card handled per coordination protocol all night (heartbeat per run inside
  the chain scripts); SAE Day-1 completed before takeover; ollama labeling
  yielded per their file.
- Projection-eval first launch failed on wrong kwarg names — caught in the
  log tee within a minute (the unbuffered-tee habit pays off).
- The frontier + 500k distill+hold + 2M-ceiling scoring (Results 3–4 above)
  landed 23:30Z–00:30Z after two false starts: the first scoring launch
  died instantly on a relative `.venv/bin/python` path from the wrong cwd
  (silent — log contained only the nohup error), and the machine rebooted
  at 22:59Z (no basemap compute running; all run artifacts persisted).
  Script recovered from the session transcript →
  `gsv:/data/latent-basemap/score_frontier.py` (absolute paths). Lesson:
  launch commands use absolute interpreter + script paths, and check the
  log has real output (not just the pid) before declaring a launch good.
- Next queue: w=100 saturation point + chosen-w seed-43 twin, distill+hold
  at 2M (teacher = the 46-min 2M ceiling, already built), mn-dose scaling
  study (does mn_weight need to grow with n?), NUMAP baseline, multilingual
  mix with cmn included, latent-scope/gallery export of the atlas-held maps.
