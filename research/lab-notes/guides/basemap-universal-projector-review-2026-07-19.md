# Basemap universal-projector review — 2026-07-19

**Scope:** is the basemap-100m program (done + planned experiments) on track for
the actual goal — *a very large parametric UMAP on one embedding model that
serves as a universal 2D projector for the latent-verse* — and what experiments
should be queued next, especially for scaling. Produced by a multi-agent review
(6 readers over plan/rounds/logs/code/literature, 5 adversarial lens critics,
per-proposal adversarial verification, then synthesis; capacity lens re-run and
merged 2026-07-19). Companion doc: `plan-map-inspection.md` (making trained
maps browsable/inspectable — written the same day).

---

## 1. On-track verdict

**On-track mechanically, off-track on the two things the goal actually
requires: out-of-distribution generalization and lifecycle stability.** As of
2026-07-19 the program has exactly one trained map — round 0018: seed-42,
30M-row MiniLM, bf16, 500k updates, all selector floors passed, proj_ffr
0.4288 beating a kNN-regressor by +0.133 — and per the 2026-07-19 topic-log
correction it is a **complete candidate pending review, not yet accepted**. That is a real scale
foothold with a frozen recipe, a measured numerics constraint, and working
infra. But the velocity reality is brutal: across rounds 0001–0018 (three
days), ~41.7 GPU-hours were *registered* while ~4.94 were *actually consumed*,
and 16 of 18 rounds produced zero trained maps — rounds 0014–0016 plus the
first 0017 attempt were five consecutive pre-CUDA kills of the *identical*
experiment, every one a governance-layer defect, never the science. The
2026-07-18 slim-protocol v2 rewrite is the fix and it demonstrably worked — it
produced the first accepted map the same day it landed. That is genuine, but it
is one data point; do not re-import the gate/capability/dispatch machinery.
Crucially, **not one of the 18 rounds ever measured out-of-distribution
placement** — the entire reason a parametric net exists over nonparametric
UMAP. The program has proven that an *in-distribution* MiniLM map scales to
30M on one 5090. It has not begun to prove the universal-projector thesis.

## 2. The goal, sharpened

Three ambiguities to resolve before more GPU is spent:

**(a) Which embedding model?** The plan bifurcates: MiniLM-384 is "the scale
proof, not the flagship substrate" (plan-basemap-100m.md:2088);
jina-v5-nano-768 is "the flagship… the thing the latent-verse actually needs"
(Phase D, :2147). **Recommendation: resolve now that the shipped universal
projector targets jina-v5-nano-768; MiniLM is a scale proxy only.** Hard
consequence the plan under-weights: the one accepted deliverable (0018) is on
the non-product substrate, and jina hits the VRAM wall at roughly half MiniLM's
row count (jina-768 fp16 device-resident ~16–20M vs MiniLM ~40M). Scaling is
being de-risked at a dimensionality whose constraint is looser than the
product's.

**(b) What "universal" must mean operationally.** The literature forces a
narrower claim: a global 2D map cannot preserve global geometry or pairwise
distance as n→100M+ (neighbor preservation provably needs d=Θ(log n); see
research 0173, 0179); only *local k-NN neighborhood* structure genuinely
transfers. **Operational definition: an unseen text's projected 2D neighbors
should be its true high-D neighbors (local trustworthiness), scored as a
retention ratio against in-domain placement.** Never claim faithful global
geometry; report fidelity as a function of n, not a headline number.

**(c) The prompt convention is an unconditional ship blocker.** Production
latent-scope auto-applies `"Document: "` (cosine shift 0.73–0.94; ~24% of k50
neighbors replaced). All 49.1M jina rows on disk are unprompted; the ~43-GPU-h
prompted re-embed is deferred behind Gate C + Phase D. **Every Phase D jina
result on current corpora is scientific rehearsal, not a shippable artifact.**
The only prompt test (O1) was withdrawn as confounded; round 0007 tests recipe
*ranking* at 200k, not whether prompted inputs land near their unprompted
twins.

## 3. What's solid

- **Round 0018 — first complete 30M map (candidate pending review).** 30M
  MiniLM, seed-42, h2048 (11,809,282 params), 2D, 500k updates, bf16, 72.6 min
  @ 115–116 upd/s (3.3649 GPU-h across all attempts). All floors passed:
  ffr@0.1% 0.4645 (≥0.40), density 0.7856 (≥0.55), purity k256 1.1152 / k1024
  0.9317 (≥0.50), corrected untrained-floor lift 1072× (the selector's original
  857.6× used a mislabeled bounding-box floor), recall@50 > recall@10.
  proj_ffr 0.4288 vs kNN-regressor 0.2960. Artifacts
  `gsv:/data/latent-basemap/runs/round-0018/`. The wide x-axis span is
  explained: **9,852 rows share one exact fp16 embedding** and collapse to one
  coordinate near (-923.67, 30.27) — a duplicate-family issue in the corpus,
  not numeric drift; a duplicate-representative-graph experiment is already
  designated as the next science unit (2026-07-19 topic log).
- **Numerics constraint (load-bearing).** fp16 AMP diverges at ~408k/500k at
  30M (low-distance gradient singularity; GradScaler → 0). bf16 trains full
  500k with 0 overflows; fp32 sits at the 45-upd/s abort floor. **bf16 required
  at ≥30M, likely worse at 50M/150M.**
- **Frozen recipe:** legacy_lp kernel (an intentional custom Lp graph-layout
  objective, NOT standard parametric UMAP — correct the naming in all claims)
  over std-curve at 8M G1; nomn over mn4; **weighted edge sampling is the
  lever (+0.067±0.002 ffr)**; 2D output (3D only +6.5% ffr at 8M).
- **Projection fidelity flat-to-rising with training N** — 0.426 (200k) →
  0.521 (8M). The strongest generalization-adjacent signal, but measured on
  held-out queries from the *same three pools*.
- **Density rises with N** (0.411→0.750, 200k→8M).
- **Infra:** 150M FAISS IVF_PQ index + `edges_150m_k15.npz` local; tiled
  exact-rerank panel_v2; three residency paths with fail-closed pipeline
  stamping; P0.9 weighted-into-legacy hole plugged.

## 4. Critical gaps (ranked)

1. **Zero OOD evidence, ever.** Every projection number scores held-out
   queries from the same fineweb/redpajama/pile pools the map trained on. The
   one registered OOD design is gated behind Gate C at 150M on the deferred
   jina substrate. No domain-shift battery exists. The universal-projector
   thesis is literature-unvalidated *and* program-unvalidated.
2. **The quality lever and the scale proof are on divergent tracks.** The
   +0.067-ffr weighted-sampling lever cannot run on the 30M/150M graphs (both
   uniform k15); 0018 ran `device_uniform`. A sharded GPU-kNN→fuzzy build at
   ≥40M does not exist locally (`compute_sigma_i_faiss` is single-GPU
   whole-X-in-RAM; SCALE_OPTIMIZATION_PLAN Step 5 unimplemented), and the 150M
   graph only exists because it was pulled from Modal, which is wound down.
   **The shippable large map is locked to the inferior uniform recipe with no
   local path to the weighted one.**
3. **The past-VRAM-wall residency path does not exist.** Zero int8 code in
   latent-basemap. 100M MiniLM fp16 = 76.8 GB; 150M = 115 GB; jina-768 caps at
   ~16–20M resident. The int8/host-gather throughput on which 150M viability
   hinges ("if <50 steps/s, defer 150M") has never been benchmarked. gsv has
   123 GB RAM (~106 available) but **swap is exhausted (7/7 GB)** — overshoot
   OOM-kills rather than swaps.
4. **Fixed 500k budget under-trains at scale.** Edges grow (8M k15 ≈ 120M →
   150M ≈ 2.25B) while the budget stays fixed: ~34 visits/edge at 8M vs ~1.8 at
   150M (~19× coverage collapse). Every ffr-flat/density-rises finding was
   measured at ≥6× coverage; the cross-N ladder was horizon-mismatched and is
   observational only. **At 150M the graph is barely traversed once; ffr≥0.4
   is at risk from under-training alone.**
5. **Lifecycle stability unproven at production scale/recipe.** 0018 is
   single-seed and unanchored; cross-seed layout instability *worsens* with N
   (anchor overlap 0.055→0.021, disparity 0.348→0.39, 200k→8M, vs ≥0.5
   target). The only validated stabilizer (distill+hold) was on the retired
   mn4 recipe and craters purity under the fuzzy recipe; nomn self-growth has
   zero valid evidence (O2 withdrawn: median drift ~27 local radii, old-only
   Jaccard@15 ≈ 0.002). The R10 versioning contract is proposed, not adopted;
   `procrustes_align` is unbenchmarked for cross-retrain recovery.
6. **[Capacity amendment, 2026-07-19; corrected same day] "Capacity is the
   lever" is unsupported at scale.** Widths actually tested: h1024 (law
   baseline), h2048 at 2M/4M/30M, h4096 never. The width gain is *decaying*
   (+20% recall at 2M → +12% at 4M) and there is **no capacity comparison at
   ≥8M** — the 30M h2048 maps have no h1024/h4096 siblings. h2048 was frozen
   off a 4M rule; the 100M sizing rests on a 2–4M extrapolation of a decaying
   signal. *Correction:* an earlier draft of this review claimed the
   `ResidualBottleneckMLP` was never run — false; the R0018/R0019 production
   configs bind `architecture: residual_bottleneck` (h2048×3, 11.8M params),
   so the residual net IS the production architecture and the open capacity
   question is width-at-scale only.
7. **Prompt convention untested at scale** (see §2c) — ~43-GPU-h re-embed
   committed on 200k-only evidence unless a scale check runs first.
8. **"MiniLM de-risks jina" is asserted, never measured.** No matched-N
   cross-substrate experiment confirms the recipe ordering transfers 384→768.
9. **Inference cost never measured.** Required panel column (plan L1576) but
   no ONNX export, CPU throughput, or size table exists anywhere — a hard
   product gap for a projector meant to run inside latent-scope (11.8M params
   ≈ 47 MB fp32; forward ≈ 3 matmuls — cheap, but unquantified, and width
   choice is a 2–4× inference-cost decision currently made blind).
10. **Panel is local-only.** Nothing checks continent-level arrangement; a map
    can permute/fold global structure and pass. Literature flags
    trustworthiness/continuity (0075) and Grassmann score (0172) as missing.
11. **jina graph recipe not adapted to anisotropic languages** (zh cone +0.34,
    hub skew 4.0) — frozen k/metric/weighting was set on near-isotropic English.

## 5. Proposed round queue

Already-registered P0 critical path (not proposals): independent review of
0018; build the int8 residency device path; multi-seed 30M (seeds 43/44) for
the first layout-disparity number at accepted scale.

### Run this week (cheap, no unbuilt dependencies)

- **Q1 — MiniLM Universality Panel v1** (~0.5–1 GPU-h; ~2h CPU prep). Project
  genuinely-OOD probe sets (BEIR scifact, trec-covid, dadabase — verify each
  was embedded with exactly all-MiniLM-L6-v2) through the 0018 forward pass;
  score ffr *within each probe set*; denominator = matched in-domain probe
  through the identical harness. Decision rule: retention R≥0.7 = standing
  pass; any probe R<0.5 is a named universality failure printed on every
  future map card. **Highest strategic value per GPU-hour in the program**;
  the harness is reused by all later OOD work.
- **Q2 — Global-structure + continuity diagnostics** (~0.5 GPU-h). Add
  continuity and Grassmann score (subsampled Laplacian eigenvectors; cuML env
  exists) to the panel as reported-but-non-gating columns.
- **Q3 — 150M host int8 gather+dequant I/O dress rehearsal** (~0.3 GPU-h +
  CPU). Real per-batch gather→pinned→H2D→dequant loop, 20k iters, including a
  deliberately-exceeds-RAM (~155 GB) config forced through NVMe with page
  cache dropped (the 57.6 GB config alone fits in page cache and would be
  misleadingly reassuring). Decision: RAM-resident ≥115 batches/s → 150M is
  GPU-bound; disk <50 → cap the ladder at 50M or gate on hardware.
- **Q4 — MRL-truncated-input jina projector** (~4–5 GPU-h). jina-2M testbed:
  graph built once from full 768d; net input {768, 384, 256} × 3 seeds + an
  int8-768 arm, so MRL-resident vs int8 is decided head-to-head. Could raise
  the jina resident ceiling from ~16M to ~40M+ rows.
- **C1 — Capacity-vs-N at 30M** (~4.3 GPU-h). Train h1024 (~36 min) and h4096
  (~146 min) siblings of 0018 (same pack/graph/budget/seed, bf16); reuse
  0018's high-D reference and untrained floor (content-addressed). Decision:
  h2048/h1024 gain ≤1.05 → freeze h1024 for 100M (2× cheaper train and
  inference); h4096 ≥1.10 on ffr or purity → evaluate h4096; else h2048
  stands, now evidenced at scale. **The missing measurement behind the whole
  "capacity is the lever" sizing.**
- **C4 — ONNX/inference characterization** (<0.1 GPU-h, mostly CPU). Export
  0018 to ONNX, verify coordinate parity, measure CPU throughput/latency/size;
  fill the required-but-empty panel column. Extend to C1's widths when they
  land; feeds the width decision.

### After the 8M fuzzy graph is built (CPU prep, then idle-GPU)

- **Q5 — Edge-coverage budget-scaling law at 8M** (~1.7 GPU-h). Budgets
  {250k, 500k, 1M} on an 8M fuzzy graph (must be built; `build_8m_sample.py`
  exists); x-axis = edge-visit coverage. If a coverage-linked knee appears,
  re-derive the 150M budget and wall-clock before committing. Escalation: only
  if the 8M ladder shows a knee, run the 30M version ({250k, 1M} vs 0018's
  500k, ~4.0 GPU-h) to size the 100M budget at decision-relevant scale.
- **Q6 — Coverage-conditioned uniform-vs-fuzzy delta at 8M** (~2.5 GPU-h).
  2×2 (fuzzy/uniform × full/throttled coverage), throttle derived from actual
  per-edge coverage arithmetic. If the weighted advantage grows as coverage
  thins, the unbuilt sharded fuzzy build is *blocking* for the shippable
  projector; if constant, a uniform 150M scale-proof is honest.
- **Q7 — Temporal crystallization probe** (~0 GPU as a rider). Milestone
  checkpoints on multi-seed-30M or Q5 runs; Procrustes disparity +
  r15-normalized drift vs training step. If layout crystallizes by ~150k,
  register a shorter stability-optimal stop and cut cost on expensive rungs.

### Gated on the int8 device path

- **Q8 — int8 residency A/B at 30M vs 0018** (~3.5 GPU-h). Same seed, graph,
  budget; X int8 resident with on-gather dequant. All KPIs within 3% and
  ≥0.8× throughput → int8 accepted for 50M/150M. **Do not run 50M and int8
  for the first time in the same rung** — it couples two untested unknowns.
- ~~C3 — Residual architecture at 30M~~ **WITHDRAWN 2026-07-19**: the
  production architecture already *is* `residual_bottleneck` (verified in the
  R0018/R0019 production configs); there is nothing left for this experiment
  to decide.

### Deferred (P2)

- **Q9 — Cross-substrate recipe-rank transfer at 2M** (jina-768 vs
  MiniLM-384, on *prompted* jina rows; after round 0007; ~7 GPU-h).
- **Q10 — Prompt-convention scale-stability rung at jina 2M** (~4–5 GPU-h;
  issue only if 0007's 200k transfer is weak/borderline).
- **Q11 — Anisotropy-aware graph for jina cmn** (+jpn probe; ~1.5 GPU-h;
  before the 25M multilingual atlas).
- **Q12 — Corpus mixture as an OOD lever** (web-only control vs +specialist
  domain; fold into Phase D's OOD probe; ~3–4 GPU-h; post Gate C).
- **Q13 — ε-local-radius bounded-drift acceptance gate** (CPU; calibrate ε to
  the seed floor; fold one clause into round-0008's decision rule).

Dropped by adversarial verification: a standalone Procrustes-versioning
experiment (redundant with the registered multi-seed stability axis + Q13).

## 6. Sequencing picture

**This week:** review 0018; run Q1/Q2/Q3/C4 (near-zero cost) and C1/Q4 as the
next queues; CPU-build the 8M fuzzy graph so Q5/Q6/Q7 can run; launch
multi-seed 30M (43/44), which Q7 rides on and gap #5 demands.

**Gates for the 100M+/150M run** (none currently registered): (1) Q5's
coverage/budget law — is ffr≥0.4 even reachable at the planned budget; (2)
Q3's host-gather throughput — is 150M GPU-bound or I/O-bound on this box;
(3) Q8's int8-vs-0018 quality A/B; plus (4) C1's capacity answer so the 100M
model is sized on ≥30M evidence rather than a 4M rule.

**Gates for publishing a *universal projector*:** (a) an OOD retention number
clearing the Q1 gate on real domain shift; (b) resolution of the
prompt-convention blocker — the ~43-GPU-h prompted jina re-embed + retrain;
(c) a valid growth/stability mechanism (corrected round-0008 self-growth
clearing a bounded-drift gate, Q13) plus an adopted versioning contract;
(d) the weighted-recipe question — port the sharded fuzzy build locally, or
publish honestly as a uniform scale-proof with the Q6-measured delta stated.
Until (a)–(d) close, Phase D output is honest scientific rehearsal, not the
shippable latent-scope projector.

## 7. Map inspection (companion plan)

`plan-map-inspection.md` (2026-07-19) covers making every trained map
browsable with provenance: a machine-readable map registry scanned from round
receipts (`/data/latent-basemap/maps.json`), a rebuilt provenance-bearing
gallery, `latent-renders large2d` raster pyramids for full-N inspection, and
roundwatch round-cards linking to published artifacts (links only — no new
launch-path authority). Its V1 "viewer-export queue node" also makes the G3
render-before-verdict rule (skipped for G1/O1/O2) free and default.

## Files of record

- Accepted map: `basemap-100m/result-0018-2026-07-18.md`;
  `gsv:/data/latent-basemap/runs/round-0018/`
- Capacity ledger: `plan-basemap-100m.md:1618-1642`; Track 1:
  `logs/process/2026-07-09_track1-scale100m.md`
- Model code: `latent-basemap/basemap/pumap/parametric_umap/models/mlp.py`
  (plain MLP + never-run `ResidualBottleneckMLP`)
- Scale plan: `latent-basemap/docs/SCALE_OPTIMIZATION_PLAN.md` (Step 5 sharded
  fuzzy build unimplemented)
- Protocol: `basemap-100m/README.md` (v2 slim)
