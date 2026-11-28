# 2026-07-11 — Phase A: recipe/capacity freeze + eval-panel-v2 audits

**Machine:** GSV. Plan: `guides/plan-basemap-100m.md` Phase A + §1.4.
**Assets:** `gsv:/data/latent-basemap/track1/` (audit_*.py + audit_*.json;
phaseA_chain.sh; configs `jina_en_{2m,8m}_track1_a{2,3}_*`).

Executing the month program's first phase. A1 (capacity default) resolved in
the Track 1 log: h2048, gain 1.118 at 4M.

## §1.4 metric audits (de-risk the panel BEFORE scale work)

The owner's explicit concern is false positives / poor metrics. These audits
test whether the Track 1 conclusions survive changes to the measurement
itself. Run co-resident with A2/A3 training via memory-bounded streaming kNN
(reuses e4's tiled corpus scan — also the seed of the B4 chunked scorer).

### A-ffr fraction sweep — PASS (4/4 fractions flat)

ffr(8M nomn)/ffr(200k) across fraction choices, canonical is 0.1%:

| fraction | 200k | 2M | 8M nomn | 8M/200k ratio |
| --- | --- | --- | --- | --- |
| 0.01% | 0.184 | 0.143 | 0.170 | 0.920 FLAT |
| 0.05% | 0.455 | 0.389 | 0.443 | 0.973 FLAT |
| **0.1% (canonical)** | 0.564 | 0.515 | 0.570 | 1.009 FLAT |
| 0.5% | 0.732 | 0.729 | 0.759 | 1.038 FLAT |

- **The "ffr flat across N" conclusion is NOT fraction-fragile** — flat at
  every fraction from 0.01% to 0.5% (all ratios in [0.8,1.25]). At the
  tightest fraction the 8M point even *exceeds* 2M (nomn recipe genuinely
  strong at 8M). Track 1's headline survives. Panel keeps ffr@0.1%.

### A-purity granularity + A-centroid-seed — PASS (with a panel refinement)

Purity ratio (map/high-D region-label agreement at 0.1%) across k_clust:

| k_clust | 200k | 2M | 8M nomn | shape |
| --- | --- | --- | --- | --- |
| 256 (region-level) | 0.990 | 0.884 | 1.024 | erode→recover (net +0.03) |
| 1024 (canonical) | 0.940 | 0.737 | 0.770 | erode→recover |
| 4096 (fine) | 0.757 | 0.547 | 0.588 | erode→recover |

- **The erode-then-recover SHAPE (dip 200k→2M, flatten/recover 2M→8M) is
  robust across all 3 granularities** — this is the Track 1 claim, and it
  passes the §1.4 "≥2 k" criterion (3/3). (My audit script's automated
  verdict said REVIEW because I coded a crude net-endpoint sign test; the
  plan's actual criterion is trend *shape*, which passes. Numbers are
  correct; the auto-label was wrong — noted, not silently overridden.)
- **Genuine finding the audit surfaced:** absolute erosion magnitude is
  granularity-dependent. At region-level (k=256) purity fully recovers by
  8M (net +0.03 — no degradation at the granularity that matters for atlas
  continents); fine granularity erodes ~0.17 but still recovers 2M→8M.
- **A-centroid-seed: PASS** — refit k=1024 seed 1, 2M purity ratio 0.7352
  vs seed-0 0.7366, delta **0.0014** (« 0.03). Purity is NOT centroid noise.
- **Panel refinement (sanctioned §1.1 edit):** report purity at **both
  k=256 (region-level, atlas-relevant) and k=1024 (fine, conservative)** —
  never a single number, since erosion magnitude is scale-of-region
  dependent.

### A-proj-floor — established

- Untrained residual_bottleneck (random init, frozen arch) projecting the
  10k held-out queries scores **ffr 0.00092** (≈ the 0.001 random floor).
  Trained 2M proj ffr 0.502 → **the projection signal is 545× the floor.**
  All projection numbers now reported as lift over 0.00092.

### A-guard-calibration — PASS (catches the real historical false positive)

| coords | recall@10 | recall@50 | density | verdict |
| --- | --- | --- | --- | --- |
| healthy 200k mn4 | 0.105 | 0.199 | 0.411 | PASS (r50>r10, density ok) |
| synthetic collapse (95% squashed) | 0.001 | 0.002 | 0.019 | FLAGGED (density craters) |
| **real 07-06 prob_nomn (naive port)** | **0.159** | **0.086** | 0.253 | **FLAGGED (r50<r10)** |

- **★ The frozen G2 guard catches the exact historical false positive:**
  prob_nomn's recall@10 (0.159) is *higher than the healthy run's* (0.105) —
  the "fake breakthrough" signature — but recall@50 < recall@10 exposes it
  as a micro-collapse. This is the 2026-07-06 "2.4× breakthrough that was a
  collapse artifact", now reproducibly flagged by the panel. Healthy control
  is not tripped. The guards work.

### Panel v2 FROZEN

All five §1.4 audits pass. Eval panel v2 (ffr@0.1% + purity@{256,1024} +
exact density + projection-over-floor + guards G1–G7) is the frozen standard
for the 100M program. Audit code + JSON: `gsv:/data/latent-basemap/track1/
audit_*.{py,json}`.

## A2 capacity frontier — WIDTH is the lever, depth regresses

Three points at 2M, 1× budget (exact-clone configs, single seed each — per G6
this gates the capacity default, not a headline conclusion):

| arch | recall@10 | density | vs 1024×3 |
| --- | --- | --- | --- |
| 1024×3 (law baseline) | 0.01058 | 0.570 | — |
| **2048×3 (width, E2)** | **0.01273** | 0.573 | **+20%** |
| 2048×4 (width+depth, A2) | 0.01165 | 0.537 | +10% (−8.5% vs 2048×3) |

- **Width is the capacity lever; adding a 4th layer on top of the 2048 width
  regresses** (0.01165 < 0.01273) and costs density (0.537 vs 0.573). The
  Δ(2048×3 vs 2048×4) = 0.00108 is ~1.5× the historical seed stdev, so depth
  is *at best neutral, plausibly slightly harmful* — either way it is not a
  lever. **Capacity default FROZEN at h2048 = 2048×3** for the 100M program;
  A1 gain (1.118, sub-1.15) + this depth-null jointly retire the h4096 probe
  (diminishing returns confirmed from two directions).
- Guards: G2 pass (r50 0.0353 > r10 0.0117), G5 (same 2M substrate/budget/
  seed as E2/law), G6 single-seed → gates the default, not a conclusion.

## A3 recipe-freeze seeds (8M nomn/mn4 × s43/s44) — running

A3 nomn s43 launched 14:40:48Z (30.8 GB VRAM, 8M X-resident). mn4 s43,
nomn s44, mn4 s44 queued in the chain; each scored at its boundary.

**Recall/density preview (2 seeds each; ffr+purity from score_a3_gate.py at
chain end):**

| recipe | seed | recall@10 | density |
| --- | --- | --- | --- |
| nomn | 42 | 0.0041 | 0.595 |
| nomn | 43 | 0.00524 | 0.606 |
| mn4 | 42 | 0.0044 | 0.750 |
| mn4 | 43 | 0.00444 | 0.752 |

- The local↔global dial is **stable across seeds**: nomn = higher recall,
  density ~0.60; mn4 = lower recall, density ~0.75. Seed-mean density
  advantage for mn4 = **0.150** — right at the rule's >0.15 flip threshold.
- **But the rule requires BOTH** density adv >0.15 AND nomn's purity lead
  <0.05. Track 1 had nomn leading purity 0.77 vs 0.62 (+0.15) and ffr 0.57
  vs 0.51 (+0.06) at 8M — the top-two priority KPIs favor nomn by margins
  far above the 0.05 tolerance. **Provisional gate call: freeze nomn**
  (mn4 kept as the high-density dial). Confirm with the full-panel seed-means
  from score_a3_gate.py before the Gate A writeup.
- Density seed-stdev is tiny (nomn 0.006, mn4 0.001); recall@10 seed-spread
  is wider in relative terms (~15–28%) but small absolute (≤0.0011 ≈ 1
  historical stdev), consistent with 8M per-batch-sampling noise.

### A3 GATE RESOLVED — recipe FROZEN = nomn (full panel, 3 seeds each)

`score_a3_gate.py` scored the frozen panel v2 on all six 8M runs:

| KPI (priority order) | nomn (3 seeds) | mn4 (3 seeds) | winner |
| --- | --- | --- | --- |
| **purity k256** (primary regional) | **0.994** | 0.812 | nomn +0.18 |
| **purity k1024** | **0.755** | 0.621 | nomn +0.13 |
| **ffr** (primary local) | **0.0052** | 0.0043 | nomn +21% |
| density (lowest priority) | 0.601 | **0.752** | mn4 +0.15 |

- **Pre-registered rule:** freeze nomn UNLESS (mn4 density adv >0.15 AND nomn
  purity lead <0.05). Density adv = **+0.151** (barely over), but nomn purity
  lead = **+0.134** (» 0.05) → flip condition NOT met → **FROZEN: nomn.**
- nomn wins both top-priority KPIs decisively; mn4 wins only the
  lowest-priority density, and only by a hair past threshold. nomn's
  **region-level purity ≈ 1.0** — the 8M map preserves region membership as
  well as the 768-D space does. Seed variance tiny (nomn ffr 0.0051–0.0052,
  purity_k256 0.98–1.02).
- **mn4 retained as the high-density dial** (density 0.75 vs 0.60) for any
  future global-structure-first variant. The ls-basemap frame-legibility
  lean toward mn4 is advisory-only and tied to density (already priced in);
  the projection-product frame question is handled separately in latent-scope
  (frame normalization), not by overriding the panel.
- Result: `gsv:/data/latent-basemap/track1/a3_gate.json`.

## A4 — 8M 3D on the frozen (nomn) recipe

**A4 RESOLVED — do NOT adopt 3D.** 8M nomn 3D, TRUE 3D coords scored via
ParametricUMAP.load+transform (G7):

| metric | 2D | 3D | ratio |
| --- | --- | --- | --- |
| ffr@0.1% (panel KPI) | 0.570 | 0.607 | **1.065** |
| (recall@10, retired) | 0.0051 | ~0.008 (2M was 2.9×) | — |

- 3D lifts ffr only **+6.5%**, far below the 1.3× adoption threshold →
  **2D stays the product output.** The 3D benefit is concentrated in exact
  top-10 ordering (recall@10, where 2M showed 2.9×) — i.e. *fine* resolution,
  which the atlas doesn't operate at. At the coarse resolution that the panel
  measures, 2D already suffices.
- **★ This vindicates retiring recall@10:** had we kept it as the KPI we'd
  have adopted 3D and added 3D→2D display complexity to Phases C/D for a
  benefit that doesn't exist at the atlas's working resolution. 2D is the
  product output; the 3D lever is dropped from the program.
- Result: `gsv:/data/latent-basemap/track1/a4_3d.json` (Z3 cached at a4_z3.npy).

## A5 — cross-seed stability of the frozen recipe at 8M

Computed on the three existing nomn s42/s43/s44 maps (no new train):

| pair | Procrustes disparity | anchor 10-NN overlap |
| --- | --- | --- |
| 42 v 43 | 0.413 | 0.022 |
| 42 v 44 | 0.409 | 0.022 |
| 43 v 44 | 0.347 | 0.019 |
| **mean** | **0.390** | **0.021** |

- **Unanchored frozen-recipe stability is POOR at 8M** (2.1% anchor overlap,
  0.39 disparity) — seed-dependent layouts, exactly as the isotropy passport
  predicted (and lower than the 0.055 seen at 200k, consistent with harder
  alignment at scale). **This is B_stab.** Plan success #3 wants anchored
  overlap ≥ 0.5 — a ~24× lift required from anchoring.
- Result: `gsv:/data/latent-basemap/track1/a5_stability.json`. Metric uses
  CPU exact-L2 kNN for neighbour identity (GPU busy with A4); G1 (radii-only)
  not implicated.

### A5 distill+hold quality-cost test — chained after A4

The isotropy result makes anchoring mandatory for the product; before relying
on distill+hold in Phase D, quantify its quality cost under the frozen (nomn)
recipe (the earlier distill+hold cliff predates the fuzzy/nomn recipe). Chain
(`a5_chain.sh`, waits on A4): **2M nomn control** then **2M nomn distill+hold**
(teacher = cuml_rand_ne2000 2M layout, w=10, 5% rows).

**A5 distill+hold RESOLVED — teacher-hold not viable with the cuML teacher;
self-anchoring (nomn) is the Phase D path.** Corrected panel (`a5_panel.json`;
first pass had an ffr bug — used top-10 not top-kf):

| map | ffr | purity k256 | purity k1024 | density |
| --- | --- | --- | --- | --- |
| control (2M nomn) | 0.592 | 1.042 | 0.908 | 0.421 |
| distill+hold (w=10) | 0.557 (94%) | 0.659 | 0.570 | 0.613 |
| **cuML teacher itself** | 0.690 | **0.653** | **0.586** | 0.136 |

- **Hold does NOT inherently cost local fidelity** — ffr holds at 94% of
  control (well above the 90% rule). The mechanism works.
- **But purity craters to 63% — and the held map's purity (0.66/0.57)
  almost exactly matches the TEACHER's own purity (0.65/0.59).** The held
  map faithfully inherited the teacher's regional structure, which is worse
  than the unanchored nomn map's (1.04/0.91). **The cuML teacher is a poor
  anchor, not the hold mechanism.**
- Per plan §A5 rule (panel KPIs <90% → teacher-hold dead under fuzzy, use
  self-growth): **teacher-distill+hold REJECTED.** But the mechanistic
  reason upgrades the fallback into a *design*: **Phase D anchors v2 to a
  v1 nomn map** (nomn purity 1.04/0.91 → a high-quality anchor), not an
  external cuML teacher. D3 self-growth was already the plan; A5 shows the
  self-teacher must be nomn and why.
- Cross-seed stability under hold is definitional (regress to one anchor);
  the open Phase-D question is whether nomn-anchored growth preserves purity
  (predicted yes, since the held map tracks its teacher's purity).
- Quick Phase-D preliminary: re-run hold with a nomn map as teacher; expect
  purity ≈ control. (Not run now — Gate A conclusion is clear.)

## GATE A — COMPLETE (owner checkpoint)

All six deliverables resolved:

| deliverable | result |
| --- | --- |
| panel v2 | FROZEN — 5/5 audits pass, guards catch real 07-06 collapse |
| capacity | **h2048 (2048×3)** — width +20%, depth regresses, no h4096 |
| recipe | **nomn** — wins purity (0.99/0.76) + ffr (0.0052) decisively |
| 3D output | **NO — 2D is the product** (3D +6.5% ffr, below 1.3×) |
| stability baseline | **B_stab overlap 0.021** (unanchored poor at 8M) |
| anchoring mechanism | teacher-hold rejected (cuML poor anchor); **Phase D = nomn self-growth** |

Ready for Phase B (16M engineering rung) on owner approval. All results +
code: `gsv:/data/latent-basemap/track1/{a1..a5,audit_*}.json`.

### A3 recipe-freeze — NEW tiebreaker input from the parallel ls-basemap work

A concurrent session (topic-log 2026-07-11 `ls-basemap`) found that **nomn's
canonical coordinate frame is outlier-dominated** (p0.1/99.9 extent x±200 vs
mn4's x±8), so datasets projected into the shared frame get squeezed to the
edge — it recommends **mn4 as the atlas for the latent-scope projection
product**. My plan §A3 rule ranks purity ≥ ffr > density on the eval panel
(where nomn led at 8M: ffr 0.57 vs 0.51, purity-ratio 0.77 vs 0.62), and does
NOT capture frame usability. **Do not override the pre-registered rule
mid-flight**, but at the Gate A recipe freeze, weigh the frame-outlier finding
explicitly: if A3 seed-means keep nomn ahead on the panel but the margin is
modest, the frame-usability advantage plausibly tips the product recipe to
mn4 — OR motivates an outlier-robust frame normalization for nomn (clip to
p1/99 before export) that would neutralize the objection. Flag both options
to the owner at the gate; this is a genuine panel-vs-product tension the
pre-registered rule didn't anticipate.

**CORRECTION (same day, ls-basemap session, after direct measurement):** the
"outlier-dominated" diagnosis was wrong. On the 200k reference sample, nomn's
p1/99 extent ≈ its p0.1/99.9 extent (x[-123,152] vs [-226,156]; y almost
unchanged), MAD is 35–75, and nomn's central-90%-mass fills MORE of its p1/99
frame (0.77) than mn4 fills of its own (0.61). The corpus genuinely disperses
across nomn's frame — there is no thin outlier tail, so the p1/99-clip remedy
is moot. What survives is a *local-legibility* observation: a narrow topical
dataset (datavis, 765 rows) gets a 50%×50% footprint in mn4's frame but a
45%×15% corner band in nomn's — i.e. mn4 gives narrow datasets more local
room, which is plausibly the same thing the density KPI already prices in
(mn4 0.75 vs nomn 0.60 at 8M). Recommendation for the gate: keep the
pre-registered A3 rule unchanged (density is already in it, and at 8M
single-seed the flip condition — density Δ>0.15 AND purity deficit <0.05 —
is not met: Δdensity=0.15 borderline, purity deficit 0.15); as *advisory*
evidence only, add a cheap product-acceptance render at the gate — project
2–3 topical latent-scope datasets through each recipe's seed runs and compare
footprints — rather than inventing a new frame metric mid-program (panel-v2
discipline: advisory-only unless audited in via §1.4).
