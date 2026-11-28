# Plan — the corpus-evolution benchmark, anchored map growth, and the md010 transition

**Owner direction 2026-08-31. Status: PROPOSED (queues after the flagship decision).**

The program has settled how to train a good map of a fixed corpus (champion
recipe, sealed constants, device-int8, projection gaps measured). This plan
addresses the product question: **a corpus that grows and drifts, and a map
that must stay stable while making room for what arrives.** It also defines
the transition from md000 (research kernel) to md010 (product kernel)
without losing the md000 evidence base.

---

## 1. The competitor and the claim

The obvious alternative to our parametric approach, for an evolving corpus:
rerun fast transductive UMAP (cuVS on GPU, minutes at 2–10M) on every
snapshot and procrustes-align each layout to the previous one. Secondary
baseline: `AlignedUMAP` (umap-learn's longitudinal alignment — transductive,
relation-constrained). **Lit task before claiming novelty:** sweep
`research/markdowns/` + a web pass for continual/streaming DR and parametric
continual learning; file summaries as `NNNN-*.md`.

Our claim to validate, stated falsifiably: *transductive reruns win each
snapshot's in-corpus quality by a few points (they are the ceiling family —
measured ~4–5% at 2M), but they shuffle unchanged points on every rerun;
the parametric head holds unchanged points bitwise-still between retrains
and places arrivals in seconds. For an atlas product whose users remember
places, stability at ~96% beats freshness at 100%.* If churn under
cuVS+procrustes turns out negligible, our approach loses its main
differentiator — that is a legitimate possible outcome.

## 2. Corpus-evolution benchmark (owner priority #3)

**Substrate timeline.** T0 = 10M MiniLM pool draw (seeded, provenance,
disjointness proofs — standing discipline). Tranches T1–T5 of 2M each:
T1, T2, T4, T5 in-distribution growth (same mix); **T3 = OOD register
injection** (reddit, holdout-disjoint from all probe truths). Every tranche
gets an exact truth graph for scoring at its snapshot.

**Arms.**
- **A (ours):** train head at T0 (champion recipe, seeded, checkpointed).
  Each tranche: transform-in (seconds). Retrain triggered by the drift rule
  (§4 novelty aggregate + per-segment probe floor); on retrain,
  procrustes-align the new head's output frame to the old (ls-umap-align).
- **B (cuVS+procrustes):** cuVS UMAP full rerun at every tranche,
  procrustes-aligned to the previous snapshot (cuml-env exists).
- **C (AlignedUMAP):** where it scales; if it cannot reach 10M+, run the
  whole benchmark at a reduced scale for the three-way comparison and note
  the scale limit as a finding.
- Bounds: frozen-transform-only (no retrains, floor) and
  retrain-every-tranche (ceiling for A's quality, worst case for A's churn).

**Metrics per snapshot** (all machinery exists):
1. **Placement latency** — wall clock from tranche arrival to on-map.
2. **Map churn** — mean/p95 displacement of UNCHANGED points vs previous
   snapshot after procrustes, normalized by map radius (the spread/procrustes
   instruments). A's churn is zero between retrains by construction; the
   honest comparison is cumulative churn over the timeline.
3. **Quality** — FFR@0.1% on the snapshot's own exact truth (v2 metric);
   member/unseen split so arrival-reception is read separately.
4. **OOD reception** — reddit probe FFR before/after T3 and after the
   subsequent retrain (does the injected register get real territory?).
5. **Cumulative GPU cost.**

**Preregistered readout:** the (churn, quality, latency, cost) trajectory
table + a one-line verdict per arm. No single-scalar winner metric — the
deliverable is the trade surface, since the product argument rests on churn
being visibly catastrophic for B, not on winning quality.

## 3. Anchored fine-tune — making room without restructuring (owner priority #4)

**Mechanism.** At a drift trigger, do NOT retrain from scratch. Warm-start
from the current head and fine-tune on (old substrate sample + new-register
sample) with an added **anchor loss**: λ · ||f_new(x_i) − f_old(x_i)||² over
a reserved reference set of old points. The graph edges of the new register
pull territory open; the anchors hold the old world in place. Geometric
slack exists: trained maps occupy 10–25% of bins (md010 maps ~2× md000 —
see §5, this is where the kernel choice becomes functional).

**The experiment: the λ-frontier.** T0-head trained WITHOUT reddit; inject
reddit; then:
- frozen transform (λ=∞ limit): reddit FFR ≈ 0.18-class, churn 0 — floor.
- full retrain (λ=0 limit): reddit FFR at trained level, churn = whatever
  it is — ceiling.
- anchored fine-tunes at λ ∈ {0.1, 0.3, 1, 3, 10} (short horizon H≈50–100K,
  seeded): measure (reddit reception, old-point churn, old-register FFR
  regression) per λ.

**Deliverable: the churn-vs-reception Pareto frontier.** The product-grade
result would be e.g. "λ=1 buys 80% of full-retrain reddit reception for 5%
of its churn." Preregister the acceptance shape before results: an anchored
point DOMINATES if it reaches ≥70% of the retrain's OOD gain at ≤10% of its
churn with no old register dropping >0.005. Also subsumes the never-run
Phase-D warm-start canary (warm-start IS the λ→0, no-new-data cell).

Fine-tune must run seeded/checkpointed with init/trained hashes; anchor
reference set drawn with provenance + disjointness from probe truths.

## 4. Retrain cadence (the trigger, not a timer)

Per arrival batch: (a) dataset-level novelty aggregate through the trained
head's input-space score (validated: aggregates calibrate, per-point does
not); (b) per-segment probe-floor check on frozen truths. Trigger when the
novelty aggregate crosses a band calibrated at T0+noise, or any probe floor
drops below its sealed band. The benchmark (§2) exercises the trigger live:
T1/T2 should NOT trigger (in-distribution), T3 SHOULD (the injection) —
that is itself a preregistered correctness check of the drift rule.

## 5. The md010 transition — switching kernels without losing the evidence base

Everything sealed so far is md000 (a=1.9328/b=0.7905). The owner intends
md010 (a=1.577/b=0.8951) as the product kernel: better-spread maps (jina
upstream occupancy 31.5% vs 25.1%; trained-map whitespace ≈2× md000), the
preferred look, and — per §3 — spread is now a functional property
(insertion room), not just aesthetics.

**Rule: md000 remains the research/mechanism kernel; md010 becomes the
product kernel. Mechanism conclusions transfer; calibration numbers get a
measured bridge, not an assumption.**

What we already have for the bridge (all single-seed, pre-seeding-fix —
directionally): jina md010 upstream 0.6465 vs md000 0.6779 (−0.031 at
reference); champion-md010-x8 0.6802 vs md000-x8 0.6871 (−0.0069 ≈ 1%).

**Bridge-calibration set (seeded, ~1 day GPU, before md010 becomes default
anywhere):**
1. md010 seeded twins of the champion at 2M on MiniLM + jina (vs the sealed
   md000 numbers) → the per-space md010 quality offset, exact.
2. Register-probe maximin through the md010 twins (frozen truths) → does
   md010 change OOD reception or only in-corpus packing?
3. One projection pair (2M md010 head → 6.25M) → the md010 transform gap.
4. Health row (fog/collapse/occupancy) → quantify the whitespace claim.

**What transfers WITHOUT re-measurement** (mechanism findings, kernel-
independent by design): rankneg=25%-of-N, dose ×4, negative-ratio necessity,
horizon linearity, seeding/determinism, device-int8 parity + throughput,
draw universality, displacement/small-register-preservation, checkpointing.
**What is md000-specific until bridged:** absolute FFR levels, ceiling
percentages, width/neck deltas (the script-coverage effect should be
re-checked once on md010 — it is a capacity result and may interact with
kernel), projection-gap magnitudes.

**Kernel-as-factor in the benchmark:** run §2 arm A and §3's frontier at
BOTH kernels at T0 (one extra T0 head each). Preregistered hypothesis:
md010's ~2× whitespace improves anchored insertion (better λ-frontier) at
~1% in-corpus cost — which would convert the kernel choice from taste to a
measured product advantage. If md010's frontier is NOT better, the extra
whitespace is cosmetic and the kernel choice returns to aesthetics (also a
fine outcome; then choose by look).

## 6. Costs and sequencing

| item | GPU est. |
|---|---|
| bridge-calibration set (§5) | ~1 day |
| evolution benchmark (§2, T0 10M head + 5 tranches + B/C arms + bounds) | ~2 days |
| λ-frontier (§3, 5 fine-tunes + bounds, short-horizon) | ~0.5 day |
| kernel-as-factor duplication (T0 heads + frontier at md010) | ~+1 day |

Sequencing (owner 2026-08-31): **benchmark + frontier FIRST, on md000 only**
— corpus-growth feasibility is the top learning priority. The flagship is
PARKED (spec still set by the arch verdict, launch deferred); the md010
bridge set and kernel-as-factor duplication are DEFERRED until after the
benchmark answers the growth question. Scale set by a cuVS feasibility
check (arm B must run at the final corpus size; ratios fixed, absolute N
flexible). All seeded, checkpointed, proofs-before-trains, preregistered
gates per standing discipline. LanceDB-facing packaging (the study protocol
for external corpora) consumes §2–§4's outputs as its evidence base.
