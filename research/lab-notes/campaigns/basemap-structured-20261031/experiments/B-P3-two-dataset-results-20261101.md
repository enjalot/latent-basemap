# P3: does a finite learned field improve a persistent global 3D map?

**Scientific comparison independently reviewed; application closeout in progress. Updated 2026-11-01 23:03 EST.**

The static decoder S outperforms the learned six-step field L on both OpenAlex and MONET at the registered exposure. Internal energy descent, nonzero hidden-state coupling and adequate graph exposure did not translate into better source-neighbor recovery. The owner speedup made this comparison affordable; computational feasibility and map utility have different answers.

[Independent review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p3-two-dataset-completion-review-v1.md) and [reporting correction](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p3-two-dataset-completion-review-v1-reporting-correction-v1.md) cover the original four fits, eight development profiles and 24 calibration profiles. The remaining application measurements are explicitly tracked below. This is a result about this finite field, objective and training horizon; recurrent or iterative placement as a family remains open.

## What did we test?

Both arms map one canonical 768D embedding to a fixed 3D coordinate. L applies six learned field steps against frozen source prototypes; S uses a nonlinear static decoder with the same source information and objective. Both also train an internal 32D representation. The field and static head have 3,583,658 and 3,605,255 trainables respectively, so S has about 0.60% more. The trunks begin with shared tensors but are then trained separately. This contrast tests the complete field package, not a pure intervention on iteration alone.

Each dataset used its original 1M fitting support and graph. Both arms reached all 163,840 registered successful updates with zero skips, retaining 81,920 checkpoints. This is a finite prefix of the fixed 650,874-update schedule, not a convergence claim. Placement uses a fixed release; source-corpus search, per-batch fitting and mutable arrival state are absent.

The primary population is 4,096 exposed development queries against 1M references per dataset. Source truth retains the original FP32 cosine cutoffs, all tied IDs and fractional mass. Calibration diagnostics use a separate fixed 128-query panel and transform the full reference population alongside the queries. No protected confirmation or sealed reserve was opened.

## What changed, and how certain are we?

All four adjusted half/final B15 intervals favor S. At the final endpoint the L−S difference is −0.078125 percentage points on each dataset. The registered +0.5-point useful-benefit margin is excluded at this scope. The final positive-quality criterion is false, and the displayed harm conclusion is supported conditional on these fitted models and query families.

| Dataset | Updates per arm | L B15 (%) | S B15 (%) | L − S (percentage points) | Adjusted 98.75% interval (points) |
| --- | ---: | ---: | ---: | ---: | --- |
| OpenAlex | 81,920 | 0.10254 | 0.17578 | -0.07324 | [-0.12452, -0.02279] |
| OpenAlex | 163,840 | 0.11068 | 0.18880 | -0.07813 | [-0.13592, -0.02279] |
| MONET | 81,920 | 0.11556 | 0.22298 | -0.10742 | [-0.16847, -0.05046] |
| MONET | 163,840 | 0.13184 | 0.20996 | -0.07812 | [-0.13997, -0.01871] |

The intervals use the original 2,000 whole-query-family resamples and fixed four-contrast allocation. They condition on the fitted seed, support, source arithmetic and exposed development populations; they do not provide seed, support-draw or protected-confirmation robustness.

![Final displayed quality on both sources](../figures/p3-final-quality-20261101.png)

All values below are recovered source-neighbor mass in percent. The figure uses logarithmic axes and descriptive 95% family intervals; those are separate from the adjusted primary decisions above. [SVG](../figures/p3-final-quality-20261101.svg) · [plotted values](../figures/p3-final-quality-20261101.json).

| Dataset / final arm | B15 | B100 | B250 | B1000 | B2000 | B10000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex L | 0.1107 | 0.6934 | 1.5560 | 5.2865 | 9.4857 | 32.7181 |
| OpenAlex S | 0.1888 | 1.0824 | 2.4300 | 8.2259 | 14.1423 | 42.0361 |
| MONET L | 0.1318 | 0.7715 | 1.8620 | 6.2354 | 11.0612 | 35.2783 |
| MONET S | 0.2100 | 1.2826 | 3.1006 | 10.1465 | 17.4821 | 49.2432 |

Eligibility coverage is 1 for both arms on these populations. The gap is therefore in ranking within the eligible population, not exclusion by a window. Both final comparisons cross the registered point harm limits at B250/B2000, zero-B15 and reachable inverse90 p95. The latter increases by 24.8457% on OpenAlex and 50.4231% on MONET. The p95 severity and unreachable90 point flags are false; a false flag is not evidence of no harm.

| Dataset / final arm | Zero recovery at B15 (%) | Reachable inverse90 p95 (candidates) | Source-distance excess p95 | Near/far diagnostic D |
| --- | ---: | ---: | ---: | ---: |
| OpenAlex L | 98.462 | 207,074 | 0.45891 | 0.70468 |
| OpenAlex S | 97.339 | 165,864 | 0.44356 | 0.71654 |
| MONET L | 98.193 | 214,914 | 0.94150 | 0.70271 |
| MONET S | 96.948 | 142,873 | 0.92615 | 0.69782 |

Full population/conditional inverse tails, unreachable fractions, six-budget zero recovery, severity intervals and source/support-density cohorts remain in the [OpenAlex uncertainty artifact](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/openalex/paired-uncertainty-v1/result.json) and [MONET artifact](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/monet/paired-uncertainty-v1/result.json). Cohorts require at least 30 query families; unavailable language labels and unsupported groups remain explicit. This experiment does not vary reference density; the campaign’s mandatory density study is a separate comparison.

## What did we learn about the mechanism?

Both original exposure floors pass at both checkpoints. All positive-incident training rows are reached; final exposed graph weight is 99.9982913% on OpenAlex and 99.9976547% on MONET. Poor overall exposure is not the observed explanation for this comparison, although it does not establish convergence or corpus representativeness.

The field is active. On each 128-query calibration panel, all 768 ordinary within-level energy changes are negative. Maximum sampled fixed-input state-Jacobian norms are 0.72648 and 0.69940, and every sampled 3×32 hidden-to-display block has rank 3. Different field levels use different objectives. These finite observations establish neither global convergence nor contraction of the input-to-output map, and they do not guarantee source-neighbor fidelity.

The quality deficit is already present in the internal 32D calibration metric: final B15 L/S is 2.5521%/6.7188% for OpenAlex and 5.3125%/12.2917% for MONET. Thus the final 3D readout alone does not account for the observed gap. Jointly trained trunks and the field differ, so this does not identify a causal decoder defect. Calibration display B15 ties do not contradict the separate development-panel gaps.

The registered hidden clamp and 64-step continuation do not recover S’s broad-budget advantage or meet the 10% surrogate-improvement diagnostic. They are fixed-model interventions, not retrained necessity controls or selectable new release endpoints. All 81 declared exact-collision populations per dataset contain zero duplicate output groups; that says nothing universal about injectivity or near collisions.

## Computational and application utility

The [owner’s implementation contribution](../owner-p3-speedup-20261101.md) replaced repeated frozen-distance computation and many small reductions with a distance cache, algebraic field evaluation and full batches. The qualified successor uses an FP64 field core with FP32 parameters/boundaries. Production achieved roughly 50× the earlier reference speed; the separate 87× sandbox figure used FP32 throughout. All four full fits occupied 4.452188 GPU-stage hours. The old 252.88-hour eager forecast is superseded. Qualification, failed attempts and analysis are additional counted work.

The original five-repeat warm measurements for batches of 1/32/256/1024 rows are about 9.28–9.80 ms for L and 8.17–8.64 ms for S across the two datasets. They include canonical-input host copy, transfer, fixed 4,096-row padding, complete placement and synchronized host output. They are observations on this implementation and machine, not a deployment latency distribution. S’s stronger tested geometry comes with lower observed warm placement cost.

Two review objections are being closed from saved artifacts:

- **P3-FINAL-01:** measure parent process launch through the first checked output, including interpreter/module startup. Four saved half/final L/S products per dataset are queued; the old child-entry timer remains labeled narrowly.
- **P3-FINAL-02:** full 1M application indexes, six-budget search/payload round trips, and file/information unions. The full consumers are admitted after measured 64-query prefixes on all eight displayed products. Their cost forecast is 106.02 CPU-seconds for OpenAlex and 103.57 for MONET; each has 180 work seconds plus closure reserved. Canonical 768 remains the placement boundary.

The known fitting-information union is 1M rows for OpenAlex and 7M for MONET, including the latter’s audited disjoint 6M PCA fit. Prototypes and temperature calibration are subsets of the 1M support. Reused canonical caches do not transfer R4’s learned 4M basemap into P3. Encoder pretraining overlap and historical PCA production cost remain unknown. Application consumers verify these bindings and count actual compact 3D coordinates, IDs/families, model/source state and serialized indexes.

At the application admission snapshot the conservative complete-card forecast is 19,152.56 GPU-seconds and 21,564.92 CPU-seconds, including remaining jobs, reserves and a separate 1,500-second external owner-benchmark hold, under 26,100/43,200. These forecasts are not measured charges. The owner sandbox hold remains unmeasured and disclosed separately. [Application admission](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/p3-full-index-application-admission-v1.json) · [live accounting](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/status.json).

## What remains unanswered, and what would distinguish explanations?

A useful next experiment would freeze the same useful trunk/features for L and S, then compare their heads on both datasets at matched registered exposure. Persistence of the gap would implicate the tested field/head package; a much smaller gap would point toward joint training interactions. It needs its own hypothesis, measured full cost and registration before execution. Longer training alone would not isolate these causes.

The current evidence does not isolate landmark coverage, the multiscale schedule, head expressiveness and optimization dynamics. It does not establish a universal limitation of global 3D maps. Compilation of this weaker L teacher is not justified by a demonstrated quality advantage. Promotion is unassessed. The current scientific finding is a supported negative for the tested benefit margin, with application closeout still required.

## Artifact paths

All paths below refer to GSV. Source preparation, checkpoints, 16 profiles per dataset, mechanism/exposure diagnostics and application receipts are linked through:

- [OpenAlex complete fits](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/algebraic/openalex/full-pair-v1/result.json), [MONET complete fits](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/algebraic/monet/full-pair-v1/result.json).
- [OpenAlex full ranks](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/openalex/full-ranks-v1/result.json), [MONET full ranks](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/monet/full-ranks-v1/result.json).
- [Original 32-profile roster](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/p3-complete-consumer-roster-v1.json), [independent numerical qualification](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p3-stable-qualification-scientific-review-v1.json).
- [Execution history and failures](B-P3-owner-run-20261101.md), [owner process amendment](../owner-steer-20261101.md).
