# Sharper maps and more reliable updates: the next experiments

**2026-09-11 · Literature and evidence review · Proposals, not a GPU allocation**

> **Owner approved execution, 2026-09-11:** Score the existing checkpoints/blends, then execute all three first-tranche pilots over the next 12 hours. The live window is 02:23:26–14:23:26 UTC, with the proposed 8 GPU-hour total and 2h/3h/3h card caps. See the [execution record](../logs/process/2026-09-11_sharpening-execution.md). The conditional follow-ups below remain outside this allocation. Statements below that no training was launched describe the earlier review, not the new authorization.

My highest-upside new experiment is **preserving the local derivatives of the old map during updates**. My preferred experiment for improving a freshly trained map is **adapting the graph's neighborhood size to local geometry**. Before either, a small **learning-rate finishing comparison** can establish whether our truncated update runs leave cheap quality on the table.

I would start with an **8 GPU-hour cap**, released in stages: 2 hours for the finishing comparison, 3 for derivative preservation, and 3 for adaptive neighborhoods. These include controls and GPU preparation, and require throughput admission before training. They are ceilings, not promised runtimes. Another large training rung is a weaker investment on the current evidence.

## What this review covered

The library contains **241 existing summary files**, rather than the index's advertised 195. I screened the entire title catalog, revisited the relevant DR, evaluation, curation and geometric-learning summaries, checked the earlier investment reviews against their corrections, and returned to primary literature for the recommendations below. This is a targeted literature reassessment, not a claim to have independently verified every statement in all 241 summaries or reread every underlying paper. The [review record](../logs/process/2026-09-11_parametric-umap-literature-review.md) identifies coverage and limitations; the accompanying inventory records the pre-review files and hashes.

The decisive experimental evidence is the [corrected September 8 tranche](../logs/process/2026-09-08_efficiency-tranche2-corrected.md), the [DINO replay report](../logs/process/2026-09-10_dino-replay-results.md), and the completed [Jina replay report](../logs/process/2026-09-10_jina-replay-results.md). I also checked the older fuzzy-sampling and NUMAP decisions, which prevent us from proposing previously rejected work as new.

## What the evidence now says

| Observation | Implication for spending |
| --- | --- |
| DINO 2M / 6M / 12M common-reference B2000 recall: .8712 / .8734 / .8745 | The operational ladder has small quality differences. It is not a controlled pure scaling law, but it weakens the case for another giant rung. |
| Grouped negatives **with endpoint reuse** delivered 1.35× elapsed speedup in the tested production pilot | Retain this engineering win for compatible fresh runs; grouping alone did not save time. Do not silently add it to an update comparison whose controls lack it. |
| Original-graph PCA768 passed its corrected pilot; PCA384 failed a cohort guard | PCA768 is a useful residency option, not evidence that all compressed inputs preserve original geometry. |
| Corrected alternating-coordinate pilot: direct .8596, teacher .5825, alternating .4391 B2000 | Do not restart auxiliary-coordinate training without a different, diagnosed failure mechanism. |
| Local residual pilots: +.0003 and −.0044 local recall | No evidence yet for a useful patching recipe. |
| DINO unseen p99 drift: IN .1877, OUT .1619; Jina .2368, .2177 | Neither uniform replay experiment passed its primary halving test or absolute .05 deployment limit. OUT versus IN intervals include zero. |
| Jina OUT versus original anchored p99: .2481 → .2177, paired interval for difference below zero | There is a modest secondary stability improvement, accompanied by Chinese and old-language quality costs. “Replay does nothing” would be wrong. |
| Jina Chinese B250: frozen .1728, anchored .3291, OUT .3157; Vietnamese B2000 still regresses | Preserving old coordinates and learning useful new neighborhoods are competing requirements. A motion-only winner is insufficient. |

A new [CPU audit of saved confirmation arrays](../logs/process/2026-09-11_replay-tail-diagnostic.json) finds that the largest-moving 1% contributes **89.7–90.7% of squared aligned drift in DINO replay**, and **75.4–79.1% in Jina replay**. These are posthoc held-out diagnostics, not training losses or a new confirmation test. Squared error is already sensitive to large displacements; the problem cannot simply be described as “MSE ignores the tail.” It matters whether training encounters the vulnerable regions and whether preservation generalizes around them.

## Literature corrections that affect the experiments

**The attraction–repulsion direction was reversed in note 0198.** Stronger attraction moves toward continuous/manifold representations and the Laplacian-eigenmap limit; stronger repulsion can reveal discrete clusters and improve neighbor recall. This is a family-level observation, not a universal prescription to increase our repulsion. [Böhm, Berens and Kobak, JMLR 2022](https://jmlr.org/papers/v23/21-0055.html).

**A coordinate-force theorem is not a neural-optimizer theorem.** Note 0220 incorrectly said its pairwise overshoot condition applied verbatim to our Adam updates. Shared network parameters couple many coordinates, with additional optimizer preconditioning. The paper motivates measuring actual motion and trying annealing; it does not prove our current runs overshoot. [Islam and Fleischer, 2025](https://arxiv.org/html/2503.09101v1).

**The sampler is part of the objective.** The effective-loss literature remains central. Our uniform binary positive edges, capped negative loss, rank mining and detached geometry weights require their own accounting; they are not literally every standard UMAP estimator. Nor is restoring fuzzy sampling a new idea: July's R0030 matched trial rejected it under an OOD guard. [Damrich and Hamprecht, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/2de5d16682c3c35007e4e92982f1a2ba-Abstract.html).

**NUMAP has already been attempted.** Its spectral construction remains interesting prior art, but our R0179/R0181/R0206 attempts failed reload or batch-composition checks. R0206's final NUMAP full-call versus chunked discrepancy was .01992 against a .0001 tolerance. That is a deployment-contract failure of the tested implementation, not a measured quality defeat of all spectral methods. Do not buy another NUMAP run by overlooking this history. [NUMAP paper](https://arxiv.org/abs/2501.11305).

## Experiment 0: exploit the checkpoints before training

**Confidence: high decision value. Incremental training cost: zero.**

Score the existing 35K/70K/140K snapshots on development data, with the same references, original encoder truth and original radius. Plot arrival quality against old-content quality and unseen movement. This asks whether the damaging tail appears early, accumulates with dose, or is already present before useful adaptation. Missing curves are an evidence gap, not proof that shorter training wins.

Also compare the original map with a coordinate blend of the updated map, using one rigid alignment fitted on training anchors: `f_alpha(x) = f0(x) + alpha * (aligned_f1(x) - f0(x))`. With that fixed alignment, movement from f0 scales exactly with alpha. Retrieval quality does not. Try alpha .25/.5/.75 on development data only. If blending attains the same quality/stability frontier as a new loss, that loss has not earned its extra training cost. Blending requires two heads at inference and can interpolate through bad neighborhoods; it is a practical baseline, not a guarantee of a good map or weight-space interpolation.

Use saved coordinates when available; otherwise bounded CPU projection. Do not extrapolate the original .05 movement guarantee to points that were never tested.

## Experiment 1: finish the optimization at a lower learning rate

**Confidence: medium for a useful win, high for a cheap diagnostic. Cap: 2 GPU hours, DINO first.**

The completed replay arms made 140K successful updates at constant .0001 LR. The epoch-driven plateau scheduler never reduced it in that interval. This is verified recipe behavior, not necessarily a bug. A finishing schedule might improve neighborhood detail or reduce additional movement without increasing model size.

Branch three arms from the same saved 70K DINO IN snapshot, each for another 70K successful updates:

1. Constant .0001 continuation.
2. Cosine decay from .0001 to .00001 across the remaining updates.
3. Constant LR equal to the **actual discrete average** of arm 2's LR sequence (approximately .000055), controlling for integrated LR exposure.

The inference snapshot lacks optimizer state. Either locate one identical resumable checkpoint for all arms and revise the branch count before registration, or reset optimizer state identically for all three and label the experiment a restart. Never compare a reset treatment against an uninterrupted historical control as though schedule were the only difference. Keep loss, replay bank, precision and sampling configuration fixed. Integrated LR is only a control, not an equivalent Adam trajectory.

**Promote for further work** if B250 improves by at least .01, with paired interval above zero and B2000/global-cohort guards intact; alternatively if unseen p99 falls at least 25% versus the matched constant control without losing more than .005 arrival recall at either budget or worsening old-quality guards. An update that still fails the absolute deployment limits remains experimental. If only the lower constant LR works, adopt the simpler explanation; if neither helps, stop buying a longer finishing run.

Measured 140K DINO replay arms took about 42 minutes; three half-length branches suggest roughly 1.05 training hours. The 2-hour cap includes admission, any GPU scoring and overhead. This is not a promise about a new implementation's throughput.

## Experiment 2: preserve the local function, not only anchor values

**Confidence: medium; highest scientific upside. Cap: 3 GPU hours for the first DINO pilot.**

[Sobolev training](https://arxiv.org/abs/1706.04859) fits function derivatives alongside outputs. We already possess a differentiable frozen teacher: the original map. Our proposal is to preserve its local response during arrival training, while retaining the graph objective that learns new content. This application is our hypothesis; the paper does not demonstrate stable UMAP updates.

Let `delta(x) = f_new(x) - f_old(x)`. For a differentiable path from an anchor a to a nearby point x,

`delta(x) = delta(a) + integral_0^1 J_delta(a + t(x-a)) (x-a) dt`.

Small error at a alone does not control that integral. Matching derivatives at sampled locations provides additional information, but still does not bound every path or guarantee unseen stability.

Keep the existing OUT replay bank, teacher, graph and anchor loss. Add a derivative penalty on a small subbatch, initially 128 replay rows per update. Use directions toward actual nearby old-content embeddings, computed from a training-only neighborhood pool and projected into the tangent plane when inputs are L2-normalized. Evaluate derivatives at the real stored input; do not assert that a line between embeddings lies on the data manifold. The graph inputs remain unchanged.

One dimensionless target is `||s_i * (J_new(x_i)-J_old(x_i)) v_i / R0||²`, with unit direction v_i, training-derived neighbor scale s_i, and fixed original map radius R0. Cache teacher directional derivatives and directions; student derivatives must retain gradients to student parameters. Include preprocessing in the differentiation contract. Do not substitute a penalty that drives the student's Jacobian to zero: that would flatten useful old structure.

Compare ordinary OUT replay, a stronger pointwise-preservation control, and derivative preservation. Use a short development-only canary to match added preservation-gradient magnitudes after the student has moved; both losses are zero at the exact teacher initialization, so calibrating there is invalid. Freeze one coefficient per treatment before full runs. Reuse a historical control only if code, start, preprocessing, step count and evaluation exclusions match; otherwise pay for the control within the cap or reduce the preregistered common dose.

Higher-order autodiff may be expensive. Require a production-path canary measuring throughput, memory, nonzero student gradients, frozen teacher state and RNG isolation. If overhead exceeds 25%, first reduce derivative subbatch size; do not silently replace the intervention with finite differences. A later finite-difference version needs its own equal-extra-points control, since it adds teacher examples. Preserve the deployment head's ordinary forward path and verify batch-size-independent inference.

**Promote** only for at least a 30% reduction in wholly unseen p99 versus ordinary replay, paired interval below zero, no increased fraction moving >.05, and preserved arrival/old-content quality. This is a new research screen, not a revision of cards006/007's halving requirement. Absolute deployment gates remain unchanged. If it works on DINO, a separately budgeted Jina analog is the next test; its Vietnamese and Chinese guards make it a harder stability–adaptation challenge.

## Experiment 3: adapt neighborhood size instead of adding training rows

**Confidence: medium-low for an immediate win; strongest fresh-map structural bet. Cap: 3 GPU hours.**

A February 2026 paper uses the ABIDE intrinsic-dimension estimator to select locally adaptive neighborhoods, then constructs an adaptive UMAP graph. Its experiments are small: 10K MNIST, 2,225 news embeddings, and synthetic manifolds. News results are mixed across metrics. This warrants a bounded test, not a claim of superiority on MONET. [Di Noia, Ravenda and Mira](https://pmc.ncbi.nlm.nih.gov/articles/PMC12992600/).

Our adaptation: construct a candidate neighbor list up to k=60 on one fixed 250K–500K DINO training draw. Compare fixed k=15, adaptive k_i bounded to [5,60], and fixed k near the adaptive mean. Keep original full-D evaluation truth. Fit any PCA on training inputs only and use the same input representation in all heads. Variable neighbor count is the treatment; fuzzy edge weighting is a separate change and stays out of this first pilot.

The larger fixed-k control distinguishes adaptation from merely providing more edges. Record degree distribution, reciprocal-edge fraction, connected components, source crossing and duplicate/tied-distance behavior. Because uniform edge sampling exposes high-degree points more often, also report source-row exposure. If this changes materially, a winner requires a follow-up with equalized source exposure before attributing the gain specifically to neighborhood geometry. Do not invent a claim that ABIDE or capped k_i establishes true semantic boundaries.

First check estimator stability on a training-only sample and exact-search-audit the candidate graph on a bounded panel. Stop before neural training if estimates mainly saturate at the cap, react to duplicated vectors, or create fragmentation. Include neighbor-search and graph-building GPU occupancy in the 3-hour cap. If admission predicts the full three-arm comparison will not fit, preregister a smaller common draw/dose before observing validation scores.

**Promote** if B250 recall improves at least .015 over both fixed-k controls with paired interval above zero, B2000 drops no more than .005 overall, and no matched cohort loses over .01. Require a fixed-sample inter-cluster reliability check and image/text examples showing the changed neighborhoods. Better separation by itself is not evidence of a better map. A successful pilot earns a 2M confirmation, not an immediate 100M training job.

## Conditional follow-ups: spend where the first results point

**Refresh replay using observed interference — 2 GPU-hour cap.** [Maximally Interfered Retrieval](https://arxiv.org/abs/1908.04742) selects memories whose loss is harmed by a prospective update. A cheaper basemap adaptation periodically ranks a separate old-content candidate pool by current teacher–student displacement, then refreshes half the replay bank with high-drift examples while retaining half uniformly sampled coverage and cohort floors. This is retrospective error mining, not an exact MIR reproduction. Compare against a bank refreshed uniformly from the *same* candidate pool, with equal bank size, refresh cadence, inference work and training dose. Never mine from confirmation IDs. Own-bank fitting already looks good, so another fixed, larger uniform bank has lower priority. A 30% unseen-p99 improvement with quality guards would justify extension. Stop if only the refreshed bank improves. Do not combine mining and derivative matching until each has an isolated result.

**Repair verified false map-neighbors — 2 GPU-hour cap.** This makes September 8's reserved LocalMAP-inspired idea concrete; it is not a newly discovered algorithm. On training points, mine pairs close in the 2D map but beyond both endpoints' original-space k60 neighborhoods and well outside their local source-distance scales. Being outside k15 alone is insufficient. Retain all positive edges and replace only 5% of negative pairs, preserving the background sampler and approximate total negative-loss scale. Compare with an equally sized source-distance-matched random-pair control. This tests verified collisions, unlike our rank-window negatives or fog's map-distance band. Stop on damaged true bridges or old-cohort regressions. Require B250 +.015 with B2000/cohort guards and fewer verified false joins. [LocalMAP](https://arxiv.org/abs/2412.15426) motivates graph-aware repair, but does not validate this custom sampling rule.

**Tail-risk and relational losses remain secondary.** CVaR can target a worst-loss fraction, and relational distillation can preserve distances/angles. Neither creates coverage where none is observed, and pairwise distances alone cannot preserve the absolute coordinate frame. The squared-drift concentration audit makes “replace MSE with a tail loss” a weaker first bet than finding vulnerable examples or preserving local derivatives. New notes [0244](../research/markdowns/0244-cvar-optimization.md) and [0245](../research/markdowns/0245-relational-knowledge-distillation.md) document these options.

## Decision contract for all candidates

Use identical reference IDs and original encoder k=15 truth. FFR is our local recall-at-map-inspection-budget name, not a universal literature standard. Report fixed B250/B2000, and a secondary budget curve B=50/100/250/500/1000/2000 so a gain can be translated into how many thumbnails a user must inspect. A query that never reaches a chosen recall level within this range stays censored; do not extrapolate a candidate budget.

Use the existing seals as development data now that repeated reviews have exposed their outcomes. Before promoting one chosen candidate, draw a new provenance-excluded confirmation set, excluded from *all* training, graph, replay, derivative-neighbor and mining pools. Report natural corpus weighting alongside equal-cohort metrics. Retain per-query IDs and paired differences. A second domain or arrival sequence is more valuable next than a seed-only repetition; query bootstrap intervals do not establish training-seed reproducibility.

For stability, retain original radii (DINO 33.6717; Jina 17.47584866), mean/p95/p99 and fractions beyond .05/.10. Fit any rigid frame on training anchors only and report both raw movement and aligned movement. Aligned motion is a deployment number only if that same fixed transform is actually applied to deployed outputs. No fitted scaling and no radius recomputed from a candidate. Preserve the previous mean≤.01/p99≤.05 limits and old/arrival quality requirements; a research improvement can remain unsuitable for deployment.

For visual fidelity, add a fixed small trustworthiness/continuity and false-join/false-split panel. Encoder recall measures preservation of the chosen representation, not semantic truth. Do not use attractive islands, low density, language identity or a small frozen-to-fresh gap to infer OOD, collapse or a theoretical quality ceiling.

## Proposed allocation

| Stage | GPU cap | Release condition |
| --- | ---: | --- |
| Saved-checkpoint curves and blend baseline | 0 training h | CPU work; bounded projection/scoring |
| DINO finishing schedule, three matched branches | 2 h | Artifact and schedule canaries pass |
| DINO derivative preservation | 3 h | Derivative throughput/gradient canary passes |
| Adaptive graph pilot, three heads | 3 h | Training-only graph diagnostic passes |
| Jina derivative analog or schedule confirmation | up to 3 h | A specific DINO intervention improves the frontier |
| Refreshed error-mined replay | up to 2 h | Coverage diagnosis warrants it |
| Verified collision repair | up to 2 h | Measured false joins warrant it |
| Winning candidate at 2M, evaluation and projection | separately costed | Pilot and untouched confirmation support promotion |

The first tranche is 8 hours; the conditional rows are **not** automatically queued or added to it. No GPU training was launched by this review. Run one heavy GPU job at a time under the existing lock, with measured aggregate VRAM below 30 GB and host RSS below 48 GiB. Stream candidate pools and avoid constructing a full-corpus graph or re-embedding the corpus for these pilots. Record total occupancy including failed admission attempts, preprocessing and scoring. Unused time stays unused.
