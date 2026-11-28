# Weight-control radius benefit fails sparse retention; factorial completion follows

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card079-scoring/`, `gsv:/data/latent-basemap/sandbox/card080-code/`, `gsv:/data/latent-basemap/sandbox/card080-train/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/degree-noise-readiness/`. [Sources, protocols, audits and preserved preparation corrections](2026-09-13_weight-retention-and-factorial-completion/).

## Card079: targeted benefit with a failed retention guard

Restoring base negative weight0.5946035575 under uniform sampling improves local-radius Spearman over uniform-base1 by **+.00960532**, paired95%CI **[.00586349,.01377544]**, meeting the targeted .005/positive-CI primary. Broad R_NX AUC changes by only **−.00066459** in point estimate, within the .005 guard; not statistical equivalence. However, B250 in pooled evaluation deciles8–10 declines **.00579529**, beyond the fixed .005 margin. This is the sole failed gate. No threshold relaxed and no promotion.

| Condition | R_NX AUC | Radius Spearman | B250 equal-source |
| --- | ---: | ---: | ---: |
| Original parent | .275911 | .644012 | .760060 |
| Ranked, base.5946 | .274437 | .650883 | .771858 |
| Uniform, base1 | .291491 | .645250 | .774497 |
| Uniform, base.5946 | .290827 | .654855 | .771219 |

At equal base.5946, the uniform-minus-ranked AUC point difference is+.016390. This suggests the weight change alone does not account for most of the observed combined-policy gain, but does not establish pure sampler causality: rank-refresh RNG, geometry-dependent band weights and AMP skips remain. The base multiplier is applied before an additive band term and before normalizing by total weight, so it also changes effective attraction/repulsion balance.

Exactly60K successful updates and checkpoint/actual weight identities validated;22AMP skips, no model nonfinite events. **1,942 independent numerical checks PASS**. Exclusive GPU occupancy **1,113.201seconds**, within2,400; CPUscore161.421seconds andaudit14.134seconds. All results from the same trained comparison and exposed development queries, not new confirmation. [Root result](2026-09-13_weight-retention-and-factorial-completion/card079-result.md).

## Card080: the missing ranked-base1 cell

One new matched2M3D60K continuation from the same023parent, ranked window500K and base weight1. Reuse073/075/079 for the other three cells; originalparent retained. Same graph/data/half-radii,LR1e-4,AdamWwd.01,clip1,batch16384,pos.1,seed42 and unchanged band/tanh recipe. No new core hook:079's isolated default-off override is reused. Branch **card080-ranked-base-weight**, commit **d100342 pushed**; immutable117-file runtime, admission and prepared parent payload bound.

This is a diagnostic factorial completion, **not a promotion gate**. Primary interaction is `(uniform1 − uniform.5946) − (ranked1 − ranked.5946)` for R_NX AUC, paired source-stratified95%CI over the fixed1800panel (2000 draws,seed80080). Radius interaction uses the10800query cohort (2000,seed80081). Both signs are informative; report all ordinary metrics/source/sparse breakdowns and control differences. Query intervals do not capture seed uncertainty. GATE_PASS is null; no reinterpretation of079's failure and no public replacement.

CPU synthetic additive/interaction/no-promotion checks4PASS. The first canary reached all numerical assertions but failed JSON serialization of a NumPy boolean; source/receipt preserved, receipt-only bool conversion repaired before release. Device controls12PASS: ranked legacy weighting versus explicit.5946 gives bit-identical model/optimizer/sampler/RNG; weight1 diverges; step and epoch resumes match; wrong policy/weight/warm/LR reject. Full2M500/3500-step preflight predicts **1,251.70seconds** including serialization reserve, within1,500arm/2,400card caps. Production started10:13:33UTC. Both GPU leases, globalVRAM<30GiB, service32GiB, extendedledger/deadline23:50:55UTC; exact successful60K dose with genuine epoch and20/40/60K checkpoints. CPU score/audit16GiB queued automatically. Core's generic epoch-horizon ETA is misleading for this capped run; admission and strict validator use60Ksuccessful updates.

## Literature revisit and CPU-only next-option preparation

Re-read sectionA of [On UMAP's True Loss Function](https://papers.nips.cc/paper_files/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Supplemental.pdf), covering the dependence of the parametric objective on how minibatch edges and negative pairs are sampled. Its graph/sampling assumptions do not match our entire current recipe. Also revisited the [PaCMAP primary abstract](https://www.jmlr.org/papers/v22/20-1061.html) and July6–8 program logs: fuzzy positive weighting and rebalanced repulsion already have earlier experiments, including a collapse warning. No duplicate fuzzy port was admitted. [Updated literature note](../../research/markdowns/0199-umap-true-loss.md).

A CPU-only proposal computes training-graph degree, a50%uniform/50%degree marginal, and a within-source shuffled probability control. Graph has fixed outgoing15; total undirected-degree quantiles0/10/50/90/99/100% are **15/16/25/50/86/353**. The top1% probability mass is **2.224%**, so this is not an extreme hub-concentration proposal. Only five real-photo training sources enter this2M support; no new evaluation query or embedding was used. The source-stratified control preserves probability spectrum and per-source mass. The earlier global permutation is preserved asv1 and is not the proposed control because it changes source exposure.

This preparation cost only a few CPU seconds and has **no GPU admission**. A later experiment still needs a frozen scientific protocol, actual sampler/self-exclusion normalization, default-off/RNG/resume/throughput checks and quality guards. It is not classical ParametricUMAP or evidence of improved quality. Preparing this option while080trains avoids turning each completion into another full data-preparation pause.

[Measurement article](http://gsv.local:5194/explorations-measuring-quality) now includes079's scale/sparse tradeoff. Build and native route/reload at1100/400/320px pass; source archived here because the article project has no remote. Root owns079interpretation,080completion and subsequent allocation. The10:02idle notice reflected079completion and080readiness work, not an overlooked admitted job.
