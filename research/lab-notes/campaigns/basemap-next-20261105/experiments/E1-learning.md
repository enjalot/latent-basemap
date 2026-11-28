# E1: 3D fuzzy local heads recovered more detail; the 2D benefit was not established

This is the independent post-result interpretation of the November 5 fixed-window experiment. All eight learned fits and the registered evaluation roster completed. The saved implementation witnesses pass. The primary 2D benefit screen is unmet; the secondary 3D fuzzy-objective result is a useful lead observed on both fixed representations. Promotion is not assessed.

E1 held the inherited 2M-trained overview/trunk and sixteen nearest-center windows fixed on each source. L0 restricts that overview to the selected window. L1 and L2 add the same independent residual MLP per window, using frozen 1024D features and a rounded 768D source bypass. L1 uses the registered fuzzy neighbor objective; L2 uses the source-ordered soft-margin objective on the same graph-positive/uniform-negative events. These heads have access to information beyond the overview coordinates. Their gains cannot establish reconstruction of fine detail from a 2D overview alone.

Both sources retained L1 and L2 in 2D and 3D at the full 16,384 successful updates per window. Each fit completed 262,144 window updates, including its 32-update-per-window probe, with no skipped updates. All sixteen accepted event chains match across the four learned fits within each source. Each fit records 469,762,048 endpoint occurrences and visits all 2M training rows. Equal updates per window do not equalize exposure per row or edge: window populations vary considerably.

At the primary 2M reference tier, development B15 means and paired pointwise 95% intervals give:

| Contrast against restricted L0 | OpenAlex change, pp [95% interval] | MONET change, pp [95% interval] |
|---|---:|---:|
| L1, 2D primary | −0.133 [−0.272, +0.005] | +0.103 [−0.184, +0.392] |
| L2, 2D primary | −0.882 [−1.016, −0.750] | −2.549 [−2.834, −2.267] |
| L1, 3D secondary | +1.864 [+1.668, +2.064] | +5.195 [+4.834, +5.565] |
| L2, 3D secondary | +0.257 [+0.103, +0.413] | +1.465 [+1.136, +1.792] |

The registered benefit screen requires a B15 point gain of at least 0.5 percentage points and a positive lower interval on both sources for the same arm/dimension. Neither 2D arm meets it. L1/2D intervals include zero, and their upper limits are below the planned 0.5 pp benefit; this is not proof of exact equality. L2/2D has a supported tight-budget decrease under this recipe. L1/3D passes the secondary screen and the separately reported B250, B2000 and zero-B15 utility guards on both sources. L2/3D misses the both-source screen because its OpenAlex gain is below 0.5 pp, and it fails the broader-budget noninferiority guards. Failure to establish noninferiority is not itself proof of harm larger than the guard margin.

The absolute operating level matters. L1/3D B15 is 3.411% on OpenAlex and 10.531% on MONET, versus L0's 1.548% and 5.335%. Even this strongest arm recovers no source neighbor at B15 for 68.970% and 40.576% of development queries. Its benefit is real in the registered comparison, but it is not a claim that tight-budget retrieval is solved.

Ranking has a budget tradeoff, not all-budget inferiority. At 2M/3D, L2−L1 is −1.606 pp on OpenAlex and −3.730 pp on MONET at B15. At the 1% budget—20,000 candidates—it instead gains +4.110 pp [3.768, 4.460] and +2.428 pp [2.126, 2.738]. L2/3D also has the highest 1% point recall at 4M. The complete six-budget profiles remain authoritative; a single tight or broad budget does not replace them. L2−L1 changes the full objective package, including weighting and distance scale, so the contrast does not isolate only the reversal of a few source-order targets.

Density changes the operating range:

| Source and map | B15, 2M → 4M | 1% recall, 2M → 4M |
|---|---:|---:|
| OpenAlex L0 | 1.548% → 0.910% | 73.747% → 75.360% |
| OpenAlex L1/3D | 3.411% → 2.324% | 75.612% → 77.319% |
| OpenAlex L2/3D | 1.805% → 1.182% | 79.722% → 81.395% |
| MONET L0 | 5.335% → 3.192% | 89.606% → 89.805% |
| MONET L1/3D | 10.531% → 7.272% | 90.174% → 90.387% |
| MONET L2/3D | 6.800% → 4.583% | 92.603% → 92.892% |

Fixed-budget recovery falls as the reference tier grows, while these proportional-budget point estimates rise. The 4M tier changes the exact source-neighbor targets and competition, and the 1% budget doubles. This is not an isolated causal measurement of crowding. B2000 and 0.1% coincide at 2M and are duplicate evidence. Global coordinate RMS also depends on the independent local frames and their gauge; it is not a comparable measure of intrinsic crowding across arms.

The training diagnostics narrow some questions without identifying a cause. L2/2D cumulative sampled-pair accuracy is 95.333% on OpenAlex and 98.740% on MONET, yet source-order reversals occur in only 0.464% and 0.180% of comparisons. Uniform in-window negatives usually produce the same easy source order. L1 has no measured pair-accuracy denominator, so its zero counter is not an accuracy measurement. The 511 saved training blocks reconcile with the final counters; losses are lower in the final 32 blocks than in the first 32 for all fits. None of this establishes a solved sampled task, convergence, or held-out fine-neighbor ordering. A mismatch between the sampled task and the nearest-neighbor scale, finite optimization, head capacity and geometric conflict remain possible explanations.

Membership did not improve. At 2M, the mean source-neighbor coverage available inside the owned window is 82.764% on OpenAlex and 93.766% on MONET, identical across L0/L1/L2 and both dimensions. The second-window union raises diagnostic potential to 88.924% and 95.586%. Those are coverage opportunities, not achieved union retrieval or evidence for an overlap-trained method. Uncovered development queries remain in unconditional results: 23/19 at OpenAlex 2M/4M and 15/17 at MONET 2M/4M. Undefined conditional values and infinite inverse budgets are preserved; positive-coverage and finite-only supplements are explicitly conditioned.

All arrival panels were evaluated separately. Development and fitted B/C queries were unseen by the A2M trunk/head; fitted A is exposed training support, and calibration is another exposed panel. For example, L1/3D B15 on fitted A/B/C is 4.219/2.930/3.268% for OpenAlex and 11.224/10.182/9.167% for MONET. These different sampling populations do not identify a causal new-point penalty or provide independent confirmation.

Alternate-chart predictions disagree substantially for the measured near-boundary queries. There are 514 OpenAlex and 441 MONET development queries in the fixed seam band. L1/3D common-frame jumps have mean/median/p95 50.839/42.996/113.591 on OpenAlex and 215.805/191.457/445.269 on MONET. The frozen overview's training RMS is 12.771 and 25.169, respectively, so these are substantial common-frame alternate-chart disagreements. L2 has smaller disagreements, but continuity is not established.

Each distance objective leaves translation and rotation unconstrained by an explicit seam loss; conversion through frozen centers/RMS does not remove learned chart drift. The second head also evaluates a point outside its owned training window. The observed differences can combine gauge drift, extrapolation and incompatible geometry. They establish large alternate-chart disagreement within the measured near-boundary band. A limiting jump at the exact routing boundary, or an actual boundary-crossing trajectory, was not measured; continuity and irreconcilable local geometry both remain unestablished. No smooth blending or universal continuous map was tested.

Implementation evidence is distinct from utility. Saved native model/optimizer roundtrips and resumed event witnesses pass, and fresh CPU saved-model checks agree with GPU coordinates on the fixed 32-row witnesses at rtol=atol=2e-4. They do not claim exact cross-platform bits. Early L0 coordinates and routing were compared array-exactly with the final independently reproduced overview. The final audit reports no implementation objections. Review work inspected metadata, source assertions, scalar summaries and small frozen frame constants; it did not rerun fits, rankings or bootstrap arrays.

The 54 E1-dedicated completed receipts sum to 3,628.980 GPU-stage seconds and 7,593.986 CPU seconds, including probes, fits, projections, scoring and dedicated consumers. Shared inherited trunks, source/cache preparation, source-truth work and campaign/reviewer overhead are outside that subtotal and remain separately charged; it is not the complete information or historical training cost. The known training-information support is 2M for OpenAlex and an 8M PCA/trunk-support union for MONET, with upstream encoder exposure unknown. Full query/reference projection timings are batch throughput, not cold single-point, index, browser or full MONET raw1536-to-PCA latency.

Certainty is conditional on one initialization and one fixed support per source. Both sources use 65,536 shared query-family draws across arms and densities, with pointwise 95% intervals on the 4,096 exposed development queries. There is no simultaneous, seed-robustness, new-domain or promotion claim. The 2D result cannot establish absent information or a universal dimensional limit.

Two next observations would distinguish remaining explanations without erasing tonight's result. First, evaluate a prospectively fixed calibration-only set of source-near and hard in-window candidate pairs alongside uniform pairs, then test one matched hard-negative objective if that diagnostic warrants it. This would locate a neighborhood-scale mismatch more directly than another unchanged run; capacity and optimization would still need separate contrasts. Second, fit only rigid translation/rotation alignment on frozen calibration correspondences and measure seams on separate exposed queries. Within-chart distances and rankings would remain unchanged, allowing the removable gauge contribution to be measured. Similarity scaling is a separate extension because it changes distances and fitted losses. These are proposals, not additional admitted experiments.

The [scientific review](../reviews/E1-scientific-claims-review-v1.md) and its [JSON evidence roster](../reviews/E1-scientific-claims-review-v1.json) bind the immutable registration, final audit, all fits/profiles, uncertainty, seam results and figures. The review's actual incremental CPU charge is recorded once in `/data2/latent-basemap-research/next-20261105/accounting/E1-scientific-claims-review-v1.json`; model/tool overhead and the disclosed metering tail are unmetered.
