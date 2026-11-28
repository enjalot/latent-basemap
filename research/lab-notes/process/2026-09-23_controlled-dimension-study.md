# Controlled basemap dimensionality study

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/basemap-dimension-study-20260923/`

## Question and motivation

Does increasing output dimension improve heldout neighborhood preservation under the same training recipe, and does 8D add anything beyond 4D? The preceding fresh graph-only 8D run used about 3.49 effective covariance dimensions at 12M, with 9.10% of variance in the fourth direction and negligible variance beyond it. Its full-map heldout FFR was 86.40%, versus 86.25% for the warm teacher-supervised 8D run; the paired-query interval included zero. That comparison also changed initialization and supervision, so it cannot isolate the benefit of dimension.

## Frozen experiment

- 3D, 4D and 8D; three paired seeds; both 2M and 12M populations: 18 runs.
- Fresh initialization, graph-only loss, no teacher inputs or supervision.
- Canonical 8D initialization per seed; smaller heads take its first output rows. All hidden weights and common output rows/biases are identical at initialization. This equality passed a CPU check for all three seeds.
- Same graph, example sampling stream, optimizer and update budget within each paired size/seed. Learning rate 0.0003; batch 16,384; 10% positive edges and 90% random negative edges. 60,000 successful updates at 2M; 360,000 at 12M.
- Seeds 2026092301/02/03; dedicated sampler seeds offset by 1,000. Dimension order rotates across seeds. All 2M arms precede the 12M arms.
- Head parameter count and total initial output variance necessarily vary with dimension. No dimension-specific hyperparameter tuning is attempted.

## Evaluation and interpretation

Primary outcome: paired change in full-map heldout FFR@0.1%, reported in percentage points, for 8D minus 3D and 8D minus 4D. A 0.5 percentage-point improvement is the preregistered practical threshold. Report every seed, mean, seed standard deviation and the wide three-seed t interval; report paired-query bootstrap uncertainty separately, conditional on observed seeds.

Use 2,048 newly selected reserved queries and 90,000 reserved reference points, disjoint from the recently scored subsets and both training populations. The panel is not family-disjoint or guaranteed unexposed across all historical research. Full-map FFR uses exact original-DINO1536 cosine top-15 neighbors against the entire 2M/12M training population, and exact Euclidean map retrieval at budgets 2,000/12,000. Panel reference selection differs from previous reports, so compare the controlled arms to each other.

Secondary outcomes: recall@15/50/150, panel FFR at 0.1%/1%, oracle source-neighbor regressor FFR, pairwise distance Spearman, covariance entropy rank and participation ratio, local effective ranks, PCA-to-3D ablations, and GPU inference throughput. Look for close-neighbor tradeoffs even if FFR improves. Three seeds and one dataset draw per size limit generalization.

## Execution and safeguards

Queue launched Tuesday September 22 at 10:53 PM EDT. The 64-update numerical/quantization pilot passed; exact checkpoint resume passed. The first 3D 2M run completed 6,000 successful updates at approximately 17.4 ms/update with zero overflow attempts. GPU utilization was 93% at the launch check. These checks establish execution correctness, not model quality.

The bounded queue has approximately 20 GPU-hours of expected work and a 36 GPU-hour cap. It acquires both existing GPU leases before each segment and seals source hashes before execution. CPU truth preparation and completed-arm scoring run independently of GPU training. Artifacts are written on the larger data2 volume, preserving previous studies.

Weekday September electricity pause remains 2–7 PM Eastern, with a 7:05 PM resume timer; weekends are exempt. Hourly local health checks catch up pending scoring, record failures, and disable themselves when all evaluations are complete or authority expires. There are no agent notification loops. Models checkpoint in bounded segments and stop before the pause; resume retains optimizer, scaler and sampler state. Failed segments require review rather than blind retries.

Services: basemapdim-queue, basemapdim-truth, basemapdim-evaluation and basemapdim-health; basemapdim-wake is the evening resume timer. The owner can stop this study using its STOP file. Results accumulate in `gsv:/data2/latent-basemap-research/basemap-dimension-study-20260923/evaluation/report.md`; machine-readable per-seed contrasts are adjacent. No quality finding is available at launch.

## Final review — September 24


All 18 planned runs and all 18 evaluations completed. Training ended September 23 at 11:25 PM EDT; scoring ended at 11:26 PM EDT. GPU stage wall time was 19.48 hours, with zero failed segments. The hourly health service closed authority and disabled both study timers at 12:03 AM EDT on September 24. Saved score and per-query artifact hashes were verified for all 18 arms during this review.

Mean full-map heldout FFR@0.1% across three seeds:

| Population | 3D | 4D | 8D |
|---|---:|---:|---:|
| 2M | 81.51% | 82.19% | 82.29% |
| 12M | 86.02% | 86.75% | 86.36% |

The fixed-recipe result supports a useful fourth direction, with no demonstrated additional benefit from eight outputs. At 2M, 8D minus 3D is +0.786 percentage points (all seeds positive), while 8D minus 4D is +0.104 points. At 12M, 8D minus 3D is +0.344 points and 8D minus 4D is -0.387 points. Both 8D-versus-4D contrasts have uncertainty intervals crossing zero. Three-seed uncertainty is substantial; in particular, the 12M 4D-minus-3D full-FFR seed interval spans zero despite all three observed deltas being positive.

Closest-neighbor panel recall also favors the fourth direction: 12M recall@15 averages 32.65% / 34.14% / 33.89% for 3D / 4D / 8D. The 8D covariance effective rank averages 3.48 at 2M and 3.42 at 12M. Its weakest four principal directions account for only 0.0058% / 0.0114% of variance respectively. These are covariance diagnostics, not proof of intrinsic source dimension or a ceiling on what a different objective could learn.

Practical interpretation: use 4D as the leading compact research representation for this recipe. Preserve 3D for native spatial display; a separate projection of a 4D representation requires its own evaluation. Do not infer clustering quality from these neighborhood metrics. No additional GPU experiments have been launched by this review.
