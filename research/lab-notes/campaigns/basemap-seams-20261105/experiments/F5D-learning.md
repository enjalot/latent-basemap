# Does useful native detail survive in 2D?

**Complete and independently reviewed, November 6.** Native 3D recovers more source-neighbor mass than native 2D at every registered candidate budget under this fitting recipe. A narrower positive finding remains: OpenAlex's finer 2D map improves tight recovery while losing broad recovery. We should retain that tradeoff without promoting the maps as reliable universal detail.

The full teacher-only comparison has two sources, dimensions 2/3, levels 16/64, reference populations 2M/4M and owned/global views: 32 profiles and 56 paired contrasts. All 128 new fine 2D charts completed 200 epochs; existing coarse teachers and corrected 3D profiles are authenticated controls. No students, new source graphs or 2M student-label corpus were added. [Independent complete interpretation](../reviews/F5D-scientific-claims-review-v2.md) · [separate manager adoption](../reviews/F5D-manager-scientific-adoption-v1.json).

## What changed scientifically?

All sixteen matched 2D-minus-3D contrasts have negative pointwise 95% intervals at all six recovery budgets. Eligibility and coverage are identical across dimensions at fixed level and population, so this difference is not explained by hiding a different set of targets. The budgets, maps and query families are dependent; these are not 96 independent replications or simultaneous confidence statements.

| Source | References | Level | 2D B15 | 3D B15 | 2D B2000 | 3D B2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex | 2M | 16 | 3.158% | 5.031% | 45.293% | 48.525% |
| OpenAlex | 2M | 64 | 3.440% | 5.171% | 36.413% | 38.044% |
| OpenAlex | 4M | 16 | 2.054% | 3.626% | 41.069% | 44.993% |
| OpenAlex | 4M | 64 | 2.278% | 3.742% | 34.714% | 36.722% |
| MONET | 2M | 16 | 8.842% | 10.895% | 67.822% | 70.363% |
| MONET | 2M | 64 | 8.577% | 10.471% | 60.286% | 61.789% |
| MONET | 4M | 16 | 6.097% | 7.905% | 65.142% | 67.909% |
| MONET | 4M | 64 | 6.109% | 7.790% | 58.729% | 60.436% |

These are development global-view means. The complete owned curves, zero recovery, coverage, source excess and inverse tails remain in the linked artifacts. At 4M, 2D zero-B15 rates are roughly 78–80% on OpenAlex and 54–55% on MONET. Relative superiority does not remove the weak absolute operating range.

OpenAlex's global fine-minus-coarse 2D B15 gain is +.282 percentage points [.064, .503] at 2M and +.224 [.046, .404] at 4M. Its B2000 losses are −8.880 and −6.356 points. The owned view also has resolved tight gains and broad losses. MONET's 2D fine B15 changes remain unresolved in both views and populations, with resolved broad losses. This supports a specific fine-detail tradeoff, not general fine-map superiority.

A resolved 2D gain and unresolved 3D gain do not establish a difference between dimensions. Seven of eight direct B15 interaction intervals include zero; only OpenAlex owned 2M barely excludes it. Fine versus coarse changes partition coverage, source graphs, negative/work allocation and placement together.

![Complete 2M native teacher recovery curves](../figures/f5d-teacher-quality-2000000.png)

The [4M figure](../figures/f5d-teacher-quality-4000000.png) preserves the same complete comparison. Increasing reference density lowers fixed-budget B15/B2000 throughout while the larger 1%-of-population budget improves recovery. Current source targets also change; this is not the separate fixed-target competition experiment.

## What the means conceal

Severe tails do not have one dimensional winner. Across eighty matched p95 inverse-threshold cells, 29 are lower in 3D, 14 lower in 2D, and 37 jointly infinite. These are descriptive marginal quantiles, without paired tail-quantile intervals. For example, OpenAlex coarse global 2M requires 1,319,919 candidates in 2D versus 1,374,432 in 3D at the p95 query to recover 90% of source-neighbor mass. The original review mislabeled a 75%-mass example as 90%; its immutable v2 corrects that label without changing outcomes or the all-threshold counts. Owned-view infinities and undefined zero-coverage populations remain visible.

Mean level-switch displacement is smaller in 2D: .08907 versus .09099 overview-RMS units on OpenAlex and .04495 versus .06861 on MONET, with negative paired difference intervals. Smaller movement does not establish better detail or overview utility. The selected paths have actual native crossings on their coarse grid, but the smallest six offsets around the old neural-router brackets have none. Their tiny gaps cannot measure a limiting native seam. Finite coarse-segment distances also include ordinary motion within charts.

## Information, performance and interpretation limits

Both dimensions use 262,144 native support rows and the same 65,536-row root. All development queries are outside native support. The canonical file's 2M rows are not 2M native fitting exposure. New 2D fitting uses one CPU thread rather than the inherited helper's two; dimension, stochastic finite optimization and alignment change together. Same seed and horizon do not isolate intrinsic dimension. MONET's inherited PCA and uncertain upstream encoder exposure remain relevant.

Fresh serving returns both levels from canonical inputs. Constructors take about 5.50–5.59 seconds; resident lookup payload is 1.819 GB, while complete file dependencies span about 6.19–6.23 GB. Median batch-one observations vary from about 4.13 to 6.40 ms across these processes. Cache/order/runtime effects prevent a pure dimension-speed claim. The 24 timings per batch are empirical measurements, not workload confidence intervals; embeddings/PCA and network service are excluded.

New numerical receipts cost 2,205.974 CPU seconds and 554.246 GPU-stage seconds. Metadata and reviews are separately charged; reused graphs, native fits, root and corrected 3D profiles keep their earlier spending. [Full accounting](/data2/latent-basemap-research/seams-20261105/reports/resource-accounting.json).

Implementation validity and complete finite scope are supported. Mechanism evidence favors 3D under this recipe and retains a limited OpenAlex 2D fine-detail tradeoff. Application utility still needs a stated task: tight-neighbor browsing, overview navigation and a 3D detail view under a 2D overview are distinct contracts. Promotion is unassessed on these exposed fixed fits; no intrinsic 2D impossibility, seed robustness or cross-domain transfer follows.

The next discriminating observations are native-support growth at fixed window count, error measured at local-neighborhood scale, and actual native-boundary responses. A better native teacher would not automatically repair a student's approximation. [Registration](../registrations/F5D-v1.json) · [complete source artifacts](/data2/latent-basemap-research/seams-20261105/teacher-dimension/).
