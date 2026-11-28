# What do atlas boundaries cost?

The frozen source hierarchy makes some nearby source points belong to different windows. This study measures the associated coordinate disagreement and tests one explicit view policy: use the unchanged overview for points within the registered source-boundary margin; use the local chart for all other points. The margin is the original H1 value, 0.1 training projection standard deviations at any ancestor split. It was fixed before atlas quality outcomes.

The policy changes which existing view is selected. It does not move points, blend coordinates or repair agreement between charts. Avoiding a transition is not evidence that the transition became smooth. Same-point sibling disagreement and root-to-child movement are reported separately, after frame alignment fitted only on training support.

Both datasets use the same 4,096 development queries and full source-neighbor denominators at 65,536 and 262,144 heldout references. A third condition preserves the original 65,536-reference targets while adding candidates. Exact existing rank arrays are combined by the predeclared rule; the code recomputes inverse budgets and verifies full-mass accounting. A qualification fixture also matches independent dense scoring for each selected view, including source and map ties.

[Registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-seam-policy-v1.json) · [Qualification](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/seam-policy-qualification-v1.json) · [Atlas controls](hierarchy-atlas-report.md) · [Resource ledger](resource-accounting.md)

Eight independent CPU stages are bounded by 1.133 CPU-core hours, 0 GPU-stage hours and 0.028 GiB of summed stage disk reservations. These are bounds, not spending. Each population can finish independently. Complete serving latency and a trained agreement/overlap intervention remain separate follow-ups.

## Current evidence


### openalex: route through the learned overview?

One new partition uses the frozen global 2D chart with the qualified spatial tree rule. Training support, graph and global coordinates stay fixed. The original source tree remains the control.

| Windows | Source-tree training coverage | Overview-tree training coverage |
|---:|---:|---:|
| 1 | 100.00% | 100.00% |
| 2 | 78.95% | 90.41% |
| 4 | 71.04% | 81.64% |
| 8 | 62.78% | 75.44% |
| 16 | 53.28% | 69.17% |

[Training evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/overview-routing-prepare-v1.json). This diagnoses a partition recipe. It does not establish unseen routing or new local-chart quality.


### openalex: overview routing at 262,144 unseen references

| Windows | Source-tree coverage | Overview-tree coverage | Paired change, pp [95% CI] | Mean payload, source → overview |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | +0.00 [+0.00, +0.00] | 262,144 → 262,144 |
| 2 | 79.73% | 90.84% | +11.11 [+10.18, +12.06] | 131,072 → 131,065 |
| 4 | 72.47% | 80.28% | +7.80 [+6.69, +8.91] | 65,526 → 65,622 |
| 8 | 64.40% | 71.14% | +6.74 [+5.51, +7.92] | 32,760 → 33,601 |
| 16 | 55.86% | 61.55% | +5.69 [+4.53, +6.88] | 16,381 → 18,082 |

[Tails, zero coverage, boundary cohorts, payload and invariants](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/overview-routing-evaluation-v1.json). Overview routing requires the existing full-support root insertion. The small tree lookup time excludes that cost.


### openalex: overview routing at 65,536 unseen references

| Windows | Source-tree coverage | Overview-tree coverage | Paired change, pp [95% CI] | Mean payload, source → overview |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | +0.00 [+0.00, +0.00] | 65,536 → 65,536 |
| 2 | 78.71% | 89.37% | +10.66 [+9.75, +11.64] | 32,768 → 32,765 |
| 4 | 70.76% | 77.48% | +6.72 [+5.62, +7.76] | 16,381 → 16,405 |
| 8 | 62.22% | 67.53% | +5.31 [+4.17, +6.39] | 8,192 → 8,398 |
| 16 | 52.96% | 57.60% | +4.64 [+3.58, +5.70] | 4,096 → 4,515 |

[Tails, zero coverage, boundary cohorts, payload and invariants](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/overview-routing-evaluation-v1.json). Overview routing requires the existing full-support root insertion. The small tree lookup time excludes that cost.


### openalex: training edges across hierarchy levels

| Windows | Retained source15 edges | Mean support payload |
|---:|---:|---:|
| 1 | 100.00% | 65,536 |
| 2 | 78.95% | 32,768 |
| 4 | 71.04% | 16,384 |
| 8 | 62.78% | 8,192 |
| 16 | 53.28% | 4,096 |

The final sibling split excludes 9.50 percentage points; earlier splits exclude 37.22 points in total. [Exact frozen-support evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/training-level-ceilings-v1.json). These are descriptive training-edge fractions. They do not establish heldout coverage, chart quality or seam smoothness.


### openalex: source-window ceilings at 262,144 unseen references

| Windows | Full-source15 coverage | Conditional 95% interval | Mean loaded references |
|---:|---:|---:|---:|
| 1 | 100.00% | [100.00, 100.00]% | 262,144 |
| 2 | 79.73% | [78.88, 80.53]% | 131,072 |
| 4 | 72.47% | [71.54, 73.36]% | 65,526 |
| 8 | 64.40% | [63.46, 65.34]% | 32,760 |
| 16 | 55.86% | [54.91, 56.76]% | 16,381 |

[All levels, boundary cohorts and training-edge decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/level-ceilings-v1.json). This is an exclusion ceiling; internal charts have not been fitted.

### openalex: source-window ceilings at 65,536 unseen references

| Windows | Full-source15 coverage | Conditional 95% interval | Mean loaded references |
|---:|---:|---:|---:|
| 1 | 100.00% | [100.00, 100.00]% | 65,536 |
| 2 | 78.71% | [77.84, 79.51]% | 32,768 |
| 4 | 70.76% | [69.85, 71.65]% | 16,381 |
| 8 | 62.22% | [61.29, 63.12]% | 8,192 |
| 16 | 52.96% | [52.07, 53.82]% | 4,096 |

[All levels, boundary cohorts and training-edge decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/level-ceilings-v1.json). This is an exclusion ceiling; internal charts have not been fitted.
openalex: median root-to-child displacement 0.406 root RMS; median sibling disagreement 0.446 root RMS. Boundary and last-split cohorts are retained in the linked profile. [Movement and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/seam-movement-v1.json).

openalex, 65536: 25.39% of queries use the overview. Against always-local, B15 changes -0.124 percentage points [-0.267, +0.013], and coverage changes +16.777 points. Mean selected-view payload is 19,694 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/65536-parent-fallback-v1.json).

openalex, 262144: 25.39% of queries use the overview. Against always-local, B15 changes +0.003 percentage points [-0.093, +0.103], and coverage changes +16.313 points. Mean selected-view payload is 78,780 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-parent-fallback-v1.json).

openalex, 262144-fixed65536: 25.39% of queries use the overview. Against always-local, B15 changes -0.050 percentage points [-0.120, +0.021], and coverage changes +16.777 points. Mean selected-view payload is 78,780 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/atlas-v1/262144-fixed65536-parent-fallback-v1.json).

### monet: route through the learned overview?

One new partition uses the frozen global 2D chart with the qualified spatial tree rule. Training support, graph and global coordinates stay fixed. The original source tree remains the control.

| Windows | Source-tree training coverage | Overview-tree training coverage |
|---:|---:|---:|
| 1 | 100.00% | 100.00% |
| 2 | 81.06% | 91.69% |
| 4 | 69.18% | 86.81% |
| 8 | 58.50% | 84.04% |
| 16 | 49.34% | 81.52% |

[Training evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/overview-routing-prepare-v1.json). This diagnoses a partition recipe. It does not establish unseen routing or new local-chart quality.


### monet: overview routing at 262,144 unseen references

| Windows | Source-tree coverage | Overview-tree coverage | Paired change, pp [95% CI] | Mean payload, source → overview |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | +0.00 [+0.00, +0.00] | 262,144 → 262,144 |
| 2 | 83.48% | 91.85% | +8.37 [+7.52, +9.24] | 131,069 → 131,074 |
| 4 | 73.01% | 85.42% | +12.41 [+11.31, +13.53] | 65,546 → 65,546 |
| 8 | 63.12% | 79.38% | +16.26 [+15.03, +17.51] | 32,776 → 33,322 |
| 16 | 54.32% | 73.89% | +19.56 [+18.26, +20.89] | 16,389 → 17,174 |

[Tails, zero coverage, boundary cohorts, payload and invariants](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/overview-routing-evaluation-v1.json). Overview routing requires the existing full-support root insertion. The small tree lookup time excludes that cost.


### monet: overview routing at 65,536 unseen references

| Windows | Source-tree coverage | Overview-tree coverage | Paired change, pp [95% CI] | Mean payload, source → overview |
|---:|---:|---:|---:|---:|
| 1 | 100.00% | 100.00% | +0.00 [+0.00, +0.00] | 65,536 → 65,536 |
| 2 | 81.08% | 89.38% | +8.31 [+7.42, +9.19] | 32,768 → 32,768 |
| 4 | 69.64% | 81.68% | +12.04 [+10.97, +13.15] | 16,386 → 16,383 |
| 8 | 59.01% | 74.98% | +15.96 [+14.76, +17.21] | 8,191 → 8,331 |
| 16 | 49.96% | 68.95% | +18.99 [+17.76, +20.28] | 4,096 → 4,292 |

[Tails, zero coverage, boundary cohorts, payload and invariants](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/overview-routing-evaluation-v1.json). Overview routing requires the existing full-support root insertion. The small tree lookup time excludes that cost.


### monet: training edges across hierarchy levels

| Windows | Retained source15 edges | Mean support payload |
|---:|---:|---:|
| 1 | 100.00% | 65,536 |
| 2 | 81.06% | 32,768 |
| 4 | 69.18% | 16,384 |
| 8 | 58.50% | 8,192 |
| 16 | 49.34% | 4,096 |

The final sibling split excludes 9.16 percentage points; earlier splits exclude 41.50 points in total. [Exact frozen-support evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/training-level-ceilings-v1.json). These are descriptive training-edge fractions. They do not establish heldout coverage, chart quality or seam smoothness.


### monet: source-window ceilings at 262,144 unseen references

| Windows | Full-source15 coverage | Conditional 95% interval | Mean loaded references |
|---:|---:|---:|---:|
| 1 | 100.00% | [100.00, 100.00]% | 262,144 |
| 2 | 83.48% | [82.76, 84.23]% | 131,069 |
| 4 | 73.01% | [72.05, 73.92]% | 65,546 |
| 8 | 63.12% | [62.14, 64.16]% | 32,776 |
| 16 | 54.32% | [53.27, 55.40]% | 16,389 |

[All levels, boundary cohorts and training-edge decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/level-ceilings-v1.json). This is an exclusion ceiling; internal charts have not been fitted.

### monet: source-window ceilings at 65,536 unseen references

| Windows | Full-source15 coverage | Conditional 95% interval | Mean loaded references |
|---:|---:|---:|---:|
| 1 | 100.00% | [100.00, 100.00]% | 65,536 |
| 2 | 81.08% | [80.34, 81.83]% | 32,768 |
| 4 | 69.64% | [68.67, 70.55]% | 16,386 |
| 8 | 59.01% | [58.02, 60.06]% | 8,191 |
| 16 | 49.96% | [48.90, 51.07]% | 4,096 |

[All levels, boundary cohorts and training-edge decomposition](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/level-ceilings-v1.json). This is an exclusion ceiling; internal charts have not been fitted.
monet: median root-to-child displacement 0.636 root RMS; median sibling disagreement 0.200 root RMS. Boundary and last-split cohorts are retained in the linked profile. [Movement and conditional intervals](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/seam-movement-v1.json).

monet, 65536: 53.08% of queries use the overview. Against always-local, B15 changes +4.660 percentage points [+4.061, +5.234], and coverage changes +36.217 points. Mean selected-view payload is 36,702 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/65536-parent-fallback-v1.json).

monet, 262144: 53.08% of queries use the overview. Against always-local, B15 changes +2.878 percentage points [+2.450, +3.319], and coverage changes +33.698 points. Mean selected-view payload is 146,813 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-parent-fallback-v1.json).

monet, 262144-fixed65536: 53.08% of queries use the overview. Against always-local, B15 changes +1.016 percentage points [+0.765, +1.260], and coverage changes +36.217 points. Mean selected-view payload is 146,813 references per query. [All budgets, tails, inverse targets, costs and paired controls](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/atlas-v1/262144-fixed65536-parent-fallback-v1.json).

## Interpretation limits

The root and local frames retain their own density profiles. Mixing a view choice across queries does not create one global metric space. Sibling charts share a parent split; the last-split cohort is reported separately from points near any ancestor boundary. These observational cohorts do not identify one cause of disagreement. The original H1 useful-effect margins are retained for policy quality contrasts; movement has no retrofitted pass threshold. Promotion is not assessed.
