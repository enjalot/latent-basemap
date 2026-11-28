# Can broader supervision improve the same chart function?

[Prospective design](chart-supervision-coverage-proposal.md) · [Capacity/work evidence](chart-capacity-work.md) · [Question synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)

H25 increases distinct supervised training arrivals from 196,608 to 737,856 in both datasets. The native 3D teacher, 16-window overview, width128 student, 16,384 updates, initialization, optimizer and original coordinate normalization remain fixed. The old target set is retained exactly; 541,248 labels are added from existing training roles. Total source exposure becomes exactly one million rows.

The primary control is H23 small/long in both datasets, irrespective of its earlier quality. More training rows imply fewer expected revisits at the same update budget. Teacher and small/short profiles remain separate context. The experiment tests broader supervised exposure, not an equal-epoch comparison or learned sharing across scales.

**Scientific roster admitted.** [Frozen registration](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/hierarchy-chart-supervision-v1.json). Full new bounds: 2.433 GPU-stage hours, 14.067 CPU-core hours and 0.208 GiB.

Completed optimizer snapshots and reference caches are retired with final models, query arrays and scientific results retained. Immediate optimizer continuation requires a new admitted reconstruction. [Artifact availability](closed-chart-retirement.md).

## OpenAlex

737,856 teacher labels available; all 196,608 old target/root/owner/ID records remain exact. [Target identities and construction cost](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/targets.json).

| Fixed training subset | Old student MSE | New student MSE | Rows |
|---|---|---|---|
| common_old_rows | 0.005559 | 0.030002 | 196,608 |
| added_rows | 0.126313 | 0.030050 | 541,248 |

Normalized MSE uses the unchanged original axis weights. These are training-role diagnostics, not unseen-query results. The old student on the common prefix exactly reproduces its original training summary. [Fit, learning curve, state history and exposure](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/fit-d3.json).

| Model | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Native teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/local-support-v1/1000000-d3_dense.json) | 7.025 | 32.402 | 51.641 | 52.930 | 65.866 |
| [Small/short context](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/dense-chart-projector-v1/d3-profile.json) | 1.270 | 12.181 | 40.508 | 85.352 | 65.866 |
| [Small/long control](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-capacity-work-v1/small_long/d3-profile.json) | 1.178 | 11.895 | 39.486 | 87.207 | 65.866 |
| [Broader supervision](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/d3-profile.json) | 1.784 | 16.725 | 46.549 | 80.762 | 65.866 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, candidate counts, density/collisions and original cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| supervision_coverage | +0.605 [+0.313, +0.892] | +4.831 [+3.991, +5.664] | +7.064 [+6.126, +7.975] |
| broad_minus_small_short | +0.514 [+0.221, +0.781] | +4.544 [+3.613, +5.443] | +6.042 [+5.084, +6.973] |
| broad_minus_teacher | -5.241 [-5.840, -4.655] | -15.677 [-16.901, -14.394] | -5.091 [-5.957, -4.206] |

[Full conditional contrasts, unchanged usefulness/preservation guards and missing cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/contrasts.json). Scientific status **complete**. The primary coverage effect and teacher-preservation question remain separate.

Teacher top15 retention, small_long: +1.081 [+0.879, +1.296]%.

Teacher top15 retention, small_short: +1.289 [+1.087, +1.510]%.

Teacher top15 retention, broad_supervision: +2.005 [+1.732, +2.279]%.

| Query movement/error | Mean | 95% conditional interval |
|---|---|---|
| d3_root_child | 0.239916 | [0.230610, 0.249349] |
| d3_sibling_disagreement | 0.556604 | [0.549138, 0.563826] |
| d3_teacher_coordinate_error | 0.023085 | [0.021769, 0.024574] |
| d3_normalized_teacher_MSE | 0.067859 | [0.057000, 0.080176] |

[Quantiles, per-query errors and fixed teacher-frame transforms](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/broad_supervision/movement.json). RMS displacements and normalized MSE have different units. Sampled sibling disagreement is not a continuity bound.

| Pipeline | Batch | Whole request, ms | Local operation, ms |
|---|---|---|---|
| teacher | 1 | 67.471 | 15.599 |
| small_long | 1 | 53.611 | 1.438 |
| broad_supervision | 1 | 52.943 | 1.444 |
| teacher | 1024 | 353.727 | 290.412 |
| small_long | 1024 | 65.346 | 1.714 |
| broad_supervision | 1024 | 64.931 | 1.743 |

Cold prototype first new-student request: 2.223s. [All ordered observations, component costs and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/openalex/chart-supervision-v1/performance.json). The original source index for the overview remains required. Three ordered observations do not establish latency tails.

## MONET

737,856 teacher labels available; all 196,608 old target/root/owner/ID records remain exact. [Target identities and construction cost](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/targets.json).

| Fixed training subset | Old student MSE | New student MSE | Rows |
|---|---|---|---|
| common_old_rows | 0.004257 | 0.024065 | 196,608 |
| added_rows | 0.108120 | 0.024059 | 541,248 |

Normalized MSE uses the unchanged original axis weights. These are training-role diagnostics, not unseen-query results. The old student on the common prefix exactly reproduces its original training summary. [Fit, learning curve, state history and exposure](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/fit-d3.json).

| Model | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |
|---|---|---|---|---|---|
| [Native teacher](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/local-support-v1/1000000-d3_dense.json) | 14.766 | 57.435 | 71.315 | 27.051 | 75.124 |
| [Small/short context](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/dense-chart-projector-v1/d3-profile.json) | 3.730 | 29.831 | 61.061 | 68.359 | 75.124 |
| [Small/long control](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-capacity-work-v1/small_long/d3-profile.json) | 4.141 | 34.115 | 64.538 | 66.211 | 75.124 |
| [Broader supervision](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/d3-profile.json) | 4.954 | 39.635 | 68.073 | 61.230 | 75.124 |

Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, candidate counts, density/collisions and original cohorts.

| Change | B15, pp [95% CI] | B250 | B2000 |
|---|---|---|---|
| supervision_coverage | +0.814 [+0.326, +1.309] | +5.521 [+4.447, +6.739] | +3.535 [+2.767, +4.304] |
| broad_minus_small_short | +1.224 [+0.736, +1.738] | +9.805 [+8.528, +11.146] | +7.012 [+6.048, +7.988] |
| broad_minus_teacher | -9.811 [-10.671, -8.958] | -17.799 [-19.206, -16.367] | -3.242 [-4.043, -2.474] |

[Full conditional contrasts, unchanged usefulness/preservation guards and missing cells](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/contrasts.json). Scientific status **complete**. The primary coverage effect and teacher-preservation question remain separate.

Teacher top15 retention, small_long: +3.451 [+3.066, +3.848]%.

Teacher top15 retention, small_short: +2.865 [+2.513, +3.262]%.

Teacher top15 retention, broad_supervision: +4.401 [+3.932, +4.915]%.

| Query movement/error | Mean | 95% conditional interval |
|---|---|---|
| d3_root_child | 0.292712 | [0.282199, 0.303616] |
| d3_sibling_disagreement | 0.661309 | [0.656792, 0.665932] |
| d3_teacher_coordinate_error | 0.012819 | [0.011873, 0.013794] |
| d3_normalized_teacher_MSE | 0.053971 | [0.046229, 0.062799] |

[Quantiles, per-query errors and fixed teacher-frame transforms](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/broad_supervision/movement.json). RMS displacements and normalized MSE have different units. Sampled sibling disagreement is not a continuity bound.

| Pipeline | Batch | Whole request, ms | Local operation, ms |
|---|---|---|---|
| teacher | 1 | 165.397 | 21.609 |
| small_long | 1 | 146.499 | 1.438 |
| broad_supervision | 1 | 148.815 | 1.441 |
| teacher | 1024 | 459.241 | 288.074 |
| small_long | 1024 | 172.252 | 1.776 |
| broad_supervision | 1024 | 169.562 | 1.668 |

Cold prototype first new-student request: 18.750s. [All ordered observations, component costs and memory](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/hierarchy/monet/chart-supervision-v1/performance.json). The original source index for the overview remains required. Three ordered observations do not establish latency tails.

Validity, mechanism, utility and promotion remain separate. No promotion is assessed. The same fixed one-million reference population is used throughout; full-population deployment remains a separate question.
