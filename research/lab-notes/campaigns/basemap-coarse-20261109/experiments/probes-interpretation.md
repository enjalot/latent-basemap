# P1 interpretation — cheap coarse students lose useful recall

November 08, 2026, 08:21 PM EST. Eight complete 32,768-update fits; no numerical failures. Independent scalar claims review is pending.

**The short students do not beat the selected existing coarse map.** Every student has lower R0.1% and R1%, and a lower Tail10%, than UC_W2048_D3 in all four dataset/reference cells, with all those paired intervals excluding zero. This is a recall/tail tradeoff, not a strict coarse win. The best common probe recipe by the registered utility is S8_MSE_PB (0.689665), versus 0.837241 for the fixed global target. Utility is a dimensionless 0–1 score, not a percentage or an adjusted selection interval.

For that 8,580,181-byte student, the 2M-reference OpenAlex results are R0.1% 24.686% [23.979, 25.412], R1% 69.661% [68.745, 70.599], and Tail10% 6.242% [5.827, 6.642]. MONET gives 41.890% [40.854, 42.925], 83.379% [82.510, 84.256], and 3.221% [2.853, 3.597]. The 4M results and all six budgets are in the [full learning page](probes-learning.md) and [metric table](probes-all-metrics.csv). The common small-MSE winner is selected on exposed development outcomes.

The source-neighborhood loss shows no resolved primary-recall gains at this horizon. On OpenAlex, RANK lowers both primary recalls at both sizes and tiers, while reducing the tail. On MONET, the small-model recall differences are unresolved; its tail difference is beneficial at 2M and unresolved at 4M. The large MONET RANK model loses both recalls, with unresolved tail changes. Larger capacity lowers R0.1% at both losses in every cell; R1% and tail details remain in the paired table. These are short-recipe results, not a general capacity or training-length plateau.

| Registered contrast | R0.1% difference (pp) | R1% difference (pp) | Tail10% difference (pp) |
| --- | ---: | ---: | ---: |
| openalex/S8_RANK_PB__none/2000000--minus--openalex/S8_MSE_PB__none/2000000 | -4.181 [-4.701, -3.680] | -3.037 [-3.473, -2.606] | -0.482 [-0.662, -0.301] |
| openalex/S34_RANK_PB__none/2000000--minus--openalex/S34_MSE_PB__none/2000000 | -4.609 [-5.116, -4.103] | -4.119 [-4.587, -3.665] | -0.433 [-0.610, -0.256] |
| openalex/S34_MSE_PB__none/2000000--minus--openalex/S8_MSE_PB__none/2000000 | -0.820 [-1.338, -0.298] | -0.190 [-0.620, 0.243] | 0.360 [0.171, 0.553] |
| openalex/S34_RANK_PB__none/2000000--minus--openalex/S8_RANK_PB__none/2000000 | -1.248 [-1.750, -0.742] | -1.273 [-1.800, -0.745] | 0.409 [0.203, 0.622] |
| openalex/S8_RANK_PB__none/4000000--minus--openalex/S8_MSE_PB__none/4000000 | -4.430 [-4.966, -3.916] | -3.057 [-3.516, -2.607] | -0.511 [-0.684, -0.337] |
| openalex/S34_RANK_PB__none/4000000--minus--openalex/S34_MSE_PB__none/4000000 | -5.106 [-5.636, -4.578] | -4.141 [-4.619, -3.678] | -0.282 [-0.456, -0.109] |
| openalex/S34_MSE_PB__none/4000000--minus--openalex/S8_MSE_PB__none/4000000 | -0.895 [-1.444, -0.358] | -0.371 [-0.807, 0.067] | 0.278 [0.096, 0.461] |
| openalex/S34_RANK_PB__none/4000000--minus--openalex/S8_RANK_PB__none/4000000 | -1.571 [-2.108, -1.037] | -1.455 [-1.992, -0.928] | 0.508 [0.296, 0.719] |
| monet/S8_RANK_PB__none/2000000--minus--monet/S8_MSE_PB__none/2000000 | 0.176 [-0.400, 0.754] | -0.088 [-0.451, 0.264] | -0.210 [-0.356, -0.060] |
| monet/S34_RANK_PB__none/2000000--minus--monet/S34_MSE_PB__none/2000000 | -2.718 [-3.369, -2.062] | -2.191 [-2.668, -1.725] | -0.117 [-0.313, 0.078] |
| monet/S34_MSE_PB__none/2000000--minus--monet/S8_MSE_PB__none/2000000 | -1.139 [-1.800, -0.436] | -0.428 [-0.850, -0.011] | 0.090 [-0.103, 0.278] |
| monet/S34_RANK_PB__none/2000000--minus--monet/S8_RANK_PB__none/2000000 | -4.033 [-4.728, -3.332] | -2.531 [-3.047, -2.026] | 0.182 [-0.003, 0.368] |
| monet/S8_RANK_PB__none/4000000--minus--monet/S8_MSE_PB__none/4000000 | 0.316 [-0.269, 0.895] | 0.054 [-0.295, 0.400] | -0.143 [-0.285, 0.008] |
| monet/S34_RANK_PB__none/4000000--minus--monet/S34_MSE_PB__none/4000000 | -2.686 [-3.353, -1.995] | -1.950 [-2.402, -1.486] | -0.114 [-0.299, 0.073] |
| monet/S34_MSE_PB__none/4000000--minus--monet/S8_MSE_PB__none/4000000 | -1.326 [-2.015, -0.612] | -0.555 [-0.970, -0.130] | 0.070 [-0.117, 0.262] |
| monet/S34_RANK_PB__none/4000000--minus--monet/S8_RANK_PB__none/4000000 | -4.328 [-5.023, -3.607] | -2.559 [-3.058, -2.056] | 0.099 [-0.080, 0.280] |

Both packages are below the working 35 MB ceiling: 8,580,181 and 34,132,693 bytes. Across these fits, warm singleton CUDA medians range from4.694 to5.579 ms on the same64 calibration rows, with three warmups/five passes and fixed padded256 inference. These are RTX5090 host-to-coordinate request timings, not CPU service claims; encoder/PCA and shared runtime are excluded. Every isolated request process opened only its package under the data roots, and batch/reverse/duplicate/singleton replay passed. Per-fit bytes and timings accompany every result.

| Source / RANK fit | Calibrated coefficient | Final weighted rank/coordinate gradient median | Clipped updates |
| --- | ---: | ---: | ---: |
| openalex/S8_RANK_PB | 0.08973211 | 1.07894 | 0 |
| monet/S8_RANK_PB | 0.05398293 | 0.98828 | 0 |
| openalex/S34_RANK_PB | 0.07779382 | 1.08013 | 0 |
| monet/S34_RANK_PB | 0.08277607 | 1.24915 | 0 |

No coefficient hit its registered bounds, and no fit clipped a gradient update. On the 32 fixed A-only diagnostic batches, initial weighted-gradient medians were approximately1 by construction; final medians remain close to1. This rules out neither optimization nor an objective mismatch. It supports only the narrow diagnostic that the tested term was present at a comparable gradient scale. The sampled negatives satisfy the registered cutoff check; they are not certified beyond the10% source rank.

All eight model/head/restart/package and coordinate audits passed. Both sets of eight FP64 graph rank witnesses had zero rank error; GPU-produced target labels passed their CPU realization witnesses. The complete probe/preparation/consumer round charged 0.320774 GPU-stage hours, of which 0.258983 were full fit stages. Cumulative campaign numerical CPU usage at the saved snapshot is 2.900484 core-hours. These fit-stage hours include loading, calibration, final audit and saving; they are not GPU utilization hours. Individual optimizer/checkpoint seconds and overheads are preserved.

The next fit changes training length for every controlled size/loss recipe. The [measured forecast](../decisions/06-main-cost-forecast.md) selects294,912 updates, with2.849045 predicted fit-stage hours after a20% margin and3.65 hours of maximum task admissions including consumers. Short fits alone cannot distinguish an optimization limit from approximation or objective mismatch, so stopping here would be premature. Routing and subsequent adaptive changes remain separately registered.

All intervals are pointwise paired-family bootstrap intervals over the same4,096 development families and identical draws as M1. One seed, exposed selection and inherited4M teacher exposure versus2M direct student support limit inference. No confirmation, multiplicity adjustment, seed robustness, navigation validation or matched-support causal claim is made. The metrics recover the existing15-neighbor truth mass at broad map budgets; they do not establish recovery of every source neighbor in a2,000-neighbor region. Sealed rows255000+, confirmation and predecessor reserves remain closed.
