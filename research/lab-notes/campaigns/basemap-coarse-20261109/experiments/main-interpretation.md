# P2 interpretation — longer coarse fits

November 08, 2026, 10:50 PM EST. Eight complete fresh294,912-update fits, with the prior eight32,768-update probes retained as controls. Independent scalar claims review passed within its registration/claims-only scope; root adopts the reviewed interpretation.

The registered common-recipe selector chooses **S8_MSE_PB__none**, utility0.689665. Strict practical wins against the fixed UC_W2048_D3 target: **0**. The selector considers all eight short/long size/loss recipes across both datasets and reference tiers; it does not choose a different model for each source. Utility selection and all intervals use exposed development data.

The horizon contrast changes the fresh cosine schedule as well as training length. The RANK coefficient follows the same A-only gradient calibration rule, so its realized numeric value may change. Size contrasts match coordinate updates rather than FLOPs; neither a longer fit nor a lower training loss is by itself evidence of a better coarse map.

**The longer recipes expose a train/unseen reconstruction gap.** Full2M training MSE falls in all eight matched comparisons. Development MSE rises in seven, with every corresponding ratio interval above1. The exception is large MONET MSE: development error falls to0.899 [0.841,0.960] times its short-fit value. For large OpenAlex MSE, training error falls to0.0164 times the short-fit error, while development error rises to1.416 [1.343,1.494] times it; full2M/4M reference errors rise to1.456/1.455 times their short-fit values. This is a descriptive generalization gap for these fresh-horizon recipes, not proof that a single mechanism causes the coarse recall loss or that more training can never help.

Long RANK is worse than matched long MSE on both primary recalls at both sizes in every source/tier cell, with adverse paired intervals throughout. Its tail is worse for both OpenAlex sizes and large MONET, while small MONET's tail difference is unresolved. Relative to their own short RANK controls, both longer RANK sizes worsen both recalls and the tail in all four cells. The term was active: calibrated gradient statistics from32 fixed A-only diagnostic batches are reported below; one update in large MONET RANK was clipped by the registered norm cap, and the other main fits recorded zero clipped updates.

The MSE horizon and capacity results are not uniformly negative. Longer MSE raises MONET R0.1% at both sizes/tiers, while small MONET loses R1% and gains tail mass; large MONET's R1% changes are unresolved, its2M tail worsens and its4M tail change is unresolved. OpenAlex's longer MSE models worsen all three primary metrics. At the long horizon, increasing MSE size lowers OpenAlex's two recalls but improves its tail; MONET's larger MSE model improves R1% and tail at both tiers, improves R0.1% at2M and leaves the4M R0.1% difference unresolved. Increasing RANK size improves OpenAlex on all three metrics; MONET improves R1% and tail with unresolved R0.1% differences. These local gains still leave every common recipe short of the fixed existing-map baseline.

| Common recipe | Selection utility | Strict practical win |
| --- | ---: | --- |
| S8_MSE_PB__none | 0.689665 | False |
| S34_MSE_PB__none | 0.684229 | False |
| S8_RANK_PB__none | 0.678913 | False |
| S8_MSE_MAIN__none | 0.671190 | False |
| S34_MSE_MAIN__none | 0.666749 | False |
| S34_RANK_PB__none | 0.662084 | False |
| S34_RANK_MAIN__none | 0.610942 | False |
| S8_RANK_MAIN__none | 0.592791 | False |

Long minus matched short recipe, in percentage points. Both recalls favor positive changes; Tail10% favors negative changes.

| Contrast | R0.1% difference [95%] | R1% difference [95%] | Tail10% difference [95%] |
| --- | ---: | ---: | ---: |
| openalex/S8_MSE_MAIN__none/2000000--minus--openalex/S8_MSE_PB__none/2000000 | -3.271 [-3.861, -2.681] | -7.313 [-7.902, -6.738] | 3.498 [3.149, 3.862] |
| openalex/S8_MSE_MAIN__none/4000000--minus--openalex/S8_MSE_PB__none/4000000 | -4.080 [-4.686, -3.480] | -7.821 [-8.420, -7.223] | 3.464 [3.112, 3.828] |
| monet/S8_MSE_MAIN__none/2000000--minus--monet/S8_MSE_PB__none/2000000 | 6.935 [6.147, 7.738] | -1.165 [-1.724, -0.602] | 1.450 [1.164, 1.748] |
| monet/S8_MSE_MAIN__none/4000000--minus--monet/S8_MSE_PB__none/4000000 | 6.055 [5.260, 6.868] | -1.613 [-2.179, -1.043] | 1.484 [1.187, 1.797] |
| openalex/S8_RANK_MAIN__none/2000000--minus--openalex/S8_RANK_PB__none/2000000 | -9.697 [-10.238, -9.162] | -17.904 [-18.641, -17.209] | 4.818 [4.461, 5.189] |
| openalex/S8_RANK_MAIN__none/4000000--minus--openalex/S8_RANK_PB__none/4000000 | -10.757 [-11.330, -10.182] | -18.649 [-19.373, -17.936] | 4.938 [4.582, 5.308] |
| monet/S8_RANK_MAIN__none/2000000--minus--monet/S8_RANK_PB__none/2000000 | -8.381 [-9.116, -7.643] | -7.660 [-8.278, -7.015] | 1.748 [1.457, 2.048] |
| monet/S8_RANK_MAIN__none/4000000--minus--monet/S8_RANK_PB__none/4000000 | -9.132 [-9.857, -8.372] | -7.961 [-8.566, -7.336] | 1.702 [1.413, 1.999] |
| openalex/S34_MSE_MAIN__none/2000000--minus--openalex/S34_MSE_PB__none/2000000 | -6.087 [-6.663, -5.526] | -9.938 [-10.549, -9.318] | 2.013 [1.742, 2.287] |
| openalex/S34_MSE_MAIN__none/4000000--minus--openalex/S34_MSE_PB__none/4000000 | -7.145 [-7.746, -6.558] | -10.326 [-10.944, -9.697] | 1.976 [1.704, 2.264] |
| monet/S34_MSE_MAIN__none/2000000--minus--monet/S34_MSE_PB__none/2000000 | 8.815 [7.974, 9.631] | 0.161 [-0.332, 0.646] | 0.244 [0.021, 0.475] |
| monet/S34_MSE_MAIN__none/4000000--minus--monet/S34_MSE_PB__none/4000000 | 8.040 [7.210, 8.864] | -0.098 [-0.592, 0.391] | 0.164 [-0.054, 0.384] |
| openalex/S34_RANK_MAIN__none/2000000--minus--openalex/S34_RANK_PB__none/2000000 | -6.317 [-6.825, -5.798] | -10.936 [-11.584, -10.273] | 2.783 [2.484, 3.099] |
| openalex/S34_RANK_MAIN__none/4000000--minus--openalex/S34_RANK_PB__none/4000000 | -6.956 [-7.472, -6.423] | -11.623 [-12.275, -10.946] | 2.785 [2.480, 3.092] |
| monet/S34_RANK_MAIN__none/2000000--minus--monet/S34_RANK_PB__none/2000000 | -4.264 [-5.011, -3.534] | -4.222 [-4.827, -3.599] | 1.069 [0.788, 1.361] |
| monet/S34_RANK_MAIN__none/4000000--minus--monet/S34_RANK_PB__none/4000000 | -4.821 [-5.575, -4.084] | -4.549 [-5.146, -3.936] | 1.045 [0.776, 1.323] |

Loss and size contrasts at the longer horizon use the same paired families. The full table preserves tradeoffs rather than reducing each model to one winning metric.

| Contrast | R0.1% difference [95%] | R1% difference [95%] | Tail10% difference [95%] |
| --- | ---: | ---: | ---: |
| openalex/S8_RANK_MAIN__none/2000000--minus--openalex/S8_MSE_MAIN__none/2000000 | -10.607 [-11.221, -9.979] | -13.628 [-14.385, -12.869] | 0.838 [0.441, 1.252] |
| openalex/S34_RANK_MAIN__none/2000000--minus--openalex/S34_MSE_MAIN__none/2000000 | -4.839 [-5.376, -4.310] | -5.117 [-5.848, -4.399] | 0.337 [0.007, 0.674] |
| openalex/S34_MSE_MAIN__none/2000000--minus--openalex/S8_MSE_MAIN__none/2000000 | -3.636 [-4.227, -3.042] | -2.816 [-3.499, -2.135] | -1.125 [-1.494, -0.760] |
| openalex/S34_RANK_MAIN__none/2000000--minus--openalex/S8_RANK_MAIN__none/2000000 | 2.132 [1.701, 2.560] | 5.695 [4.954, 6.447] | -1.626 [-2.041, -1.222] |
| openalex/S8_RANK_MAIN__none/4000000--minus--openalex/S8_MSE_MAIN__none/4000000 | -11.107 [-11.756, -10.457] | -13.885 [-14.653, -13.101] | 0.964 [0.555, 1.370] |
| openalex/S34_RANK_MAIN__none/4000000--minus--openalex/S34_MSE_MAIN__none/4000000 | -4.917 [-5.485, -4.375] | -5.438 [-6.170, -4.712] | 0.527 [0.192, 0.874] |
| openalex/S34_MSE_MAIN__none/4000000--minus--openalex/S8_MSE_MAIN__none/4000000 | -3.960 [-4.556, -3.354] | -2.876 [-3.581, -2.168] | -1.209 [-1.582, -0.837] |
| openalex/S34_RANK_MAIN__none/4000000--minus--openalex/S8_RANK_MAIN__none/4000000 | 2.230 [1.771, 2.674] | 5.571 [4.814, 6.312] | -1.646 [-2.061, -1.239] |
| monet/S8_RANK_MAIN__none/2000000--minus--monet/S8_MSE_MAIN__none/2000000 | -15.140 [-15.965, -14.325] | -6.582 [-7.238, -5.929] | 0.088 [-0.231, 0.410] |
| monet/S34_RANK_MAIN__none/2000000--minus--monet/S34_MSE_MAIN__none/2000000 | -15.798 [-16.637, -14.956] | -6.574 [-7.199, -5.933] | 0.708 [0.457, 0.960] |
| monet/S34_MSE_MAIN__none/2000000--minus--monet/S8_MSE_MAIN__none/2000000 | 0.741 [0.037, 1.465] | 0.898 [0.371, 1.437] | -1.117 [-1.408, -0.819] |
| monet/S34_RANK_MAIN__none/2000000--minus--monet/S8_RANK_MAIN__none/2000000 | 0.083 [-0.602, 0.758] | 0.907 [0.254, 1.569] | -0.496 [-0.827, -0.163] |
| monet/S8_RANK_MAIN__none/4000000--minus--monet/S8_MSE_MAIN__none/4000000 | -14.871 [-15.700, -14.051] | -6.294 [-6.932, -5.630] | 0.075 [-0.243, 0.394] |
| monet/S34_RANK_MAIN__none/4000000--minus--monet/S34_MSE_MAIN__none/4000000 | -15.547 [-16.385, -14.714] | -6.401 [-7.030, -5.771] | 0.767 [0.526, 1.012] |
| monet/S34_MSE_MAIN__none/4000000--minus--monet/S8_MSE_MAIN__none/4000000 | 0.659 [-0.060, 1.390] | 0.960 [0.422, 1.509] | -1.250 [-1.548, -0.954] |
| monet/S34_RANK_MAIN__none/4000000--minus--monet/S8_RANK_MAIN__none/4000000 | -0.016 [-0.687, 0.666] | 0.853 [0.197, 1.501] | -0.558 [-0.881, -0.239] |

The separately registered CPU diagnostic measures reconstruction in the fixed A-only teacher frame. Training and reference means use the full saved populations; only development sampling has a paired-family interval. A development/training difference is descriptive, not a causal identification of memorization.

| Longer / short reconstruction contrast | Full2M training MSE ratio | Development MSE ratio [95%] | 2M reference ratio | 4M reference ratio |
| --- | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_MAIN--over--openalex/S8_MSE_PB | 0.165625 | 1.564 [1.471, 1.663] | 1.67179 | 1.67332 |
| openalex/S8_RANK_MAIN--over--openalex/S8_RANK_PB | 0.663779 | 1.630 [1.548, 1.719] | 1.64248 | 1.64419 |
| openalex/S34_MSE_MAIN--over--openalex/S34_MSE_PB | 0.0163846 | 1.416 [1.343, 1.494] | 1.45601 | 1.45511 |
| openalex/S34_RANK_MAIN--over--openalex/S34_RANK_PB | 0.395953 | 1.335 [1.258, 1.433] | 1.32103 | 1.32206 |
| monet/S8_MSE_MAIN--over--monet/S8_MSE_PB | 0.0466362 | 1.283 [1.165, 1.419] | 1.23813 | 1.23596 |
| monet/S8_RANK_MAIN--over--monet/S8_RANK_PB | 0.451116 | 1.409 [1.327, 1.491] | 1.37089 | 1.36947 |
| monet/S34_MSE_MAIN--over--monet/S34_MSE_PB | 0.0062006 | 0.899 [0.841, 0.960] | 0.915072 | 0.913674 |
| monet/S34_RANK_MAIN--over--monet/S34_RANK_PB | 0.355942 | 1.108 [1.042, 1.178] | 1.0693 | 1.06712 |

[All absolute coarse estimates, six budgets and tails](main-learning.md) · [all paired differences](main-all-metrics.csv) · [full coordinate diagnostic](coordinate-diagnostic-learning.md). Per-result package bytes and warm CUDA request medians appear with every absolute result. Request inputs are canonical768-dimensional vectors plus the saved package; stored collections of source vectors, neighbor indexes and layouts are absent from placement. Encoder/PCA and shared runtime are outside the package count.

The gradient medians below cover32 fixed A-only diagnostic batches, not the full training distribution. The final audit replays the registered calibration batches without optimizer updates.

| Source / main fit | Package bytes | Warm singleton ms | Coefficient | Final weighted rank/coordinate gradient median (32 batches) | Clipped updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_MAIN | 8,580,181 | 4.657 | None | None | 0 |
| openalex/S8_RANK_MAIN | 8,580,181 | 4.785 | 0.10098159091637586 | 0.9695346018152335 | 0 |
| openalex/S34_MSE_MAIN | 34,132,693 | 4.919 | None | None | 0 |
| openalex/S34_RANK_MAIN | 34,132,693 | 4.811 | 0.053557671389477784 | 0.7845763397249639 | 0 |
| monet/S8_MSE_MAIN | 8,580,181 | 5.035 | None | None | 0 |
| monet/S8_RANK_MAIN | 8,580,181 | 4.940 | 0.06049404360918035 | 0.9566257990188525 | 0 |
| monet/S34_MSE_MAIN | 34,132,693 | 5.235 | None | None | 0 |
| monet/S34_RANK_MAIN | 34,132,693 | 5.032 | 0.06073586083291451 | 0.8386785704392385 | 1 |

The complete P2/D1 round charged2.393381 GPU-stage hours, including2.355513 full fit-stage hours. At the saved idle completion snapshot (`gsv:/data2/latent-basemap-research/coarse-20261109/main-completion-snapshot.json`), after D1 finished, the campaign totals are2.714155 GPU-stage,2.614497 fit-stage and5.621550 CPU-core hours. All eight fits, their persisted model/head/restart/package and6656/2M/4M coordinates passed the registered root post-run witnesses. Zero P2 numerical failures were recorded. These checks are not independent implementation certification.

All intervals are pointwise95% paired-family bootstrap intervals conditional on one fitted instance, without adjustment for exposed target/recipe selection. Fresh students have2M direct supervision and inherit a4M-trained teacher; this is not a matched-support causal comparison. Coarse recall measures recovery of the fixed15-neighbor source-truth mass at broad map budgets. No confirmation, seed robustness, navigation validation or general impossibility/plateau claim follows. Sealed rows255000+, confirmation sets and predecessor reserves remain closed.
