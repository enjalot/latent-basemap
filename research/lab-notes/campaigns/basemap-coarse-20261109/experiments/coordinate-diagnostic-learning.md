# Fixed-frame reconstruction diagnostic

Adaptive descriptive readout after partial coarse outcomes were visible; fixed-frame normalized MSE, one fit per recipe. Pointwise paired-family intervals concern development sampling only and are not adjusted for exposed selection. Training/reference means are finite-population quantities. No causal mechanism or general plateau is identified.

MSE units are squared coordinate residuals divided by the A-only target RMS radius squared, averaged across three dimensions. They are not percentages.

| Source / recipe | Full2M training MSE | Development MSE [95%] | 2M reference MSE | 4M reference MSE |
| --- | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_PB | 0.006692611 | 0.009457676 [0.008754745, 0.01018045] | 0.009261108 | 0.009248332 |
| openalex/S8_RANK_PB | 0.01028578 | 0.01234522 [0.0115981, 0.01313774] | 0.01229353 | 0.01228661 |
| openalex/S34_MSE_PB | 0.005065745 | 0.009447137 [0.00873748, 0.01016878] | 0.00933663 | 0.009331317 |
| openalex/S34_RANK_PB | 0.008645103 | 0.01205421 [0.01130748, 0.0128229] | 0.01217294 | 0.01216404 |
| openalex/S8_MSE_MAIN | 0.001108467 | 0.01479402 [0.0137561, 0.01583771] | 0.01548262 | 0.01547546 |
| openalex/S8_RANK_MAIN | 0.006827491 | 0.02012105 [0.01884996, 0.02147289] | 0.02019184 | 0.02020147 |
| openalex/S34_MSE_MAIN | 8.300005e-05 | 0.013375 [0.01246926, 0.01433896] | 0.01359419 | 0.01357813 |
| openalex/S34_RANK_MAIN | 0.003423055 | 0.01608662 [0.01496031, 0.01740015] | 0.01608077 | 0.01608157 |
| monet/S8_MSE_PB | 0.004693311 | 0.007311329 [0.006581822, 0.008088475] | 0.007758433 | 0.007773997 |
| monet/S8_RANK_PB | 0.006215752 | 0.008080469 [0.007341364, 0.008865064] | 0.008776977 | 0.008797148 |
| monet/S34_MSE_PB | 0.003907597 | 0.007478734 [0.00672177, 0.008311704] | 0.008008612 | 0.008017421 |
| monet/S34_RANK_PB | 0.006634433 | 0.009228923 [0.00845746, 0.01006308] | 0.00981933 | 0.009838933 |
| monet/S8_MSE_MAIN | 0.0002188782 | 0.009382836 [0.008225476, 0.01074872] | 0.009605919 | 0.009608341 |
| monet/S8_RANK_MAIN | 0.002804028 | 0.01138435 [0.01032309, 0.01252602] | 0.01203228 | 0.01204745 |
| monet/S34_MSE_MAIN | 2.422946e-05 | 0.006722176 [0.006005299, 0.007521565] | 0.007328453 | 0.007325311 |
| monet/S34_RANK_MAIN | 0.002361472 | 0.01022346 [0.009318364, 0.01121082] | 0.01049983 | 0.01049932 |

Ratios are longer divided by matched short fit; values below1 indicate lower error. Training/reference ratios have no population-sampling interval.

| Comparison | Train ratio | Development ratio [95%] | 2M reference ratio | 4M reference ratio |
| --- | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_MAIN--over--openalex/S8_MSE_PB | 0.1656255 | 1.564234 [1.470662, 1.662669] | 1.671789 | 1.673325 |
| openalex/S8_RANK_MAIN--over--openalex/S8_RANK_PB | 0.6637793 | 1.629866 [1.54844, 1.718641] | 1.642477 | 1.644186 |
| openalex/S34_MSE_MAIN--over--openalex/S34_MSE_PB | 0.01638457 | 1.415773 [1.342834, 1.493778] | 1.456006 | 1.455114 |
| openalex/S34_RANK_MAIN--over--openalex/S34_RANK_PB | 0.3959531 | 1.334522 [1.258255, 1.432726] | 1.321027 | 1.322058 |
| monet/S8_MSE_MAIN--over--monet/S8_MSE_PB | 0.04663621 | 1.283328 [1.164642, 1.418777] | 1.238126 | 1.235959 |
| monet/S8_RANK_MAIN--over--monet/S8_RANK_PB | 0.4511164 | 1.408872 [1.326895, 1.491371] | 1.370891 | 1.369472 |
| monet/S34_MSE_MAIN--over--monet/S34_MSE_PB | 0.006200603 | 0.8988388 [0.8412239, 0.9598108] | 0.9150715 | 0.9136743 |
| monet/S34_RANK_MAIN--over--monet/S34_RANK_PB | 0.3559419 | 1.107764 [1.042038, 1.177946] | 1.069302 | 1.06712 |

All panel means, development/training gaps and ratios, paired differences, zero-denominator accounting, exact input/output bindings and bootstrap samples are retained under `gsv:/data2/latent-basemap-research/coarse-20261109/reports/coordinate-diagnostic`. No model was fitted or changed by this CPU diagnostic.
