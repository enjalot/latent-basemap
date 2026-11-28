# Teacher-pair continuation: interpretation

Written November 07, 2026, 12:59 PM EST, after both registered sources and all consumers completed.

The tested distance-ratio loss did not meet the registered joint B15/teacher-retention improvement rule against its matched MSE continuation. Every primary B15 and teacher-retention difference has a pointwise 95% interval containing zero. B2000 improved by small amounts in all four source/tier cells, with all four intervals above zero. These results reject promotion of this recipe on tight detail; they do not establish equivalence or reject neighborhood objectives as a family.

All results here are fine64/global/development, conditional on the exposed, adaptively selected P16_U16 checkpoint and this fitted seed. Percentages use mass15; contrasts are percentage points. The 8,192 paired whole-family bootstrap draws are the frozen campaign draws, not new confirmation or selection-adjusted intervals.

| Dataset / refs | Contrast | B15, pp [95%] | Teacher retention, pp [95%] | B2000, pp [95%] |
| --- | --- | ---: | ---: | ---: |
| openalex / 2M | PAIR_CONT − MSE_CONT | -0.008138 [-0.042318, 0.026042] | -0.001628 [-0.029297, 0.027669] | 0.131836 [0.076497, 0.188802] |
| openalex / 2M | MSE_CONT − P16_U16 | -0.040690 [-0.079753, -0.001628] | -0.013021 [-0.047201, 0.024414] | -0.069987 [-0.146484, 0.006510] |
| openalex / 2M | PAIR_CONT − P16_U16 | -0.048828 [-0.087891, -0.009766] | -0.014648 [-0.048828, 0.021159] | 0.061849 [-0.014648, 0.138346] |
| openalex / 4M | PAIR_CONT − MSE_CONT | -0.001628 [-0.027669, 0.022786] | -0.013021 [-0.039062, 0.013021] | 0.131836 [0.065104, 0.198568] |
| openalex / 4M | MSE_CONT − P16_U16 | 0.003255 [-0.026042, 0.032552] | 0.014648 [-0.016276, 0.045573] | -0.058594 [-0.138346, 0.019531] |
| openalex / 4M | PAIR_CONT − P16_U16 | 0.001628 [-0.029297, 0.032552] | 0.001628 [-0.027669, 0.029297] | 0.073242 [-0.011393, 0.156250] |
| monet / 2M | PAIR_CONT − MSE_CONT | 0.003255 [-0.061849, 0.068359] | 0.050456 [-0.013021, 0.113932] | 0.193685 [0.115560, 0.273438] |
| monet / 2M | MSE_CONT − P16_U16 | -0.032552 [-0.104167, 0.040690] | 0.042318 [-0.026042, 0.110677] | 0.016276 [-0.066732, 0.100911] |
| monet / 2M | PAIR_CONT − P16_U16 | -0.029297 [-0.102539, 0.045573] | 0.092773 [0.021159, 0.166016] | 0.209961 [0.113932, 0.304362] |
| monet / 4M | PAIR_CONT − MSE_CONT | 0.004883 [-0.048828, 0.060221] | 0.050456 [-0.003255, 0.102539] | 0.239258 [0.157878, 0.320638] |
| monet / 4M | MSE_CONT − P16_U16 | 0.008138 [-0.053711, 0.069987] | 0.004883 [-0.052083, 0.063477] | 0.066732 [-0.032552, 0.164388] |
| monet / 4M | PAIR_CONT − P16_U16 | 0.013021 [-0.052083, 0.079753] | 0.055339 [-0.003255, 0.115560] | 0.305990 [0.196940, 0.411784] |

Both continuations lose OpenAlex 2M B15 against their starting checkpoint, with intervals below zero. MONET PAIR_CONT raises 2M teacher retention and B2000 at both tiers against the start, but does not resolve a B15 gain. The starting-checkpoint contrasts are part of the result; relative B2000 gains against a continuation are not sufficient for adopting a new product.

Both arms start from the same selected checkpoint within source, reset Adam and run all 131,072 additional updates. The pair arm retains coordinate MSE and unchanged coarse steps, but evaluates two extra endpoints on fine steps; it is update matched, not FLOP matched. Calibration used only the frozen A-only teacher graph and original event stream. Both lambdas hit the preregistered lower clip at 1e-5 (raw median ratios: OpenAlex 7.882422e-6; MONET 8.814537e-6). The clip and achieved gradient ratios remain recorded. This was one fixed calibration policy, not evidence of an optimal coefficient.

All four fits reached their full horizons. The post-run saved-head, coordinate/rank, calibration arithmetic and continuation-counter checks passed in manager-run verification; these are implementation checks, not independent scientific replication. No failed numerical task was recorded through this round.

[Full point estimates, intervals and all six budgets](pair-learning.md). [Pre-outcome recipe](../registrations/pair-v1.md). [Selection and cost admission](../decisions/04-selected-pair-round.md).
