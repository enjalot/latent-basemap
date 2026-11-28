# Final adaptive horizon:64× capacity and8× updates

November 07, 2026, 05:05 PM EST. Both complete fresh fits and all post-outcome checks have finished.

The P64_U8−P64_U4 contrast raises B15 and teacher retention together at both MONET reference tiers. OpenAlex has no resolved tight-detail gain at either tier; its4M B2000 declines. Thus training length still helps MONET at the largest tested capacity. The OpenAlex result is consistent with diminishing gains over this interval, without establishing equivalence or a formal plateau.

| Dataset / refs | B15 change, pp [95%] | Retention change, pp [95%] | B2000 change, pp [95%] |
| --- | ---: | ---: | ---: |
| openalex / 2M | -0.041 [-0.122, 0.046] | 0.037 [-0.041, 0.117] | -0.254 [-0.592, 0.085] |
| openalex / 4M | 0.000 [-0.070, 0.073] | 0.020 [-0.041, 0.078] | -0.369 [-0.731, -0.008] |
| monet / 2M | 0.342 [0.186, 0.501] | 0.273 [0.132, 0.412] | 1.169 [0.768, 1.572] |
| monet / 4M | 0.156 [0.041, 0.272] | 0.133 [0.033, 0.233] | 1.395 [0.936, 1.857] |

The full contextual comparisons against P64_U1, the original selected P16_U16 and fresh P1_U1 are retained in [wide-u8-learning.md](wide-u8-learning.md). Against P16_U16, the final model has resolved B15 gains in OpenAlex4M and both MONET tiers, but not OpenAlex2M; joint B15/retention gains hold in the two4M cells. That comparison changes both width and horizon. No P16_U8 cell exists, so it cannot identify a fixed-U8 width effect.

P64_U8 closes only3.038–12.109% of the original dense-teacher-minus-C2 B15 gap across the four cells. Every paired ratio denominator was positive. All absolute gaps and intervals remain in [final-gap-learning.md](final-gap-learning.md). OpenAlex2M P64_U4 has a higher B15 point estimate than U8, so the final horizon is not a uniformly best product.

All claims use fine64/global/development, mass15 recovery/retention, percentage-point differences and the inherited8,192 paired whole-family draws. They are conditional on one fitted seed and exposed adaptive data, not selection-adjusted, simultaneous, seed-robust or confirmation evidence. Length changes the update count and full cosine schedule together. Native teacher layouts remain training targets; serving retains the frozen learned router without source-neighbor lookup.

All28 full fits are retained. Total useful fitting-stage time is6.805383h, total GPU-stage time7.088603h, numerical CPU-core time9.508824h. All456 numerical tasks completed with zero failures; manager-run post-outcome persistence, optimizer/init, serving, coordinate and rank checks passed. Independent scientific claims review is requested separately; these checks are not independent replication.
