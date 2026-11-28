# Adaptive64×,4×-update interpretation

November 07, 2026, 02:39 PM EST. Both complete fits and registered consumers are available.

Increasing P64 training from U1 to U4 raises B15 and teacher retention together with positive paired lower bounds in all four primary source/tier cells. At fixed U4, P64−P16 has a joint gain only in OpenAlex2M: OpenAlex4M B15 improves but retention remains unresolved, and both MONET tight-detail contrasts remain unresolved. B2000 improves with width in both OpenAlex tiers and MONET4M; MONET2M is unresolved. These statements do not infer a formal width-by-length interaction or equivalence from differing significance statuses.

| Dataset / refs | Contrast | B15, pp [95%] | Retention, pp [95%] | B2000, pp [95%] |
| --- | --- | ---: | ---: | ---: |
| openalex / 2M | P64_U4 − P16_U4 | 0.109049 [0.024414, 0.192057] | 0.092773 [0.014648, 0.172526] | 0.712891 [0.291341, 1.134440] |
| openalex / 2M | P64_U4 − P64_U1 | 0.148112 [0.063477, 0.232747] | 0.135091 [0.053711, 0.216471] | 2.999674 [2.542318, 3.452148] |
| openalex / 2M | P64_U4 − P16_U16 | 0.113932 [0.026042, 0.203451] | 0.096029 [0.014648, 0.177409] | 2.128906 [1.689453, 2.569987] |
| openalex / 4M | P64_U4 − P16_U4 | 0.081380 [0.014648, 0.148112] | 0.055339 [-0.003255, 0.115560] | 0.735677 [0.284831, 1.197917] |
| openalex / 4M | P64_U4 − P64_U1 | 0.087891 [0.019531, 0.154622] | 0.100911 [0.043945, 0.159505] | 2.976888 [2.514648, 3.452148] |
| openalex / 4M | P64_U4 − P16_U16 | 0.074870 [0.006510, 0.141602] | 0.096029 [0.039062, 0.152995] | 2.115885 [1.647135, 2.584635] |
| monet / 2M | P64_U4 − P16_U4 | 0.065104 [-0.086263, 0.219727] | -0.011393 [-0.146484, 0.125326] | 0.452474 [-0.006510, 0.916341] |
| monet / 2M | P64_U4 − P64_U1 | 0.704753 [0.559896, 0.851237] | 0.621745 [0.496419, 0.745443] | 6.731771 [6.145833, 7.325846] |
| monet / 2M | P64_U4 − P16_U16 | -0.074870 [-0.231120, 0.078125] | -0.175781 [-0.317383, -0.037435] | -0.317383 [-0.818685, 0.188802] |
| monet / 4M | P64_U4 − P16_U4 | 0.068359 [-0.045573, 0.183919] | 0.011393 [-0.086263, 0.112305] | 0.909831 [0.377604, 1.464844] |
| monet / 4M | P64_U4 − P64_U1 | 0.431315 [0.325521, 0.541992] | 0.361328 [0.275065, 0.449219] | 8.880208 [8.245443, 9.542643] |
| monet / 4M | P64_U4 − P16_U16 | 0.109049 [-0.006510, 0.224609] | -0.027669 [-0.126953, 0.074870] | -0.141602 [-0.724284, 0.457357] |

Against the original selected P16_U16, P64_U4 improves both tight metrics at both OpenAlex tiers but has a resolved MONET2M teacher-retention loss. MONET B15 differences against that selected comparator remain unresolved. Thus the larger model is not a uniform replacement. The complete baseline comparisons and all six budgets remain in [wide-u4-learning.md](wide-u4-learning.md).

All claims use fine64/global/development, mass15 percentages and percentage-point changes, with the frozen8,192 paired whole-family draws. Intervals condition on one fitted seed and adaptively exposed development data; they do not establish selection-adjusted coverage, confirmation or a unique mechanism. Neither the original-conditioned head readout nor route strata selected the next fit.

Measured fit stages: OpenAlex 2013.174953s; MONET 2017.090644s. Optimizer loops: 2004.744376s / 2007.541543s. Manager-run post-outcome persistence, serving and rank witnesses passed; no failed numerical task is recorded.
