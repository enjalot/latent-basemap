# relations — root interpretation

The longer ranking fits reduce their finite training-bank surrogate, yet have worse unseen surrogate loss than their short versions in all eight size/source/reference cells, with paired intervals above zero. Against long MSE, long ranking has worse unseen surrogate in seven of eight cells; OpenAlex34MB at2M is unresolved. This supports a generalization problem for these tested recipes. There is also a metric-alignment mismatch: short ranking improves the unseen surrogate over short MSE in all four OpenAlex size/reference cells, while P1's paired primary recalls worsen there. Thus merely improving this surrogate need not improve coarse recall. Short MONET8.6MB surrogate differences are unresolved; short MONET34MB surrogate is worse. These observations are descriptive and metric/source/tier-specific, not a unique mechanism diagnosis. Training-bank and query/reference pair laws differ. All source-rank witness errors were zero; no evaluation graph is used for placement.

Intervals are unadjusted pointwise95% paired-family bootstrap intervals from4096 exposed development families. One fit per recipe; no seed-robustness, held-out confirmation, navigation or multiplicity-adjusted claim. Both sources use the same6656panels and2M/4Mreferences. Source-neighbor tables are training/evaluation artifacts only; placement reads canonical query vectors and a compact package.

Unseen surrogate differences (lower is better):

| Contrast | Difference [95% CI] |
| --- | ---: |
| openalex/S8_RANK_PB/2000000--minus--openalex/S8_MSE_PB/2000000 | -0.0207 [-0.0242, -0.0172] |
| openalex/S34_RANK_PB/2000000--minus--openalex/S34_MSE_PB/2000000 | -0.0127 [-0.0160, -0.0092] |
| openalex/S8_RANK_MAIN/2000000--minus--openalex/S8_RANK_PB/2000000 | 0.0862 [0.0797, 0.0929] |
| openalex/S8_RANK_MAIN/2000000--minus--openalex/S8_MSE_MAIN/2000000 | 0.0206 [0.0129, 0.0285] |
| openalex/S34_RANK_MAIN/2000000--minus--openalex/S34_RANK_PB/2000000 | 0.0593 [0.0538, 0.0648] |
| openalex/S34_RANK_MAIN/2000000--minus--openalex/S34_MSE_MAIN/2000000 | 0.0046 [-0.0020, 0.0112] |
| openalex/S8_RANK_PB/4000000--minus--openalex/S8_MSE_PB/4000000 | -0.0193 [-0.0225, -0.0161] |
| openalex/S34_RANK_PB/4000000--minus--openalex/S34_MSE_PB/4000000 | -0.0116 [-0.0148, -0.0084] |
| openalex/S8_RANK_MAIN/4000000--minus--openalex/S8_RANK_PB/4000000 | 0.0971 [0.0906, 0.1035] |
| openalex/S8_RANK_MAIN/4000000--minus--openalex/S8_MSE_MAIN/4000000 | 0.0312 [0.0238, 0.0387] |
| openalex/S34_RANK_MAIN/4000000--minus--openalex/S34_RANK_PB/4000000 | 0.0614 [0.0561, 0.0665] |
| openalex/S34_RANK_MAIN/4000000--minus--openalex/S34_MSE_MAIN/4000000 | 0.0103 [0.0040, 0.0164] |
| monet/S8_RANK_PB/2000000--minus--monet/S8_MSE_PB/2000000 | -0.0025 [-0.0057, 0.0009] |
| monet/S34_RANK_PB/2000000--minus--monet/S34_MSE_PB/2000000 | 0.0081 [0.0035, 0.0126] |
| monet/S8_RANK_MAIN/2000000--minus--monet/S8_RANK_PB/2000000 | 0.0516 [0.0450, 0.0583] |
| monet/S8_RANK_MAIN/2000000--minus--monet/S8_MSE_MAIN/2000000 | 0.0352 [0.0277, 0.0429] |
| monet/S34_RANK_MAIN/2000000--minus--monet/S34_RANK_PB/2000000 | 0.0243 [0.0181, 0.0307] |
| monet/S34_RANK_MAIN/2000000--minus--monet/S34_MSE_MAIN/2000000 | 0.0350 [0.0288, 0.0413] |
| monet/S8_RANK_PB/4000000--minus--monet/S8_MSE_PB/4000000 | -0.0029 [-0.0061, 0.0002] |
| monet/S34_RANK_PB/4000000--minus--monet/S34_MSE_PB/4000000 | 0.0088 [0.0048, 0.0128] |
| monet/S8_RANK_MAIN/4000000--minus--monet/S8_RANK_PB/4000000 | 0.0480 [0.0417, 0.0542] |
| monet/S8_RANK_MAIN/4000000--minus--monet/S8_MSE_MAIN/4000000 | 0.0332 [0.0258, 0.0405] |
| monet/S34_RANK_MAIN/4000000--minus--monet/S34_RANK_PB/4000000 | 0.0247 [0.0187, 0.0309] |
| monet/S34_RANK_MAIN/4000000--minus--monet/S34_MSE_MAIN/4000000 | 0.0378 [0.0312, 0.0445] |

Full diagnostic point estimates: [relations-learning.md](relations-learning.md). Package bytes and CUDA request latency for the underlying fits remain in [probes-learning.md](probes-learning.md) and [main-learning.md](main-learning.md). Numerical verification was performed by the root harness after execution; independent review is limited to registrations and scalar claims.
