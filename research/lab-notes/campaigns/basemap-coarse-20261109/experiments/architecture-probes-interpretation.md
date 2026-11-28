# architecture-probes — root interpretation

At both package sizes, residual bodies improve R0.1% and R1% over matched shallow probes in all four source/reference cells; tails worsen in all four. Within the residual family,34MB improves both recalls over8.6MB in all four cells, while tail differences remain unresolved. Neither size meets the strict win against UC_W2048_D3: both recalls remain worse throughout; OpenAlex tails are worse and MONET tail differences are unresolved. The common utility selects RES34_MSE_PB(.812854 versus.788976 for RES8), still below the existing14.19MB export(.830782) and the M1target(.837241). Architecture, activation, depth and initialization shape change together. The large, resolved recall gain motivates longer residual MSE fits and residual ranking cost probes; it does not justify declaring a general capacity plateau from the earlier shallow fits.

Intervals are unadjusted pointwise95% paired-family bootstrap intervals from4096 exposed development families. One fit per recipe; no seed-robustness, held-out confirmation, navigation or multiplicity-adjusted claim. Both sources use the same6656panels and2M/4Mreferences. Source-neighbor tables are training/evaluation artifacts only; placement reads canonical query vectors and a compact package.

Selected paired contrasts, percentage points:

| Contrast | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/RES8_MSE_PB__none/2000000--minus--openalex/S8_MSE_PB__none/2000000 | 20.3809 [19.6012, 21.1719] | 4.9202 [4.3034, 5.5322] | 2.6416 [2.3226, 2.9769] |
| openalex/RES8_MSE_PB__none/4000000--minus--openalex/S8_MSE_PB__none/4000000 | 20.8382 [20.0130, 21.6520] | 4.3262 [3.6914, 4.9495] | 2.6351 [2.3079, 2.9769] |
| monet/RES8_MSE_PB__none/2000000--minus--monet/S8_MSE_PB__none/2000000 | 32.9313 [32.0036, 33.8656] | 5.4590 [4.8096, 6.0986] | 0.8301 [0.5241, 1.1247] |
| monet/RES8_MSE_PB__none/4000000--minus--monet/S8_MSE_PB__none/4000000 | 32.0589 [31.1230, 33.0306] | 5.1855 [4.5378, 5.8350] | 0.8203 [0.5046, 1.1214] |
| openalex/RES34_MSE_PB__none/2000000--minus--openalex/S34_MSE_PB__none/2000000 | 28.9453 [28.1266, 29.7591] | 6.2630 [5.6738, 6.8441] | 2.2461 [1.9238, 2.5781] |
| openalex/RES34_MSE_PB__none/4000000--minus--openalex/S34_MSE_PB__none/4000000 | 29.6175 [28.7842, 30.4557] | 6.0075 [5.3988, 6.6113] | 2.3258 [1.9938, 2.6676] |
| monet/RES34_MSE_PB__none/2000000--minus--monet/S34_MSE_PB__none/2000000 | 38.5254 [37.5553, 39.4727] | 6.7041 [6.0840, 7.3324] | 0.6331 [0.3434, 0.9212] |
| monet/RES34_MSE_PB__none/4000000--minus--monet/S34_MSE_PB__none/4000000 | 37.8109 [36.8311, 38.7695] | 6.3607 [5.7357, 7.0003] | 0.6787 [0.3857, 0.9701] |
| openalex/RES34_MSE_PB__none/2000000--minus--openalex/RES8_MSE_PB__none/2000000 | 7.7441 [7.1224, 8.3545] | 1.1523 [0.6901, 1.6243] | -0.0358 [-0.3369, 0.2653] |
| openalex/RES34_MSE_PB__none/4000000--minus--openalex/RES8_MSE_PB__none/4000000 | 7.8841 [7.2380, 8.5189] | 1.3102 [0.8301, 1.8083] | -0.0309 [-0.3467, 0.2816] |
| monet/RES34_MSE_PB__none/2000000--minus--monet/RES8_MSE_PB__none/2000000 | 4.4548 [3.8818, 5.0016] | 0.8171 [0.4281, 1.2093] | -0.1074 [-0.3581, 0.1497] |
| monet/RES34_MSE_PB__none/4000000--minus--monet/RES8_MSE_PB__none/4000000 | 4.4255 [3.8639, 4.9821] | 0.6201 [0.2214, 1.0140] | -0.0716 [-0.3337, 0.1937] |

Full point estimates, package bytes and CUDA request latency: [architecture-probes-learning.md](architecture-probes-learning.md). Numerical verification was performed by the root harness after execution; independent review is limited to registrations and scalar claims.
