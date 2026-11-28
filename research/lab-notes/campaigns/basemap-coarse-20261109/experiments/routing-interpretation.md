# routing — root interpretation

Blending improves R0.1% and R1% and reduces Tail10% relative to hard routing in all four source/reference cells, with every paired interval beneficial. It uses the same fitted weights. Against the global S8_MSE_PB control, blending has better OpenAlex R0.1%, unresolved OpenAlex R1%, and worse OpenAlex tails; MONET is worse on all three metrics. The global control has higher common utility(.689665 versus.685078 blend and.680284 hard). Keep global placement for the next fits. The routed/global comparison also changes parameter allocation and initialization shape; it is not a pure causal routing comparison. Query non-boundary coordinates are held fixed by the inference rule, but changed reference coordinates can affect their recall. Boundary counts are descriptive, not boundary-conditional quality claims.

Intervals are unadjusted pointwise95% paired-family bootstrap intervals from4096 exposed development families. One fit per recipe; no seed-robustness, held-out confirmation, navigation or multiplicity-adjusted claim. Both sources use the same6656panels and2M/4Mreferences. Source-neighbor tables are training/evaluation artifacts only; placement reads canonical query vectors and a compact package.

Selected paired contrasts, percentage points:

| Contrast | R0.1% | R1% | Tail10% |
| --- | ---: | ---: | ---: |
| openalex/ROUTED_S8_MSE_PB__hard/2000000--minus--openalex/S8_MSE_PB__none/2000000 | 0.1318 [-0.4020, 0.6836] | -0.9017 [-1.3623, -0.4395] | 0.5452 [0.3223, 0.7699] |
| openalex/ROUTED_S8_MSE_PB__hard/4000000--minus--openalex/S8_MSE_PB__none/4000000 | 0.1188 [-0.4655, 0.7080] | -1.0384 [-1.5218, -0.5648] | 0.4574 [0.2458, 0.6755] |
| openalex/ROUTED_S8_MSE_PB__blend/2000000--minus--openalex/S8_MSE_PB__none/2000000 | 0.6885 [0.1481, 1.2321] | -0.2197 [-0.6706, 0.2279] | 0.2913 [0.0911, 0.4932] |
| openalex/ROUTED_S8_MSE_PB__blend/2000000--minus--openalex/ROUTED_S8_MSE_PB__hard/2000000 | 0.5566 [0.3678, 0.7454] | 0.6820 [0.4883, 0.8757] | -0.2539 [-0.3564, -0.1514] |
| openalex/ROUTED_S8_MSE_PB__blend/4000000--minus--openalex/S8_MSE_PB__none/4000000 | 0.6592 [0.0765, 1.2370] | -0.2344 [-0.7161, 0.2279] | 0.2148 [0.0212, 0.4183] |
| openalex/ROUTED_S8_MSE_PB__blend/4000000--minus--openalex/ROUTED_S8_MSE_PB__hard/4000000 | 0.5404 [0.3418, 0.7357] | 0.8040 [0.6104, 0.9945] | -0.2425 [-0.3516, -0.1335] |
| monet/ROUTED_S8_MSE_PB__hard/2000000--minus--monet/S8_MSE_PB__none/2000000 | -1.8245 [-2.5521, -1.0872] | -1.9043 [-2.4268, -1.3753] | 0.4411 [0.2083, 0.6803] |
| monet/ROUTED_S8_MSE_PB__hard/4000000--minus--monet/S8_MSE_PB__none/4000000 | -1.8978 [-2.6530, -1.1377] | -2.0850 [-2.5960, -1.5788] | 0.4118 [0.1823, 0.6494] |
| monet/ROUTED_S8_MSE_PB__blend/2000000--minus--monet/S8_MSE_PB__none/2000000 | -1.2777 [-1.9954, -0.5566] | -1.3428 [-1.8571, -0.8285] | 0.2425 [0.0260, 0.4639] |
| monet/ROUTED_S8_MSE_PB__blend/2000000--minus--monet/ROUTED_S8_MSE_PB__hard/2000000 | 0.5469 [0.3548, 0.7373] | 0.5615 [0.3809, 0.7471] | -0.1986 [-0.3044, -0.0928] |
| monet/ROUTED_S8_MSE_PB__blend/4000000--minus--monet/S8_MSE_PB__none/4000000 | -1.3151 [-2.0605, -0.5729] | -1.4697 [-1.9727, -0.9668] | 0.2441 [0.0163, 0.4736] |
| monet/ROUTED_S8_MSE_PB__blend/4000000--minus--monet/ROUTED_S8_MSE_PB__hard/4000000 | 0.5827 [0.3825, 0.7829] | 0.6152 [0.4313, 0.8057] | -0.1676 [-0.2702, -0.0667] |

Full point estimates, package bytes and CUDA request latency: [routing-learning.md](routing-learning.md). Numerical verification was performed by the root harness after execution; independent review is limited to registrations and scalar claims.

Boundary census under the registered inclusive log(3) rule. These are exact counts of the evaluated rows, with no population-uncertainty interval or boundary-conditional quality claim.

| Source | Universe | Rows | Boundary rows | Boundary share |
| --- | --- | ---: | ---: | ---: |
| openalex | query/dev | 4,096 | 1,186 | 28.955% |
| openalex | query/fitted_A | 512 | 157 | 30.664% |
| openalex | query/fitted_B | 512 | 174 | 33.984% |
| openalex | query/fitted_C | 512 | 165 | 32.227% |
| openalex | query/calibration | 1,024 | 302 | 29.492% |
| openalex | query/6656 | 6,656 | 1,984 | 29.808% |
| openalex | train/2000000 | 2,000,000 | 606,059 | 30.303% |
| openalex | reference/2000000 | 2,000,000 | 605,907 | 30.295% |
| openalex | reference/4000000 | 4,000,000 | 1,213,420 | 30.335% |
| monet | query/dev | 4,096 | 1,013 | 24.731% |
| monet | query/fitted_A | 512 | 113 | 22.070% |
| monet | query/fitted_B | 512 | 107 | 20.898% |
| monet | query/fitted_C | 512 | 122 | 23.828% |
| monet | query/calibration | 1,024 | 253 | 24.707% |
| monet | query/6656 | 6,656 | 1,608 | 24.159% |
| monet | train/2000000 | 2,000,000 | 477,851 | 23.893% |
| monet | reference/2000000 | 2,000,000 | 481,197 | 24.060% |
| monet | reference/4000000 | 4,000,000 | 961,956 | 24.049% |
