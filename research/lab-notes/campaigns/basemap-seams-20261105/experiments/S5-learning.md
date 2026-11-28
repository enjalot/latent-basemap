# S5: leaving depth unanchored partly restores spread, with a limited retrieval benefit

Both sources completed all 4,096 additional updates per owner and their matched analyses. Constraining only XY restores some third-direction variation relative to full XYZ anchoring. MONET gains a small amount of tight recovery at 2M references, but that gain is unresolved at 4M. OpenAlex has no resolved tight-recovery change. The simple explanation that the full anchor loses detail only by compressing depth is therefore incomplete.

**What changed.** OCXY starts from the same original L1 weights as OC and OCA. It retains the frozen trunk, routing, overlap, fuzzy events, agreement coefficient, independent optimizers and complete horizon. All sixteen event chains match the controls. The new anchor penalizes common-frame XY displacement from the overview; z receives no direct anchor penalty. Fuzzy loss, agreement, shared hidden weights and weight decay can still move z. OC has agreement without an overview anchor; OCA anchors all XYZ coordinates.

The coefficient uses the same 128 training-only calibration batches and a 25% initial gradient-RMS budget. Matching that initial norm does not match later gradient cancellation, clipping or AdamW influence. This is a direction-allocation intervention, not an isolated causal test of variance as the quality mediator. OpenAlex did not have an established OCA tight-recovery loss to repair. No strength sweep or new promotion gate was introduced.

**Useful recovery.** The primary comparison is OCXY−OCA for the 3D hard map at 2M. All twelve new local/hard/blend × 2M/4M profiles, saved OC/OCA controls, six budgets and population roles remain available. Below, changes are percentage points with pointwise 95% paired-family intervals.

| Source | References | View | OCXY − OCA, B15 | OCXY − OC, B15 |
| --- | ---: | --- | --- | --- |
| openalex | 2M | local | 0.026 [-0.075, 0.127] | 0.003 [-0.117, 0.125] |
| openalex | 2M | hard | 0.023 [-0.078, 0.124] | 0.016 [-0.106, 0.138] |
| openalex | 2M | blend | 0.007 [-0.094, 0.107] | 0.042 [-0.081, 0.166] |
| openalex | 4M | local | 0.026 [-0.068, 0.120] | 0.003 [-0.103, 0.109] |
| openalex | 4M | hard | 0.033 [-0.060, 0.127] | 0.011 [-0.096, 0.117] |
| openalex | 4M | blend | -0.005 [-0.096, 0.088] | -0.034 [-0.140, 0.070] |
| monet | 2M | local | 0.186 [0.018, 0.355] | -0.151 [-0.353, 0.047] |
| monet | 2M | hard | 0.189 [0.021, 0.358] | -0.150 [-0.352, 0.049] |
| monet | 2M | blend | 0.151 [-0.018, 0.322] | -0.160 [-0.360, 0.041] |
| monet | 4M | local | -0.011 [-0.161, 0.138] | -0.192 [-0.368, -0.016] |
| monet | 4M | hard | -0.015 [-0.163, 0.135] | -0.195 [-0.371, -0.020] |
| monet | 4M | blend | -0.011 [-0.161, 0.137] | -0.133 [-0.309, 0.042] |

MONET’s 2M hard improvement over OCA is +0.189pp [0.021, 0.358], accompanied by a similar owner-local improvement. It is therefore not solely a change in foreign-window competition. At 4M that difference is −0.015pp [−0.163, 0.135], while OCXY loses 0.195pp [0.020, 0.371] relative to OC. The loss of statistical resolution between tiers is not itself a tested density interaction. OpenAlex intervals cross zero; this does not establish equivalence or preservation.

At 2M, OCXY−OCA hard B250/B2000/1% changes are −0.005/+0.116/−0.057pp on OpenAlex and +0.236/−0.062/−0.023pp on MONET. The tight MONET benefit therefore does not imply uniform improvement across search budgets. Zero-B15 changes are unresolved: +0.317pp [−0.610, 1.245] and −0.757pp [−1.733, 0.220], respectively. Against its own hard map, OCXY blending loses B15 on both sources: −0.125pp [−0.199, −0.055] and −0.148pp [−0.234, −0.067].

| Source | References | OCXY hard B15 / B250 / B2000 / 1%, % | Zero B15, % | Inverse90 median / p95 candidates |
| --- | ---: | --- | ---: | --- |
| openalex | 2M | 3.734 / 29.295 / 60.228 / 76.247 | 66.919 | 38,289 / 1,142,713 |
| openalex | 4M | 2.544 / 22.327 / 54.720 / 77.855 | 74.487 | 45,748 / 2,089,017 |
| monet | 2M | 11.040 / 59.735 / 83.581 / 90.254 | 39.038 | 646 / 932,854 |
| monet | 4M | 7.637 / 49.673 / 80.132 / 90.462 | 48.999 | 1,099 / 1,901,349 |

Global coverage is one; local coverage and unreachable inverse budgets remain explicit in the full profiles. The high zero rates and large global inverse-search tails still limit reliable tight-neighbor use. The 2M/4M profiles reuse fixed functions and coordinates but change current target identities, competition and fractional budgets. They do not isolate competitor pressure or represent insertion-induced coordinate movement.

![Quality and overview-plane placement](../figures/s5-plane-anchor-quality-placement.png)

**Directional mechanism.** The table reports medians of sixteen paired owner ratios at 2M in the common-frame hard map, rather than ratios of two medians. The minor eigenvalue is not necessarily the overview-normal z direction. Affine residual fraction measures variance unexplained by an affine function of the root coordinates; it is not neighbor recovery.

| Source | Comparison | z-centered variance ratio | Total variance ratio | Minor-eigenvalue ratio | Affine residual-fraction ratio | Owners with larger minor eigenvalue |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| openalex | OCXY / OCA | 1.1382 | 1.0045 | 1.0382 | 1.0238 | 12/16 |
| openalex | OCXY / OC | 0.8899 | 1.1022 | 0.9360 | 0.7973 | 3/16 |
| monet | OCXY / OCA | 1.2487 | 1.0020 | 1.0739 | 1.0265 | 12/16 |
| monet | OCXY / OC | 0.8109 | 1.1121 | 0.8620 | 0.7194 | 4/16 |

Compared with OCA, z variance rises roughly 14% on OpenAlex and 25% on MONET, while total variance is almost unchanged. Minor variance increases in 12/16 owners for each source. Against OC, however, median z and minor variance remain smaller. The complete 4M moments show the same broad pattern. This partial restoration and the limited quality response weaken a one-variable compression account; they do not identify optimization, representation or exposure as the alternative cause. These full-population moments are descriptive, with no training-seed or causal interval.

![Directional spread by original owner](../figures/s5-plane-anchor-directional-spread.png)

**Placement and seams.** On development queries, OCXY hard movement from inherited L1 has median/p95 0.0945/0.3038 root RMS on OpenAlex and 0.1001/0.3068 on MONET. Overview displacement has median/p95 0.1134/0.3714 and 0.1265/0.3997. These are changes between fitted model versions, not movement caused by adding references. All XY, normal-z, signed-z, pair-distance and role/band distributions are retained.

The same 64 preselected synthetic paths per source retain the original source inputs, features and crossing brackets. These are not natural crossing frequencies or evidence of continuity. Final-bracket hard gaps remain substantial, particularly in MONET’s tail:

| Source | Arm | Hard final gap median / p95, root RMS | Blend final gap p95 | Blend maximum coarse-step motion median / p95 |
| --- | --- | --- | ---: | --- |
| openalex | OC | 0.09875 / 0.37081 | 3.78e-07 | 0.00769 / 0.20442 |
| openalex | OCA | 0.07589 / 0.30847 | 3.74e-07 | 0.00660 / 0.18704 |
| openalex | OCXY | 0.08585 / 0.30514 | 3.68e-07 | 0.00783 / 0.18415 |
| monet | OC | 0.15125 / 0.64325 | 2.82e-06 | 0.08919 / 0.63487 |
| monet | OCA | 0.11849 / 0.68857 | 2.9e-06 | 0.07956 / 0.64485 |
| monet | OCXY | 0.12689 / 0.69594 | 2.96e-06 | 0.08061 / 0.64552 |

Plane-only anchoring does not repair MONET’s hard-switch tail. Blending removes the large sampled final switch under all three arms, while finite coarse motion and the separate retrieval penalty persist. A small bracket gap is not enough to prefer an application map.

![Finite path and final crossing behavior](../figures/s5-plane-anchor-crossing-tails.png)

**Serving and cost.** The existing eager implementation computes local, hard and blend outputs together. Its 64-point sequential batch-one median is 5.292ms on OpenAlex and 6.130ms on MONET after 16 warmups; this includes Python/CPU routing and transfers. The 4M reference loop takes 13.666s/14.854s in total, of which the OCXY three-output calculation is 9.143s/9.567s. These are combined-call observations, not isolated mode latency, an optimized implementation bound or a deployment service guarantee. F4 uses a different measured single-mode protocol, so these numbers should not be presented as a controlled architectural speed ratio.

**Certainty and remaining alternatives.** The primary 4,096 development queries are previously exposed exploratory families, unseen by the A-trained trunk/heads. Fitted A/B/C (512 each) and calibration (1,024) retain separate results; B/C are unseen by this A model. MONET retains inherited 6M PCA with a known 8M PCA/trunk-support union; upstream encoder exposure is unknown. No confirmation or reserve was opened. Quality intervals use the frozen 65,536 paired-family resamples, conditional on these fits, populations and calibration choices. They are pointwise, not simultaneous, seed-robustness, causal-mediation or universal-representation bounds. This is a 3D study and makes no new 2D claim.

| Judgment | Scoped conclusion |
| --- | --- |
| Validity | Both complete horizons and all registered quality, geometry, moments, paths and serving consumers finished. Exact event matching is retained. Repaired implementation defects and their costs remain in the record. |
| Mechanism | Removing the direct depth anchor partly restores directional spread. That change is insufficient to explain useful detail across both sources and densities. |
| Utility | A small MONET 2M improvement over full anchoring coexists with unresolved 4M benefit, a 4M loss versus agreement alone, hard seam tails and a blending quality cost. |
| Promotion | Unassessed; no new advancement gate or family rejection. |

**Next discriminating observation.** Do not tune this anchor merely to restore more z variance. A separately controlled change in relationship supervision or learned capacity that improves local ordering and global zero/tail behavior would be more informative. A recovery gain without restored variance would weaken compression as the necessary mediator; restored variance without recovery already warns against treating spread as utility. Genuine sharing across learned levels remains untested by this single-detail-level study.

The settled S5 task receipts total **0.2206 GPU-stage hours and 1.1812 CPU-core hours**. Registration, publication and reviews settle separately; inherited control production is attributed without charging it twice.

[Registration](../registrations/S5-v1.json) · [Clarification](../registrations/S5-clarification-v1.json) · [Frozen inputs](../registrations/S5-input-bindings-v1.json) · [Full source artifacts](/data2/latent-basemap-research/seams-20261105/plane-anchor/) · [Resource accounting](/data2/latent-basemap-research/seams-20261105/reports/resource-accounting.json). Independent review of this completed interpretation is pending.
