# S7: this cross-window objective sacrifices local ordering and global recovery

Adding existing cross-window positive relationships to the wide shared map made tight retrieval worse on both datasets, in both 2D and 3D, at both 2M and 4M references. The same-work owned-relationship control is the relevant comparison. Losses already occur within the frozen owner window in six of eight source/dimension/population cells; global competition increases the deficit. The two OpenAlex 2D local contrasts remain unresolved. This narrows the problem from “the shared function merely lacks cross-window edges” to how those relationships interact with local ordering, geometry and optimization. It is evidence against this specific mixture and horizon, not against cross-window supervision as a family.

**What was tested.** Eight continuations start from the corresponding F4 width-1281 shared function: two sources × two output dimensions × OWN/CROSS. Every continuation completes 4,096 additional updates, reaching 20,480 total. Each update preserves the original 16-owner base batches and adds 64 eligible anchors per owner. OWN chooses a within-owner positive; CROSS chooses a cross-owner positive. The anchors, five uniform global negatives, endpoint work, parent checkpoint, restored AdamW history and base random streams are paired. Both conditional positives are drawn so the negative exclusion set is identical; an unused counterfactual positive is not counted as supervised. Existing edge weights and the frozen anchor-owner radius remain in the objective. The loss mixture is 80% original base and 20% added events.

This is not an isolated edge-label intervention: weights, difficulty, gradients and clipping can differ between OWN and CROSS. OWN versus the parent also changes the anchor law, negative pool and mixture, so it is not a pure longer-training control. All original source exposures and unique supervised edges, complete quarter traces, checkpoint identities and exact paired event chains are retained. No protected confirmation data were read.

**Complete primary contrast.** CROSS minus OWN, in percentage points. B15 means true-neighbor mass recovered among 15 map candidates. Intervals are paired family-bootstrap 95% intervals conditional on these fitted models and exposed development queries; they are pointwise, not simultaneous or seed/draw uncertainty. Coverage and the full six-budget profile are retained separately.

| Source | D | References | Candidates | ΔB15 [95% interval] | ΔB250 | ΔB2000 | Δ1% | Δzero B15 |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| openalex | 2 | 2M | owned | -0.1074 [-0.2246, +0.0081] | -1.751 | -2.816 | +0.384 | +1.025 |
| openalex | 2 | 2M | global | -0.3809 [-0.4736, -0.2897] | -5.399 | -16.165 | -6.432 | +4.639 |
| openalex | 2 | 4M | owned | -0.0830 [-0.1742, +0.0081] | -1.255 | -3.138 | +0.474 | +1.001 |
| openalex | 2 | 4M | global | -0.2376 [-0.3076, -0.1693] | -3.483 | -13.861 | -6.105 | +3.027 |
| openalex | 3 | 2M | owned | -0.3239 [-0.5046, -0.1449] | -1.945 | -1.012 | +0.771 | +1.587 |
| openalex | 3 | 2M | global | -1.1149 [-1.2874, -0.9424] | -7.747 | -9.925 | -2.114 | +8.374 |
| openalex | 3 | 4M | owned | -0.3548 [-0.5062, -0.2051] | -1.629 | -1.829 | +0.711 | +2.490 |
| openalex | 3 | 4M | global | -0.8643 [-1.0075, -0.7227] | -6.043 | -10.812 | -1.825 | +7.495 |
| monet | 2 | 2M | owned | -1.2500 [-1.5023, -0.9993] | -8.488 | -4.766 | -0.093 | +7.227 |
| monet | 2 | 2M | global | -3.0452 [-3.2910, -2.8027] | -25.062 | -27.866 | -5.218 | +21.606 |
| monet | 2 | 4M | owned | -0.6689 [-0.8561, -0.4818] | -6.623 | -7.030 | -0.050 | +5.371 |
| monet | 2 | 4M | global | -1.7790 [-1.9515, -1.6081] | -18.944 | -31.048 | -4.647 | +16.162 |
| monet | 3 | 2M | owned | -1.7399 [-2.0703, -1.4111] | -6.079 | -2.367 | +0.397 | +6.909 |
| monet | 3 | 2M | global | -4.6012 [-4.9528, -4.2562] | -18.874 | -13.018 | -2.575 | +19.653 |
| monet | 3 | 4M | owned | -1.0856 [-1.3688, -0.8040] | -5.623 | -3.813 | +0.376 | +6.104 |
| monet | 3 | 4M | global | -3.1006 [-3.3887, -2.8158] | -16.676 | -15.674 | -2.321 | +17.163 |

The largest 2M global 3D difference is MONET: −4.6012 pp B15 and +19.6533 pp zero recovery. OpenAlex is −1.1149 pp and +8.3740 pp. These are large costs relative to the already modest absolute tight recovery. Broad recovery also decreases globally. Some owned 1% changes are positive; a single scalar winner would hide this tradeoff.

![Matched local and global recovery](../figures/s7-relational-local-global.png)

**Absolute operating range.** The table shows the complete global roster for the new continuations. All development panels have 4,096 queries. Coverage is one globally; owner-restricted coverage is smaller and is retained in the source profiles. Inverse90 is the map budget needed to recover 90% of the true-neighbor mass; its median/p95 below are descriptive quantiles, not confidence bounds.

| Source | D | Refs | Arm | B15 / B250 / B2000 / 1% (%) | Zero B15 (%) | Inverse90 median / p95 | Mean source excess |
| --- | ---: | --- | --- | --- | ---: | --- | ---: |
| openalex | 2 | 2M | OWN | 0.802 / 11.066 / 43.748 / 72.633 | 89.966 | 60389 / 1283808 | 0.27780 |
| openalex | 2 | 2M | CROSS | 0.422 / 5.667 / 27.583 / 66.201 | 94.604 | 86345 / 1193096 | 0.33928 |
| openalex | 2 | 4M | OWN | 0.493 / 6.919 / 32.835 / 74.585 | 93.652 | 74298 / 2515980 | 0.30002 |
| openalex | 2 | 4M | CROSS | 0.256 / 3.436 / 18.975 / 68.480 | 96.680 | 124681 / 2347333 | 0.36117 |
| openalex | 3 | 2M | OWN | 2.832 / 25.290 / 57.879 / 75.809 | 73.877 | 39806 / 1340937 | 0.20187 |
| openalex | 3 | 2M | CROSS | 1.717 / 17.542 / 47.954 / 73.695 | 82.251 | 49671 / 1112430 | 0.26135 |
| openalex | 3 | 4M | OWN | 1.989 / 18.620 / 51.162 / 77.521 | 80.054 | 49157 / 2626314 | 0.22220 |
| openalex | 3 | 4M | CROSS | 1.125 / 12.576 / 40.350 / 75.697 | 87.549 | 61711 / 2171193 | 0.28197 |
| monet | 2 | 2M | OWN | 4.412 / 40.334 / 78.166 / 89.728 | 63.818 | 1331 / 855370 | 0.27943 |
| monet | 2 | 2M | CROSS | 1.367 / 15.272 / 50.299 / 84.510 | 85.425 | 6992 / 912604 | 0.55966 |
| monet | 2 | 4M | OWN | 2.534 / 29.017 / 70.413 / 89.937 | 74.707 | 2327 / 1610645 | 0.29680 |
| monet | 2 | 4M | CROSS | 0.755 / 10.073 / 39.365 / 85.290 | 90.869 | 12220 / 1770418 | 0.57717 |
| monet | 3 | 2M | OWN | 10.085 / 57.249 / 83.182 / 90.171 | 42.114 | 713 / 858830 | 0.17209 |
| monet | 3 | 2M | CROSS | 5.483 / 38.376 / 70.164 / 87.596 | 61.768 | 2096 / 729343 | 0.37721 |
| monet | 3 | 4M | OWN | 6.885 / 47.048 / 79.339 / 90.417 | 52.222 | 1166 / 1614384 | 0.18667 |
| monet | 3 | 4M | CROSS | 3.784 / 30.371 / 63.665 / 88.096 | 69.385 | 3476 / 1332869 | 0.39113 |

The 3D 2M CROSS maps recover only 1.7171% / 5.4834% at B15 (OpenAlex / MONET), with zero recovery for 82.2510% / 61.7676% of queries. Yet an inverse-budget tail can improve while tight recovery deteriorates: MONET’s 2M 3D inverse90 p95 is 729,343 for CROSS versus 858,830 for OWN. This descriptive tail difference is not a confidence-supported overall benefit. All five query roles, density radii, eligibility coverage, inverse unreachable/undefined fractions, source-excess distributions and conditional intervals remain linked in the full profiles. Some inherited density metadata still carries an E1 warning about independent local frames; that warning is not the serving interpretation of these shared global functions.

**Where does recovery disappear?** The decomposition opens the same frozen map to foreign-owner references while holding its coordinates fixed. It is distinct from CROSS minus OWN. For CROSS 3D at 2M, newly visible targets contribute only 0.0195 pp B15 on OpenAlex and 0.0065 pp on MONET. Owned-target recovery simultaneously loses 0.9342 / 2.9460 pp to global competition. At 1% the newly visible contribution is larger, 3.7321 / 1.5495 pp, but owned losses of 5.8675 / 4.2773 pp still dominate. Direct cross-owner training therefore did not translate into appreciable tight cross-owner recovery in this recipe. This is not an eligibility ceiling: the eligible foreign target mass is 17.2363% / 6.2337%.

**Geometry and motion.** Both arms are persistent functions with no owner-selected decoder at serving time. On the 64 original selected synthetic paths per source, the final 3D gap p95 is about 6.38×10⁻⁷ / 1.14×10⁻⁶ root RMS for CROSS and 1.23×10⁻⁶ / 2.72×10⁻⁶ for OWN. Small final gaps already occur for the parent shared architecture; they do not establish natural-path continuity, crossing frequency or good retrieval. CROSS reduces the 3D coarse adjacent-motion p95 from 0.06994 to 0.05168 on OpenAlex and 0.53542 to 0.24507 on MONET, while median motion slightly increases. These are finite selected-path observations, not a general smoothness guarantee.

The maps contract substantially during CROSS training. The 3D centered development radius is 34.864 versus 79.694 for OWN on OpenAlex, and 69.240 versus 385.452 on MONET, in native coordinate units. A positive global rescaling cannot by itself change Euclidean ranking with fixed eligibility. Scale-free pair distortion relative to the overview also rises: 0.4247 versus 0.3416 and 0.5690 versus 0.3868. Geometry therefore changes beyond units, but resemblance to the inherited overview is not itself semantic utility. Full calibration-fitted global frames, XYZ/XY/z displacement, covariance spectra, boundary cohorts and version movement are retained. Version movement compares separately trained functions; insertion does not mutate existing coordinates.

**What the loss traces do and do not show.** In 3D, the added CROSS loss falls while the original base loss rises between the first and last 32-update trace blocks on both sources. OWN’s base and added losses decline slightly. MONET CROSS begins with frequent global clipping; OpenAlex 3D CROSS does not clip in those two trace blocks. Declining loss is not convergence, and trace association is not causal mediation of retrieval. The separately registered [S7B diagnostic](../registrations/S7B-v1.json) restores identical weights and AdamW state for disposable one-step policy comparisons, allowing a more direct local objective test without another trained trajectory. Its interpretation is reported separately.

**Serving and cost.** The complete canonical-input → GPU transfer → frozen trunk → FP16 bypass → decoder → CPU-output timing is retained for every map, including batch-size deviations from saved quality coordinates. For OpenAlex CROSS 3D, batch-one median is 0.738 ms over 64 calibration points and seven passes, versus 0.883 ms for this L1 bank implementation. The difference is not an optimized deployment comparison. Batch-one coordinates differ from canonical-4096 quality coordinates by at most 6.04×10⁻⁶ root RMS in that measured panel. Source encoding/PCA and index search are outside this serving boundary; projection-loop, transfer, flush/hash and full task costs remain distinguishable.

| Judgment | Scoped conclusion |
| --- | --- |
| Validity | All eight full continuations, 32 new profiles, decomposition, geometry, serving and path consumers completed. Exact common event chains and parent identities hold. |
| Mechanism | This objective damages local ordering as well as foreign-reference competition; adding cross-owner relationships under this mixture and horizon is not sufficient to repair the parent’s limitation. Optimization conflict and geometry change remain plausible mechanisms. |
| Utility | Some motion and broad/tail tradeoffs improve, but this recipe substantially worsens tight and intermediate global retrieval. Persistent coordinates alone are insufficient for useful unseen-point maps. |
| Promotion | Not ready. No technique-family rejection, equivalence claim, confirmation claim or retrospective gate change follows. |

**Remaining questions and next discriminator.** A locally conflicting cross objective may need a different normalization, relationship law, capacity allocation or optimization schedule; a short continuation can also retain harmful history or remain transient. S7B distinguishes immediate actual-step conflict from a story based solely on clipping or gradient norm. It cannot identify the long-run remedy. Do not start a blind coefficient sweep from this negative result. Genuine sharing across distinct learned coarse/fine targets remains an independent architecture question; F4 and S7 share across owners at one learned level and do not answer it. The higher goal remains useful persistent 2D/3D placement as unseen populations grow, not merely eliminating visible seams or increasing a single score.

Settled S7 task receipts total **0.335696 GPU-stage hours and 2.798441 CPU-core hours**. Parent production, registration, publication and reviews are separately attributed. Failures remain in accounting; no inherited cost is charged twice.

[Registration](../registrations/S7-v1.json) · [Complete scalar inventory](/data2/latent-basemap-research/seams-20261105/relational/complete-summary/result.json) · [Full artifacts](/data2/latent-basemap-research/seams-20261105/relational/) · [Resource ledger](/data2/latent-basemap-research/seams-20261105/reports/resource-accounting.json). [Independent complete-claims review](../reviews/S7-complete-claims-review-v1.md) passed. The subsequent wording refinement narrows the interpretation without changing any result.
