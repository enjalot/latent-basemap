# F4C: global scale explains much of the shared map’s raw displacement

A calibration-only global similarity greatly reduces the shared maps’ apparent movement from the overview. Rigid alignment alone changes much less. Raw displacement therefore mixed global scale mismatch relative to the overview with geometric deformation and additional, potentially useful 3D depth. The remaining displacement and scale-free pair distortion are substantial, but neither is a direct measure of semantic map utility. This revises the placement interpretation of F4 without changing its measured retrieval tradeoff.

**What was tested.** This diagnostic fits one global frame for each frozen map, using only the 1,024 exposed calibration queries. It compares native coordinates, proper rigid alignment, proper positive similarity, and reflection-allowed orthogonal positive similarity. The full roster is eight maps per source: raw and per-owner-aligned L1 in 2D/3D, plus both F4 widths (128/1281) in 2D/3D. All 6,656 queries retain their original development, A/B/C and calibration roles, including boundary-band subsets. No weights, references, truth or ranks were changed.

Procrustes transforms are computed in FP64 and estimated only on calibration. The 3D target is the root overview padded with zero z, so its rank-two geometry weakly identifies normal orientation. The reflection-allowed control was registered before outcomes; its fitted determinants are positive in this realized roster, and its residuals match the proper-similarity result within numerical precision. No negative scale is allowed.

**What changed in our understanding.** The following values use the 4,096 development queries. Displacement is Euclidean distance to the frozen overview divided by the original root RMS. “Aligned” here means one global calibration similarity; it is distinct from L1’s inherited per-owner similarities.

| Source | Frozen map | Global similarity scale | Native median displacement | Rigid median | Similarity median / p95 | Mean scale-free absolute pair distortion |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| openalex | L1-raw-d2 | 0.14750 | 2.8267 | 2.7996 | 0.5869 / 1.2050 | 0.5461 |
| openalex | L1-raw-d3 | 0.15882 | 2.3816 | 2.3424 | 0.6066 / 1.1305 | 0.5270 |
| openalex | L1-root-similarity-d2 | 1.00000 | 0.0638 | 0.0638 | 0.0638 / 0.2613 | 0.0950 |
| openalex | L1-root-similarity-d3 | 1.00000 | 0.1053 | 0.1053 | 0.1053 / 0.2683 | 0.0926 |
| openalex | flat-w128-d2 | 0.10799 | 4.8430 | 4.8779 | 0.3844 / 0.7442 | 0.3759 |
| openalex | flat-w128-d3 | 0.11296 | 4.9113 | 4.9008 | 0.4522 / 0.6940 | 0.3712 |
| openalex | flat-w1281-d2 | 0.11738 | 4.5276 | 4.5182 | 0.3662 / 0.8557 | 0.3959 |
| openalex | flat-w1281-d3 | 0.12379 | 4.1402 | 4.0948 | 0.4405 / 0.8354 | 0.3905 |
| monet | L1-raw-d2 | 0.08364 | 5.5945 | 5.5071 | 0.5608 / 1.3045 | 0.5655 |
| monet | L1-raw-d3 | 0.07321 | 5.5486 | 5.6903 | 0.5706 / 1.3150 | 0.5245 |
| monet | L1-root-similarity-d2 | 1.00000 | 0.0777 | 0.0777 | 0.0777 / 0.3178 | 0.1142 |
| monet | L1-root-similarity-d3 | 1.00000 | 0.1082 | 0.1082 | 0.1082 / 0.3553 | 0.1198 |
| monet | flat-w128-d2 | 0.04867 | 10.5158 | 10.8336 | 0.3841 / 1.1449 | 0.4170 |
| monet | flat-w128-d3 | 0.04410 | 11.9544 | 12.1016 | 0.3872 / 1.0652 | 0.4181 |
| monet | flat-w1281-d2 | 0.05345 | 9.6922 | 10.1140 | 0.4040 / 1.2189 | 0.4363 |
| monet | flat-w1281-d3 | 0.04568 | 10.7411 | 10.9811 | 0.4346 / 1.1591 | 0.4231 |

For the wide shared 3D function, OpenAlex’s median displacement falls from 4.1402 to 0.4405 root RMS with scale 0.12379. MONET falls from 10.7411 to 0.4346 with scale 0.04568. These reductions show why treating the raw values as evidence of a ruined overview would overstate the finding. They do not make the shared map agree with the overview: the remaining median is still larger than the inherited aligned bank’s 0.1053/0.1082. That comparison includes depth absent from the 2D overview; useful depth is not automatically an error. All XY, absolute-z, covariance-spectrum, radius and population-specific records remain available.

The 65,536 frozen development pairs per source provide a scale-free check. Each pair distance is divided by its own map’s centered development radius, and compared with the root pair distance divided by the root radius. The table reports the mean absolute difference, not a relative percentage error or neighbor-recovery metric. Wide shared 3D has mean absolute distortion 0.3905/0.4231 versus 0.0926/0.1198 for the aligned bank. The rigid/similarity invariance error of this statistic is at most 2.7×10⁻¹⁵ in the saved FP64 calculations. This leaves genuine geometric differences after scale removal, without proving that all such differences are harmful.

![Global frame and remaining geometry](../figures/f4c-global-frame.png)

**Why this does not repair retrieval.** In exact real arithmetic, applying the same orthogonal transform, translation and positive global scale to both queries and references preserves Euclidean order when eligibility is fixed. F4’s owner-local and global ranking deficits therefore cannot be explained away by choosing these global units. F4C transforms only saved query coordinates; it did not rerun native FP32 reference placement, establish bitwise serving interchangeability or validate transformed ranks. The exact-real invariant is a mathematical interpretation, not a newly measured native-serving result. Per-owner alignment is different: it can change foreign-owner competition, as S1B already measured.

**Certainty.** These are descriptive complete-roster scalar summaries conditional on fixed trained maps, previously exposed calibration/development queries and a preselected pair roster. There is no seed robustness, independent confirmation, causal utility estimate or new promotion gate. A calibration optimum is not a population optimum, and held-out residuals do not prove that no other frame could work. MONET retains its inherited 6M PCA and known 8M PCA/trunk-support union; upstream encoder exposure remains unknown. No protected reserve was read.

| Judgment | Scoped conclusion |
| --- | --- |
| Validity | Both source diagnostics and the registered frame/control roster completed. Finite transforms, role separation and saved geometric identities are retained; no model or rank rerun occurred. |
| Mechanism | Global scale explains much of raw shared-map displacement. Residual geometry differs substantially after that freedom is removed. |
| Utility | A fixed global frame could make coordinates easier to place against an overview. This diagnostic does not show semantic usefulness or remove the observed tight-recovery deficit. |
| Promotion | Unassessed. Neither large raw displacement nor this repair justifies accepting or rejecting a map family. |

**Next discriminator.** The admitted S7 matched-work continuation tests existing cross-owner relationships against additional owned relationships in the same shared function. Better local ordering and global recovery would address a limitation that global frame selection cannot. If the geometric residual is later used to choose a UI map, a separately defined overview task is needed: neighbor recovery and similarity to the existing overview do not by themselves establish useful navigation. Learned multiscale sharing remains a separate architectural question.

The three F4C task receipts total **6.098300 CPU seconds and 0.000000 GPU-stage seconds**. Registration, publication and reviews are separately charged; inherited F4/L1 production is not charged again.

[Registration](../registrations/F4C-v1.json) · [Reflection control](../registrations/F4C-clarification-v1.json) · [Interpretation limits](../registrations/F4C-interpretation-v1.json) · [Full artifacts](/data2/latent-basemap-research/seams-20261105/shared-frame/) · [Resource accounting](/data2/latent-basemap-research/seams-20261105/reports/resource-accounting.json). [Independent complete-claims review](../reviews/F4C-complete-claims-review-v1.md) passed; its original page identity is preserved in that review.
