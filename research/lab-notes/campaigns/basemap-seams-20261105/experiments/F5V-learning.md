# Does native support growth help visible 2D maps?

**The full comparison, figures and independent outcome review are complete; manager interpretation is adopted.** Larger native support improves tight unseen-point recovery in 2D on both sources. The matched 3D recipe remains stronger, and broad recovery, tails, movement and cost prevent treating support growth as a general solution.

F5S found a tight 3D benefit from expanding native support from 262,144 to 2M points. F5D found a 3D advantage at smaller support, but also an OpenAlex 2D fine-window tight-versus-broad tradeoff. F5V tests the missing coarse 2D/2M-support condition. All thirty-two new native charts ran 200 epochs on the frozen 2M source graphs. The complete comparison contains 32 logical profiles, eight new and twenty-four frozen, with both sources, 2M/4M references, owned/global visibility and 92 paired contrasts.

Global source-neighbor recovery below is a percentage; B15 means fifteen map candidates. These are all 4,096 exposed development families, outside the 2M native support. The map is fixed between 2M and 4M evaluation.

| Source | References | 2D B15, 262k→2M support | 3D B15, 2M support | 2D B2000, 2M support | 2D zero-B15 fraction |
|---|---:|---:|---:|---:|---:|
| OpenAlex | 2M | 3.158→6.118 | 8.997 | 46.572 | 61.01% |
| OpenAlex | 4M | 2.054→4.438 | 7.181 | 44.362 | 68.43% |
| MONET | 2M | 8.842→12.144 | 14.604 | 67.144 | 37.70% |
| MONET | 4M | 6.097→8.836 | 11.164 | 65.605 | 47.00% |

The global 2D support gains at B15 are +2.961 [2.664, 3.267] and +2.384 [2.132, 2.656] percentage points for OpenAlex at 2M/4M; MONET gains +3.301 [2.912, 3.706] and +2.739 [2.396, 3.079]. These are paired 95% pointwise intervals, conditional on fixed fits and the exposed families. Eligibility is unchanged. The new 2D maps still lose B15 as competitors increase.

More support does not close the 2D/3D gap under this recipe. At 2M support, global 2D minus 3D B15 is −2.879/−2.743 points OpenAlex and −2.461/−2.327 MONET at 2M/4M references, with all intervals negative. The direct support-by-dimension interaction is negative for OpenAlex at both densities and MONET at 4M. MONET's 2M upper endpoint is numerical zero (about1.3e−18 as a fraction); it does not establish a strictly negative interaction. Different dimensions also change stochastic native fitting, objective geometry and frame freedom, so this is not an intrinsic-dimensional impossibility result.

The broad profile is mixed. Global 2D B2000 improves on OpenAlex by +1.279 [0.716, 1.852] and +3.293 [2.679, 3.901] points. MONET loses −0.679 [−1.260, −0.109] at 2M; its +0.464 [−0.151, 1.071] at 4M is unresolved. Global 1%-budget recovery loses on both sources at both densities, by approximately 0.96–1.54 points, with intervals below zero.

Inverse tails remain severe. For new 2D/4M maps, the median candidate requirement for 90% of source-neighbor mass is 540,037 OpenAlex and 49,155 MONET; p95 is 2,620,155/2,481,271. Both medians worsen relative to smaller support. OpenAlex's p95 also worsens slightly; MONET's improves. These are descriptive quantiles, not paired tail confidence intervals or stochastic dominance. The full owned/global profiles retain unreachable fractions and all role/membership strata.

Support refitting changes the map version. Mean 2D development displacement is 0.11099 [0.10843, 0.11364] OpenAlex and 0.06128 [0.06011, 0.06243] MONET overview RMS. Mean overview displacement increases by 0.00507 [0.00221, 0.00793] OpenAlex; MONET's difference is unresolved. Native-boundary outputs use exactly the frozen F5P pairs, retaining selected-path and finite-precision limits. More support is not evidence of stable coordinates across refits or repaired seams.

The coarse 2D serving observations also qualify the cost story. Resident lookup payload grows from 1.011 to 6.370 GB. Fresh 2M constructors take 28.32/21.09 seconds; empirical batch-one medians are 9.71/7.74 ms OpenAlex/MONET, versus 2.21/2.44 ms at smaller support. Earlier F5S 3D/2M measurements were 108–126 ms despite the same lookup payload. These were different process/run contexts. That discrepancy needs a matched component measurement before attributing it to dimension or calling either number the intrinsic cost of native support. No production SLA or upstream encoder/PCA cost is measured.

The MONET projection initially checkpointed because its first block forecast 407.93 seconds remaining against a 356-second stage. F5V-R1 preserved that directory, result and paid receipt, copied progress into a distinct output directory and admitted a 600-second continuation. All remaining consumers completed without changing the roster, horizons, quality gates or original study ceilings. Resource interruption was not treated as scientific rejection.

Validity: complete native fits and full matched outcomes, with the resource continuation explicitly linked. Mechanism: native relational support adds useful tight detail at unchanged eligibility in both visible dimensions. Utility: a real quality/cost/version tradeoff, with absolute density and tail limits. Promotion: unassessed. This is teacher evidence; no student compression, fine 64-window/2M-support condition, learned hierarchy or semantic navigation task was tested here.

The missing fine-support condition now matters: a weak fine teacher at 262k support does not establish that useful finer levels cannot be learned with denser native support. Any follow-up must retain coverage and broad/global quality, rather than treating another tight-budget gain as the whole result.

[Registration](../registrations/F5V-v1.json) · [source/cost review](../reviews/F5V-scientific-source-cost-review-v1.json) · [original admission](../reviews/F5V-full-admission-v1.json) · [resource continuation](../registrations/F5V-R1-v1.json) · [continuation review](../reviews/F5V-R1-scientific-source-cost-review-v1.md) · [saved scalar evidence](../reviews/F5V-manager-scalar-evidence-v1.json) · [4M quality figure](../figures/f5v-native-support-quality-4000000.png) · [complete artifacts](/data2/latent-basemap-research/seams-20261105/teacher-visible-support/complete/result.json)

Producer cost, including the paid interrupted attempt: **2,232.168 CPU seconds and494.193 GPU-stage seconds**, plus separately accounted preparation/admission/review.35queue specs resolve to24complete results, onepaid checkpoint andtenunstarted superseded consumers. [Independent outcome review](../reviews/F5V-scientific-claims-review-v1.md) · [manager adoption](../reviews/F5V-manager-scientific-adoption-v1.json).
