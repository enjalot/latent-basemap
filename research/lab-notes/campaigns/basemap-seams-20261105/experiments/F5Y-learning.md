# Can compact 2D students preserve the denser teachers' useful detail?

**Complete and independently reviewed. All four full fits and all 60 registered tasks are complete.** Child conditioning improves fine-level coordinate fidelity and tight/intermediate recovery, but neither student preserves the dense teacher's useful fine-over-coarse nearest-15 increment. The child student recovers only **0.225–0.715%** of source-neighbor mass in its nearest 15 global candidates, with zero recovery on **91.43–97.14%** of development queries. This is a completed limitation of the tested coordinate-loss students, not a rejection of 2D, hierarchy or conditional sharing.

The earlier child-conditioning study used 3D teachers with 262,144 native support points. Here the teacher is the completed **2D, 2M native-support** system whose fine windows earned a small tight-detail improvement. Both student arms are fresh. The result closes a substantive bridge between useful native 2D detail and compact persistent placement.

## What did we test and change?

F5Y compares SHARED128 (parent-conditioned) and CHILD_SHARED128 against the same frozen dense coarse/fine teachers. Each of 16 parent banks shares learned weights across two learned levels. The child arm supplies a child-specific fine-level token; the parent arm has only the level token. The child arm adds **384 resident parameters** and optimizer states: 1,860,256 versus 1,859,872 parameters. This is a matched-event conditional-capacity intervention, not a parameter-pure comparison, cross-parent sharing or learned routing.

All four fits finish **32,768 updates**, balanced 16,384 per level, with 134,217,728 row-label occurrences each. Core initialization, initial output function, sampled events, optimizer, coordinate MSE and clipping are matched within source. New labels for all 2M A inputs use the native insertion rule with stable-ID self-exclusion. Fitted coordinates are never substituted for query-like labels. Both levels use new pooled per-parent mean/RMS normalization in the same parent-native 2D frame. The 16,384 checkpoint is only resumable state.

The complete assessment retains **48 logical profiles and 112 direct quality contrasts**: two sources, two levels, two reference populations, owned/global views, two students and frozen teachers. It includes all six candidate budgets, zero recovery, coverage, source excess and inverse tails; full training/query fidelity; teacher-neighbor retention; errors relative to local spacing; old-support/added-A/outside-A strata; paths, native boundaries and loaded serving dependencies. [Frozen proposal](../registrations/F5Y-proposal-v2.json), [registration](../registrations/F5Y-v1.json), [source and cost review](../reviews/F5Y-scientific-source-cost-review-v1.md).

## What did we learn about useful detail?

The table shows the **fine level, global view**, with recovery in percent of the full source-neighbor target mass. B15 means 15 map candidates; B2000 means 2,000; 1% uses 20,000 or 40,000 candidates. These are different operating budgets.

| Source / references | Arm | B15 recovery | B2000 recovery | 1% recovery | Zero B15 recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| OpenAlex / 2M | Teacher | 6.597% | 36.986% | 45.197% | 57.25% |
| | Parent | 0.243% | 14.038% | 45.793% | 96.88% |
| | Child | 0.358% | 19.282% | 43.953% | 95.58% |
| OpenAlex / 4M | Teacher | 4.907% | 36.753% | 47.075% | 65.31% |
| | Parent | 0.137% | 9.619% | 47.985% | 98.05% |
| | Child | 0.225% | 13.550% | 45.820% | 97.14% |
| MONET / 2M | Teacher | 12.639% | 59.521% | 64.748% | 35.84% |
| | Parent | 0.544% | 28.734% | 63.634% | 93.63% |
| | Child | 0.715% | 35.506% | 63.164% | 91.43% |
| MONET / 4M | Teacher | 9.283% | 58.818% | 65.868% | 44.46% |
| | Parent | 0.314% | 20.579% | 65.410% | 96.44% |
| | Child | 0.407% | 26.737% | 64.377% | 94.63% |

Child minus parent fine-global B15 is positive in all four cells: **+0.116 [0.044, 0.186] / +0.088 [0.037, 0.140] percentage points** for OpenAlex at 2M/4M, and **+0.171 [0.072, 0.267] / +0.093 [0.013, 0.171]** for MONET. B2000 gains are larger: +5.244/+3.931 and +6.772/+6.157 points, all with paired intervals above zero. Coarse-level B15/B2000 differences remain unresolved.

The fine-over-coarse comparison is the more demanding test of learned detail. The teacher gains about **0.45–0.50 B15 points** at both densities in both sources, with all four intervals positive. Parent students lose in all four cells. Child students yield +0.033 [−0.041, 0.104] and +0.042 [−0.013, 0.098] points on OpenAlex, both unresolved, and **−0.197 [−0.308, −0.086] / −0.086 [−0.166, −0.007]** on MONET. The child-by-level B15 interaction is resolved positive only on OpenAlex; both MONET interactions remain unresolved. Separate significant and nonsignificant effects are not an interaction test.

There is a view-dependent broad tradeoff. Fine **owned-view** 1% recovery improves with child conditioning in every cell: OpenAlex +1.615/+1.548 points and MONET +0.404/+0.366, all paired intervals positive. Fine **global-view** 1% recovery instead falls by −1.839/−2.165 points on OpenAlex and −1.033 on MONET/4M; MONET/2M is unresolved at −0.470 [−1.104, 0.150]. This is not all-budget child inferiority. Y alone does not say whether the global loss comes from sibling targets, targets outside the parent, or expansion competition; a separately registered fixed-category analysis can distinguish them. The earlier 3D/small-support attribution cannot simply be transferred here.

Coverage is inherited from frozen routing and is identical between arms within a profile. Global search has full eligibility; fine owned coverage is approximately 45.77/47.44% on OpenAlex and 65.70/66.65% on MONET at 2M/4M. Owned inverse90 medians and p95s are infinite at the fine level. Child fine-global inverse90 medians are about **287,533/530,836 candidates** on OpenAlex and **78,712/137,855** on MONET. Its p95s are about **1.27M at 2M** and **2.51–2.53M at 4M**. These tail quantiles are descriptive, not a paired tail-improvement claim. The full profile retains unreachable and undefined cases. Fixed-budget density losses coexist with proportional-budget increases, where both budget and current source truth change.

[Full 4M global profile](../figures/f5y-dense-2d-compression-global-4000000.png) · [2M global](../figures/f5y-dense-2d-compression-global-2000000.png) · [4M owned](../figures/f5y-dense-2d-compression-owned-4000000.png) · [2M owned](../figures/f5y-dense-2d-compression-owned-2000000.png). Figures supplement the paired contrasts; visually overlapping bands do not decide a paired result.

## Why does better coordinate copying still fail locally?

Fine development-query error in the registered normalized frame falls from **0.2727 to 0.1182** on OpenAlex and **0.1682 to 0.0860** on MONET. Paired changes are −0.1545 [−0.1612, −0.1478] and −0.0822 [−0.0866, −0.0779]. Full-2M training mean errors similarly fall from 0.2619 to 0.1169 and 0.1681 to 0.0846. This substantial training error means that unseen-point extrapolation alone is not a sufficient explanation; it does not isolate capacity from optimization or loss scaling. Coarse-query differences remain unresolved.

Teacher-neighbor retention improves at fine level but remains tiny. Child fine-global retention of the teacher's nearest 15 is **0.479%/0.249%** on OpenAlex and **0.605%/0.327%** on MONET at 2M/4M. All four child-minus-parent intervals are positive. This measures copying the teacher's map neighborhood, separately from recovering source-space neighbors.

The typical approximation remains much larger than the teacher's local spacing. The median relative query/reference vector error divided by the teacher's 15th-neighbor radius falls from **63.43 to 33.74** at 2M and **92.05 to 48.83** at 4M on OpenAlex. On MONET it falls from **107.70 to 63.38** and **161.03 to 93.43**. Child p95 ratios still reach 252.65/386.02 and 916.98/1456.86 respectively. Coarse median ratios remain about 39.6–103.1. These are descriptive distributions; the consumer also retains paired conditional mean intervals, both views, all roles and zero/undefined-radius counts. A ratio is a diagnostic, not a proven monotone utility surrogate.

This evidence favors testing whether the training objective controls error at the scale needed for neighborhood ordering. It does not prove that a neighborhood objective will succeed, or that capacity and optimization no longer matter. A bounded comparison with the same teacher, architecture and event budget can distinguish an objective-scale explanation from continued failure under changed supervision.

## What happens at seams and between levels?

Child conditioning restores finite fine-level differences at selected child-only boundaries. At the final frozen bracket, the parent student's median/p95 gap is zero; the child's median/p95 is **0.03795/0.13436 overview RMS** on OpenAlex and **0.01422/0.04666** on MONET. Teacher values are 0.03742/0.13410 and 0.01858/0.06645. Child endpoint error falls: median maximum endpoint error is 0.01016 versus 0.02384 on OpenAlex and 0.00589 versus 0.01509 on MONET.

This shows a concrete copying-versus-smoothness tradeoff at the sampled finite pairs. It does not show that every child-conditioned function must jump, that a limiting discontinuity was proved, or that these particular jumps caused the retrieval differences. Parent-changing brackets retain much larger gaps: child medians 0.5596/0.6156 overview RMS for OpenAlex/MONET. The roster contains 315/359 overlapping bracket tags, representing 216/247 distinct pairs and 57/59 paths; the 117/118 child-only tags are not independent population samples or natural crossing frequencies.

Mean level-switch movement is **0.07163/0.04134 overview RMS** for child students and 0.06888/0.04062 for parent students. This is within-version level movement, not movement of an existing coordinate caused by appending references. Native support refits create a new version and were studied separately. [Native-boundary figure with readable axes](../figures/f5y-dense-2d-native-boundaries-readable-v2.png), [presentation-only provenance](../reviews/F5Y-boundary-presentation-v2.json), [original registered figure](../figures/f5y-dense-2d-native-boundaries.png).

## What does serving and completion cost?

All canonical singleton/bulk, reverse-order and duplicate request checks pass on the registered roster. The function is deterministic within its frozen version and uses the same model for both learned levels. It still requires native source-neighbor root/routing lookup and executes all 16 padded parent banks even for a singleton; it is not a lookup-free vector function or optimized dispatch.

Observed singleton medians for coarse/fine requests are **17.99/18.14 ms parent versus 26.35/24.56 ms child** on OpenAlex, and **15.22/15.59 versus 11.27/11.32 ms** on MONET. Batch-64 per-point medians range about 0.174–0.417 ms. These are separate research processes with three warmups and three measured passes, not a paired architecture-speed conclusion. The opposing source directions do not establish an intrinsic child-conditioning cost or speedup.

Exported weights occupy about **7.45 MB**. The implemented constructor's unique file dependency union is still **6.233 GB**, including a full canonical source container and teacher arrays loaded by the reused helper even where only a prefix is used. Loaded model/root device allocation is about 0.210 GB, later request observations about 0.243 GB, with roughly 21.8 GB research-process RSS after mapped projection inputs. These quantities are neither equivalent nor a minimized deployment footprint; preprocessing and caller embeddings remain additional dependencies.

All 60 tasks completed with **no failed numerical receipts**, using **3,623.363545 CPU-core seconds (1.0065 h)** and **662.317877881229 GPU-stage seconds (0.1840 h)**. These include fresh dense labels, all four fits, projection, quality, fidelity, neighborhood, boundary and figure consumers. Actual metadata/review costs are charged separately once. The admitted task forecast was 9,712 CPU / 1,600 GPU-stage seconds; inclusive study ceilings were 11,000 / 2,200. The predecessor's teacher construction remains inherited spending, not free work or a second charge here.

Pre-execution source fixes corrected a metadata gate lookup, the completion actor's gate reader and a serving-description sentence. They changed no scientific recipe, horizon or roster. The independent saved-scalar audit reconciles all 60 receipts, 48 profiles, 112 contrasts, full horizons, event identities and loaded request checks without a material outcome-validity objection. [Scalar audit](../reviews/F5Y-independent-scalar-audit-v1.json), [root source-scalar record](../reviews/F5Y-manager-scientific-scalar-evidence-v1.json), [admission](../reviews/F5Y-full-admission-v1.json).

## How certain are we, and what remains open?

The primary population is 4,096 exposed development queries outside A per source. All 6,656 registered rows and old-support/added-A/outside-A strata remain in the source consumers. Intervals use the original 8,192 whole-family draws and are pointwise, conditional on these fits and exposed families. They are not seed uncertainty, simultaneous inference, confirmation or independent replication. MONET retains inherited 6M PCA exposure plus disjoint 2M A support, an 8M known preprocessing/support union; upstream encoder exposure is not newly established. No protected confirmation or reserve was opened.

**Implementation validity:** the full registered comparison completed, with exact request and source joins; independent scientific claims review passed. **Mechanism evidence:** child identity improves conditional coordinate approximation and teacher-neighbor retention, restores teacher-like finite child-boundary differences, and leaves a large neighborhood-scale error. **Application utility:** modest relative tight/intermediate gains coexist with very low absolute tight recovery, severe tails and a broad global tradeoff; reliable fine navigation is not demonstrated. **Promotion readiness:** not established. There is no new retrospective gate and no family-wide rejection.

The next discriminating observation is useful source recovery and teacher-neighbor retention under a fixed-capacity, matched-work neighborhood-scale objective, with coordinate/frame anchoring and the full broad/tail profile retained. Achieving substantially faithful teacher-neighborhood copying without useful source recovery would shift priority back toward teacher quality; a small fidelity improvement while large approximation errors remain would not identify that bottleneck. Continued failure would leave capacity, optimization and extrapolation unresolved. Fixed fine-child/sibling/outside-parent accounting can meanwhile localize the current broad loss without another model fit. Cross-parent sharing and learned routing remain independent architecture questions; they should not wait indefinitely for a loss to succeed.

Artifacts: gsv:/data2/latent-basemap-research/seams-20261105/dense-2d-bridge/. Per-source quality, fidelity, neighborhood, boundary, both students' diagnostics and projections, and complete/result.json bind the full record. [Dense native findings](F5W-learning.md), [native target accounting](F5X-learning.md), [earlier child-conditioned study](F5T-learning.md), [current synthesis](../audited-synthesis.md).

Independent [scientific claims review](../reviews/F5Y-scientific-claims-review-v1.md) passed. The manager read the full review and separately adopted its scientific scope, corrected wording and source-cost limits; [adoption record](../reviews/F5Y-manager-scientific-adoption-v1.json). The reviewed page snapshot preserves the pre-adoption text; this update only adds the completed review status and links.
