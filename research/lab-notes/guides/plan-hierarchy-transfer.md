# Cross-dataset hierarchy and seam research

**Research complete — October 19, 2026.** The campaign began October 18 at
13:58:40 UTC, with an original deadline of October 19 at 13:58:40 UTC
(**9:58:40 a.m. EDT**). All admitted experiments and numerical/report audits
finished at 11:46 UTC; final figure review and execution closure followed by
11:49 UTC. All owned workers and the admission queue have exited, ahead of the
deadline. The stronger-parent main, million-reference and retained-OpenAlex
comparisons are complete.

**Objective:** a reproducible recipe for corpus-level 2D/3D maps learned from a
subset, with measured local fidelity, broader fidelity, zoom transitions and
costs. OpenAlex and MONET are the main tests; additional text embeddings test
transfer. Full 125M-row export is outside this campaign's completion contract.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/`.
**Code:** `gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy_transfer/`.
[Execution readout](../../latent-basemap/experiments/hierarchy_transfer/README.md) ·
[Complete notebook](../logs/process/2026-10-18_hierarchy-transfer.md) ·
[Earlier hierarchy plan](plan-hierarchical-relayout.md).
The earlier, long version of this living plan is preserved at
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/plan-pre-synthesis-1010.md`;
dated notebook entries remain the historical record.

## What the evidence currently supports

A hierarchy can improve the closest-neighbor view across image and text
representations. It does not give one static coordinate set that wins at every
scale. The useful view changes with reference population and neighborhood
budget. More local detail also excludes more true source neighbors, and view
transitions can lose neighbors for individual queries even when average recall
increases.

The strongest replicated implementation rule is to **place new points in the
raw coordinates of each local fit, then align the resulting positions**.
Pre-insertion rescaling is harmful across all eight tested representations.
Uniform training support remains the default: representative coverage measures
alone did not identify a better general sampling strategy.

The insertion rule has an implementation explanation: aligning a local fit can
rescale its coordinates while insertion still uses the original optimizer's
distance units, clipping and numerical constants. The scale factorial measures
B15 losses of roughly 1–9 pp across its global-map cases. The separate operator
audit checks the relevant updates and their limits; it does not turn the
empirical result into a claim of full trajectory invariance.
[Frame and optimizer audit](../research/reviews/2026-10-19-frame-scale-optimizer-audit.json).

**No candidate passed every requirement in fresh confirmation.** Of 76 fixed
candidate decisions, 70 failed at least one guard and six remain unresolved.
All 380 resource-ceiling checks and the fresh transition guards passed; fidelity,
cohort losses and uncertainty at broad budgets prevented promotion. This is a
result under the specified requirements, not a universal ranking of usefulness.
[Fresh findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-findings-v2.json).

## Measured improvements and failures

**Reading the scores:** B15/B250/B2000 mean recall of the 15 nearest neighbors
in the original embedding space among the map's 15/250/2,000 nearest candidates.
Changes are percentage points (pp). These are discrete candidate budgets, not
camera zoom levels. `flat413` and `flat563` are single maps fitted on 262,144
training points for 413 and 563 epochs. `policy64` uses a 64-region local view
at B15 and its global parent at broader budgets.

| Intervention | What happened | Consequence for the recipe |
| --- | --- | --- |
| Raw local placement, followed by alignment | B15 improves in all 16 representation/dimension cases versus inserting in the aligned frame. The separate frame factorial identifies pre-insertion scaling as consistently harmful; rigid-only intervals cross zero. | Preserve the fit's insertion context. Crossing intervals do not establish rotation invariance. |
| Larger uniform support | 65K→262K at fixed 200 epochs improves B15/B250 in all 16 cases. At fixed 262K, 200→800 epochs improves B2000 in all 16, while all B15 intervals cross zero. | Coverage and optimization address different failures. Compare both support and work, not update count alone. |
| 1M support at 200 epochs versus 262K at 800 | Fresh wide-panel B15/B250 improves in all eight cases. OpenAlex B2000 means are +1.06/+0.84 pp, with both intervals crossing zero; DINO loses B2000. | Scale support for local recall; do not assume broad superiority. Observed million-support fit time is 1.68–2.28× the smaller long fit despite similar row-epochs. |
| Seam and frame repair | Translation-only frame reconciliation has no clear average gain in the tested comparisons. Pointwise seam repair loses B2000 versus the whole map in all 16 cases. | Do not add a general second pass without its own matched control and broad-neighbor check. |
| Static blending | Half blending has negative fresh B250 intervals in all 16 main cases. At 1M references all eight B250 means become positive, six with positive intervals; B2000 remains harmful. | Reference population can reverse a fixed-budget conclusion. A static blend does not resolve all scales. |
| Confidence-gated blending | Worse B15 than the half blend in all 16 main cases; all 24 B15 means are below the training-only constant-weight control. It beats within-route shuffling at B15/B250 but still loses broad fidelity to flat413. | Association between point and weight matters, but that does not validate the chosen gate. |
| 16→64 local regions, matched local work with the 263-epoch parent | Main B15 improves in seven of eight intervals, with OpenAlex 2D crossing. At 1M references all eight B15 intervals are positive, +1.27–3.21 pp. Route-only restriction does not reproduce this gain. | Refitting smaller contexts helps detail; tighter routing alone does not. Support, local graph, initialization and negative-sampling context change together. |
| Longer-trained parent, 263→413 epochs, then 64 local regions | All eight B15 intervals cross zero versus the previous hierarchy on both main and million-reference panels. Against flat563, the new policy gains B15 in all eight: +4.40–7.17 pp on main and +3.86–5.58 pp at 1M references. Main DINO 3D loses B250/B2000; all broader wide-panel intervals cross zero. | More parent training does not establish a finest-scale gain. Parent geometry, partitions, routes and initialization change together. Crossing broad intervals do not establish equivalence or noninferiority. |
| Intermediate 16-region view | At 1M references the three-level policy improves B250 over flat563 in all eight cases, +2.96–6.96 pp. Main-panel B250 is worse in seven intervals and crosses in one. | A useful intermediate level depends on scale. The B250→2000 switch still loses recall for 3.66–9.96% of wide queries. |
| Targeted secondary reference views | On the 262K panel, B15 loses in all eight cases (−0.95 to −0.34 pp), while B250 improves over exclusive64 in all eight (+0.61–1.73 pp). Targeting beats count-matched shuffling at all three broader budgets; B15 intervals cross. | Extra candidates recover excluded neighbors but compete with existing ones. Enablement must be evaluated by budget and population. |
| Keep exclusive 64-region views at B15, add overlap at B250, use parent above | All eight B250 intervals are negative versus the parent policy (−2.72 to −0.84 pp) and flat413 (−3.67 to −1.26 pp). The first transition has zero movement/loss, but the later parent switch loses recall for 6.54–16.41% of queries. | Do not promote this fixed policy. Smooth positions at one transition do not establish fidelity across the sequence. |
| Farthest-point or mixed support | Better worst-case source coverage can accompany worse mean coverage and map recall. The fixed 25% farthest-point /75% uniform mixture gives no general advantage. | Keep uniform support unless a measured cohort objective justifies another sampling distribution. |
| Centering and whitening | Centering's tested intervals cross zero; whitening does not provide a general tight-neighbor fix and can harm broad fidelity. | Diagnose geometry before transforming it; anisotropy is not itself a reason to whiten. |

These are original study-specific interval families. Counts of dimensions,
reference populations and query panels are dependent comparisons, not independent
dataset replications. Later depth, overlap, confidence and descriptive-curve
studies use exposed development queries; they do not override fresh-confirmation
outcomes. The dense curves add **no new confidence intervals or chosen cutoff**.

## Why local improvements can coexist with global losses

Let C be the fraction of a query's 15 true source neighbors that are eligible
in its chosen view, and R be its recall at the requested candidate budget.
The measured loss has an exact decomposition: **1 − R = (1 − C) + (C − R)**.
The first term is truth excluded by view membership; the second is eligible
truth missed by ranking. This is an accounting identity, not an attribution of
all error to a particular optimizer.

For the latest OpenAlex 2D local views, mean C is only 61.17% on the main panel.
Increasing the budget eventually recovers everything eligible, but cannot
recover the remaining 38.83% through that view. Local refitting improves the
ranking term; routing restriction alone does not reproduce that gain. Secondary
reference copies raise eligibility, while also adding candidates that can displace
existing true neighbors from a small budget. The fixed-coordinate overlap tests
measure those two effects separately. This explains why extra context can help
broader budgets and hurt B15 in the same representation.
[View-loss evidence](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-main-findings-v1.json) ·
[Fixed-coordinate overlap evidence](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-findings-v1.json).

At one million references, the same OpenAlex 2D local fits have 66.90% eligible
truth, but B15 recall is 8.26%: 58.65% remains eligible but missed, and 33.10%
is excluded. The main-panel B15 recall was 14.66%, despite its lower eligibility.
Adding references can change both terms. Source truth is recomputed for each
population, so these scores describe different neighbor-recovery tasks.
[Million-reference decomposition](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-wide-findings-v1.json).

Training-support coverage, insertion behavior and display membership therefore
need separate controls. More support, more optimization and more visible
references are different interventions; none is a substitute for checking the
full recipe on the intended reference population.

## OpenAlex remains the harder replacement test

Here, the retained map is our previous selected recipe: 2M-trained neural heads,
4M short-refined t-SNE support, and conditional placement. Its 2D version also
uses the previously confirmed 85% local / 15% conditional coordinate mixture;
3D retains conditional placement. The supplied 2D atlas is an additional
external comparison in the [earlier campaign](../../latent-basemap/experiments/hierarchy/README.md).
The current final hierarchy uses 262,144 training points. Shared reference and
query identities make the quality comparison interpretable, while the different
training histories prevent an equal-resource attribution to hierarchy alone.
[Retained recipe provenance](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-incumbent-catalog-v1/catalog.json).

Compare against the retained OpenAlex map, not just the common flat training
control. On 217,782 common references, the latest 413-epoch-parent policy is
−2.52 pp at B15 in 2D and +0.36 pp in 3D; the 2D interval is negative and the 3D
interval crosses zero. B2000 losses are −5.20/−3.60 pp and B16000 losses are
−5.06/−2.68 pp, all with negative intervals. The longer parent improves 2D B2000
by +1.23 pp over the earlier hierarchy, but does not close the retained-map gap.
[Latest retained findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-retained-findings-v1.json).

The previous 263-epoch-parent policy loses −6.44/−3.58 pp at B2000. All six
earlier retained-map comparisons lose B2000 and B16000 in both dimensions.
Retained historical work is incompletely known, so these are quality comparisons
with unequal costs. Eligible cohort losses also remain: the latest policy is
−11.90 pp at B2000 for Health Professions in 2D (42 query families), a descriptive
cohort result rather than a separate confidence claim.
[Earlier retained findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-retained-findings-v1.json).

On the main panel, refining 16→64 lowers source-neighbor view coverage from
72.86→60.52% in OpenAlex 2D and 75.25→63.06% in 3D. MONET DINO retains
79.31/82.10% in 64 regions. A local optimizer cannot recover truth excluded by
the view. Overlap recovers some coverage, but its additional candidates can
reduce the fraction of the closest neighbors that are correct.

The fresh comparison is separate: the nominated hierarchy gains +4.43/+3.48 pp
against flat413 at B15, yet is −3.45/−0.34 pp against retained OpenAlex. The 3D
retained interval crosses zero; broad losses remain. Keep both results visible.

## Classifying embedding spaces without inventing a predictor

Profiles below use 262,144 training rows. Mean-direction norm measures the length
of the average unit-normalized embedding. Participation rank measures how broadly
the centered covariance distributes variance, divided here by embedding width.
Radius p90/p10 compares the 90th and 10th percentiles of distance to the 15th
source neighbor. These describe the original embedding space, not the map.

TWO-NN is a neighborhood-dimension estimate, not a certified manifold dimension.
Its raw and outside-family values use the same eligible rows after excluding
degenerate distance pairs; the linked CSV includes those counts. Same-family
excludes source-document companions under the recorded family definition. A zero
fraction is not proof that the corpus has no duplicates.

| Representation | Mean-direction norm | Participation rank / width | Same-family NN1 | TWO-NN raw / outside family | Radius p90/p10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MONET CLIP | 0.695 | 0.161 | 0.0% | 22.1 / 22.1 | 1.62 |
| MONET DINO | 0.142 | 0.302 | 0.0% | 17.0 / 17.0 | 2.20 |
| OpenAlex | 0.275 | 0.301 | 0.0% | 26.4 / 26.4 | 1.18 |
| Jina FineWeb | 0.319 | 0.261 | 2.8% | 19.0 / 20.3 | 1.20 |
| Jina Pile | 0.350 | 0.290 | 30.9% | 14.1 / 26.6 | 1.18 |
| MiniLM Wikipedia | 0.149 | 0.335 | 3.0% | 24.6 / 26.2 | 1.18 |
| Paired Jina FineWeb | 0.340 | 0.265 | 25.4% | 13.2 / 20.7 | 1.21 |
| Paired Qwen FineWeb | 0.407 | 0.197 | 23.8% | 14.8 / 22.0 | 1.15 |

[Full descriptors and provenance](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v11/training-space-descriptors.csv).

Use these as **measured diagnostic classes**, with overlapping membership:

- **Family-dominated neighborhoods:** Jina Pile and the paired FineWeb panels
  have large companion fractions. Their dimension estimates change substantially
  after family exclusion. Adding companions improves headline recall while
  outside-family recovery can worsen; report both.
- **Different representation, different neighborhood task:** MONET CLIP and DINO
  share source items but only 15.89% of their 15 nearest source neighbors. In paired intervention
  tests, DINO gains more from added support at B15 and from longer fitting at
  B2000, but can suffer larger broad losses under hierarchy or blending. This
  shows an effect of changing the embedding representation while keeping items
  matched. It does not isolate architecture, preprocessing or semantic correctness.
- **Coverage limited local views:** OpenAlex's 64-region coverage is substantially
  lower than DINO's, and its retained broad map is stronger. Measure owner loss
  before tuning the local optimizer. The contrast with Jina and MONET does not
  by itself identify the causal embedding property.
- **Population-sensitive competition:** every core representation changes its
  useful budget range when references grow 262K→1M. Equal population fractions
  reduce some differences but do not eliminate them. Source truth also changes
  with population. The fitted maps and query positions stay fixed in these
  extensions; this is not a pure density intervention.
- **Budget-dependent local ranking:** with the final million-reference routes
  held fixed, local refitting improves B15/B250 over parent coordinates in all
  eight cases. At B2000 it loses in both CLIP dimensions, improves in OpenAlex
  2D, and remains unresolved in the other five cases. Measure ranking within
  the eligible view separately from excluded truth; additional local fitting
  is not a general improvement at every budget.
- **Geometry descriptors without a validated repair:** high mean direction in
  CLIP or narrow radius distributions in text are useful diagnostics, but
  centering/whitening results do not turn them into a recipe selector.

Paired Jina/Qwen source-neighbor overlap is 51.64%. All 64 paired intervention-response
intervals cross zero. This is unresolved response difference, not equivalence
or evidence that their embeddings are interchangeable. Eight representations
from five corpus families are too few for a validated geometry-to-recipe
classifier. The table names mechanisms to test, not automatic policy rules.
[Paired responses](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-response-findings-v1.json).

## Current construction recipe and acceptance procedure

1. **Freeze corpus identity and held-out roles.** For OpenAlex target the retained
   125,130,657-row deduplicated population. Define document/family exclusions,
   stable IDs and main/wide evaluation references before fitting. The locally
   qualified reservoir is 23,999,693 rows; that is not evidence that the complete
   retained corpus is locally available.
2. **Start with nested uniform supports.** Applying this hierarchy recipe at
   2M/4M/12M training sizes remains a separate scale-up from these 65K/262K/1M
   experiments. Earlier support-size experiments do not validate the hierarchy
   at those sizes. Preserve common evaluation queries and report support coverage
   and cost. Representative sampling is an ablation, not the default winning method.
3. **Fit and retain a global parent.** Use qualified source-neighbor graphs and
   record all fit ancestry, graph edges, epochs and actual times. A stronger
   parent is a broad-fidelity control; row-epochs alone are not runtime equality.
4. **Train local views with context.** The tested nested construction uses
   balanced parent-space median splits, half-core halos and fixed local work.
   Core membership is nested; halos need not be. Route with training-source
   neighbor votes, without looking at held-out map scores.
5. **Project offline in bounded batches.** Keep local reference coordinates fixed,
   insert in the raw local fit frame, and align after insertion. Qualify source
   search accuracy and replay placement witnesses. Persist compact coordinates,
   route IDs and audit witnesses; stream full neighbor arrays when possible.
6. **Evaluate explicit views at multiple populations and budgets.** Keep parent,
   local and intermediate views separate. Measure global-denominator recall,
   excluded truth, within-view misses, secondary-candidate competition, cohort
   effects, query movement and individual transition losses. Continuous camera
   zoom has not been tested by these discrete neighbor-budget policies.
7. **Choose a policy on development data, then freeze it for fresh validation.**
   Use all required budgets and cohorts, keep interval families explicit, and
   compare against both work-matched flat controls and the strongest retained
   map. Do not select a threshold from the dense curves and call it confirmed.
8. **Promote only within demonstrated scope.** No current candidate meets all
   frozen fresh requirements. These steps provide a reproducible experimental
   construction path, not a validated universal production map.

Representative cluster labels, title-only previews and the external search API
are still product/data-integration work. This campaign does not claim those
features are implemented or that abstract storage has been replaced.
The earlier selected OpenAlex recipe remains the build candidate; this campaign
does not supply a qualified replacement. Applying the generic hierarchy at the
requested 2M/4M/12M supports still requires its own scale and fresh checks.

## Final parent experiment: all three populations complete

The frozen stronger-parent test puts 413 epochs into the shared parent, then fits
64 local regions at 100 epochs each, compared with the previous 263-epoch parent
recipe and flat563. Total hierarchy work is 563N row-epochs, with 65 fits and two query
placements; flat563 has one fit and one placement. A parent-coordinate view
restricted to the new 64 routes separates candidate restriction from local refit.
Parent geometry, partition, routing and initialization still change together.

All four core representations in 2D/3D are retained: 262K training/main references,
1M references, plus both OpenAlex dimensions on the common retained panel. There
are 192 main, 240 wide and 24 retained comparisons. These use exposed development
queries. All three whole audits and all eleven figures are complete. All
512 local fits finished at 10:42 UTC, and million-reference placement finished
at 11:41 UTC. The wide audit independently checked 6,400 geometric score cells,
4,096 source witnesses, 10,240 placement scalar cells and 40 bootstrap draws;
the complete main audit supplies its eight full local-fit replays.

The main policy improves B15 over flat563 by +5.09/+4.40 pp in OpenAlex 2D/3D.
All eight main B15 intervals cross zero versus the previous hierarchy, and the
worst eligible change is −4.14 pp for DINO 2D's synthetic-flux-klein cohort
(66 families). Parent-only coordinates restricted to 64 routes lose every
broader-budget comparison with the full parent. Local refitting recovers some
within-view ranking, but source-neighbor exclusion still limits the view.

At one million references, all eight B15 intervals again cross zero versus the
previous hierarchy (means −0.31 to +0.64 pp). The new policy gains B15 over
flat563 by +4.22/+3.86 pp in OpenAlex 2D/3D. All 32 broader-budget intervals
against flat563 cross zero. Relative to the old policy, B2000 improves for both
DINO dimensions and OpenAlex 2D; the latter is +1.10 pp [0.01, 2.16]. Other
improvements are selective. Broad equality to flat413 remains a construction
identity because the policy uses that exact parent.

The fixed-route control also changes with population. Main-panel local refitting
improves B2000 over parent coordinates in all eight cases. At 1M references,
CLIP loses −1.12/−1.49 pp in 2D/3D, OpenAlex 2D gains +0.97 pp, and five
intervals cross. Main and wide results therefore cannot be collapsed into a
single ranking of local optimizers.

Switching from the local view at B15 to the parent at B250 loses recall for
1.86–4.98% of main queries, despite positive average changes. Query movement's
95th percentile reaches 0.445 of the parent training RMS radius; this is a
discrete-view measurement, not a continuous camera-zoom guarantee. Broad equality
to flat413 is by construction because the policy uses that parent directly.
At 1M references the first-transition loss is 2.34–6.01%, including 6.01/4.25%
for OpenAlex 2D/3D. Query movement is identical to the main panel because query
positions are reused; the changed recall loss comes from the reference/truth
population. Cohort losses remain: wide OpenAlex 2D Environmental Science loses
3.40 pp at B2000 versus flat563 (100 families), and Chemistry loses 5.83 pp at
B64000 (40 families). These are descriptive cohort means.

The new policy retains 5–7.5 MiB of support coordinates and 17–25 MiB of
million-reference coordinates/routes per case. Recorded fit calls total
699–991 seconds; recorded full-panel placements total 2,040–2,299 seconds.
These shared-host component times are nonadditive observations. Isolated
source-search and complete end-to-end times remain unmeasured.
[Main findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-main-findings-v1.json) ·
[Wide findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-wide-findings-v1.json) ·
[Retained findings](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-retained-findings-v1.json) ·
[Frozen intent](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-intent-v1.json) ·
[Admission](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-production-registration-v1.json).

## Metrics, provenance and resources

The primary metric is recall of the 15 nearest source neighbors among the map's
nearest B candidates, with fractional credit for ties and the global denominator
of 15 retained for local views.
A query's relevant source neighbors are recomputed on each reference population.
Bootstrap units are unique source families, conditional on the fixed fitted maps.
Cohorts below 40 query families remain unassessable. Crossing zero is not
equivalence; exact policy identities are marked as construction identities.

The fresh assessment contains 536 comparisons across 16 main, eight wide and two retained
cases, with 142 lifecycle records. Its whole audit independently checked 19,712
geometric score cells and 13,564 decision checks. Late studies retain their own
original families; dense curves are descriptive. All scientific failure records
and successful successor records remain available.

Three operational recoveries matter. Fresh retained local ANN failed its accuracy
gate and was replaced, before map outcomes, by exhaustive FP64 local search across
all 128 regions; completed global ANN remained unchanged. The late curve report
exceeded 0.03 GiB after generating figures; recovery preserves the same figures
and source rows with an explicit 0.035 GiB allowance. The backbone qualification
also records a post-fit alignment roundoff amendment across package stacks:
raw fit/placement replay remains bit-exact; alignment metadata/coordinates must
agree within 1e−13/1e−12 absolute tolerance. Observed maximum coordinate error is
3.55e−15. None changes quality metrics or selects an outcome.

The final evaluation uses lossless compressed bootstrap storage after a
pre-evaluation footprint check. All draws, columns and float64 values remain;
8.64 million representative values round-trip exactly and the full inference
record matches the original implementation. The pending tasks were superseded
before launch, and the original fitting/placement release remains unchanged.
[Storage qualification](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-qualification-inspection-v1.json).

Aggregate limits remain 26 CPUs / 96 GiB reserved RAM, at least 16 GiB available RAM,
GPU memory below 30 GB and both GPU leases, 80 GiB campaign artifacts, and at least
150 GiB free on each data volume. The stronger-parent study has a reduced 0.28 GiB
artifact allocation, plus 100 MiB reserved for closure. Never trade away source
accuracy, cases or the deadline to fit another experiment.

Coordinate payload forecasts for 125,130,657 OpenAlex rows: float32 2D+3D is
2.331 GiB per training support, or 6.992 GiB for three pairs. IDs, routes, metadata,
indexing, headers and copies are additional. Full 30-neighbor arrays would cost 41.95 GiB
with float64 scores or 27.97 GiB with float32 scores; they need not persist for
streamed offline placement. Title bytes remain unmeasured.
[Storage budget](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/corpus-coordinate-storage-budget-v1.json).

That coordinate estimate covers one stored level per training rung. Retaining
two levels for each 2M/4M/12M rung raises the coordinate payload to 13.984 GiB;
three levels require 20.977 GiB. Additional reference copies and routes depend
on the chosen policy. An additional uncompressed float16 embedding copy alone
would be 179.001 GiB. At the recorded free-space snapshot, neither volume can
hold that whole extra copy while preserving the 150 GiB floor. Full-corpus work
therefore needs streaming, explicit sharding, or a separate storage/reclamation
plan. These figures do not estimate the eventual dataset package's compression.
[Deployment headroom snapshot](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/deployment-headroom-snapshot-v1.json).

## Literature and closeout

The library now distinguishes overlap in coarse affinity estimation from
membership overlap in detailed views. HSNE influence sets and HUMAP's RNH
similarity overlap should not be described as replications of these secondary
reference placements. The notes also retain the density/local-repair and
optimizer/frame caveats.
[HSNE](../research/markdowns/0278-hierarchical-sne.md) ·
[HUMAP](../research/markdowns/0279-humap.md) ·
[Source review](../research/reviews/2026-10-19-hierarchy-overlap-distinction.json).

The [complete evidence index](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-final-evidence-index-v1.json)
binds 13 evidence groups and 54 reviewed figures. Its 9,480 comparison records
include dependent budgets, populations and construction identities; they are
provenance counts, not pooled statistical power. Descriptive curves remain
separate from original interval families.

The [execution closure](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-execution-closeout-v1.json)
verifies 342 immutable task registrations, 118 source releases and 17,084 source
file hashes. All 327 launched studies have terminal records and no owned workers
remain. The [49 historical dispositions](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-task-dispositions-v1.json)
retain failed, superseded and unadmitted attempts with their completed successors
or reviewed no-repair decision. The idle admission queue was deliberately stopped
after science completed; its generic interruption label is explained by the
[shutdown receipt](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/queue-shutdown-v1/summary.json).

Closure storage is 79.87 GiB, below the 80 GiB cap, with about 254.59 GiB and
313.91 GiB free on the two data volumes. Observed reservation peaks were 26 CPU
threads, 96 GiB RAM and one GPU stage. Resource monitors are sampled, so they
do not certify every instantaneous peak. The measured construction recipe and
its failures are complete; production replacement, continuous zoom and actual
125M-row quality remain outside the demonstrated scope.
