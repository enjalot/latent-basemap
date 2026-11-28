# Scale, Explained

This owner-authorized goal investigates fresh confirmation, difficult-query routing,
UMAP's scale behavior, and composition of density transport, selective query search
and routing. It also isolates training-data size from the number of successful
optimizer updates. Results and immutable experiment contracts live at
`/data2/latent-basemap-research/scale-explained-20261026`.

All registered experiments and evaluations are complete. Halving search improves
mean top-15 retrieval on fresh queries and composes with density adjustment and
the existing router. The attempted learned router failed its quality gate.
The neural controls show that the benefit of 4M support depends on training
budget and sampling-window size. The pinned UMAP implementation also benefits
from a wider window, but Fineweb's scale reversal remains. More data alone is
not an adequate explanation of the original scale results.

| Research question | Completed evidence | What it supports |
| --- | --- | --- |
| Does the search gain survive fresh queries? | On 4,096 fresh queries, halving raises top-15 recall from 31.28% to 32.62%; the gain is 1.34 percentage points, with a 95% family interval of [1.18, 1.51]. All five broader-budget guards pass. | The mean gain confirms on the frozen maps. Some queries worsen, and this does not establish robustness to new teachers or partitions. |
| Can routing recover the hard queries within the same cost limits? | An oracle raises hard-query coverage from 74.89% to 93.43%, but the registered learned router reduces it to 73.33%. | There is headroom, but this predictor does not realize it and fails the registered quality gate. |
| Why does UMAP change with scale? | At 4M support, widening the window from 200k to 400k raises B15 by 0.772 points on OpenAlex and 1.313 on Fineweb. Both paired initializations match exactly. Continued optimization helps both datasets, but near-matched-work 4M has no clear B15 advantage on OpenAlex and loses 3.273 points on Fineweb. | Window size and training work matter. The wider window resolves OpenAlex's small B15 decline relative to 2M; Fineweb's reversal persists. These results concern the pinned implementation and one spectral seed. |
| Do density adjustment, search and routing work together, at what cost, and does 3D help? | The frozen combination passes fresh recall and routing-cost guards. Mean warm local embedding-to-response latency is about 551 ms for native and 553 ms for density. The 3D comparison improves top-15 recall but fails the broader 1% guard. | The 2D composition is supported in this workload. A larger 3D fit is not admitted, and browser/network costs remain unmeasured. |
| How much comes from more support versus more training? | The neural factorial, schedule and sampling controls are complete. At B15, 4M has no clear benefit at the smaller update budget and gains 0.288 percentage points at the larger budget. Under a fixed 500k window and update clock, 4M loses 0.283 points; widening its window recovers 0.285. | Extra training and sampling-window size matter. There is no unique percentage attributable to more data, and these single-seed controls do not establish a universal scaling law. |

Here, top-15 recall (B15) measures how much of the true embedding-space
15-neighbor set appears among the 15 nearest map candidates. A larger candidate
budget allows more map candidates; the 1% budget uses 1% of the reference
population for that comparison. The percentage-point changes above are absolute
recall differences. Different datasets, reference panels and map pipelines have
separate baselines, so their headline recall numbers are not interchangeable.

The completed October 24 scale48 campaign is inherited read-only. Its actual-4M
support/direct-512, cold-reference-map result is the primary map baseline. Its
earlier 2M-support/256-to-512 occupancy maps are separate evidence.

The [final evidence bundle](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/manifest.json)
contains six PNG/SVG figures and complete recall/contrast/density CSVs. All 281
active jobs completed; the source/output/resource audit and artifact review passed.

## Registered design

1. Completed the OpenAlex 2M/4M support by 323,102/650,874 successful-update
   factorial, reusing its two diagonal cells and training the off-diagonals from
   the original initialization. The same 4,096 development queries and 1M heldout
   references serve every cell. Common-schedule prefixes and four sampling
   controls distinguish additional mechanisms. Matched successful updates match
   batch work, not wall time or FLOPs.
2. Audited actual random variation in the reference layout. Changing the seed
   with deterministic explicit initialization produced identical maps. Two
   registered 1% initialization perturbations therefore test conditional local-map
   sensitivity; neither counts as an independent teacher/partition replication.
3. Audited work/article-family exposure and evaluated ten frozen methods on
   4,096 fresh primary queries. The additional 4,096-query reserve remains unopened.
4. Evaluated a cost-matched routing oracle and a source-only learned predictor
   under the deployable router's request and payload caps, separating coverage
   from ordering within loaded tiles.
5. Completed pinned UMAP graph/initialization controls, fixed versus fractional
   negative windows, matched event work, and fitted/insertion readouts on
   OpenAlex and Fineweb. Every registered condition and budget is retained.
6. Completed density/search/router compositions in four support/reference cells,
   fresh confirmation at 4M, local embedding-to-response timing, and the bounded
   3D comparison. Browser rendering and wide-area network remain unmeasured.
   The failed broad-budget 3D guard prevented a larger 3D fit.

## Training-work interpretation

The primary factorial uses the original cosine schedule completed over each
declared update budget. At a fixed budget, both support sizes have the same
learning-rate schedule. Within a support size, the longer-budget contrast includes
both more updates and the longer cosine schedule; it is a training-budget
intervention, not a pure extra-steps claim. A separate common-horizon checkpoint
comparison distinguishes schedule stretching from extra training.

This factorial answers the registered question about the coarse N2 neural map.
Each model directly places the same development queries and heldout references.
The search, density and routing studies use separately frozen hierarchies and
local reference maps. Propagating a neural-control result through the full atlas
would require rebuilding that hierarchy and its local maps for each condition;
the neural recall changes cannot simply be added to the fresh search gains.

The original 4M run completed about twice as many successful updates as the
original 2M run, while keeping the average pair exposure per training point
almost equal. Each successful neural update samples 1,638 positive pairs,
giving the following completed exposures:

| Support | Successful updates | Pairs in successful updates | Pairs per support point |
| --- | ---: | ---: | ---: |
| 2M | 323,102 | 529,241,076 | 264.62 |
| 2M | 650,874 | 1,066,131,612 | 533.07 |
| 4M | 323,102 | 529,241,076 | 132.31 |
| 4M | 650,874 | 1,066,131,612 | 266.53 |

Comparing rows with the same update count asks what more support buys at fixed
total batch work. Comparing the original diagonal asks what more support buys
when work grows with it. These are counts of sampled pair events, including
repeats, not unique examples, nonzero gradients or FLOPs. Skipped AMP batches
add compute work outside these counts. The historical receipts do not retain
their skipped-attempt counts; the new fits record them explicitly.

The original neural rank window stays at 25% of support. Its absolute size and
epoch-based refresh cadence change with support. Record these effects explicitly;
the factorial alone does not isolate them. The qualified step-clock controls
below test these sampling effects. UMAP epochs/edge events and neural updates are
different units and must not be equated.

Use paired identity-family intervals, seed dispersion, and whole-owner density
sensitivity. Keep development and confirmation results separate. Failed gates,
incomplete jobs and inherited costs remain visible. Do not select or report a
single favorable scalar in place of the full comparison.

## Execution

`bootstrap.py` creates the campaign. `scheduler.py` is a source-bound copy of the
previous local resource controller with this campaign's identity and output root.
Every numerical job has an immutable spec, an execution receipt, source snapshots,
and resource accounting. CPU work and GPU work may overlap within aggregate limits.
The initial envelope is 40 GPU-stage hours, 880 CPU-core hours and 50 GiB of new
storage, with a 60 GiB filesystem floor. The 72-hour admission horizon is an
operational limit chosen for this campaign, not a user-specified deadline.

## Results, October 26–27

The training-work factorial is complete. The long-budget 2M fit completed exactly
650,874 successful updates in 10,570.7 seconds of fit time. The short-budget 4M
fit completed 323,102 successful updates in 5,175.0 seconds, with 144 skipped AMP
attempts and no nonfinite loss or gradient. All four models record the same
initialization fingerprint, `8538783503be70ef` (a truncated SHA256 fingerprint).
On the unchanged panel of 4,096 development queries and 1M heldout references,
coarse-neural B15 recall is:

| Support | 323,102 updates | 650,874 updates |
| --- | --- | --- |
| 2M | 0.028483 | 0.031576 |
| 4M | 0.027539 | 0.034456 |

The registered B15 contrasts use 10,000 paired identity-family bootstrap draws.
Their 99% intervals use Bonferroni adjustment for nominal 95% coverage within this five-contrast
family, conditional on these fitted maps, supports and reference panel.

| Contrast | B15 change, percentage points | 99% interval, percentage points |
| --- | ---: | ---: |
| 4M minus 2M, at 323,102 updates | -0.094 | [-0.342, +0.161] |
| 4M minus 2M, at 650,874 updates | +0.288 | [+0.011, +0.573] |
| Larger update budget, at 2M support | +0.309 | [+0.059, +0.565] |
| Larger update budget, at 4M support | +0.692 | [+0.438, +0.952] |
| Support-by-budget interaction | +0.382 | [+0.005, +0.745] |

The original diagonal gain is +0.597 percentage points. Changing support first
gives -0.094 points, followed by +0.692 from the larger budget at 4M. Changing
the budget first gives +0.309 points, followed by +0.288 from larger support.
Both paths sum to the same gain. Because the factors interact, neither path
provides a unique causal percentage for "more data." The sampling policy still
couples absolute window size and epoch refresh cadence to support size.

The larger budget includes a stretched cosine schedule. At the 1% candidate
budget, its effects are unclear at both support sizes: the paired descriptive
95% intervals include zero. The full report retains all six recall budgets;
the B15 finding is not a claim of uniform improvement.

![Completed neural factorial across all six recall budgets](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/neural-factorial.png)

The figure copies the stored cell means. The contrast table supplies the primary
uncertainty estimates; neither includes variation across independent training seeds.

The long-schedule 2M epoch-10 checkpoint is safely preserved at 297,988
successful updates. Both registered 323,102-update prefixes of the
650,874-update cosine schedule have completed. The 2M arm resumed the preserved
full checkpoint; the 4M arm started from the original seed.
Qualification passed: the stopping/checkpoint hook leaves training unchanged,
and checkpoint continuation reproduces uninterrupted weights bitwise.
These controls separate schedule stretching from extra optimization along the
same configured schedule. Both new fits passed saved-model projection replay,
initialization-fingerprint checks, exact rank witnesses and canonical identity
audits. The 4M fit used 5,224.1 seconds and recorded 323,248 attempted batches,
including 146 skipped AMP attempts, to reach 323,102 successful updates.
The 2M continuation used 413.4 seconds for 25,114 additional successful updates.
Its earlier 297,988 updates are inherited work; its short invocation time is
not a full training-cost comparison with the 4M fit.

| Common schedule, stopped at 323,102 successful updates | B15 recall | Recall at 1% |
| --- | ---: | ---: |
| 2M support | 0.023617 | 0.736556 |
| 4M support | 0.024170 | 0.728597 |

The common-schedule paired report is also complete. Its five primary B15
contrasts use 99% intervals, with the same within-family multiplicity treatment.
At this shared prefix, 4M gains 0.055 percentage points at B15, with an interval
of [-0.184, +0.295]: no clear difference. All five larger budgets favor 2M under
their descriptive 95% intervals.

Stopping the long schedule at 323,102 updates performs worse at B15 than
completing the short schedule: -0.487 points at 2M (99% interval
[-0.734, -0.234]) and -0.337 at 4M ([-0.579, -0.091]). Continuing from that
prefix to the long-schedule endpoint improves B15 by +0.796 points at 2M
([+0.545, +1.048]) and +1.029 at 4M ([+0.780, +1.281]). Thus schedule setting
and further optimization both matter. At the 1% budget, continuation is clearly
positive for 4M under its descriptive 95% interval; the 2M interval includes zero.

The absolute rank window and epoch-based refresh cadence still differ with
support. Those differences prevent a claim about support size alone from this
table. The native force correction is the same at both support sizes because
both use a 25% window; the sampling controls preserve that correction when they
change the window fraction.

Four additional 323,102-update fits are registered to separate
support, absolute rank window and refresh cadence. They compare 2M/500k and
4M/500k with a common successful-update refresh clock, then 4M/1M on that clock
and on the original epoch clock. Repulsion strength stays fixed. Rank directions
use a shared ordinal seed sequence isolated from the edge-sampling RNG. GPU
qualification established unchanged legacy weights, exact refresh events,
and bitwise checkpoint continuation. All four fits and their retrieval/density
readouts are complete. Each reached exactly 323,102 successful updates and passed
saved-model replay. The step-clock arms recorded all 11 registered refreshes;
the epoch-clock arm recorded six. Every refresh preserved the edge-sampler RNG.

| Support / window / refresh clock | B15 recall | Recall at 1% | Heldout density Spearman |
| --- | ---: | ---: | ---: |
| 2M / 500k / updates | 0.028597 | 0.731738 | 0.241015 |
| 4M / 500k / updates | 0.025765 | 0.709408 | 0.159509 |
| 4M / 1M / updates | 0.028613 | 0.743018 | 0.208474 |
| 4M / 1M / epochs | 0.028532 | 0.740804 | 0.213223 |

| Registered contrast, with 323,102 updates throughout | B15 change, percentage points | 98.33% interval, percentage points |
| --- | ---: | ---: |
| 4M minus 2M at fixed 500k window, update clock and force | -0.283 | [-0.519, -0.050] |
| 1M minus 500k window at fixed 4M support, update clock and force | +0.285 | [+0.053, +0.527] |
| Epoch minus update clock at fixed 4M support, 1M window and force | -0.008 | [-0.240, +0.219] |

These intervals use 10,000 paired family draws and Bonferroni adjustment for
nominal 95% coverage within the three primary B15 contrasts. At every broader
budget, the fixed-window support contrast is negative and the wider-window
contrast is positive under descriptive 95% intervals. At the 1% budget, those
changes are -2.233 points ([-2.811, -1.650]) and +3.361 points
([+2.845, +3.875]). Every recall-budget interval for the clock contrast includes
zero; this is no clear effect in this run, not proof that cadence never matters.

The fixed-window comparison halves both work per support point and the window's
fraction of the population when support doubles. Widening the window restores
the original 25% fraction. This helps explain why support size cannot be assessed
independently of the sampler configuration. The controls also use a separate
rank-direction RNG, so their contrasts cannot be spliced into a unique causal
decomposition of the original factorial. The native-to-isolated-RNG comparison
is retained as descriptive evidence. All four arms share one initialization seed;
the larger support necessarily has a different graph.

Density is a separate diagnostic. All ten neural maps have completed readouts
on their fitted supports and on the common 1M heldout panel. On that common panel,
more training changes Spearman from 0.232656 to 0.255518 at 2M, and from 0.202000
to 0.203404 at 4M. Widening the 4M sampling window changes it from 0.159509 to
0.208474. These are descriptive correlations using identical source-only anchor
pools and eligibility rules; the query-recall intervals do not apply to density.
Different fitted-support universes are reported separately.

![Schedule and sampler contrasts at B15 and the 1% budget](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/neural-controls.png)

The B15 panel uses 99% schedule intervals and 98.33% sampler intervals from
their separate registered families. The 1% panel uses descriptive 95% intervals.

Density adjustment followed by halving search has completed in all four cells.
All six development recall-budget lower bounds pass the registered -0.002 guard
against native-map halving. These are conditional development comparisons.

| Training support | References | Native halving B15 | Density + halving B15 |
| --- | --- | --- | --- |
| 2M | 1M | 0.324032 | 0.323665 |
| 2M | 4M | 0.316504 | 0.316130 |
| 4M | 1M | 0.325985 | 0.325643 |
| 4M | 4M | 0.322445 | 0.322493 |

The density gain also remains positive when resampling 16 larger regions from
depth four of each original hierarchy. The gains in the table's order are
0.010748, 0.009767, 0.012751 and 0.013142. For actual 4M support and 4M references,
the region interval is [0.010433, 0.015283], compared with the inherited
512-owner interval [0.010976, 0.015429]. All reference coordinates remain inside
their frozen half-open owner bounds. This is a declared secondary sensitivity
analysis after the density gains were known; it does not include training-seed
variation. A duplicate archive-key error in the first serialization attempts
was corrected through a bound adapter, retaining those failures and costs.

The original CPU scorer rejected FP64 coordinate artifacts before scoring. The
replacement retains FP64 coordinates, passes 40 exhaustive precision/tie/self-ID
fixtures, replays every saved density-four-start control query, and checks six
exhaustive full-reference witnesses for every map. The failed v1 attempts and
their costs remain in the artifact directory; v2 produced the accepted results.

The selected routing dependency chain now replays the original native-map unions,
payloads and requests on four fixed queries in each support/reference cell.
Density-map coarse/fine cells and anchor postings are rebuilt before routing.
All four support/reference compositions pass their recall and cost guards for
both crossfit195 and worst195. In the actual-4M-support/4M-reference case, density
plus halving plus crossfit195 has recall 0.874935 at the full-reference 1% budget,
with mean requests 1.95015 times bulk12. These are development results.

Fresh confirmation is complete. All ten registered predictions were frozen
before scoring the 4,096 primary queries, whose identity families are disjoint
from the retained exposure inventory. The additional 4,096-query reserve remains
unopened. Halving raises native-map B15 from 0.312777 to 0.326188: a gain of
0.013411, with a 10,000-resample paired-family 95% interval of
[0.011816, 0.015088]. All five broader-budget lower bounds pass -0.002.
Density plus halving reaches 0.326538 and passes every recall guard against
native halving. With the frozen development-calibrated crossfit195 router,
density plus halving reaches 0.872428 at the 1% budget, with mean requests
1.950019 times bulk12; every payload and maximum-request guard passes.
The worst195 policy also passes. These intervals remain conditional on the
frozen maps and reference population, and do not cover unrecorded exposure or
embedding-model pretraining.

The primary result is a mean improvement, not a claim that every query improves.
Fresh zero-B15 fractions are 0.029541 for four-start and 0.033447 for halving.
The report retains the frozen hard205 cohort, all inverse-budget tails and
source-distance excess. The learned router's failed development result has not
been promoted or tuned using these fresh queries.

![Fresh confirmation across all six recall budgets](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/fresh-composition.png)

The figure shows the primary search and density/router composition methods.
All ten frozen methods remain in the confirmation report.

The first fresh source-lookup attempt failed development replay because padding
every owner GEMM to 512 rows changed FP32 rounding and swapped two interior neighbors
for one query. A bound recovery freezes each owner's historical GEMM row count.
All 4,096 saved neighbor lists, reversed requests and individual requests for
every observed owner replay exactly before that producer opens primary vectors.
The failed run and its costs remain retained; no equality check was relaxed.

The two actual-4M reference fits with 1% initialization perturbations have
completed, each in about 66 minutes with zero ownership or boundary violations.
Their insertion and scoring are also complete. On development queries, halving
improves B15 over four-start by 0.012109 and 0.012305, respectively, and passes
the five broader-budget guards in both maps. Absolute map performance varies:
one repeat loses 0.002376 at B2000 relative to the original halving map. They measure
local initialization sensitivity conditional on the same coarse teacher and
hierarchy. Fresh halving B15 is 0.326278 and 0.327181 for these two repeats,
compared with 0.326188 on the original map.

All pinned UMAP window and work controls are complete. Within each dataset,
the new 200k and 400k window fits have bitwise-identical captured initialization.
Both new default-window fits also reproduce the historical coordinates bit for
bit. The input/fit review passed. The four full fit times were 4,484.1 and
4,396.8 seconds for Fineweb's 400k and 200k windows, and 4,104.2 and 4,318.7
seconds for OpenAlex's. These are observed invocation costs, not isolated
performance effects of changing the window.

The insertion evaluator replays all 4,096 historical development placements
on both datasets, plus independent heldout witnesses. Every new condition has
separate development, fitted-query and conditional-reinsertion readouts against
heldout and fitted references. Reinserted training queries remain explicitly
labeled as exposed to reference fitting.

A pre-outcome identity review found six repeated families among Fineweb's
4,096 fitted queries. A qualified reporting adapter now uses the audited
4,090 families for secondary fitted/reinserted bootstrap intervals. OpenAlex's
fitted-query families are all distinct and retain the exact original group
coding. Primary development comparisons already used the correct family
groups; their statistics and all numerical placements remain unchanged.

A qualified observer recorded the new UMAP fits' exact optimizer initialization,
RNG state and graph-array fingerprints without changing their endpoints. The
work-control contract chose an integer epoch count using scheduled events
alone, targeting the historical 2M/200-epoch work within 1% for both positive
and negative events. It compares an uninterrupted prefix of the 200-epoch
schedule with a completed short schedule from the same 4M graph and initialization.
The graph-only event plan selected 101 epochs for both datasets. Relative to the
2M/200-epoch target, the 4M/101-epoch positive-event discrepancy is -0.077% on
OpenAlex and -0.125% on Fineweb; negative-attempt discrepancies are -0.680%
and -0.723%. Both meet the registered 1% tolerance. The direct-optimizer input
reconstruction, uninterrupted-prefix endpoint and event-counter qualifications
passed. Both prefix invocations reproduce their full 200-epoch baseline endpoints
bitwise. The following means use the same development4096/heldout1M identities
within each dataset; all six budgets and other evaluation panels are exported.

| Support / window / schedule | OpenAlex B15 | OpenAlex 1% | Fineweb B15 | Fineweb 1% |
| --- | ---: | ---: | ---: | ---: |
| 2M / 200k / completed 200 epochs | 0.023633 | 0.644401 | 0.066439 | 0.796126 |
| 4M / 200k / completed 200 epochs | 0.022550 | 0.636735 | 0.036556 | 0.752474 |
| 4M / 400k / completed 101 epochs | 0.021794 | 0.488981 | 0.033708 | 0.655924 |
| 4M / 400k / epoch 101 of 200 | 0.026742 | 0.579541 | 0.045850 | 0.720345 |
| 4M / 400k / completed 200 epochs | 0.030273 | 0.648014 | 0.049691 | 0.756706 |

The 400k window restores the historical 2M window fraction of 10% at 4M support.
The paired window comparison holds the 4M graph, initialization and 200-epoch
budget fixed. Its two primary B15 intervals use 97.5% confidence for nominal
95% coverage within that contrast family.

| 400k minus 200k window at 4M | B15 change, percentage points | 97.5% interval |
| --- | ---: | ---: |
| OpenAlex | +0.772 | [+0.556, +0.994] |
| Fineweb | +1.313 | [+1.038, +1.595] |

The five broader-budget descriptive 95% intervals are also positive in both
datasets. Comparing the wider-window 4M map with historical 2M gives +0.664 B15
points on OpenAlex (descriptive 95% interval [+0.448, +0.881]), but -1.675 on
Fineweb ([-1.995, -1.353]). At the 1% budget, OpenAlex's scale contrast remains
unclear and Fineweb still loses 3.942 points. Thus a fixed absolute window
explains part of the observed scale behavior, while Fineweb's reversal remains.
These scale comparisons still change support, graph and total work.

![UMAP window contrasts across all six budgets](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/umap-window.png)

The work controls distinguish schedule settings from further optimization.
The 101-epoch short run and the 101-epoch prefix have the same scientific event
counts; their optimizer/adaptation schedules differ. Continuing the prefix to
200 epochs follows the same configured trajectory. The six primary B15 contrasts
use 99.1667% intervals for nominal 95% coverage within their family.

| Work-control contrast | B15 change, percentage points | 99.1667% interval |
| --- | ---: | ---: |
| OpenAlex: continue from epoch 101 to 200 | +0.353 | [+0.130, +0.578] |
| OpenAlex: long-schedule prefix minus completed short schedule | +0.495 | [+0.273, +0.729] |
| OpenAlex: 4M/101 epochs minus 2M/200, nearly matched events | -0.184 | [-0.443, +0.069] |
| Fineweb: continue from epoch 101 to 200 | +0.384 | [+0.063, +0.693] |
| Fineweb: long-schedule prefix minus completed short schedule | +1.214 | [+0.884, +1.543] |
| Fineweb: 4M/101 epochs minus 2M/200, nearly matched events | -3.273 | [-3.717, -2.817] |

Both schedule and continuation contrasts favor the long-schedule trajectory
at all five broader budgets under descriptive 95% intervals. In the nearly
matched-work support comparison, every broader budget favors 2M in both
datasets; recall at 1% falls by 15.542 points on OpenAlex and 14.020 on Fineweb.
Matching work therefore provides no clear 4M advantage here. Event counts are
scheduled positive activations and negative candidates, not accepted gradients
or FLOPs. Across support sizes, graph and spectral initialization change, and
fixed total work gives different work per point. This is one-seed development
evidence about this pinned implementation, not a universal sample-size law.

![UMAP work and schedule contrasts across all six budgets](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/umap-work.png)

The conditional reinsertion diagnostic also depends on the reference panel.
At the 400k window, reinserting the same already-fitted queries improves B15
against heldout references by 0.986 points on OpenAlex and 1.273 on Fineweb,
with positive descriptive 95% intervals. Against fitted references, the same
intervention loses 0.273 points on OpenAlex and is unclear on Fineweb. This
does not support a single blanket insertion-penalty explanation. It is not an
unseen-query experiment, and the distinct development and fitted cohorts must
not be compared as though placement alone differed.

Retrieval and density also diverge. On the common 1M heldout panel, widening
the 4M window changes density Spearman from -0.055302 to -0.068906 on OpenAlex,
and from -0.025242 to +0.062265 on Fineweb. Fineweb's historical 2M value remains
higher at 0.157637. These are descriptive density diagnostics; all twelve UMAP
maps' fitted-support and heldout readouts are exported separately.

A 101-epoch scientific snapshot requires only its prefix events, but the
observer actually ran all 200 epochs to verify the endpoint. Both complete
invocations are charged: 1,033.3 optimizer seconds on OpenAlex and 882.2 on
Fineweb. The completed short schedules used 378.5 and 373.2 seconds. These
optimizer timings omit inherited graph construction and initialization; they
are not full rebuild costs.

The justified dimensional comparison is complete at 2M support and 1M heldout
references. Recomputing the same halving search on native 2D, voxel 3D and the
3D map's PCA plane exactly replays all 4,096 native 2D placements and the old
four-start metrics. 3D halving raises B15 from 0.324032 to 0.343343, a paired gain
of 0.019312 with a 95% interval of [0.017375, 0.021192]. At the 1% budget, it loses
0.001937, with a 95% interval of [-0.003825, -0.000049], failing the -0.002
lower-bound guard. It also fails that guard against density-adjusted 2D.
The frozen reference-density correlation is 0.438022 in 3D versus 0.444609 in
native 2D. No larger 3D fit is admitted. The same 12 sweeps cost 299.6 and 296.4
summed CPU seconds for all 4,096 queries in 2D and 3D, respectively; these are
incremental search costs, not full request latency.
Different coarse initializers and geometric directions still prevent a claim
that dimension alone caused the differences.
The one-million-reference FP64 coordinate arrays occupy 16 MB in 2D and 24 MB
in 3D. That is a 50% increase for coordinates alone, excluding trees, source
embeddings and other serving state.

Local request timing is complete for native and density maps: three process
restarts per map, then 64 fixed identities twice in opposite order. All 768 warm
responses and six first requests passed the registered consistency checks.
The actual HTTP service receives a 768D embedding, performs source lookup, all placement
stages, routing, file reads for every selected tile, complete-union ranking and
response serialization. It distinguishes process startup from warm requests,
records bounded 16-owner caches and retains all responses. The OS page cache is
not flushed. Wide-area network, text embedding and browser rendering remain
outside this measured scope. Qualification replays the source, placement and
route arrays before timing; a local variable-shadowing error in the first
qualifier was corrected without changing those assertions or numerics.

| Local embedding-to-response workload | Native map | Density map |
| --- | ---: | ---: |
| Mean warm latency | 550.8 ms | 553.4 ms |
| Median warm latency | 555.7 ms | 556.7 ms |
| Descriptive warm p95 | 602.7 ms | 615.6 ms |
| Process startup to service ready | 28.68–29.13 s | 28.73–33.26 s |
| First request after service ready | 0.914–0.960 s | 0.916–1.013 s |
| Mean local tile bytes per request | 424,699 | 424,467 |

The mean paired difference between each identity's median density and native
latency is 1.73 ms. These sequential runs do not establish a causal latency
penalty or a production service percentile. The largest measured stages are
the 64-step Fermi placement (about 265 ms), two source-neighbor lookups
(113–115 ms combined), halving search (85 ms) and routing (43 ms). Tile reads
and complete-union ranking together average about 2.3 ms on this local
filesystem. The sampled device VRAM peak is 16.48 GiB; sampled process-group
RSS peaks are 2.60 and 2.76 GiB. The serving cost includes the resident 4M
source index, even though the coordinate arrays themselves are small.

![Measured local request time by pipeline stage](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/local-request-cost.png)

Construction ancestry now covers 1,629 bound JSON artifacts and 92 distinct
retained scheduler jobs across the two pipelines. A correction links the coarse
neural fit to its scheduler's `complete.json`: its bytes are identical to the
ancestry's `fit_receipt.json`, and the earlier compute-exposure report already
binds both fit and scheduler. This adds 10,486.1 GPU-stage seconds to each
pipeline's accounting without counting the shared fit twice within a pipeline.
The retained v1 report omitted this match. Corrected native/density totals are
27,998.7/28,258.4 summed wall seconds, 82,645.4/83,831.4 CPU seconds and
13,322.4 GPU-stage seconds each, with one failed attempt separately charged.
These historical job totals remain partial inventories, not minimal rebuild
times or elapsed makespans. Unmatched producer timers stay visible.
For the selected density flow,
the sum of 512 owner median CPU times is 22.66 seconds, plus 0.99 seconds for source
fields. The full four-method, three-repeat research worker used 1,069.48 CPU
seconds, including 572.37 seconds of source diagnostics. Flow-only timings
exclude input preparation and assembly and are never called end-to-end costs.

The matched-cost oracle found substantial hard-query headroom: on the hardest
205 development queries, true-neighbor coverage could rise from 0.748943 to
0.934309 within each query's existing request and payload limits. This is an
oracle bound, not deployable performance.

The preregistered learned router did not capture that gain. Its four-family-fold
model combines the existing kernel probability, source-space cell centroids,
cell population and centroid cohesion. The primary regularization setting
reduces hard-query coverage to 0.733333: a paired change of -1.56 percentage
points, with a 95% interval of [-2.89, -0.29]. Overall recall at the 1% budget
falls from 0.874967 to 0.872119. All per-query request/payload limits pass; the
quality gates fail. The stronger-regularization sensitivity is retained as
descriptive evidence and does not replace the failed primary setting.

Prediction diagnostics explain why log-loss alone is insufficient here. The
primary model improves both global and outside-owner log-loss, while worsening
cell Brier score and routing coverage. Optimizing calibrated probability mass
or the routing decision itself remains a research question. The fresh reserve
has not been used to tune this model.

Scoring corrections remain auditable. Fresh scoring v2 removes a redundant
summary call incompatible with the restricted-window output schema. Common-
horizon scoring v3 handles optional work metadata absent from historical fit
receipts and restores the exact retained development metadata path. These
corrections change neither ranking arithmetic nor experiment thresholds. Original
sources, failed receipts, partial arrays and costs are retained.

Common-horizon score headers hash raw uint32 source IDs while the canonical
metric hashes int64 IDs. A separate identity audit verifies exact ordered values,
lossless conversion and equality to the frozen truth hashes, preserving the
original scores and adding a canonical comparison identity. The original 4M
control and both new prefix certificates passed, as did the combined identity
audit. All 4,096 development families
are distinct, so the factorial's paired-row resampling also resamples families
on this panel.

The inherited handoff has one prose error: it says all 16 linear-flow
whole-owner intervals include zero. The underlying receipts and detailed table
show 11 including zero and five positive lower bounds. In particular, all four
linear-radius versus native comparisons have positive lower bounds; all eight
linear-versus-matched-heat comparisons include zero. This correction does not
change the older mean-gain gate, which the 2M-support/4M-reference cell missed.
The prior campaign remains unchanged, with the discrepancy documented here.

## Wikipedia and other evidence gaps

The missing Wikipedia result is the original 12M union panel, which requires
4M training rows plus 8M projection rows. Its fixed row-priority allocation
could supply only 3,635,038 of the additional 4M projection rows, a shortage
of 364,962. Article families and exact-vector duplicates stay in one role;
chunks belonging to families already claimed by training, queries or heldout
references cannot fill the projection role. This is a limit of the frozen
allocation, not a missing download or a claim that Wikipedia has too few rows.

We have 41,969,857 embedded Wikipedia chunks. The valid 4M training, 4M
projection and 1M heldout roles are available, and their prior canonical
evaluations are complete. An older whole-component split has an 8M projection
selector, but its different sampling policy and cohorts prevent substituting
it into this benchmark. Restoring the original 12M target would require a new
registered split or corpus version and new matched controls. It is unnecessary
for the current fixed-reference support/update comparison.

The 41 local text shards also contain article IDs, titles, URLs, chunk indices,
token counts and chunk text; their metadata row counts match the embeddings.
These are useful inputs for checked ID joins and readable failure examples.
They have not yet been turned into independent human relevance labels. A
retired 3.072 GB gathered Wikipedia training cache is separately reproducible
from retained sources; its absence does not mean the data were lost.

The matched-work evidence is now complete. The most useful remaining data are
utility-focused routing labels and independent validation, human semantic
relevance judgments, upstream teacher/partition replicates, and actual
viewer/network/workload measurements. More embedding rows alone would not supply
these. The confirmation reserve remains unopened.

## Next research questions

| Priority | Question | Why it matters now | Evidence or data needed |
| --- | --- | --- | --- |
| 1 | Can routing predict the recall gained by loading a tile under the existing byte/request limits? | The hard-query oracle has substantial headroom, while better log-loss from the learned model did not improve routing. | Marginal tile-utility and overlap labels from development replays, a decision-aligned objective, and a separately registered validation cohort. Keep the failed primary model and all cost guards as controls. |
| 2 | Do the support/work/window effects and search gains survive new teachers, partitions and full atlas rebuilds? | The neural controls use one initialization, and the two reference-map perturbations share the same coarse teacher and hierarchy. | Independent training and partition seeds, matched support/work contracts, and rebuilt local maps for selected conditions. Existing source data suffice; the missing evidence is replication and transfer through the full pipeline. |
| 3 | Do people find useful content faster with the improved map pipeline? | Embedding-neighbor recall is a geometric proxy. The measured 551–553 ms local requests exclude text embedding, wide-area transport and browser rendering. | Checked joins to the existing Wikipedia text/metadata, independently judged query results, browsing tasks, and real viewer/network/cache traces. These would expose semantic failures and establish which latency stages matter in use. |
| 4 | Which objective or initialization changes preserve broad neighborhoods at larger support under matched work? | A wider UMAP window helps, but Fineweb's reversal remains; matched event work favors 2M at every broader budget on both datasets. Retrieval and density can also move in different directions. | New controlled objective/initialization comparisons using the retained graphs and panels, with all six budgets, density and seed variation reported. Another corpus download is not the first requirement. |

The original 12M Wikipedia panel becomes useful when a new question specifically
requires that larger projection population. A newly audited split and matched
controls should precede that comparison; filling the numerical row shortage by
mixing old selectors would change the experiment.

## Evidence and closeout

`completion_audit.py` checks required reports, every active job and expected
output, retained failures and resource charges. It also compares each completed
job's static import closure across retained source snapshots and checks frozen
Python bindings, preserving the explicitly superseded v1 scorer sources. The
audit passed with all 281 active jobs complete and no pending numerical work.
The 15 earlier failed scheduled attempts remain retained and charged. The
campaign used 12.17 GPU-stage hours and 44.58 CPU core-hours, with about 38.1 GiB
of allocated artifacts and no paid cloud. These charges include failed scheduled
work; metadata orchestration is outside that ledger, and inherited construction
costs are reported separately.

The idle campaign controller was stopped after verifying all 281 active-job
receipts were complete and all 596 recorded job-process identities were inactive.
The [controller closeout](/data2/latent-basemap-research/scale-explained-20261026/audits/controller-closeout-v1.json)
records the verified PID and shutdown. The
[final closeout](/data2/latent-basemap-research/scale-explained-20261026/reports/scale-explained-closeout-v1.json)
binds this report, the reviewed exports, the final completion audit and remaining
research limitations. No registered numerical work remains.

`report_bundle.py` exported full recall/contrast/density CSVs and six scientific
figures from all 21 required reports. It copies stored statistics and preserves
each contrast family's registered interval level. The artifact review checked
480 recall rows, 408 interval rows and 44 density rows against their source
reports exactly, with complete coverage and unique keys. CSV values are raw
recall fractions; the contrast figures display percentage points.
The admission revision corrects one dependency label: the
identity audit reports `passed`, while the original queue entry expected
`complete`. The original unexecuted entry is retained, and the renderer,
required reports, numerical results and output paths are unchanged.
The completed `final-evidence-bundle-v3` uses a bound presentation adapter to separate
overlapping factorial labels and clarify that the absolute window varies while
its fraction stays fixed. It preserves all plotted numbers and statistics and
binds the corrected construction-cost inventory. Its initial registration attempt
failed a metadata round-trip check before changing the queue; that record and
the earlier previews are retained. All six final figures were visually reviewed;
the four earlier reviewed figures also match their final PNGs byte for byte.

Exports: [recall means](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/recall-means.csv),
[paired contrasts and intervals](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/recall-contrasts.csv),
[density diagnostics](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/density.csv),
[figure/input manifest](/data2/latent-basemap-research/scale-explained-20261026/delivery/evidence-v1/manifest.json),
and [artifact review](/data2/latent-basemap-research/scale-explained-20261026/audits/final-evidence-review-v1.json).

Evidence: [composition recall](/data2/latent-basemap-research/scale-explained-20261026/reports/density-halving-retrieval-v1.json),
[learned routing](/data2/latent-basemap-research/scale-explained-20261026/reports/learned-routing-v1.json),
[sampling controls](/data2/latent-basemap-research/scale-explained-20261026/registrations/rank-sampling-controls-v1.json),
[completed sampling comparisons](/data2/latent-basemap-research/scale-explained-20261026/reports/rank-sampling-controls-v1.json),
[all ten neural density readouts](/data2/latent-basemap-research/scale-explained-20261026/reports/neural-control-density-v1.json),
[completed support/update factorial](/data2/latent-basemap-research/scale-explained-20261026/reports/support-update-factorial-v1.json),
[completed common-schedule comparisons](/data2/latent-basemap-research/scale-explained-20261026/reports/common-horizon-prefix-v3.json),
[UMAP window comparisons](/data2/latent-basemap-research/scale-explained-20261026/reports/umap-window-evaluation-v1.json),
[UMAP work controls](/data2/latent-basemap-research/scale-explained-20261026/reports/umap-work-evaluation-v1.json),
[UMAP density diagnostics](/data2/latent-basemap-research/scale-explained-20261026/reports/umap-control-density-v1.json),
[2M common-schedule prefix](/data2/latent-basemap-research/scale-explained-20261026/scores/common-horizon-v3/prefix2m/summary.json),
[4M common-schedule prefix](/data2/latent-basemap-research/scale-explained-20261026/scores/common-horizon-v3/prefix4m/summary.json),
[fresh confirmation](/data2/latent-basemap-research/scale-explained-20261026/reports/fresh-primary-confirmation-v2.json),
[dimensional comparison](/data2/latent-basemap-research/scale-explained-20261026/reports/dimensional-halving-comparison-v1.json),
[request-cost protocol](/data2/latent-basemap-research/scale-explained-20261026/registrations/local-request-costs-v1.json),
[measured request costs](/data2/latent-basemap-research/scale-explained-20261026/reports/local-request-costs-v1.json),
[construction costs](/data2/latent-basemap-research/scale-explained-20261026/reports/construction-cost-inventory-v2.json),
[data gaps and inherited prose correction](/data2/latent-basemap-research/scale-explained-20261026/reports/inherited-evidence-and-data-gaps-v1.json),
[completion audit](/data2/latent-basemap-research/scale-explained-20261026/audits/completion-latest.json),
and [current status](/data2/latent-basemap-research/scale-explained-20261026/status.json).
