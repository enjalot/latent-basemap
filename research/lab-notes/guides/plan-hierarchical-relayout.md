# Research direction: hierarchical (tiled) relayout of basemaps

**Opened:** October 17, 2026 (owner request). **Updated:** October 18 after the OpenAlex fidelity report. **Status:** the owner-authorized hierarchy experiments and numerical audits are complete within the original 00:37:12–12:37:12 UTC window on October 18 (8:37 a.m. EDT deadline). Current decisions are below; dated subsections preserve observations made during the campaign. The earlier probe remains exploratory evidence.
**Process log:** [2026-10-17 hierarchical relayout probe](../logs/process/2026-10-17_hierarchical-relayout-probe.md)
**Assets:** `gsv:/data/latent-basemap/sandbox/hier-relayout-20261017/` (scripts, `res_*.json`, `coords/`)
**Lit:** [0278 HSNE](../research/markdowns/0278-hierarchical-sne.md), [0279 HUMAP](../research/markdowns/0279-humap.md), [0237 UMATO, including its 2025 extension](../research/markdowns/0237-umato.md), [0275 LAMP](../research/markdowns/0275-lamp-local-affine-projection.md), [0276 MLS](../research/markdowns/0276-moving-least-squares-deformation.md), [0033 openTSNE](../research/markdowns/0033-openTSNE.md)

**Final scientific evidence, 11:21 UTC:** the complete OpenAlex 2D recipe passes its
fresh-query screen and a second-seed development replication. The full 128-window
3D result improves tight recovery but fails broader/cohort/boundary retention;
fresh 3D confirmation is skipped without selecting identities. MONET's eight
1M regions originally yielded one narrow positive free-view block contrast;
expanding global probes from 16 to 128 per region reverses that 2D advantage.
Halo variants and coordinated feedback sweeps fail their follow-up screens.
The continuation-seed repeat fails its
adjusted tight-recovery screen despite a positive mean. The completed mechanism
diagnostic finds fitted-versus-reinserted core B15 gaps of 1.068 / 1.758 points,
below the preset 2-point trigger for longer placement. Independent audit and
the conditional longer-placement skip are complete. A source-graph partition control passes its independently
audited training gate: 17.22% less cut affinity overall, with closely matched
core sizes and seven of eight regions improving. The corresponding eight
1M map fits are complete and audited: none of 24 contrasts passes the
prospectively fixed 72-metric family screen. Lower cut does not improve map
fidelity under this recipe. A
matched two-sweep follow-up tests feedback between cores at the same
total row-update budget, with a whole-map restart control and 120 metrics.
It is complete and independently audited; no gated contrast passes.
Independently checked caps on both references and queries do not rescue tight
fidelity. The longer-insertion follow-up is skipped because its registered
placement-loss trigger did not pass. Title pages plus their index extrapolate to
10.19–10.99 GiB; byte-exact parallel placement extrapolates to 20.63 hours on
four CPU threads for the local 125M component, excluding the rest of the build.
See the latest process entry and
[comparison report](../../latent-basemap/experiments/hierarchy/README.md).

The graph-partition test isolates region ownership: the parent, original
floating affinities, full parent context, row-epoch budget, continuation seeds
and unseen insertion are fixed. It compares against geometric blocks, matched
whole 1M continuation and the stronger 200K whole map, using both free views
and consistent reference/query caps. Lower training cut alone cannot select
a map. The original confirmation exclusions and 10:37/11:37/12:37 UTC
selection/fit/final cutoffs remain unchanged. [METIS note](../research/markdowns/0283-metis-multilevel-graph-partition.md).

The separate 3D strength-response diagnostic is audited: 25% local weight
misses the minimum tight gain; 50% gains 1.209 / 1.429 points but narrowly
fails boundary retention; 75% and higher lose too much broader recovery.
All five fixed weights are reported, with no replacement selected into the
failed 85% confirmation protocol. Future 3D work should address cross-window
consistency and test a frozen change prospectively, rather than optimize a
weight around this exposed panel's point tolerances.

The completed MONET measurement expands global source truth from16 to all128
existing development queries in each of the eight fixed regions. Seven frozen
maps, unchanged query positions, the same eligible full-corpus references and
a prospectively fixed72-metric family distinguish probe-sampling variability
from a map change. All old global probes must replay exactly. Two full source
hash passes,16 independent CPU full-reference witnesses and1,344 new map-rank
witnesses audit the expansion. None of 20 gated contrasts passes. Geometric
blocks score 5.924% versus whole 1M's 6.276% in expanded 2D global B15; the
original 1.042-point gain is a 0.352-point loss. It remains exposed development on four regions
per dimension, without fresh confirmation or extra independent regions.

The completed fixed-level study tests the earlier small-region zoom signal as a
real choice between levels: fine child coordinates at B15, coarse coordinates
at B250/B2000. The existing single-view source zoom passed against flat200 in
2D global truth but lost too much broader recovery against the stronger
coarse200 continuation. The fixed level policy keeps coarse context and adds
two stronger 300N flat controls, accounting for its extra training, overlapping
coordinates/IDs and two query placements when both views are used. All 32
regions, two routing policies and both controls enter the fixed 72-metric
family. Training-only child-to-coarse alignment measures transition cost.
This is a regional zoom prototype, not one static map, a nested neighbor
ranking, a fresh confirmation or a production replacement. All 64 new flat
controls and the independent audit are complete. Five individual contrasts
pass, but neither dimension meets the primary rule across both panels and
both stronger controls. In particular, 3D regional source routing passes
against all controls while 3D global recovery does not; 2D global routing
passes against the restarted 300N control but not the long continuation.
All 100,000 draws, budget receipts and transition fits are independently checked.

The completed scale extension combines the existing 48K, 200K and 1M maps as
separate levels: B15 from 48K, B250 from 200K and B2000 from 1M. A secondary
two-level policy uses 1M at both broad budgets. Two new 1M flat controls each
receive 250N row-epochs, covering the combined training cost, with both restart
and long-continuation schedules required. It uses all 1,024 expanded old
queries, the same four regions per dimension and a fixed 72-metric family.
The old level optimizers differ, so this tests a complete multilevel recipe.
Extra coordinate/ID storage, placements and shared-ID transition movement
are measured. This exploration was registered after the confirmation cutoff;
no result can enter confirmation or production, and the original fit/final
deadlines remain. [Scale-level protocol](/data/latent-basemap/sandbox/hierarchy-20261018/monet-scale-levels-prespec-v1.json).

**The 2D three-level policy passes its fixed exploratory screen against both
250N controls on regional and global truth.** Global B15 is 11.263% versus
6.237% for long flat continuation, and B250 is 40.820% versus 35.820%.
B2000 loses 0.924 point, within the registered one-point mean tolerance;
its interval extends to −1.853 points, so this is not noninferiority.
All four 2D regions improve at B15. The two-level policy loses too much B250
against long continuation, while the 200K intermediate view repairs that loss.
Ten individual comparisons pass, all in2D. No3D contrast passes.

This is a positive development lead on four previously exposed regions,
registered after confirmation closed. It changes the next research priority
to an independent2D zoom-policy replication, not a production replacement.
The source-cohort macro guard can conceal individual losses: cc12m loses
2.667 global B250 points in its20-query cohort against long continuation.
Fresh replication should add more independent regions, another seed and
explicit worst-cohort checks. A separate matched-optimizer factorial should
distinguish level size from the differing existing local optimizers.

All8 budgets,16 fits,48 public insertions,384 new map-distance witnesses,
16 training transitions and all72metrics/256regional draws are independently
audited. Three levels store about1.248N coordinates and identities and need
up tothree placements. They consume99.87–99.88% of the250N row-epoch budget;
this is not equality of total source-search/graph/edge work. Fine-to-medium
95th-percentile movement reaches1.232 larger-map RMS radii in2D after alignment,
so a seamless morph is not qualified. Keep stable IDs and explicit zoom views,
and test transition constraints separately.

The follow-on order is now: reproduce MONET2D three-level behavior on fresh
regions; separate optimizer and scale effects; test the same frozen view policy
on OpenAlex against its stronger incumbent; and address3D boundary consistency
before a new replacement attempt. Preserve the confirmed OpenAlex2D build
candidate, stream sources and share title-only pages. Representative training
titles can support cluster labels, but label coverage and quality need their
own review. The full datasets package and browser delivery remain follow-on.

## October 18 revision: what the completed campaign changes

The new campaign lives at `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/`.
Its process record is [hierarchy campaign](../logs/process/2026-10-18_hierarchy-campaign.md).
The [completed OpenAlex report](../../latent-basemap/experiments/openalex/README.md)
supersedes the old native-only baseline. Its selected recipe uses 2M-trained
300K native heads, 4M short-refined t-SNE support, bounded affine initialization
and independent conditional placement: 100 updates in 2D, 10 in 3D.

| Fixed fresh-query replication | Original 250K references B15 | Dense 2M references B15 |
| --- | ---: | ---: |
| Selected OpenAlex 2D | 15.8227% | 10.1533% |
| Selected OpenAlex 3D | 17.5200% | 11.7760% |
| Supplied 2D atlas | 14.9093% | 10.0013% |

Both selected dimensions pass the registered broader/cohort/movement checks.
The dense 2D difference from the supplied atlas remains unresolved, and provider
fitting membership is unknown. The original final test set remains sealed.
These fresh-query numbers document the incumbent; comparisons in the new
campaign must score candidates and controls on identical query/reference roles.

The previous campaign already tested 128 overlapping windows of 47,059 training
anchors in each dimension, with independently checked local neighbor graphs.
Its default UMAP windows plus bounded affine transfer failed. This is a useful
negative control, not evidence that every hierarchy fails. The separate panel
probe used stronger negative sampling and fitted the evaluation queries, so its
24.8% score is not an unseen-query improvement over the incumbent. First isolate
the local optimizer change at the same anchor density, then measure transfer.

Longer unchanged neural training reached 400K updates without a resolved last
100K tight-recall gain; 3D lost broader recovery. Another unchanged march to 1M
is outside this campaign. Larger support, placement and hierarchy mechanisms
receive the time instead.

MONET has complete 103,816,750-row CLIP/DINO embeddings and several 2D/3D maps
locally. Verified existing training graphs include CLIP 4M and DINO-PCA768 12M;
a 103.8M all-row kNN graph has not been established. Full maps are not source
neighbor graphs. Reuse these graphs where their populations and metric match;
build bounded local graphs for full-density windows instead of assuming that
an induced k15 graph preserves local-neighbor accuracy. Keep CLIP, DINO-1536
and DINO-PCA768 results separate.

At 01:05 UTC, an exhaustive FP64 audit of 512 fixed CLIP training rows gives
the retained 4M graph 99.4792% mean top-15 recovery, with p10 100% and minimum
86.6667%. It narrowly fails the prospectively fixed 99.5% mean gate. All eight
independent CPU witnesses agree within 1.12e-15 in score. Keep the graph as an
approximate diagnostic, and compute exact local graphs for the next MONET fits;
do not relax the threshold after seeing it. The audit took 20.07 seconds and
sampled 17.56 GB peak device allocation.

The full-density measurements also change window sizing: the median region
containing 50K CLIP training points contains 1.29M full-corpus points in both
dimensions. A 50K full-density radius is only 0.134 / 0.197 of the training
radius in 2D / 3D. These counts include unfiltered rows; new fit and query roles
must remove protected identities and query families before using these windows.

At 01:29 UTC, the stronger OpenAlex engine finishes all 128 windows per
dimension and matched unseen placement. Conditional B15 is 15.1907% / 9.5240%
in 2D and 16.7027% / 10.1973% in 3D on the original / dense development panels.
The selected controls score 16.3027% / 10.4120% and 17.9133% / 12.2013% on these
same roles. Both dimensions fail promotion, including broader and boundary
guards. The 3D seam cohort loses 3.62 B15 points. Stronger within-window fitting
did not carry through to a better global map. The two exploratory 54-contrast
families remain separate, not a campaign-wide 95% guarantee.

The strong-parent pilot then initializes and aligns the same windows using the
retained refined 4M map. In 2D, training-window B15 improves by 5.16 points with
hard assignment and 1.09 points with a fixed edge taper; both pass the fixed
follow-up gate. In 3D, hard assignment gains 0.488 point, below the 0.5-point
gate, and taper loses 0.859 point. Only 2D advances. Its successor preserves all
4M support identities and the incumbent's 4M search and placement, modifying
the first 2M supports and retaining the other 2M exactly. This tests a specific
local refinement, not a locally refitted 4M corpus. Fresh confirmation remains
necessary if a candidate passes development.

At 01:48 UTC, the first MONET comparison is complete on 32 full-density regions
and 4,096 family-unseen development queries. A parent-prefix plus four children
uses 199.4N row-epochs, compared with 200N for flat fitting or a whole-region
restart. All use exact local source graphs and the same unseen-placement rule.
Conditional B15 is 1.7415% / 3.2324% for the hierarchy versus 1.9043% / 3.1543%
for the flat fit in 2D / 3D. Both dimensions beat the native geometry but fail
the gate against flat and restart controls. The next tests must separate
source-neighbor coverage, stitching and transfer. Measure fitted-reference
fidelity alongside unseen queries, test true child zoom views at fixed retrieval
budgets, and qualify placement using the local fit's own objective. The 4,096
reserved confirmation queries remain unopened; these regional figures are not
full-corpus recall.

At 02:05 UTC, the full first-2M-only strong-parent follow-up also fails:
hard / tapered conditional B15 is 13.5200% / 14.0907% on the original panel
and 7.3347% / 7.6120% on the dense panel. The unchanged incumbent is
16.3027% / 10.4120%. Tapering protects broader structure but does not recover
tight fidelity. Retaining an unchanged second half of the support leaves a
mixed local geometry; test this mechanism with coherent all-4M windows.
The new 94,118-anchor windows pass stronger local graph qualification in all
16 pilots. At 02:24 UTC, their 2D hard variant passes the training-only gate
(+5.34 B15 points versus the strong parent); taper and both 3D variants fail.
Only the coherent 4M 2D hard variant is eligible for full follow-up.

The 02:08 UTC MONET result changes the priority of the placement work. A
qualified frozen-reference UMAP-SGD insertion raises flat200 unseen B15 from
1.9043% to 10.0033% in 2D and from 3.1543% to 17.3307% in 3D. Fits used Adam;
the insertion uses compatibility SGD and per-query membership/schedules.
Single-query public-transform parity, scalar gradient replay, fixed-reference
checks and batch/permutation invariance pass. This is a frozen local development
snapshot, not a verified upstream release. An experimental symmetric incoming
membership variant does not improve the broader tradeoff.

With standard insertion, a single child zoom scores 11.0612% / 18.3236% B15,
but loses 2.54 / 3.54 B250 points against flat200. Two child routes increase
source-neighbor coverage but dilute tight recovery at the same total candidate
budget. None of the 72 registered hierarchy contrasts passes. Next preserve
boundary context explicitly, compare pinned and free halos under the same
optimizer, and test geometry-based route allocation rather than doubling the
retrieval budget. Before interpreting regional gains as scalable fidelity,
an exact full-corpus source-neighbor probe finishes at 02:38 UTC for 512 fixed
development queries against 101,076,700 eligible references. The selected
regions contain only 52.58% / 56.20% of global top-15 neighbor mass in 2D / 3D;
the first routed child contains 45.36% / 50.03%. Two child routes contain
48.85% / 52.97%. Identity aliases do not increase regional coverage. Both full
embedding hash passes agree, and eight CPU witnesses agree with the complete
truth IDs. These are coverage ceilings for the measured regions, not global
map recall or a corpus probability sample. Increase the priority of graph-aware
region construction and measure coverage versus region size before scaling
the same geometric split. Confirmation remains unopened.

At 02:43 UTC, numerical qualification passes for constrained child continuation
in the parent's raw UMAP frame. The free wrapper is bit-exact to the unchanged
optimizer; an all-pinned run returns the initial coordinates exactly; actual
halos remain fixed at every epoch while core points move. The public fuzzy
graph and retained parent similarity also replay exactly. The next comparison
uses the same 71 child epochs for free and pinned halos, plus a 100-epoch
whole-region raw-frame restart. This third control separates pinning from
initialization effects: the public fit path rescales supplied initial coordinates
per axis. Every child keeps the same parent similarity, avoiding independent
realignment. Evaluate static and one-child zoom views with the qualified
standard insertion, fixed routes and the original quality gates.

That comparison finishes at 03:00 UTC. Pinning improves the static map relative
to free children, but neither static nor zoom candidates passes the 84-contrast
family. In 2D, pinned static B15/B250/B2000 is 9.60%/31.91%/50.54%, versus
10.14%/36.58%/53.65% for raw-frame whole-region restart. The 3D figures are
17.35%/45.62%/68.54% versus 17.16%/50.15%/70.73%. Fixed coordinates alone are
insufficient. The full-parent-context follow-up qualifies at 03:04 UTC: an
all-core update reproduces the unchanged full optimizer exactly, and partial
cores retain every pruned parent graph edge plus full parent negative context.
Compare one 100-epoch block sweep with two 50-epoch sweeps, updating shared
context between sweeps. Whole100 and whole50+50 controls isolate restart
effects; all four arms use exactly 200N row-epochs including the parent prefix.
Use the same full-regional unseen insertion for all four, removing child routing
as a confound. This context still stops at the parent region boundary.

At 03:22 UTC, that full-context comparison is complete. A single block sweep
scores 10.0163%/36.3346%/53.3496% in 2D at B15/B250/B2000; the matched whole
update scores 10.3841%/37.0378%/53.8184%. In 3D the corresponding figures are
17.1517%/50.1465%/70.3353% versus 17.2526%/50.0553%/70.5111%. Context repairs
much of the loss from isolated children, but does not establish a gain from
splitting updates. Two 50-epoch sweeps also fail. All 36 registered contrasts
fail the hierarchy screen. An independent audit reproduces the comparisons
and all 96 saved block-stage assemblies. Scale work should retain a strong
whole-context control, rather than advance blocking as an established benefit.

The global coverage size ladder finishes at 02:57 UTC. Eligible geometric
regions of 200K rows retain 79.51%/80.08% of global neighbor mass; at 1M they
retain 89.74%/87.89%, and at 4M 94.43%/93.65%. Query-centered 50K contexts do
better than fixed regional centers, but this advantage mostly disappears by
200K. Prepare nested 200K/1M references in fixed windows 0,4,8,12 per dimension,
keeping the old development and reserved confirmation identities. Admit fitting
only after exact-query-vector exclusion and source graph accuracy checks.
At 1M, the frozen optimizer's default 200K negative-selection range changes the
repulsion locality; include an explicit full-range control instead of attributing
that change to hierarchy or density.

The source inspection at 03:37 UTC adds a second required control. The frozen
Adam runtime also changes repulsion strength: with adaptation enabled and no
explicit scale, the initial multiplier is `(range/N)^0.75`. It adapts that
multiplier for whole-layout updates but not partial-core transforms. Therefore
compare full versus restricted negative range and unit versus corrected strength
with adaptation disabled on the same raw parent. Keep the public adaptive
default as a separate practical control. Explicit full-range whole/core parity
must qualify before the 1M hierarchy comparison. This behavior belongs to our
frozen development snapshot, not a claim about every UMAP implementation.

All eight 200K source graphs qualify at 03:29 UTC. The lowest mean audited
recall is 99.9740%, all tenth-percentile gates pass, and none of the 1.6M
regional row occurrences matches any of the 8,192 query-vector digests. The
graphs use the prior MONET metric exactly: FP64 dot products of vectors
normalized in FP32. Graph construction takes 436 seconds including monitoring
and uses a sampled 2.05 GB of device memory. The 200K scale fits compare flat200,
parent100 plus whole100, and parent100 plus four full-context core updates,
each with a 200N row-epoch budget. Larger 1M graph qualification follows.

The 200K score protocol holds the original 48K coordinate frame and movement
cap fixed across sizes. It measures the same 128 development queries per region
against fixed 200K source truth, plus the preselected 16-query global probe.
Old 48K views receive zero credit for true neighbors outside their candidate
population. Full-corpus source truth is therefore explicit, but this remains
retrieval from regional views, not a full-corpus map. Four regions per dimension
form a pilot; the 48-contrast family uses exact enumeration of all 256 regional
bootstrap resamples. A promising result requires a larger regional replication
and reserved confirmation before promotion.

The 200K fits and scores complete by 03:42 UTC. Against fixed full-corpus source
truth on the 64 selected queries per dimension, flat200 B15/B2000 is
8.02%/51.25% in 2D and 10.42%/46.56% in 3D. The old 48K flat view scores
9.79%/43.65% and 12.08%/36.25%. Larger context therefore improves broad recovery
here while losing tight recovery; all 48 pilot contrasts fail their joint
screen. A repaired aggregation preserves every regional output and the original
protocol. The independent audit reproduces all decisions, 256 global coverage
checks, eight block assemblies and every exact bootstrap draw.

At 03:45 UTC, graph-only fitting qualifies: a one-column API placeholder with
the retained precomputed source graph reproduces the real-CLIP200K parent and
final layouts bit-for-bit in both dimensions. This permits 1M layout fitting
without another dense embedding copy. The new 1M fit family retains default
and full-range public fits, a common full-range parent, the explicit range/force
factorial, and full-context block continuation. Every final arm has 200N
row-epochs; the raw-frame continuations retain one parent similarity. Actual
1M all-core/whole parity is required on window0 in both dimensions.

A source-space baseline completes at 03:06 UTC: flat 128-way spherical k-means
and a 32-parent/four-child hierarchy, learned from 100K eligible native training
anchors, assign all 101.08M eligible rows in one streamed pass. At roughly 1M
candidates per query, flat one-route source coverage is 75.29%/77.76%; hierarchical
one-route coverage is 73.33%/68.20%. Geometric regions at each query's actual
candidate population retain about 88–90%. Two flat routes narrow the gap;
two hierarchical routes remain worse. These fixed development views favor no
corpus-wide claim, and the baseline is not HSNE. Do not advance hard centroid
partitions on this evidence. Test retained graph context and graph-derived
overlapping membership separately from centroid routing.

The coherent 4M OpenAlex 2D comparison completes at 03:20 UTC. All 128 windows
fit, and all-4M ownership is independently rebuilt. With the incumbent's source
search and conditional placement, dense B15 improves from 10.4120% to 10.9387%,
but original B15 falls from 16.3027% to 15.5680%. B250 and boundary retention
also fail; the seam cohort loses 1.83 original B15 points and 3.17 dense B250
points. Both the primary conditional and diagnostic affine families contain
27 contrasts. The independent statistical audit passes, but the candidate
does not pass the incumbent screen. The first-2M-only result stays a failed
control, and 3D does not advance after its training gate failed.

The next OpenAlex comparison isolates insertion and routing. Keep the coherent
4M 2D local fits, qualify local source query neighbors, then insert both the
2M map references and original 5K queries using the qualified UMAP-SGD rule in
each raw local frame. Apply the retained similarity and original native cap.
Compare nearest-native-center routing with weighted votes from the retained
global 4M source neighbors over overlapping window membership. Freeze these
routes before scoring; all 128 local searches must pass the accuracy gate.
The two maps face the same three controls and nine metrics in a 54-contrast
family. This changes query search cost as well as placement and must report
both. It does not open a new confirmation panel.

A separate MONET experiment removes the global query-movement cap inside
independent zoom views and grants the same freedom to flat/whole controls.
Every old capped query is reproduced exactly before new scoring. It also tests
source-neighbor voting over child membership, with the old parent routes as a
control and one total retrieval budget across two routes. At 03:51 UTC, 2D
global-probe B15 is 11.02% for one source-routed child versus 8.88% for the whole
control, but B250/B2000 lose 2.14/1.69 points. Only the comparison against the
weaker flat control clears its global screen; no candidate passes the stronger
combined requirements. Three-dimensional source routing gains local tight
recall but still loses broader recovery. This is a zoom-view result, not a
bounded static map. Keep the original static-map requirements unchanged.

By 04:26 UTC, the local OpenAlex insertion comparison and its independent audit
are complete. Native-center routing reaches 18.9533% original and 13.8933%
dense B15, versus the incumbent's 16.3027% / 10.4120%. Source voting is weaker.
The geometric map still loses 0.8493 original B2000 point and 0.5453 dense
B16000 point, and fails cohort retention. The transfer rule matters substantially;
the full local map still does not pass the complete screen.

Constant 25%, 50% and 75% mixtures with the incumbent fail the first follow-up
family. The 75% mixture retains overall breadth but narrowly fails dense B250
at seams. A second, prospectively fixed four-candidate family tests 85%, a
smooth native-margin rule, and two mixtures with conditional placement into the
same refined support. The 85% and margin-rule candidates pass the unchanged
development screen. The independent audit reconstructs all seven maps and
both 54/72-contrast families. Its first attempt exposed missing aggregate
receipts; the repaired audit independently reconstructs the combined values
from retained, hash-bound panel results without changing a score or threshold.

Freeze **85% geometric local placement + 15% incumbent placement in 2D** for
new confirmation. It scores 17.8853% / 12.2120% B15, with original B2000 down
0.4253 point and worst cohort macro down 0.7232 point. Prefer its simpler
constant rule and larger tight gains over the margin candidate. The selection
receipt predates new query identities and all confirmation quality. Prepare
5,000 unused qualified queries outside the first 15M pool rows and every
retained training/research role, including all previous fresh-query panels.
Keep the original final test sealed. Do not change weights or switch to the
other development winner after opening confirmation. The candidate remains
unpromoted until the fixed 27-contrast confirmation and its audits finish.
Seed stability and a held-out 3D placement pilot remain separate follow-ups;
the earlier 3D training failure alone cannot establish insertion quality.

All eight 1M MONET source graphs qualify by 04:09 UTC. The registered 1M
evaluation covers the range/strength factorial and matched blocks, including
48K and 200K controls. Both capped and unrestricted regional placement give
every control the same freedom. All 396 metric contrasts are registered before
new map scores, with exact enumeration of four-region bootstrap resamples.
These are scale pilots; four fixed regions per dimension cannot establish
production readiness. Public full-range and default 200-epoch controls take
about 27 minutes together in the first three concurrent regions. Continuation
timings will determine the full-family estimate; the earlier two-hour estimate
was optimistic.

An equal-size halo diagnostic on fixed 1M window0 in both dimensions creates
16 balanced native cores and 200K core-plus-context sets. Selecting outside
points by retained parent fuzzy affinity keeps 98.29% / 99.69% of training
affinity, versus 89.33% / 91.24% for geometric halos. Under fixed geometric
query routes, global-source coverage on the 16 probes rises from 70.00% to
75.00% in 2D and 82.08% to 90.83% in 3D. These are coverage ceilings from one
region per dimension. The admitted fit test updates only each core, holds its
halo fixed, preserves parent affinity weights without renormalization, and
uses one parent similarity. Geometric halos, source halos and all-parent
context each use parent100 plus 100N core updates, matching the 200N whole
control. All 16 cores assemble once into a complete regional map. Its held-out
score protocol is frozen and awaits the fits; no halo fidelity gain is claimed.

At 05:07 UTC, the frozen OpenAlex 2D mixture passes prospective confirmation
and an independent audit. On 5,000 unused identities, tight recovery improves
from 15.9560% to 17.6093% on the original 250K panel and from 10.2013% to
11.7307% on the dense 2M panel. The 27-family intervals for these paired gains
are +1.2520 to +2.0579 points and +1.1147 to +1.9493 points. Original B2000
loses 0.2240 point; dense B16000 changes by +0.0053 point. All registered
point-estimate retention gates pass, including the worst cohort macro
(-0.5817 point) and the worst seam metric (-0.9316 point). This is tolerance
based retention, not statistical proof that every broader metric is equal.

The audit independently reconstructs all 5,000 routes and local query
coordinates, checks all five maps and role exclusions, recomputes 80 additional
full-reference distance witnesses, and replays every one of the 100,000 paired
bootstrap draws. All decisions agree, with maximum arithmetic error 4.83e-15.
The supplied atlas scores 15.0333% / 10.3987% B15 on these same identities;
its comparison remains descriptive because its training membership is unknown.
No weight or candidate changed after confirmation opened at 05:06:07 UTC.

Keep this as the confirmed **2D candidate**, pending seed stability, serving
cost and campaign closeout. The second seed was registered before confirmation
quality and is now fitting all 128 windows, changing only fit random_state.
Its 18-metric comparison uses the original development queries; it cannot
replace the primary seed based on the new confirmation. The original OpenAlex
final test and MONET confirmation remain sealed. The 1M MONET range/strength
and graph-halo tests continue; three of eight complete regional comparisons
are available, with no aggregate result yet. Their audits are queued behind
the score jobs within the same CPU allowance. The original 12:37:12 UTC
campaign deadline remains unchanged.

At 05:28 UTC, a geometry-only check of the proposed eight-window 3D transfer
pilot finds 311 development queries, including only eight native-boundary
queries. The registered pilot stays intact, but cannot establish boundary
behavior across all 128 windows. Before any new 3D transfer quality is computed,
prospectively admit a separate full 128-window replication of the same 85%
recipe. Reuse eight qualified graphs/fits; build and fit the other 120, then
apply matched local UMAP insertion to all fixed 2M references and 5K development
queries. The unchanged 27-metric family, tight/broad/cohort/boundary gates and
later fresh confirmation govern any recommendation. This admission uses the
confirmed 2D mechanism and the pilot's sparse boundary coverage; it is not a
post-score relaxation of the pilot's thresholds. The original conditional
transfer training gate remains a negative result for that earlier recipe.

The current placement rate is also a scale constraint: about 480 queries/sec
per CPU core in the second-seed measurements implies roughly 72 core-hours
for 125M rows, before other stages. A separate implementation experiment
parallelizes independent query rows while keeping each row's edge order and
random state unchanged. It must reproduce 1/2/4-thread, batch, permutation and
public-wrapper canaries in both datasets and dimensions, then reproduce all
2,005,000 original 2D local and mixture coordinate bytes. Only a successful
replay permits this backend in later work. It changes no fit, weight or
scientific selection criterion. Benchmarking and full 3D work wait for existing
MONET reservations to clear; disk and CPU limits remain fixed.

At 05:48 UTC, the full 3D implementation is frozen as code-v78 and its five
stages are queued. Graph construction waits for the MONET 1M fit/audit and
eight-window 3D score jobs to exit. Three fit workers then use the released
12-CPU reservation while qualified graphs arrive. Query search follows the
graph GPU process; placement follows all fits/searches and the parallel-insertion
canary. A failed canary selects the already qualified serial backend, without
changing the candidate. Every retained pilot coordinate must reproduce exactly.
The full test uses one fixed 85% candidate and the original development panel.

Code-v79 queues a separate audit in the released canary CPU slot. It checks
all 5,000 development routes, 4,096 additional fixed route witnesses, both map
assemblies, raw-query alignment and scalar movement caps. For each of the pilot
and full studies it recomputes 80 full-reference distance/continuity witnesses
and all 100,000 explicit bootstrap draws. A canary on the existing selected 3D
map matches both reference panels exactly. Source-search accuracy witnesses
are bound and their gates independently recomputed; this audit does not claim
to rebuild every source graph. New 3D confirmation remains conditional on the
full development result and audit, with new identities excluding the 2D panel.

At 05:57 UTC, code-v80 also queues the conditional fresh 3D confirmation.
It waits for the full development audit, then either records a skip or freezes
the unchanged candidate before selecting 5,000 new identities (seed 2026101973).
The source-role scan explicitly excludes hierarchy-created panels as well as
the retained training/research roles. The original final set stays sealed.
Native inference, exact source truth, qualified source search, ten-update
incumbent placement, local insertion, scoring and audit run sequentially in
one four-CPU reservation, with separate GPU processes. The confirmation family
uses seed 2026101974 and all original gates. No candidate selection may occur
after 10:37:12 UTC; a negative development result does not trigger a different
candidate or confirmation sample. No new 3D identities have been selected yet.

At 06:20 UTC, the storage and serving evidence is being measured alongside the
quality work. The retained serial local insertion receipts imply about 72.2
core-hours for 125M rows by linear extrapolation. That is an incremental local
placement estimate, not a delivery ETA; the 85% mixture also needs incumbent
placement, source search, native inference and packaging. The query-parallel
canary must establish its own numerical parity and measured rate. The cost
snapshot is `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/runtime-storage-accounting-v1.json`.

Approximately 341.5 GiB is free on `/data`. A full 125M FP16 embedding cache
would consume 179.0 GiB and leave only 12.5 GiB above the 150 GiB floor before
new maps, staging and previews. It narrowly fits alone but remains a poor use
of the recovered space. Keep bounded streaming, one shared title pack and one
ID directory for all maps. Code-v81 queues a 131,072-title compression benchmark
after the secondary-seed audit, using the existing uniform 12M training metadata,
the current eight-record page format, exact identity joins and complete page
roundtrips. Source-order and random-order samples measure ordering sensitivity;
they are not contiguous full-corpus pages or confidence bounds.

Two title-only Science Made Readable probes pass the existing TypeScript parser;
all six returned work IDs resolve through the retained ranged lookup. The API
has advanced beyond the pinned dataset, so preserve explicit outside-map hits.
The dataset package still needs selected coordinates and a navigation adapter.
External user search can avoid a hosted search index; offline projection still
needs its own qualified source-neighbor search.

The UMATO library note now includes the 2025 journal extension. It suggests a
further controlled angle: representative coarse anchors with local refinement,
compared with geometric partitions at equal update budgets and identical unseen
insertion. This is a follow-up hypothesis, not an implemented UMATO comparison.
Interpret the pending MONET range/strength and graph-halo results first, so a
new experiment targets the remaining failure rather than repeats a negative
partitioning test. Replication and confirmation keep priority before closeout.

At 06:40 UTC, the parallel-insertion preflight exposes a defect in its public
comparison wrapper: the frozen vendor chooses a parallel edge kernel even when
its caller passes `parallel=False`. Four diagnostic queries match exactly at
one thread but differ at four, with identical initial coordinates and schedules.
The earlier scientific jobs use one thread. Correct only the wrapper's thread
handling, preserving all placement kernels and selected coordinates. The
recovered five-context preflight passes all original checks on 1,408 queries;
the full 2M replay is still required. Stop the original queued canary with its
failure evidence preserved. The existing full 3D pipeline will use its registered
serial fallback. A separate recovered canary waits for the secondary-seed and
title-cost jobs to release their CPU slot, avoiding a change to the 3D recipe.

Three reviewed [interim report figures](../../latent-basemap/experiments/hierarchy/README.md)
now show fresh 2D recovery, simultaneous paired differences and boundary losses,
and MONET global-neighbor coverage by context size. In particular, the 2D result
passes point tolerances but does not establish statistical noninferiority of
all broader metrics. Final 3D, seed and MONET comparisons remain outstanding.

At 06:56 UTC, checking the proposed title records against the actual browser
mapper catches an unknown-year format error before any sample is drawn: the
label suffix must be an empty string, not null. Code-v86 replaces the waiting
title benchmark with the same input bindings, sample size and seeds. Its
recovered parallel canary now waits for that successor, preserving CPU
reservations. Both cancelled waiting attempts and their stop receipts remain.
An independent audit will regenerate the sample and both permutations, check
every source/map/work-ID join, and run the unchanged browser decoder and record
mapper on all pages in Node. The unknown-year fixture passes and the original
null is rejected. This validates page data, not rendering or map navigation.
The audit waits for the halo audit to release its CPU slot. No scientific
candidate, evaluation roles or original campaign deadlines change.

At 07:13 UTC, seven of eight MONET 1M regions have fitted and scored. The last
halo case has thirteen of sixteen cores complete. A runtime/retention snapshot
checks all 111 launch receipts and 90 code manifests. One rejected, unused
release has a preserved manifest-generation error; admitted releases pass.
Of the prior campaign's 334 evidence paths, 331 retain their original bytes.
The two literature notes have authorized appended findings; their exact earlier
versions are recovered by hash and archived. The live GPU coordination record
has changed through normal acquire/heartbeat/release writes. Keep that distinction
in the final retention statement. Monitor durations include dependency waits and
overlap; report active timings and observed CPU counters with their actual scope.

## Twelve-hour experiment program

| Window from campaign start | Work and decision |
| --- | --- |
| 0–2 hours | Verify MONET row/representation identities and graph coverage; measure full-map window occupancy and source-neighbor containment. In parallel, compare UMAP negative rates 5 and 60 on the same saved OpenAlex anchor windows. No evaluation queries enter those fits. |
| 2–5 hours | Run paired density/scale tests on MONET and full OpenAlex anchor-window candidates. Compare flat windows with a two-level parent/child hierarchy at matched fitted-row and update budgets. Advance mechanisms on measured quality and cost, not panel appearance. |
| 5–8 hours | Test the specific failure mode: routing/halo coverage, hard assignment versus fixed boundary context, or unseen placement. Test both native and refined support as parents. Keep a complete end-to-end OpenAlex comparison alongside MONET scale work. |
| 8–10 hours | Replicate promising settings across seeds, dimensions and representative regions. Freeze finalists, graph/search parameters and thresholds before opening a new confirmation panel. |
| 10–12 hours | Finish fresh confirmation, dense/global scoring, storage/runtime accounting and reviewed figures. Last fit admission is at hour 11 and must leave measured time for evaluation. Stop by the original cutoff and report incomplete work explicitly. |

This is an adaptive allocation, not a requirement to exhaust every variant. CPU
scoring and independent GPU graph work can overlap within aggregate limits.
The initial paired study distinguishes local fit quality from transport quality;
a complete hierarchy must pass both. An engineering timing or containment result
does not by itself select a better map.

Additional angles worth testing:

- **True zoom hierarchy versus one stitched map.** Score the flattened layout
  against global references, and score a separate zoom representation at its
  declared level and candidate budget. A cropped local score is not global B15.
  Measure parent/child continuity, route coverage and storage per level.
- **Adaptive window size and graph-aware halos.** Compare equal-cardinality
  windows with windows sized by retained source-neighbor mass. Preserve the
  same total fitted-row budget. Report boundary and rare/dense region results.
- **Retain cross-boundary context.** Compare the existing seam pass with pinned
  halo points or a small weighted summary of neighboring regions. Separate
  missing attractive edges from missing outside repulsion with matched controls.
- **Transfer is a separate mechanism.** Compare bounded affine transport,
  local conditional t-SNE and a qualified local UMAP transform. Route new points
  without their true-neighbor labels; multi-route overfetch must report its cost.
- **Strong-parent control.** Apply hierarchy to the retained refined anchors
  as well as native anchors. Beating a weak parent alone is not a promotion.
- **Density and cost.** Keep both fixed rank budgets and fixed population
  fractions visible across scale. Record actual local graph construction,
  fitting, routing, query placement and export time separately.

The primary OpenAlex screen requires at least 0.5 percentage point improvement
on both original and dense B15 with positive family-adjusted paired intervals,
while retaining broader recovery within 0.5 point and every registered cohort
recall macro within 1 point of the incumbent. Also compare direct native and
4M-affine controls. Movement caps and boundary cohorts are fixed before scores.
Use the original development queries for selection; reserve different unused
qualified identities for confirmation. Never reuse confirmation to tune a
candidate, and do not open store rows 255000:260000.

MONET's first scale diagnostics can use training anchors and unlabeled map
geometry. Its comparative quality protocol must bind source representation,
eligible references, excluded training/test IDs, duplicate/self policy and
cohorts before looking at candidate scores. Use existing validation roles only
when their provenance permits it. Report membership and transductive scores
separately from unseen placement; a full-density regional test is not a full-map
projection or a corpus-wide quality claim.

## Storage decision

The owner requested reclamation before this campaign. The ledger is
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/reclamation-20261018-v1/`.
Thirteen retired files release 72.04 GiB gross; exact compact replacements use
0.36 GiB, for **71.68 GiB net**. All 334 files in the completed campaign's final
audit remain present. Retain source embeddings/IDs, neural checkpoints, local
and global neighbor graphs, the 4M vector cache, selected affinities/maps,
per-query scores, figures, source, contracts and audits. Retired scratch and
unselected alternative affinities have checksum tombstones and rebuild recipes.
Three restart files retain exact numerical state with shared immutable affinities.

The new campaign starts with a 60 GiB output allowance and 150 GiB free-space
floors on both data volumes. Reuse source arrays through bounded memory maps;
do not create another full MONET or OpenAlex embedding cache. Keep compact
coordinates, routing information and per-query measurements. Review scratch
retention at stage boundaries; preserve failures and their evidence without
retaining redundant bulk arrays. No existing MONET artifact is deleted.

## Idea

Native parametric maps recover regions well (B2000 ≈ 67% on the OpenAlex panel) but exact neighbors poorly (2D B15 ≈ 6%). The proposal is to keep the native map as the macro layout and re-embed only local windows with a non-parametric UMAP or t-SNE. Each window layout is then fitted back into its footprint. Movement stays bounded, so the coarse map, and everything already built on it (regions, clusters, labels, links), survives.

## Why it can work (math)

1. **Bounded movement preserves coarse neighborhoods.** If every point moves at most ε, every pairwise map distance changes at most 2ε. Neighborhoods at radius ≫ ε are kept. The native 2000-neighbor radius is r2000 ≈ 1.1% of the map diameter (r250 ≈ 0.27%), so movement well under r2000 frees fine structure while keeping B2000-scale structure. Caveat: rank sets can still flip when many candidates sit near the boundary.
2. **Rank metrics are similarity-invariant inside a window.** A local layout can be rotated, scaled and translated into the window's footprint without changing any within-window rank. In 2D a similarity transform is z → a·z + b over complex numbers, so the least-movement fit is a weighted Procrustes, and aligning all windows jointly is a single sparse linear least-squares problem.
3. **Attraction is local.** UMAP and t-SNE attraction lives on the kNN graph, so a window holding most of its interior points' true neighbors sees nearly the same attractive forces as a global fit. What is missing is outside repulsion. Seams are therefore the expected failure mode.
4. **Routing diagnostic.** Source-neighbor mass inside a routed window limits a search restricted to that window. It is not a universal upper bound on globally scored stitched-map recall: points from other windows can still become map neighbors. Measure route coverage and within-window layout quality separately.

## What we found (2D, one seed, 250K refs + 5K validation queries; transductive)

| layout | B15 | B250 | B2000 | seam B2000* | median move / r2000 | moved > r2000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native 2D | 6.40 | 41.57 | 67.36 | 58.8 | 0 | 0 |
| global UMAP 0.6dev (native init) | 5.78 | 37.90 | 70.01 | — | 1.64 | 75% |
| global t-SNE | 25.08 | 53.52 | 67.49 | — | 6.8 | 99% |
| **tiled UMAP, hard** (K=128, M=6000) | **17.33** | 50.57 | 66.35 | 54.4 | 0.33 | 5.2% |
| tiled UMAP + seam pass (band 0.7) | 16.43 | 48.31 | 66.83 | **57.1** | 0.33 | 4.9% |
| tiled t-SNE, hard | **25.37** | 47.06 | 63.85 | 45.6 | 0.53 | 11.4% |
| **tiled UMAP nsr60, hard** (round 4) | **24.76** | 47.87 | 66.48 | 56.1 | 0.34 | 4.0% |
| tiled UMAP nsr60 + seam pass (round 4) | 23.27 | 47.93 | 66.81 | **58.1** | 0.34 | 4.3% |

\*Seam queries are the 11% whose two nearest window centers are nearly equidistant (d1/d2 > 0.8). They are harder even on the native map (58.8 against 68.4 for interior queries), so compare the seam column with native's 58.8.

- **Tiling helped in these panel probes.** Global UMAP stayed near 6% B15 under the tested epoch, local-negative and initialization controls; 30–100 global polishing epochs erased the gain. Scale separation is a working explanation, not an isolated causal result. Kernel changes also helped: min_dist=0 gave 8.0% and a heavier tail (a=1, b=0.7) gave 10.6%.
- **UMAP 0.6dev is the initial CPU candidate.** Measured small windows took 1.1 s each (t-SNE: 17 s), with a 3-minute first tiling on 8 threads. These timings do not establish full-density cost. Pin the local source hash; the upstream revision of this development package is not verified.
- **Seams:**
  - *Hard nearest-center assignment* is the best base: the seam cost is −4.4 B2000 points for UMAP and −13 for t-SNE.
  - *Blending* overlapping windows blurs fine structure (B15 13.7–14.4).
  - *Joint rigid synchronization* (complex least squares, λ = 0.1 or 1) does not help. Seams come from non-rigid disagreement, and sync increases movement (24% of points move > r2000 at λ = 0.1).
  - *Halo-residual warp* (smooth correction from overlap residuals) reintroduces native noise: B15 drops to about 11%.
  - *Seam-centred second pass* (Schwarz-style: UMAP windows on Delaunay-edge midpoints, initialized from the stitched map, replacing only band points) cuts the seam cost from −4.4 to −1.7 B2000 points. It costs about 1 point of B15.
  - *Global polish* erases the tiling gain (see above).
- **t-SNE vs UMAP tiles.** t-SNE gives more B15 (25 vs 17) but much worse seams and B250. UMAP's B250 (50.6) beats native, which t-SNE tiles do not.

## Open questions and experiment ladder

These are the original proposal questions. The disposition below distinguishes
completed experiments from options that remain unimplemented.

1. **Full density (the decisive test).** A panel window corresponds to about 3M full-corpus points. Re-run with windows defined on the 2M/4M training anchors, scoring dense references. MONET showed B250 falling from 76% to 8% between 250K and 103.8M references, so density may erase or amplify the gain. UMAP 0.6dev handles about 50K-point windows in seconds on CPU.
2. **Seam ladder.** Try a second pass with larger seam windows (M = 8000) and a wider band. Try fixed-halo optimization: points outside the window core held at the stitched coordinates, which needs a UMAP with pinned points. Try HSNE-style soft windows (areas of influence) instead of k-means. Try two-level tiles (coarse 32 windows, then 128).
3. **Kernel inside tiles. Round 4 suggests nsr60.** It gives 24.8% stitched panel B15, with seam B2000 −0.7 after a seam pass. The observed 2D/3D plateaus near 27%/32% apply only to those transductive panel configurations. They do not prove a dimensional ceiling or rule out better objectives, supports or routing. The new campaign tests the stronger local engine at anchor and full-map density.
4. **New points.** Route each point with the native head to a window, embed it with the window's transform (UMAP `transform` or a small per-window head), then apply that window's similarity. This is required before tiled maps can serve as basemaps instead of static layouts.
5. **3D, more seeds, a fresh panel.** This is required before any claim. The current probe includes the 5K validation queries in every fit (transductive), so it is not comparable to campaign anchor-only evaluations.
6. **Window-aware global objective.** Can the parametric head be trained for window-scale recall instead of B15? Round 3 found only ±4 ceiling points at 255K, and naive coarsening hurt. The real test is the parametric head at 2M+, where capacity is limited and dropping local detail could free it. Candidate losses: positives at window-scale neighbor mass, near-field repulsion off, and a containment-aware term.
7. **Product shape (original hypothesis).** Show the native map at low zoom and tiled relayouts at high zoom. A small local morph requires an actual movement bound; the later scale-level transitions show substantial movement and do not establish that bound.

## Disposition of the original ladder, October 18

The initial program explicitly permits adaptive allocation rather than every
variant. Its experiment options are not claims of implementation or production
readiness. The final campaign report and individual protocols govern the
measured results.

| Original question | Current evidence and remaining limit |
| --- | --- |
| 1. Density | OpenAlex coherent 4M support and unchanged 2M evaluation references; MONET eligible 200K/1M fits plus exact global truth and coverage through 12M contexts. Full 125M/103M map fidelity is not established. |
| 2. Seams and hierarchy | Free/pinned children, geometric/source-graph halos, complete parent context, repeated sweeps and fixed zoom views are tested. An HSNE influence hierarchy and the proposed wider seam pass are not implemented here. |
| 3. Local objective | Paired negative-rate tests and range/strength controls isolate important optimizer changes. The confirmed OpenAlex improvement belongs to its full fit/placement/blend recipe. No dimensional ceiling is inferred. |
| 4. New points | Qualified local insertion, fixed routing, public/scalar checks and complete 2M coordinate replay are available. This does not qualify full-corpus packaging or navigation. |
| 5. Dimensions, seeds, fresh queries | Fresh OpenAlex 2D confirmation and a second-seed development replication pass. Full 3D and strength-response checks fail retention, so fresh 3D is conditionally skipped. MONET single-map seed/global-probe checks do not establish a robust win; the later 2D three-level lead awaits fresh replication. |
| 6. Window-aware neural objective | Not trained in this campaign. The initial revision excluded an unchanged march to one million updates; a new objective remains a future hypothesis. |
| 7. Zoom product | The small two-level policy and training-only transition audit are complete; neither dimension meets its primary rule. The completed 48K/200K/1M extension passes its primary exploratory rule in 2D against both stronger controls; 3D fails. Separate views require extra storage/placement and do not yet establish a seamless local morph. |

Source-mass-adaptive window selection is also not implemented as a fitted
policy. The coverage ladder and source/geometry partition comparisons supply
evidence for choosing future policies. No optional unexecuted variant is
silently counted as a successful experiment.

## Guardrails

Never use sealed OpenAlex test rows **255000:260000** in fitting or scoring; rows at or above 260000 include the authorized training pool. Preserve MONET test roles identified by its manifests. Use both GPU leases and current resource observations before GPU work; the owner has authorized this new campaign, and the old CPU-only side-probe restriction does not govern it. Keep whole-device allocation below 30 GB, at least 16 GiB host memory available, and aggregate CPU use at or below 26 threads. Run durable jobs under `systemd-run --user`, with explicit deadlines and independent CPU evaluation. Persist compact coordinates and per-query scores so rescoring does not require refitting.


## October 18, 07:40 UTC — completed scale evidence and next tests

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-scale-scores1m-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-halo-scores-v2/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-audit-v2/`.

All eight 1M fits/scores and their independent audit complete. Of 132 contrasts
in the 396-metric family, only the 2D free block-versus-whole unit-strength
global-source comparison admits follow-up: B15 8.021% versus 6.979%, a gain
of 1.042 points with family interval [0.418, 1.665]. Its regional-truth
counterpart fails; the stronger 200K whole control scores 11.042% global B15.
This is one limited lead, not a broad hierarchy advantage. All six halo fits
also finish; neither geometric nor source-graph mode admits follow-up.
The original halo scorer asserted when no 2D global source cohort reached
its minimum eight rows. Recovery preserves all maps, IDs and thresholds,
replicates the 18 prior partial arrays byte-exactly, reports the empty cohort
macro as null and fails retention. The independent audit passes. Four new
PNG/SVG figures have numeric replay and visual review (receipt 18e9d147).

The 3D pilot's scorer uses all recall budgets for cohort guards, but the first
independent audit compressed them to nine primary metrics and omitted original
B1000, where the worst decade loss occurs. The all-budget audit correction
reproduces every decision and all 100,000 bootstrap draws, maximum arithmetic
difference 9.99e-16. The scientific pilot screen still fails retention.
The separately registered full 128-window science pipeline remains code78.
All eight original fresh-3D stages had skipped after the audit failure, before
selection or IDs. Code94 restores only stage paths/protocol hash/dependency;
normalized scientific ASTs equal code80 exactly (receipt e871e875).
Fresh selection still requires the full audited screen before 10:37 UTC.
No fresh 3D IDs have been selected; no original final test has been opened.

The reproducibility inventory binds 1,678 files totaling 17.883 GiB and exactly
replays all 128 primary local-fit alignments. It preserves original 2M/4M/12M
heads, selected 300K heads, 4M support, transforms, graphs and insertion code.
This is an inventory, not a selected full-corpus production export.

Two follow-ups are planned before any new quality is observed. The 2D 1M
continuation-seed replication is registered and launched with the same four
parents, core partitions, 200N budgets and old query roles. Only continuation
RNG changes; no best-seed selection. It uses one four-thread worker and a
24-metric family across regional/global truth. A separate cap diagnostic
will add a radius-five reference cap to the existing capped-query maps,
retaining FP64 reference precision so rounding does not confound the change.
Current MONET capped scores bound queries only; they do not describe an
all-points-bounded global map. These follow-ups do not open confirmation.
The original end remains 12:37:12 UTC (8:37 a.m. EDT).


## October 18, 07:55 UTC — current follow-ups and execution lineage

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-reference-cap-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-continuation-seed-v1/`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/openalex-full3d-runtime-recovery-v1.json`.

The reference-cap diagnostic completes all 15 cases in eight regions with the
same capped query coordinates and unchanged unclipped FP64 references. No
block-versus-control screen passes in its 228-metric family. These are
**preliminary until the queued independent audit completes**. For 2D full-unit
1M maps, global B2000 rises from 20.833% to 34.375%, but B15 moves only from
0.625% to 0.833%; the 200K whole control remains 5.938% B15 under the same
reference-cap intervention. Consistent movement limits repair part of broad
recovery, not the tight-neighbor deficit. Code96 manifest 9af6d36b; intent
8b663116. The continuation-only seed repetition uses code95 (99689222),
intent e70d3682, one four-thread worker, and the same four 2D parents/cores.
Its independent code97 audit waits for that worker to exit, then checks both
studies' geometry, source-distance witnesses, all 24/228 metrics and all
256 regional resamples. No best-seed selection or confirmation opening.

A broader queue inspection finds that the original full3D search controller
failed at 07:15 when a process disappeared between `/proc` listing and stat
reading (`ProcessLookupError`). It had created zero arrays and had not acquired
its GPU lease. All 128 graph qualifications nevertheless finish at 07:41,
and fitting continues. Queued dependent insert/score/audit controllers are
stopped only after PID/start-tick verification, with receipts. The process
helper now handles both ordinary absent-file and vanished-process cases;
both simulated exit races and a real live PID pass the fixture. Full search,
insertion and scoring scripts are byte-identical to code78; only common
output/intent paths advance to v2. Audit-v3 keeps every all-budget science
check and waits for the twelve fit CPUs to exit before its four-CPU work.
Code97 manifest fd1c59c4; recovery receipt 0376c7dd; audit intent b464e743.
The passed pilot audit from v2 remains preserved, despite cancellation of its
later waiting full-stage controller.

Fresh3D truth-v2 also failed on import because its assigned cuVS interpreter
lacks PyTorch. All v2 stages are now terminal without admission, selection,
arrays or quality. The v3 protocol (5e3799ae) retains every original scientific
field, seed, candidate and cutoff, while pointing at the recovered full-stage
and audit paths. Ten module ASTs remain unchanged after explicit path/hash
normalization (99f626e8). All eight modules import successfully in their actual
assigned environments before launch (a17f715c); truth now uses the existing
PyTorch environment. Code98 manifest 94233b07. No fresh 3D IDs are selected.
At 07:52, full fits reach 80/128, recovered search 45/128, and the second 2D
seed 115/128. Both original final test panels remain sealed.

The resource schedule remains at most 26 CPU threads, one GPU lease, 96 GiB
aggregate working RSS and 150 GiB disk floors. At 07:54 `/data` has 336.72 GiB
free and `/data2` 313.91 GiB. A new attempt/retention snapshot is running.
A possible later mechanism diagnostic is fitted-reference fidelity versus
leave-one-out reinsertion on fixed 1M graph-audit rows. Exact source truth for
those training probes would first need reconstruction: current graph artifacts
retain audit recall, not the full training-probe truth arrays. This idea has
not been registered or launched and supplies no result yet.


## October 18, 08:06 UTC — audited cap result and remaining mechanism tests

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-followup-audit-v3/cap-audit.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-20261018/monet-continuation-seed-v2/`.

The reference-cap result now passes its independent audit: all 228 metrics,
all 256 regional resamples, every gate and 1,920 independently remapped
full-distance query witnesses agree. No block-versus-control screen passes.
Cap receipt SHA `2a754bf5a7dee263ec6fa5145ea06d75d303a7744898476ab93e84145fe5608f`; scorer summary `0a4e51de5427f0accd10daf31073a7e2c9165a5c8c72b1bf23590e72e9311c80`.
The cap subsection is complete; the combined follow-up auditor still waits for
seed replication. These remain eight fixed regional comparisons, not a complete
103.8M map. The broad gains do not resolve tight fidelity.

The first seed-repeat region completed both fits and all scores, then its JSON
writer rejected an ndarray from the insertion debug report. Code99 retains
scalar/hash fields and reruns the identical fixed seed, requiring all 16 prior
NPY files to reproduce SHA-exactly before the other three regions continue.
An actual two-query insertion/serialization fixture passes (e22f8311).
Fit, graph, alignment and insertion calls, plus every contrast and statistical
function, have identical ASTs (45ba3309). No scores or seeds were reselected.
Code99 manifest aac20886; seed-v2 intent 28c7950e. The original failure and
arrays remain. Full first-region replay is still pending.

The first cap audit reached 1,680 distance witnesses, then incorrectly applied
a dimensionless absolute score tolerance to coordinate values near 300. One
FP64 ULP there is 5.684e-14, larger than its 5e-14 absolute check. Recovery uses
an independent extended-precision geometric oracle with a magnitude-aware
forward-rounding bound. Actual production reference hashes still replay exactly,
and every metric/cohort/bootstrap tolerance is unchanged. All 15 cases in the
failed region qualify first. The final audit checks every coordinate; maximum
error is 5.684e-14 and at most 9.19% of the forward-error bound. Full-distance
witnesses evaluate the actual byte-replayed map. Code100 manifest 8fe4b788;
intent f33e4d3b; oracle fixture 8aaa87a7. The original audit failure is retained.

All 128 full3D query searches complete at 07:57:33, summary 3dbf8f90. At08:05:51
local fits reach 119/128; the second2D seed reaches 123/128. Current execution
lineage is graph/fits-v1, search/insert/scores-v2, independent3D audit-v3,
conditional fresh stages-v3. No fresh3D IDs or original final tests are opened.
The 07:54 runtime snapshot passes 140 launch receipts and 98 code releases,
with 331 original files unchanged, two exact historical literature archives,
and one documented mutable GPU register. Its 95 complete/23 failed/22 live
counts are a timestamped snapshot, before subsequent seed/audit recoveries.
Summary3f315469; allocated campaign upper bound20.32GiB, live groupRSS12.21GiB,
remaining disk336.72/313.91GiB. It is not the campaign completion audit.

The cap experiment motivates another possible mechanism test: optimize within
movement limits at every update, with a matched whole-layout control, rather
than applying the limit only after fitting. First separate fitted-reference
fidelity from leave-one-out insertion on fixed graph-audit rows. Neither new
mechanism experiment has been registered or launched. Any admission must retain
all original protected roles and fit/end cutoffs. The 12-hour goal stays active.


At08:29 UTC the second OpenAlex2D fit seed passes its unchanged development
screen and independent audit. This supports stability without reusing fresh
confirmation or selecting the better seed. Both tight gains remain positive,
with point/cohort/boundary retention passing. Title-only page/index estimates
are now measured at10.19–10.99GiB; all sampled records pass the existing
decoder and exact identity joins. Full3D placement is active after all128 fits.

The new MONET mechanism diagnostic compares fitted training-probe positions
with self-excluded frozen-map reinsertion in the existing eight1M regions.
It separates reference geometry from placement loss. It is explicitly
transductive, with fixed uniform/core panels and an independently checked
108-metric family; it cannot promote a candidate. Continue seed replication
and use the mechanism result to decide whether more insertion updates or
movement-constrained optimization deserves the remaining experimental time.
Keep all protected queries and the original campaign cutoffs unchanged.


At08:44 UTC the full128-window OpenAlex3D result confirms a tradeoff rather
than an accepted replacement: tight recovery gains3.199/3.825 points, but
originalB2000/denseB16000 lose1.101/0.917 points, with larger boundary losses.
The independent27-family/coordinate audit confirms rejection; all fresh3D
stages skip without IDs or quality. Keep the incumbent3D recommendation.
The 2D result and secondseed remain positive within their stated scopes.

MONET's new continuation seed has a positive1.875-point global block effect,
but its adjusted interval crosseszero; regional truth also fails. Together
with the consistent-cap and halo results, this argues against treating tiling
alone as an established improvement. The active mechanism test will determine
whether to execute the registered100/400/1600-insertion-dose family, including
matchedwhole and strong200Kcontrols. This cannot tune or promote on protected
confirmation. Source-neighbor graph partitions and weighted landmark
aggregation remain separate possible hierarchy mechanisms; neither is claimed
as an implementation of HSNE/HUMAP or as tested by these geometric splits.

The measured parallel2D replay establishes identical bytes across2,005,000 rows
in19.84minutes on4threads. Its local125M-component estimate20.63hours excludes
incumbent/search/inference/packaging and is not a total delivery ETA. Keep
source streaming: a fullFP16cache leaves only6.75GiB above the diskfloor at
this snapshot, before titles and maps. Final research end stays12:37:12UTC.
