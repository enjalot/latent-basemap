# OpenAlex and MONET hierarchy campaign

The 12-hour research campaign runs **October 18, 2026, 00:37:12–12:37:12 UTC**
(8:37 a.m. EDT deadline). **Final campaign report.** Scientific experiments and
their numerical audits finished by 11:21 UTC, within the original window.
Full 125M OpenAlex map export and Latent Craft packaging remain subsequent
project work.

[Research plan](../../../latent-labs/guides/plan-hierarchical-relayout.md) ·
[Process log](../../../latent-labs/logs/process/2026-10-18_hierarchy-campaign.md) ·
[Live artifact state](/data/latent-basemap/sandbox/hierarchy-20261018/progress.json)

## Research findings

An OpenAlex 2D recipe improves tight unseen-neighbor recovery over the previously
replicated placement baseline. It uses 128 coherent windows of the refined 4M
support, stronger local UMAP fitting, matching frozen-reference insertion and
an 85% local / 15% incumbent coordinate mixture. Its registered screen passes
on 5,000 fresh queries, with unchanged 250K and 2M reference identities. The
second fit seed also passes the unchanged development screen and its independent
audit. The full 3D replication improves tight recovery but fails broader and
boundary retention, so it does not advance to fresh confirmation.

Intervals adjust the registered comparisons within each study. They do not
provide one simultaneous 95% guarantee over this adaptive campaign. Later
MONET level-policy studies use exposed development and remain exploratory;
the original OpenAlex final test and MONET confirmation stay sealed.

The OpenAlex improvement belongs to this complete recipe. It does not isolate a
causal benefit from hierarchy alone, or establish fidelity against all 125M papers.

MONET now has a promising **2D zoom policy**: use the 48K map at B15, the 200K
map at B250 and the 1M map at B2000. It passes the fixed exploratory screen
against both flat controls whose 250N row-epoch budgets cover all three levels.
Global-source B15 is 11.263% versus 6.237% for long flat continuation; B250
is 40.820% versus 35.820%. B2000 loses 0.924 point, within the registered
one-point mean tolerance. This uses four already exposed regions and is a
fresh-replication priority, not a confirmed production replacement. It does
not pass in 3D. Switching views is essential to interpreting these endpoints.

The earlier single-map block advantage reverses when global probes increase
from 16 to 128 per region. Graph halos, graph-core ownership and coordinated
sweeps do not qualify. Those negative findings remain; they are distinct from
the later result obtained by choosing different maps at different zoom levels.

## OpenAlex: fresh 2D comparison

| Map | B15, 250K refs | B15, 2M refs | B2000, 250K refs | B16000, 2M refs |
| --- | ---: | ---: | ---: | ---: |
| Native neural map | 5.877% | 1.469% | 66.340% | 74.052% |
| Refined 4M affine placement | 10.012% | 3.795% | 66.553% | 74.496% |
| Incumbent conditional placement | 15.956% | 10.201% | 66.189% | 74.188% |
| 85% local / 15% incumbent | **17.609%** | **11.731%** | 65.965% | 74.193% |
| Supplied 2D atlas | 15.033% | 10.399% | 55.821% | 63.777% |

B is the map-neighbor budget used to recover the true source top 15, with
fractional treatment of boundary ties. The supplied atlas's fitting membership
is unknown. It is a descriptive external comparison.

The two tight gains over the incumbent are **1.653 and 1.529 percentage points**;
their family-adjusted intervals are positive. Broader retention uses registered
point tolerances, not a statistical noninferiority test. Continuity declines
slightly, and the original-panel B2000 interval extends below the −0.5-point
tolerance. The 551 native-boundary queries gain less than the 4,449 interior
queries: their dense B250 change is −0.932 point, just within the −1-point
boundary tolerance. The broader screen against affine-only placement fails;
the primary comparison is against the stronger incumbent.

[Recovery curves](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-foundation-v1/openalex-2d-confirmation-recovery.png) ·
[Paired differences and boundaries](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-foundation-v1/openalex-2d-confirmation-change.png) ·
[Scores](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-confirmation-scores-v1/summary.json) ·
[Independent audit](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-confirmation-audit-v1/summary.json)

No tuning follows fresh confirmation. The original final 5K OpenAlex queries
remain sealed. The full 3D development failure prevents fresh 3D admission;
no fresh identities were selected and no fallback candidate is substituted.

The prospectively fixed second fit seed passes on the original development
queries: original/dense B15 are 17.867% / 12.117%, versus the incumbent's
16.303% / 10.412%. Its gains are 1.564 / 1.705 points, with positive
family-adjusted intervals and passing point/cohort/boundary retention checks.
The corresponding primary-seed scores are 17.885% / 12.212%. This supports
seed stability; it is not another fresh-query confirmation or a best-seed
selection. Statistical noninferiority is not established. All 2,005,000
coordinates, 128 fit receipts and the 18-metric bootstrap family pass the
[independent seed audit](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-secondary-seed-audit-v1/summary.json).

[Second-seed comparison figure](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-openalex-followups-v1/openalex-2d-second-seed-change.png)

## OpenAlex: full 3D comparison

All 128 local fits and query searches are complete. On the unchanged 5,000
development queries, the 85% local recipe improves original/dense B15 from
17.913% / 12.201% to **21.112% / 16.027%**. The gains of 3.199 / 3.825 points
have positive family-adjusted intervals. However, original B2000 falls by
1.101 points and dense B16000 by 0.917 point, both beyond the registered
0.5-point tolerance. The 374 boundary queries lose 1.872 / 2.157 points on
those broader measures, beyond their 1-point tolerance. Cohort retention also
fails. This is a clear local-versus-broader recovery tradeoff, not an accepted
3D replacement for the incumbent.

The independent audit reconstructs all 2,005,000 coordinates, reproduces the
eight pilot windows exactly, checks new distance/continuity witnesses and
replays all 100,000 bootstrap draws and the 27-metric family. It confirms the
failure. Fresh 3D stages record a conditional skip without opening identities
or quality. Existing failed engineering attempts remain in the cost record.

[3D development scores](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-full3d-scores-v2/summary.json) ·
[Independent 3D audit](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-audit-v3/summary.json)

[3D recovery curves](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-openalex-followups-v1/openalex-3d-development-recovery.png) ·
[3D retention and boundary changes](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-openalex-followups-v1/openalex-3d-development-change.png)

A subsequent fixed strength-response diagnostic is also complete and audited.
It adds 25%, 50% and 75% local coordinate weights on the same exposed development
queries, retaining the existing 85% and pure-local endpoints in one 45-metric
family. No weight passes every guard. At 25%, tight gains are only 0.427 / 0.564
points, so the first panel misses the 0.5-point minimum. At 50%, tight gains
are 1.209 / 1.429 points and mean/cohort retention passes, but boundary B16000
falls 1.052 points, narrowly beyond its 1-point tolerance. The 75% and higher
weights lose too much broader recovery. This identifies a boundary-sensitive
tradeoff; it does not justify selecting a weight just below a cutoff.

The audit reconstructs all coordinates at every strength, checks 96 new
full-distance/continuity witnesses, and reproduces all 100,000 resamples and
all gates. The original 85% rejection and fresh-confirmation skips remain
unchanged. No new weight is selected, and no confirmation data are reused.
[Strength response figure](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/openalex-3d-strength-response.png) ·
[Strength diagnostic](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-strength-v1/summary.json) ·
[Independent audit](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-3d-strength-audit-v1/summary.json)

## MONET: density, context and hierarchy controls

The retained CLIP embeddings and native maps cover 103,816,750 rows. A verified
all-row source graph was not found; complete maps and training graphs are
different artifacts. The retained 4M CLIP graph narrowly fails the registered
99.5% mean source-recall gate, so new local graphs are qualified independently.

Exact global source truth for 512 fixed development queries uses 101,076,700
eligible references. Geometric contexts retain this mean top-15 neighbor mass:

| Context rows | 2D fixed region center | 3D fixed region center |
| --- | ---: | ---: |
| 50K | 53.93% | 57.03% |
| 200K | 79.51% | 80.08% |
| 1M | 89.74% | 87.89% |
| 4M | 94.43% | 93.65% |
| 12M | 96.35% | 96.59% |

These are coverage diagnostics on fixed regions, not map-retrieval scores or
a corpus probability sample. Query-centered contexts help at 50K; most of that
advantage disappears at larger sizes.

[Coverage figure](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-foundation-v1/monet-global-neighbor-coverage.png) ·
[Complete coverage measurements](/data/latent-basemap/sandbox/hierarchy-20261018/monet-global-radius-v1/summary.json)

Completed experiments distinguish isolated children, pinned halos, full-parent
graph and negative context, single and repeated block sweeps, and true child
zoom views at fixed retrieval budgets. Matching unseen insertion substantially
improves the flat controls. Preserving parent context repairs many child losses,
but the completed 48K and 200K families do not establish a broad hierarchy advantage.
The unrestricted 48K source-routed zoom does pass one 2D global comparison
against flat200: B15 improves by 2.865 points with broader losses within its
tolerance. Against the stronger parent100-plus-whole100 continuation, the
tight gain is 2.135 points but B250/B2000 fall by 2.135/1.693 points, so that
screen fails. Its original audit checks 256 explicit bootstrap draws, all
intervals and all gates; it does not independently replay all 100,000 draws.
The 1M comparison also controls negative-sampling range and strength, which
otherwise change with dataset size. All eight 1M fits and their independent
396-metric audit are now complete. Only one of 132 contrasts meets its follow-up
criteria: the 2D free regional block view improves global-source B15 from
6.979% to 8.021% against its matched whole continuation (+1.042 points;
family interval +0.418 to +1.665). The regional-truth counterpart fails,
and the stronger 200K whole control scores 11.042% global B15. This is a
limited original-panel lead. The expanded global panel below does not reproduce
it, so it is no longer a current replication recommendation.

All six halo fits are complete and independently audited. Neither geometric
nor source-graph halos passes the follow-up screen. With only 16 global probes
per parent, no 2D source cohort reaches the registered minimum of eight;
its cohort-retention check is unassessable and cannot pass. An initial reporting
assertion on that empty cohort set was repaired without lowering the threshold
or changing the saved maps. Reserved MONET confirmation stays sealed.

[Context and blocks](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-monet-v2/monet-1m-context-and-blocks.png) ·
[Optimizer controls](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-monet-v2/monet-1m-optimizer-and-block-effects.png) ·
[Halo capped queries](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-monet-v2/monet-halo-context-capped.png) ·
[Halo free views](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-monet-v2/monet-halo-context-free.png)

The existing capped regional comparisons cap only query displacement, while
references use the aligned fitted geometry. A consistent reference-and-query
cap has now been tested on all 15 cases in the eight fixed regions. Its
results improve broad 1M recovery but do not rescue tight recovery
or pass any block-versus-control screen. Independent checks now reproduce all
228 metrics, every regional resample and 1,920 full-distance witnesses.
These bounded regional views still do not define one consistent global map.
The new continuation seed is complete and independently audited. Global B15
is 8.229% for the block map versus 6.354% for matched whole continuation.
The 1.875-point difference has an adjusted interval of **−0.695 to +5.529
points**, so the replication screen fails. The regional-truth comparison also
fails. The original parent and core assignments were fixed; this tested
continuation stability, not an independently rebuilt hierarchy. All 16 arrays
saved before the first attempt's reporting failure replay exactly. Neither
follow-up opens confirmation queries, and no best seed is selected.

A separate registered mechanism diagnostic has compared fitted reference
positions with self-excluded reinsertion in all eight existing 1M regions.
It uses fixed uniform and inner/outer-core training probes, exact source truth,
five matched map cases and exhaustive map-distance checks. The probes were
part of the original fit: removing them from truth, rankings and the insertion
reference does not turn this into held-out validation. Its purpose is to
separate fitted geometry from placement loss before choosing further work.
All eight regions and the independent audit are complete. On the
whole-map core probes, fitted-minus-reinserted B15 is 1.068 points in 2D and
1.758 points in 3D. Both are below the preset 2-point follow-up threshold.
Fitted positions have worse broader recovery on these same probes, so the
diagnostic does not support attributing the scale problem solely to insertion.
The audit reproduces all 108 metrics and 256 regional resamples, with 64 new
source-truth witnesses, 704 map-distance witnesses and 120 public insertion
replays. The conditional 100/400/1,600-update experiment was **not executed**:
its preset trigger failed in both dimensions. A separate audit verifies that
skip. This is a decision about which experiment to run, not evidence that
longer insertion cannot help.
[Mechanism figure](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/monet-fit-versus-insertion.png) ·
[Independent mechanism audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-fit-insertion-audit-v1/summary.json)

The next controlled test changed which points update together. Four source-graph
cores replace the four geometric cores, while retaining the same parent,
original floating-point affinities, complete positive/negative context,
200N total row-epoch budget and 100-update unseen insertion. METIS reduces
weighted cut by **17.22% overall**, with 23.97% / 9.07% reductions in 2D / 3D;
seven of eight regions improve and every core size stays within 1.02% of its
original target. All partitions, cut counts and admission gates have been
independently reproduced. This is training evidence, not map fidelity.

The eight map fits and independent audit are complete. Their 72-metric family was fixed
before partitioning: source-graph blocks versus geometric blocks, whole 1M
continuation and the stronger 200K whole control, in free and consistently
capped regional views. The original queries, broader/cohort guards and
confirmation exclusions remain fixed. This source-graph partition uses no
query features and does not implement HSNE/HUMAP's landmark influence hierarchy.

None of the 24 contrasts passes the registered follow-up screen. In the free
view, source-graph versus geometric blocks changes regional B15 by −0.117 /
+0.234 points in 2D / 3D; global-source B15 changes by 0.000 / −0.833 points.
The 2D global mean still gains 1.042 points over whole 1M continuation, but its
family-adjusted interval is −0.380 to +2.065 points. Both dimensions remain
behind the stronger 200K whole control in tight recovery. Lower graph cut did
not earn a map-fidelity benefit under this one-sweep recipe.

The audit checks all eight assemblies and update budgets, reproduces all 72
metrics and 256 regional resamples, and adds 1,024 full-distance witnesses and
24 public insertion replays. A figure legend that obscured two observations
was moved above the panels in a separate, reviewed revision; score data did
not change.

[Graph boundaries and fidelity](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/monet-graph-boundaries-and-fidelity.png) ·
[Regional recovery](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/monet-graph-core-regional-recovery.png) ·
[Global-source recovery](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-hierarchy-followups-v2/monet-graph-core-global-recovery.png) ·
[Independent map audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-core-map-audit-v1/summary.json)

[Partition study](/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-partition-v2/summary.json) ·
[Partition audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-partition-audit-v2/summary.json) ·
[Registered map comparison](/data/latent-basemap/sandbox/hierarchy-20261018/monet-graph-core-map-intent-v1.json)

A second control now tests communication between core updates. Two synchronous
50-epoch sweeps replace one 100-epoch sweep: each core starts from the same
parent within a sweep, then all updated cores are assembled before the next
sweep starts. A whole-map arm also restarts after 50 epochs. This preserves
the 200N total row-epoch budget, including the original parent, and keeps
insertion at 100 updates. Both new arms share the changed pruning and annealing
schedule; the 120-metric family includes their interaction with block updates,
the original one-sweep maps, and the stronger 200K control.

Synthetic tests in both dimensions verify exact invariance to core execution
order, correct use of the assembled first sweep, and parity with an independent
two-call whole-map composition. All eight regions and the independent audit
are complete. None of 32 gated contrasts passes; the other eight contrasts
are schedule interactions without selection gates. The 120-metric family and
all 256 regional resamples replay, with 1,280 new distance witnesses and 48
public insertion checks. Its design was fixed before complete one-sweep
quality was opened. No protected confirmation is used.
[Feedback-sweep design](/data/latent-basemap/sandbox/hierarchy-20261018/monet-feedback-sweeps-prespec-v1.json)

[Feedback effects](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-feedback-sweeps-v1/monet-feedback-paired-effects.png) ·
[Independent feedback audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-feedback-sweeps-audit-v1/summary.json)

A final measurement follow-up addresses the small global probe count. It
expands from 16 to all 128 existing development queries per region, for 1,024
queries across the same eight regions. Exact global source truth uses the
unchanged 101,076,700-reference mask, two full source scans, per-query exact
vector exclusion and fractional boundary ties. Sixteen previously unselected
queries receive independent CPU checks across every source block; all 128 old
global probes must reproduce their truth and scores exactly.

Seven frozen maps enter this comparison: the 48K and 200K whole controls,
whole 1M continuation, geometric and graph blocks, and both two-sweep arms.
No map or query coordinate is refitted. The registered 72-metric family
includes both dimensions, free/consistent caps, matched schedule effects and
all three retrieval budgets. Independent audit checks 1,344 new exhaustive
map-distance witnesses and every family decision. All old truth and scores
replay exactly. None of the 20 gated contrasts passes; four interaction
contrasts remain descriptive. This adds measurement
coverage on already exposed development queries; it does not add independent
regions or supply fresh confirmation. The original cutoffs remain fixed.
[Expanded global design](/data/latent-basemap/sandbox/hierarchy-20261018/monet-expanded-global-prespec-v1.json)

The expanded free-view global B15 scores are:

| Map | 2D | 3D |
| --- | ---: | ---: |
| Whole 48K | 11.263% | 11.497% |
| Whole 200K | 9.688% | 13.008% |
| Whole 1M, one continuation | 6.276% | 10.052% |
| Geometric blocks, one sweep | 5.924% | 10.221% |
| Graph blocks, one sweep | 5.794% | 10.417% |
| Graph blocks, two sweeps | 5.313% | 10.417% |
| Whole 1M, two continuations | 5.872% | 10.573% |

The original 2D geometric-block gain of 1.042 points becomes a 0.352-point
loss with the larger query panel. In 3D its expanded gain is only 0.169 point.
The strong 200K control remains ahead of every 1M arm in tight recovery;
the 1M maps retain more broad neighbors. Larger geometric coverage therefore
does not automatically translate into a better tight map. The fixed four
regions per dimension still limit generalization.

[Expanded recovery](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-expanded-global-v1/monet-expanded-global-recovery.png) ·
[All paired effects](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-expanded-global-v1/monet-expanded-global-effects.png) ·
[Probe-count sensitivity](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-expanded-global-v1/monet-expanded-global-sampling.png) ·
[Independent expanded audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-expanded-global-audit-v1/summary.json)

One registered study tests an actual choice between zoom levels. It
uses the existing 48K child view for B15 and the existing stronger coarse view
for B250/B2000, with fixed source routing as primary and parent routing as
secondary. Both 300N flat controls are newly fitted: one extends coarse200
by 100 epochs, the other extends the parent100 prefix by 200 epochs. The
hierarchy costs at most 300N row-epochs; integer child epochs leave a small
slack that is recorded for every region. All 32 regions and both dimensions
enter a 72-metric family. A primary lead must pass both panels against both
300N controls. The original smaller-probe panel remains explicit.

These endpoints describe different zoom views, not one coordinate system or
nested neighbor list. The study also measures training-only alignment between
levels and counts the extra coordinates, overlapping identities and query
placements. It uses exposed development only; no outcome can enter fresh
confirmation in this campaign. All 64 new controls and the independent audit
are complete. Neither dimension meets the primary lead rule. Five of 24
individual contrasts pass: both 2D global policies against the restarted
300N control, and 3D regional source routing against all three controls.
The 2D regional tight gain remains below one point, while 3D global gains
are too small and uncertain. The stronger long-continuation control matters;
reporting only the restarted control would overstate the result.

All 32 budget receipts, 192 public insertion witnesses, 768 independent
map-distance witnesses, 128 training-only transition fits and all 100,000
bootstrap draws pass independent audit. Keeping both views stores about
2.4N coordinates and identities including overlapping child rows, and takes
two query placements if both levels are used. The transition diagnostics
show appreciable movement even after similarity alignment; no seamless
browser transition is qualified.
[Fixed level policy](/data/latent-basemap/sandbox/hierarchy-20261018/monet-level-policy-prespec-v1.json)

[Level-policy effects](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-level-policy-v1/monet-level-policy-effects.png) ·
[Transition diagnostics](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-level-policy-v1/monet-level-policy-transitions.png) ·
[Independent level-policy audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-level-policy-audit-v1/summary.json)

The completed scale extension tests fixed 48K/200K/1M levels on the eight
larger regions and all 1,024 expanded queries. The primary policy uses 48K
at B15, 200K at B250 and 1M at B2000. A secondary policy uses 1M for both
broad budgets. Two new flat 1M controls receive 250N row-epochs, which covers
the combined training cost of all three existing maps: one extends whole200
by 50 epochs, the other extends parent100 by 150. Their schedule differences
are retained, and both controls are required. This is a test of the complete
multilevel recipe; the existing small and large maps use different optimizer
settings. Training transitions and duplicate coordinate/ID storage are
measured explicitly. The study was registered after the confirmation cutoff,
cannot admit confirmation, and retains the original fit/final deadlines.
[Scale-level design](/data/latent-basemap/sandbox/hierarchy-20261018/monet-scale-levels-prespec-v1.json)

All eight regions, 16 new flat fits and the independent audit are complete.
**2D passes the primary three-level rule on both panels against both 250N
controls; 3D fails.** Ten of 24 individual comparisons pass, all in 2D.
The two-level alternative fails against long continuation because B250 loses
1.354 points regionally and 1.159 points globally. The intermediate 200K level
is therefore consequential under this fixed policy.

| 2D global-source endpoint | B15 | B250 | B2000 |
| --- | ---: | ---: | ---: |
| Whole 1M, 200N | 6.276% | 34.661% | 61.888% |
| Whole 1M, restart to 250N | 5.638% | 33.672% | 60.885% |
| Whole 1M, long continuation to 250N | 6.237% | 35.820% | 62.813% |
| Two levels: 48K / 1M / 1M | 11.263% | 34.661% | 61.888% |
| Three levels: 48K / 200K / 1M | **11.263%** | **40.820%** | 61.888% |

Against long continuation, three-level 2D gains 5.039 / 5.026 points in
regional/global B15. Their family-adjusted intervals are +1.585 to +7.423 /
+1.536 to +7.471 points, with nonnegative changes in all four regions. Global
B250 gains 5.000 points. Global B2000 changes by −0.924 point, with interval
−1.853 to −0.270: the registered mean-retention rule passes, but statistical
noninferiority is not established. The cohort guard averages eligible source
cohorts; it is not a worst-cohort guarantee. For example, the 20-query cc12m
cohort loses 2.667 global B250 points against long continuation even though
the source-macro guard passes. These are priorities for fresh replication.

In 3D, global B15 is 11.497% versus 10.208% for long continuation, a 1.289-point
change with interval −2.389 to +5.191. Against the restarted control, its gain
is only 0.339 point and only two of four regional changes are nonnegative.
No 3D contrast passes. Neither result authorizes reopening confirmation after
the cutoff or selecting another policy from these exposed scores.

The independent audit checks all eight actual-cost budgets, old-score parity,
48 public insertion replays, 384 new exhaustive map-distance witnesses,
16 training-only transition fits and all 72 metrics / 256 regional resamples.
Three-level storage is about **1.248N coordinate and identity rows**, including
duplicates across levels; it uses up to three query placements if all views are
requested. Actual row-epochs are 99.87% / 99.88% of the flat 250N budget in
2D / 3D. This is row-update accounting, not equality of graph construction,
edge work or end-to-end time. The 16 new controls took 39.27 minutes of monitored
wall time with 16 CPU threads reserved; that includes startup and scoring.

In 2D, aligned RMS movement is 0.381–0.631 of the larger map's RMS radius for
48K→200K and 0.297–0.433 for 200K→1M. Fine-to-medium 95th-percentile movement
reaches 1.232 radii. Separate levels cannot be presented as a small seamless
morph on the strength of similarity alignment. Stable IDs, visible level
changes and transition constraints need their own browser and quality tests.

[Zoom endpoints](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-scale-levels-v1/monet-scale-level-endpoints.png) ·
[All paired effects](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-scale-levels-v1/monet-scale-level-effects.png) ·
[Movement between levels](/data/latent-basemap/sandbox/hierarchy-20261018/report-figures-scale-levels-v1/monet-scale-level-transitions.png) ·
[Independent scale-level audit](/data/latent-basemap/sandbox/hierarchy-20261018/monet-scale-levels-audit-v1/summary.json)

## Storage and delivery implications

Preparation reclaimed **71.68 GiB net**, retaining all 334 files from the prior
campaign's final evidence audit. Both volumes retain 150 GiB free-space floors;
this campaign has a 60 GiB new-output allowance. Bounded source streaming and
shared title pages avoid another full embedding copy.

A later retention check finds 331 original files byte-identical in place and
archives the exact earlier versions of two updated literature notes. The live
GPU coordination record changes during normal job execution. All 334 paths
remain present; their current hashes are not all unchanged.

The parallel query implementation reproduces every local and blended coordinate
across **2,005,000 rows in 19.84 minutes on four CPU threads**. It also passes
thread-count, batch, ordering and public-wrapper checks on both datasets and
dimensions. Linear extrapolation gives **20.63 hours for local 125M placement
on four threads**, excluding incumbent placement, source acquisition/search,
native inference and packaging. This is a component estimate, not a delivery
ETA; corpus window distribution may differ. The earlier serial estimate is
72.2 core-hours, measured over a different workload with overlapping route
occurrences. Comparing these aggregate times directly would overstate speedup.
The parallel estimate reserves 82.5 core-hours; measured process CPU may differ.
The public-wrapper thread race found during qualification is repaired; earlier
scientific insertion used one thread and its coordinates remain unchanged.

The title benchmark and independent decoder audit are complete. A fixed
131,072-row training sample projects to **10.19 GiB in source order or 10.99
GiB in random order**, including the page index, across 125,130,657 papers.
These two orders measure compression sensitivity, not statistical uncertainty;
sampled source-order pages are not contiguous full-corpus pages. The estimates
exclude coordinates, ID lookup, labels, geometry and transfer overhead. Optional
offline title hashes add 1.86 GiB and need not enter the browser payload.
Median UTF-8 title length is 83 bytes; none required truncation, and 21 titles
are empty. Both orderings pass source-to-work-ID checks and every decompression
roundtrip. The existing browser decoder and mapper, exercised through Node Web
APIs, pass all 262,144 records. HTTP range delivery, rendering and navigation
remain separate integration work. The initial unknown-year representation
failure was fixed before sampling; the sample and seeds were unchanged.

[Title cost measurements](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-title-pack-cost-v2/summary.json) ·
[Decoder and identity audit](/data/latent-basemap/sandbox/hierarchy-20261018/openalex-title-pack-browser-audit-v1/summary.json)

Two live title-only Science Made Readable requests pass the existing parser;
all six returned W-IDs resolve through the retained ranged cohort lookup.
Selected full-map coordinates and UI navigation still need packaging. External
user search can avoid a hosted search index, while offline map construction
still requires qualified source-neighbor search.

[Cost snapshot](/data/latent-basemap/sandbox/hierarchy-20261018/runtime-storage-accounting-v2.json) ·
[Reclamation ledger](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/reclamation-20261018-v1/complete.json) ·
[Search integration notes](../../../latent-craft/docs/openalex-search.md)

An inventory now binds 1,678 retained reproducibility inputs (17.883 GiB summed
file sizes) and reproduces every primary 2D local-fit alignment exactly. It
retains the original 2M/4M/12M native training heads as well as the selected
300K-update native heads and 4M refined support. This is an input inventory,
not a completed 125M production qualification.

## Recommendation and next work

| Area | Decision from this campaign |
| --- | --- |
| OpenAlex 2D | Retain the unchanged confirmed 85% local recipe as the next build candidate, with the incumbent available for comparison. |
| OpenAlex 3D | Retain the incumbent; the hierarchy candidate fails broader and boundary retention. |
| MONET 2D | Replicate the fixed three-level zoom policy on new independent regions and a frozen validation protocol before promotion. |
| MONET 3D | Retain the current baseline; neither the small zoom policy nor the scale extension establishes a primary lead. |
| Delivery | Stream sources, share title-only pages and stable work-ID lookup across maps, and use external user search. Full exports and browser navigation remain follow-on work. |

The next research priority is a prospective MONET 2D replication with more
independent regions, another fit seed, enough rare-source queries and explicit
worst-cohort as well as macro retention. Preserve the fixed level policy and
both flat controls. A separate factorial should give all levels matched local
optimizer settings to distinguish scale from optimizer choice. Keep actual
edge work, source search, storage, placement and transition costs alongside
row-epochs. The existing confirmation roles remain sealed until a new protocol
is admitted; this campaign does not reopen them.

Then test the same fixed-zoom idea on OpenAlex with its stronger incumbent
and unchanged identity rules. For 3D, target cross-window context and boundary
consistency with training-only constraints. A full HSNE-style influence
hierarchy or window-aware neural loss is a separate experiment; neither has
been implemented here. Longer unchanged training toward one million updates
is not supported as the next use of compute.

For the eventual Latent Craft, keep multiple views explicit and load the
requested level on demand. Use representative training titles for cluster
labels, including rare and boundary examples, rather than store all abstracts.
Label quality and coverage need separate checks; neighbor recovery does not
validate a semantic label. External search hits must join through the pinned
W-ID mapping and preserve outside-map hits as source links.

All **27 report figures** have saved numeric inputs, PNG/SVG exports and visual
review. The final byte audit rehashes **26,097 bound files** (47.85 GiB summed
sizes), including the original six training heads and all 1,678 selected build
inputs. It passes without changed or missing evidence. Full source arrays
represented by exhaustive upstream scan hashes are not claimed rehashed here.

The final census contains **177 monitored job attempts: 149 completed and
28 failed or interrupted**, each failed attempt retaining its logs and a
completed successor or audited conditional skip. These include fitting,
scoring, audits and reporting jobs; they are not 177 independent experiments.
One additional nonadmitted code-manifest preparation failure is preserved.
The first foreground completion review also stopped on two resource-snapshot
formats mixed into the GPU-watch directory; the preserved recovery validates
both snapshot schemas separately without changing any scientific result.
All owned durable jobs have exited. Queued and overlapping wall times are
not added together as compute time, and unavailable CPU counters remain unknown.

Campaign allocation is about **22.45 GiB**, separately from the **71.68 GiB net
reclaimed**. Both volumes retain about 334.6 / 313.9 GiB free. The conservative
sum of recorded study peaks across overlapping launch intervals is 56.80 GiB;
minimum recorded host availability is 79.48 GiB, and the recorded whole-device
peak is 20.10 GB. The GPU compute list is empty. These are sampled resource
observations with configured CPU scheduling limits, not a continuous resource
trace. No source corpus was duplicated.

The completion review checks all 20 original requirements and nine registered
follow-ups, retained inputs, protected roles, failed-attempt dispositions,
original deadlines, final documents and the seven-question original ladder.
It explicitly separates tested results, conditional skips and optional ideas
left for another campaign. No production map is promoted.

[Current artifact audit](/data/latent-basemap/sandbox/hierarchy-20261018/campaign-artifact-integrity-v1/summary.json) ·
[Attempt and retention accounting](/data/latent-basemap/sandbox/hierarchy-20261018/runtime-attempt-accounting-v9/summary.json) ·
[Failure dispositions](/data/latent-basemap/sandbox/hierarchy-20261018/attempt-resolution-v1.json) ·
[Final resource envelope](/data/latent-basemap/sandbox/hierarchy-20261018/resource-envelope-review-v2.json) ·
[Requirement-by-requirement completion review](/data/latent-basemap/sandbox/hierarchy-20261018/campaign-completion-review-v2/summary.json)
