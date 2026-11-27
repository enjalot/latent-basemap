# OpenAlex DenseOn preparation

The owner-authorized [hierarchy campaign](../../../latent-labs/guides/plan-hierarchical-relayout.md)
is now active through October 18, 8:37 a.m. EDT. Its preparation reclaimed
**71.68 GiB net** from redundant restart data and rebuildable scratch/alternative
affinities. [Reclamation ledger](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/reclamation-20261018-v1/complete.json)
and [retained-evidence audit](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/reclamation-20261018-v1/retained-audit-v1.json)
record the changes. All 334 evidence files in the completed campaign's final
audit passed the post-cleanup checksum check; selected models and maps are retained.

## Fidelity campaign complete — October 18, 00:26 UTC

The 24-hour research campaign ended at **October 17, 8:25 p.m. EDT / 7:25 p.m.
fixed EST**. All fits, evaluations and original monitoring processes have exited.
The [final audit](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-completion-audit-v1.json) verifies 334 evidence files;
the [closeout report](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-closeout-report-v2.json) records the results and remaining project work.

The selected recipe uses the 2M-trained 300K neural heads, 4M short-refined
t-SNE support points, bounded affine initialization and independent conditional
placement: 100 updates in 2D, 10 in 3D. A fixed 5,000-query replication passed
all native/affine gain, broader-recovery, cohort and movement checks.

| Fresh-query tight recovery | Native | Selected | Supplied atlas |
| --- | ---: | ---: | ---: |
| 2D, 250K references | 5.79% | 15.82% | 14.91% |
| 2D, 2M references | 1.42% | 10.15% | 10.00% |
| 3D, 250K references | 9.34% | 17.52% | — |
| 3D, 2M references | 3.06% | 11.78% | — |

The selected 2D map improves on the supplied map at 250K references; its dense
tight difference remains statistically unresolved. Provider fitting membership
is unknown. These are fixed-reference evaluations, not full-125M retrieval scores.
No tuning follows this replication, and the reserved final 5K tests remain sealed.

The [fresh-query curves](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-figures-v1/recovery-curves.png),
[15K–400K neural dose curves](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-final-400k-figures-v2/constant-dose-through400k.png)
and [56-endpoint development comparison](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-frontier-figures-v3/tight-broad-frontier.png)
show the main results. The [attempt ledger](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-attempt-ledger-v1.json)
preserves failed attempts and their separate recoveries. Relevant papers and
local findings are recorded in the literature library.

Full 125M maps and the Latent Craft package remain pending. The
[production handoff](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/production-handoff-v2.json) pins all six original
training heads and the replicated recipe. The selected coordinate pair needs
2.33 GiB; source embeddings must stream to preserve the 150 GiB free-space floor.
The final registered research storage allowance is 374.05 GiB.
[Measured placement costs](/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-cost-summary-v2.json) imply roughly
4.84–7.05 hours for selected-dose optimization alone. Acquisition, nearest-neighbor
lookup, initialization, export and packaging are excluded; this is not a complete
delivery ETA. The full 8-thread placement path and treatment of anchor members
still require qualification before production.

The unchanged 2M neural dose branch ends at 400K updates. Its final 100K yields
no resolved tight-neighbor gain, and 3D fails broader/cohort retention. One
million unchanged updates is not admitted. The 12M matched-dose experiment is
also complete through 300K in both dimensions. Neither passes the tight-gain
screen against 2M; graph construction and per-anchor exposure still differ.
All 14 endpoints and 90 contrasts are independently audited. The original
GPU-admission failure is preserved alongside the successful recovery.

The 4M support version of bounded affine transfer from short t-SNE refinement
is the strongest affine-only recipe: 50 normal updates in 2D and 200 in 3D.
Original/dense tight recall is 10.2160% / 3.8520% in 2D and 15.9627% / 8.2360%
in 3D. Gains over the prior 2M affine maps are 0.5453 / 0.6040 and
0.6693 / 0.9547 percentage points, respectively. All four family-adjusted
intervals are positive; broader/cohort and movement guards pass. Scalar,
geometric, metric and bootstrap audits pass, and both figures are reviewed.
The native neural base is unchanged; 4M is the refinement/placement support.
This size comparison also changes the graph and numeric auto learning rate.

The longer 2D 100-step / 3D 500-step continuation is complete. Its tight gains
over those retained versions are only 0.1333 / 0.0880 and 0.0400 / 0.1373
percentage points, with all four intervals crossing zero. Broader/cohort and
movement point guards pass, but the incremental screen fails. The separate
2D 200-step transfer also fails to improve sufficiently. Retain 50/200.
The source-space LLE displacement test loses to translation and bounded affine
in both dimensions; its six quality screens fail.

`native_free_coordinate_v2/` is complete and audited at 10K/50K/100K updates.
All six candidates and 18 control screens fail; all 162 contrasts and movement
bounds are audited. At 100K, tight recall is 4.9867% / 1.4680% in 2D and
9.7787% / 4.2360% in 3D. Actual training-anchor tight recall also falls, so
transfer alone does not explain the loss. Optimizer and precision differences
prevent a pure capacity claim. No unchanged extension is admitted. Both fits
take 227.25 seconds; the full study takes 542.21 seconds and releases the GPU.

`hierarchical_preflight_v1/` independently rescores the separate transductive
side probe and measures window coverage on training anchors only. With 128
centers, 6,000-point windows cover about 37% of 2M anchors. Scaled 47,059-point
windows cover over 99.8%; 84.3% / 86.4% of sampled source-neighbor mass shares
a window in 2D/3D. A separate incidence-matrix audit reproduces all counts.
No local-refinement fit is admitted by this diagnostic.

The subsequent four-window preflight exposes insufficient neighbor-graph
accuracy: sampled source k14 recall is 92.86–94.64%, below the fixed 95% mean
and 90% tenth-percentile requirements. A separately registered CAGRA build
finishes all 256 graphs in 632.32 seconds including monitoring. An independent
full-sort audit recomputes 32 queries per window: the lowest window mean is
99.7768%, and all window tenth percentiles are 100%. The supplied-graph
preflight passes with unchanged layout settings. These are training-graph
checks; the subsequent fixed window map fails its quality screen.

`window_refinement_v1/` launches at 18:42 UTC with 128 overlapping windows per
dimension, 47,059 training anchors per window and 200 Adam epochs. Four completed
preflight fits are reused. Each local layout is aligned to its native frame;
each anchor takes its nearest containing window, with uncovered anchors
unchanged. Unseen points use the same global source-neighbor lookup and bounded
affine displacement. The local development UMAP source is frozen by hash, but
its upstream revision is unverified. This is a distinct optimizer/locality
recipe, not an isolated test of tiling.

The fixed 54-contrast screen compares direct native and retained short-refinement
affine maps. It also checks all nine metrics separately for native boundary
and interior groups, fixed before fitting (585/374 boundary queries in 2D/3D).
The guarded fit forecast is 49.62 minutes, with a two-hour fit deadline and
30 minutes reserved for scoring. Four CPU threads allow this independent
branch to overlap with the existing 4M fit and subsequent affinity family.
All 256 window fits complete at 19:06 UTC in 1,430.00 worker seconds. The full
study completes in 1,616.94 seconds with independent ownership, geometry,
metric and bootstrap audits. Tight recall is 7.7773% / 2.3800% in 2D and
12.0013% / 4.9000% in 3D. Both dimensions lose to the prior 2M affine maps
and fail the fixed boundary guards. This recipe is closed. Boundary-stratified
losses do not prove that stitching caused them. A subsequent fixed diagnostic
also finds weaker actual training-anchor B15: 10.6771% / 16.1068% versus
15.1823% / 26.1068% for short global t-SNE. The same512 training queries and
1,999,488 references are used; unseen transfer alone does not explain the loss.
Its independent metric/scalar checks pass. A preserved import failure and a
separate10.30-second successor share the original deadline and allowance.

A separate small neural model tests prediction of the retained short-refinement
anchor movements. Both 2K pilots beat a constant predictor, but the fixed 10K
follow-up remains 64.7% / 114.2% worse than affine placement on common regression
holdout witnesses. Training error falls while held-out error worsens. Independent
CPU model replay, error reconstruction and fresh-process checkpoint checks pass.
This fixed squared-error regression recipe is closed. These are teacher-coordinate
errors, not unseen map-recovery scores or a general neural-capacity conclusion.

The fixed fitted-anchor diagnostic shows much stronger short-refined training
neighborhoods than unseen affine placement. A subsequent absolute-mode plus
cap5 test reaches tight recall of 17.3440% / 13.4644% in 2D and
20.0173% / 16.6373% in 3D, but loses 5.28–6.91 points of widest recovery
against retained affine. Both candidates fail retention; all 54 contrasts
and movement bounds are audited. A separate plotting repair changes no scores.
That absolute-mode result does not replace affine. The completed larger-support
comparison below selects the 4M versions.

The 4M graph preparation is complete in 844.36 seconds, with 791.20 seconds
of GPU work and a 27.20 GB observed whole-device peak. Its hashes and independent
cosine witnesses pass. Both native preparations preserve the original 2M
prefixes exactly. The shared affinity build is complete and independently
audited: 1,875,521,824 entries, 282.11 seconds including the watcher, and
28.20 GiB observed peak RSS. The full 75 GiB storage reservation is admitted.
Both full 4M restart checks pass with exact coordinate and optimizer arrays.
The original three-hour window then refuses production because its remaining
time is shorter than the conservative 177.25-minute forecast. A separate
four-hour successor reuses those passed checks, preserves the original attempt,
and keeps the scientific settings unchanged. The 2D 50-step fit completes in
239.42 seconds; the 3D 200-step fit completes in 5,314.60 seconds. The full
successor takes 5,789.45 seconds, including scoring/audit and rendering, with
31.40 GiB observed peak fit RSS. Both dimensions pass against direct native
and prior 2M affine; all 54 contrasts and six control screens are audited.
The 4M maps are selected on reused development data. All earlier results and
the initial timing refusal remain preserved.

The affinity-scale follow-up now has two audited 2M matrices: p30 and an equal
average of separately normalized p30/p100 probabilities, both on the original
k300 candidate graph. Construction and its watcher take 274.13 seconds and
store 25.20 GiB. Independent scalar checks include all 942 p30 rows outside
1% realized-perplexity error; the original solver is unchanged. Keeping k300
matters: the fixed probe measures mean probability-distribution distance
0.1358 between p30 on k300 and p30 on k90.

Four fixed endpoints are registered: both affinities in 2D/3D, with the same
native initialization, 50/200 normal updates and bounded affine placement.
The 108-contrast family uses 100K paired bootstrap draws and the existing
primary gain, broader/cohort and movement requirements. Its worker starts at
19:11 UTC after the actual 4M fit exits. All four full2M restart/timing checks
pass; fresh production is admitted at 19:16 UTC. The registered primary
control stays the frozen 2M p100 affine map. All four fits and the independent108-contrast audit are complete; none passes.
A separately registered36-contrast comparison with the4M leaders also fails
all four candidates, with all eight tight-recall intervals negative. The4M
leaders remain selected. Earlier small-support multiscale results remain documented.

The [literature review](../../../latent-labs/research/reviews/2026-10-17-openalex-local-fidelity.md)
connects the results to primary papers and retains negative findings. The
library has 283 notes, including HSNE, HUMAP, multiscale similarities, CAGRA
and Net2Net. Static HUMAP code inspection
identifies dense input copying, a 2D default without a public dimension setting,
and hierarchy projection rather than unseen-vector placement. One full-corpus
FP32 feature copy would be 358.00 GiB, before graphs and other copies.

Canonical runs and frozen code are linked in [comparison.json](comparison.json).
The earlier campaign storage plan was 368.05 GiB, before the final late follow-ups, including a shared 40 GiB affinity-build/fit
allowance, 1 GiB for local preflight/source files and 4 GiB shared by window graphs
and full window fits, plus 2 GiB shared by the two neural-regression studies and 0.1 GiB for the
existing-coordinate window diagnostic, plus a shared 2 GiB NCE feasibility allowance.
The global-p100 NCE kernel/noise factorial is complete and independently audited:
eight100K final endpoints,16 immutable checkpoints,24 metric outputs and234 contrasts.
None passes both direct native300K and4M-affine practical controls. The3D
Student/high arm passes the native control alone, at14.2960% /5.3160% tight
recall, but still trails4M support. Higher noise weight improves tight recall
in all four matched comparisons while losing widest recovery. Kernel effects
depend on dimension and noise weight; no universal ranking follows.

The whole study takes95.86minutes. GPU stage occupancy is92.08minutes,
including projection/serialization; observed whole-device peak is12.131GB.
All100K bootstrap draws are explicitly replayed, with a separate post-exit
contrast/screen audit. Actual-anchor neighborhoods remain weaker than short
t-SNE, so unseen placement alone cannot explain the neural deficit.
Final validation and anchor figures are reviewed at
`/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-final-figures-v2/`.

All six preset low-strength affine/mode blends are complete and audited; none
passes. The four m500 depth arms also finish: all144 contrasts,12 control
screens, eight checkpoint audits and100K bootstrap draws are checked. None
passes against native300K,4M affine and its matched smaller NCE head. The3D
Student depth arm passes native alone. Full production takes45.32min and
releases theGPU; its actual-anchor diagnostic and final figures are complete.
The pre-GPU admission-label recovery is preserved. Added gradients affect
clipping, so these are architecture/optimization results, not a pure capacity test.

A separately registered fixed-reference t-SNE study now starts from the retained
4M-affine map. It preserves the4M refined anchors and the source30 cosine
weights, with10/50 updates in each dimension and a72-contrast family. Scalar
forces, all4M frame inversion, batching, fresh-process resume and actual full-map
timing pass. Production starts22:11UTC; its conservative forecast, including
scoring, ends23:47UTC (7:47PM EDT). One4GiB allocation covers qualification and
production. The older partial-placement negative is preserved separately.

A final3GiB NCE continuation intent selects the2D native/high and3D Student/high
100K parents for matched constant500 and500-to9 noise-weight schedules. It
keeps learning rates and sample counts fixed and requires complete model,
optimizer, normalizer, scaler and RNG restoration. Four primary200K NCE
endpoints form126 contrasts. Full-state rebinding, first-step/gradient parity,
paired sample draws and fresh-process4-versus2+2 restart all pass on actual2M
inputs. Production starts22:38:46UTC. The measured four-fit forecast is33.36min;
50% margin plus600s and20min scoring gives80.03min, about7:59PM EDT.
No deadline is extended. This differs from the earlier LR anneal.

The campaign finishes October17 at8:25PM Eastern local time (EDT), or7:25PM
fixed EST. This is the research deadline; full-corpus projection is still pending.
The latest snapshot has about291 GiB free, above
the 150 GiB floor. These are reused development measurements. The final 5K
queries remain sealed, and no 125M projection has begun.

This preparation pins a 203,725,202-row source release and targets its
**125,130,657 deduplicated searchable publications**. The owner confirmed that
2M, 4M and 12M are training sizes, each producing 2D and 3D maps of that selected
corpus. No separately named playbook exists: `comparison.json` derives the
strategy from the local Jina/MONET and representative-subset research.

The [October 17 literature review](../../../latent-labs/research/reviews/2026-10-17-openalex-local-fidelity.md)
connects scalable/parametric t-SNE, normalization and optimization schedules to
this campaign, including local counterevidence and differences from the papers.
Relevant papers are added to the shared literature library as the work proceeds.

The supplied 2D atlas is retained as an external comparison. The original 12M
uniform selection is a control, not a claim that uniform sampling is optimal.
A 24M uniform candidate pool preserves that control and the frozen evaluation
IDs while allowing cluster-aware nested selections. Acquisition, sampler
selection, and all six 2M/4M/12M heads are complete. The matched cluster reweighting
did not pass its promotion rule; the nested training strategy remains uniform.

The 2M 2D/3D heads each completed 15,000 updates in about 244 seconds, without
AMP retries. Exhaustive source truth uses 5,000 validation queries against the
same 250,000 references. Fractional boundary-tie credit applies in both source
and map space; the other 5,000 queries remain sealed.

| Map | Source top-15 recovered within 15 map points | Within 250 | Within 2,000 |
| --- | ---: | ---: | ---: |
| Supplied 2D atlas | 15.12% | 39.93% | 56.67% |
| Uniform 2M, native 2D | 3.05% | 29.04% | 64.23% |
| Uniform 2M, native 3D | 6.08% | 38.78% | 67.67% |
| Uniform 4M, native 2D | 3.72% | 33.02% | 65.66% |
| Uniform 4M, native 3D | 7.15% | 41.44% | 67.83% |
| Uniform 12M, native 2D | 4.80% | 37.06% | 66.52% |
| Uniform 12M, native 3D | 8.63% | 44.47% | 67.76% |

These are validation results over 250K references, not full-125M recall. Provider
fitting membership is unknown. Paired 10,000-replicate bootstrap intervals and
family-adjusted contrasts are in `validation/comparisons/baseline-4m.json`.
The additional 15–5,000 budget curve is a diagnostic after the original results,
stored with its registration, per-query values, independent exhaustive map
witnesses and PNG/SVG plots in `validation/local-recall-4m/`. Original 250/2,000
per-query results reproduce exactly. The 4M heads improve over 2M but still
substantially underperform the supplied atlas in the immediate 15-neighbor
neighborhood. Wider-region recovery must not be presented as tight NN quality.
4M doubles both training support and updates (30K instead of 15K), so this ladder
does not isolate a sample-size effect. The provider fits openTSNE on 291,556
references with per-year quotas proportional to square-root publication volume.
Code inspection corrects the dataset card's older ten-neighbor description:
the selected `tsne-mode` release uses 30 nearest references, a density-mode
placement with three mean-shift steps, and a deterministic per-work offset.
The exact original reference membership has not been obtained. Which part of
our parametric model or training objective causes the remaining local gap is
not isolated by the completed placement and dose controls below.

Both 4M fits finished on October 15 at 15:39/15:48 UTC. The original scale-up
stopped at the separate 2M spill qualification because CuPy does not implement
`lexsort(axis=1)`. The failed outputs and code remain intact. A stable two-key
row-sort successor passes a CPU oracle and real CuPy parity check. The
`scaleup-v2-progress.json` supervisor reran qualification in
`graph-spill-probe-v2`, then completed the 12M graph and fits after the
original accuracy/resource gates passed. It finished October 15 at 23:22 UTC
and produced `full-projection-inputs.json`. Full 125M projections remain pending.

The 12M graph subsequently passed at 99.388% mean strict recall@15 over 512
witnesses (p10=100%, minimum=66.67%), in 918.3 seconds with a 4.734GB observed
device peak. The paired 90K-update fits finished in about 1,462 seconds each.
Tight recall improves over 4M by 1.081/1.481 percentage points in 2D/3D;
the four-contrast family95 intervals are [0.804, 1.358]/[1.153, 1.805] points.
Support and update count both increase, so this is not a fixed-dose size effect.

`research/local-fidelity-v1/` completed October 15 at 23:34 UTC, in 750.5 seconds
after the 12M GPU sequence. It compares direct projection, weighted-neighbor placement
and mode placement using identical 291,556 qualified training-only anchors
for our 4M 2D/3D charts and an external provider-chart control. The probe omits
jitter and clipping deliberately; it is not a reproduction of the provider's
year-balanced reference fit. It also continues the same 2M checkpoints to 30K
total updates with all other settings unchanged, separating dose from support.
Actual fresh-process 64+64 versus 128-step full-state restart checks passed for
both continuations. Anchor search passed at 99.876% mean strict recall@30
over 512 training witnesses (p10=100%, minimum=93.33%). The study completed
inside its one-hour execution cap. The final test remains sealed.

| 4M placement | Within 15 | Within 250 | Within 2,000 |
| --- | ---: | ---: | ---: |
| 2D direct | 3.72% | 33.02% | 65.66% |
| 2D mode, no jitter | 8.24% | 29.76% | 57.72% |
| 3D direct | 7.15% | 41.44% | 67.83% |
| 3D mode, no jitter | 11.87% | 39.27% | 61.91% |

Mode placement raises tight recall by 4.518/4.723 points (family95 intervals
[4.162, 4.874]/[4.290, 5.153]), but loses 7.942/5.916 points at 2,000.
All four mean/mode candidates fail the prespecified wider-recovery/cohort
retention screen; none replaces a direct head. Mode placement coalesces some
coordinates: 224,460/245,901 unique reference positions in 2D/3D, versus
249,999 direct. Complete fractional boundary-tie scoring avoids arbitrary
tie-breaking credit. With the same anchors and mode rule, provider-coordinate
placement reaches 13.99% within 15; this suggests anchor layout matters, but
unknown provider fit membership prevents a controlled algorithm attribution.

The fixed-dose control is more decisive about the earlier size ladder: **2M
at 30K updates nearly matches 4M at 30K**. The 2M continuation scores are
3.76%/32.96%/65.45% in 2D and 7.09%/41.44%/68.05% in 3D at 15/250/2,000.
All six matched-dose support contrasts have family95 intervals spanning zero.
Extra optimization accounts for nearly all observed 2M-to-4M gains on this
validation panel; this is not an equivalence proof or a multi-seed result.

The October 17 closeout in `validation/local-fidelity-closeout-20261017/`
adds the 12M diagnostic curve, checks saved placement/dose hashes, verifies
independent exhaustive map-distance witnesses (including fractional ties),
and reproduces original 12M 250/2,000 per-query scores exactly. It includes
`local-fidelity.png`/`.svg` and four diagnostic 12M B15 contrasts. The original
study code and results remain intact. At that closeout, the fresh matched-anchor
t-SNE control had not yet launched, the GPU was idle and about 492 GiB was free.
The subsequently authorized campaign below is now running that control.

The owner subsequently authorized a **24-hour fidelity campaign**, running
October 17 00:25:27 through October 18 00:25:27 UTC. Its contract, frozen code,
durable supervisor, live scores and plots are in `research/fidelity-20261017/`.
The initial plan continued both 2M heads from their exact 30K states toward **1M total updates**
at unchanged settings, alternating dimensions at 50K, 75K, 100K, 150K, 200K,
then each 100K through 1M. Full-state restart checks pass for both dimensions.
Each milestone saves its checkpoint and fp32 validation projection; the
independent CPU scorer updates `dose-curves.json`, `.png` and `.svg`. The
first concurrent segment runs at about 57.5 successful updates/s, suggesting
4.7 hours of additional fitting per head, plus startup/scoring overhead.

At **October 17 03:01 UTC**, the owner questioned whether the plan placed too
much weight on reaching 1M. The registered queue amendment in
`research/fidelity-20261017/priority-v1/` finishes both **300K** checkpoints,
parks further constant-rate updates with restart state preserved, and brings
forward the learning-rate, objective-normalization and 2M-anchor t-SNE controls.
The new supervisor is armed; at registration, 2D300K was complete and 3D300K
was still training. Its handoff requires actual process exit and verified saved
checkpoints. The original contracts, workers, scores and failed attempts remain
unchanged; successor execution contracts explicitly amend scheduling only.

The 2D100K/200K/300K tight-recall scores are **5.036%/5.496%/6.025%**;
the corresponding recovery within2,000 is **66.540%/67.075%/67.205%**.
Training still helps, but these observations do not establish a plateau or
predict that1M closes the15.116% provider gap. Going from300K to1M in both
dimensions would consume about **6.77 additional GPU fit hours** at the observed
100K-segment rate, excluding startup and projection. Additional dose is now a
later evidence-based decision rather than a prerequisite for the other tests.

The early density queue computes the already registered2M-reference truth and
anchor lookup and scores available t-SNE endpoints. The original projection
stage requiring1M native weights remains deferred, not falsely marked complete.
Large-anchor t-SNE can start after this preparation exits; its6h shared CPU cap
and the normalization family's4h shared GPU cap remain unchanged. The latter
still compares all six registered arms against matched300K controls. Scientific
worker hashes match all13 original training, graph, objective and scoring files
checked for the handoff. The final test remains sealed.


The three-seed t-SNE replication completed at **03:04 UTC**. At the fixed750
iterations, seed-mean15/250/2,000 recall is16.408%/42.282%/57.864% for2D p30,
15.608%/42.718%/59.066% for2D p100,17.620%/43.043%/59.891% for3D p30,
and17.657%/44.248%/61.303% for3D p100. The broader setting improves wider
recovery in every seed;2D pays a tight-recall cost, while the3D tight difference
remains unresolved by the conditional query interval. Seed ranges are reported
separately; these three fixed-seed query intervals do not estimate uncertainty
from choosing new anchors. Audited results and figures are in
`research/fidelity-20261017/tsne-replication/`.

`dose-cohorts-v1/` now tracks every available constant-dose checkpoint against
30K, with field/decade/type means and qualified source-neighbor continuity.
Both baseline recall arrays reproduce exactly, every checkpoint has exhaustive
continuity witnesses, and both200K continuity arrays reproduce the earlier
normalization qualification exactly. At2D300K, continuity is0.944742 versus
0.943678 at30K; at3D200K it is0.955396 versus0.956490. All existing cohort
macro scores reproduce. Field differences are descriptive and preserve group
counts; small groups are not treated as significant discoveries.

To keep the denser comparison useful after deferring1M, `density-300k-v1/`
registers the supplied atlas and both fixed300K neural heads on exactly the
same2M-reference panel, in a separate output namespace. The successor priority
controller adds a bounded600s projection stage after density truth/lookup and
before the large-anchor graph, with independent CPU scoring. It retains old
query/reference coordinates and requires byte-exact original-prefix scores,
new-reference batch witnesses and exhaustive dense map witnesses. No fit is
added, and the original native1M endpoint definitions remain intact. The extra
storage allowance is0.5GiB; total registered planning allowance is116.5GiB.
Actual GPU projection and dense scoring are pending.


The matched300K handoff completed at **03:19 UTC**. Final15/250/2,000 recall
is **6.025%/40.645%/67.205% in2D** and **9.724%/46.013%/67.969% in3D**.
The3D continuity score is0.955068, down0.001422 from30K. All saved recall
and continuity witnesses pass. Learning-rate restart checks are now active.

The first handoff observer failed when a completed child remained briefly as
an unreaped process with an empty command line. The failed controller and its
outputs remain preserved. Both300K artifacts were verified before gracefully
stopping the original supervisor;1,620 additional2D updates from the next
segment remain in its rolling checkpoint, while the300K comparison models are
unchanged. A successor process check reproduces and handles this exit case,
rejects unrelated live commands, and leaves ambiguous observations as errors.
Twelve real short-lived child transitions pass. The recovered queue verifies
actual primary exit and every recorded child return code before GPU admission.
Its execution record is `priority-v1/execution-observation-v3.json`; the
handoff and matched-model audits are in the same directory.

At **03:42 UTC**, the first annealed2D150K checkpoint is scored and audited:
15/250/2,000 recall is **5.728%/40.051%/67.204%**, versus
5.379%/39.065%/67.012% at the same constant-LR dose. The tight difference is
+0.349 percentage points, family-adjusted95% interval[+0.047,+0.663].
Broader/cohort guards pass, but the one-point practical gain threshold does not.
This50K segment took808.63fit seconds. Both restart gates passed;3D150K and
both200K branches remain in the registered queue.

Training-only affinity diagnostics in `affinity-diagnostic-v1/` verify saved
joint probabilities and show26.11%/49.30% of p30/p100 probability outside the
symmetric15-neighbor support **on the same291,556 anchors**. The first neighbor
also receives more mass than a uniform15 control. This separates questions
about support and weights; it is not a direct comparison to the native2M graph.
`affinity-numerics-v1/` reproduces44p30 entropy misses above1%, with a tiny
aggregate probability perturbation under exponent centering. No completed fit
or queued scientific worker was changed. Both diagnostics and their saved-output
audits pass, cost15.37CPU elapsed seconds combined, and retain84.75MiB. Their
0.25GiB allocation raises the planning total to116.75GiB, retaining the150GiB
free-space floor. See the linked literature review for interpretation limits.

The CPU queue fits new t-SNE layouts on exactly the earlier 291,556 qualified
training-only anchors. Its audited cosine graph passes at 99.9957% mean strict
recall@90 and 99.9193% @300 over 512 witnesses. Initial fits use perplexity30,
PCA initialization, seed0, 250 early-exaggeration steps and 500/1000/2000 normal
steps, with FFT in 2D and Barnes-Hut in 3D. Held-out placement uses the unchanged
mean/mode controls. These are new fits, not the external provider's layout.
Both CPU backends pass finite-output and pickle-resume checks. The GPU dose
queue and CPU fit/scoring queues execute independently under the campaign
deadline, 150 GiB disk reserve and 30 GB GPU ceiling. The final test stays sealed.

Early campaign results at October 17 00:54 UTC:

| Candidate | Within 15 | Within 250 | Within 2,000 |
| --- | ---: | ---: | ---: |
| 2M 2D, 50K updates | 4.12% | 35.26% | 65.92% |
| 2M 3D, 50K updates | 7.83% | 43.32% | 67.91% |
| Fresh t-SNE 2D, 750 total iterations, mode placement | 16.35% | 42.17% | 57.49% |
| Fresh t-SNE 2D, 2,250 total iterations, mode placement | 16.91% | 41.32% | 57.26% |
| Fresh t-SNE 3D, 750 total iterations, mode placement | 17.63% | 43.08% | 59.97% |

These remain single-seed development results. The 2D t-SNE fit took 468.2s
through 2,250 total iterations. Its encoder-distance diagnostic also improves:
pooled returned-neighbor distance divided by the true top15 distance is 1.242,
versus provider 1.257 and direct4M2D 1.414. The new diagnostic uses fractional
map-boundary ties and reproduces the older no-tie controls. It lives in
`research/fidelity-20261017/distance-initial-2d/`.

Two separately registered follow-ups are queued: p100 t-SNE after the initial
p30 CPU queue, and a matched cosine-learning-rate branch from 100K to 200K
updates after both requested1M GPU trajectories finish. The latter changes
only the rate, 3e-4 to 3e-5; new restart checks gate execution. The prior
Card008 schedule trial did not promote, so this is one bounded transfer test
on DenseOn/local recall, not a general finishing sweep. All earlier controls,
failed attempts and final-test exclusions remain intact.

At October 17 01:24 UTC, both long-training heads have passed **100K updates**.
Their 15/250/2,000 recall is **5.036%/37.732%/66.540% in 2D** and
**8.552%/44.452%/67.736% in 3D**. Fitting remains about 58 updates/s. One
million updates means 16.384 billion pair draws per head, including 1.638 billion
positive draws over the same 30M directed training edges: 54.6 draws per edge
in expectation. The full requested continuation is still running.

The p100 2D fit completes with 16.545%/42.439%/59.072% recall at 2,250 total
iterations. At 750 iterations it is 15.622%/42.956%/59.292%; longer t-SNE fitting
does not improve every budget. The p30 3D trajectory likewise declines from
17.633%/43.083%/59.968% at 750 to 17.358%/42.451%/59.617% at 2,250. The p100 3D
fit is running. No peak is treated as independent confirmation.

One multiscale follow-up is registered in `multiscale-tsne-contract.json`:
an equal mean of the already-tested p30(k90) and p100(k300) normalized joint
affinities, with all fitting/placement settings held fixed. Its two seed0 CPU
fits wait behind p100. This follows the averaged-affinity construction in the
[openTSNE API](https://opentsne.readthedocs.io/en/stable/api/affinity.html),
while retaining each control's original neighbor truncation. Both backends
pass exact pickle-resume checks using the worker's matched 50-step chunks.
A different 50 versus 25+25 chunk-count check differs by 2.33e-21 in 2D and is
preserved as a failed bitwise diagnostic; no general chunk-invariance claim
is made. Its 5 GiB additional storage plan raises the campaign plan to 30 GiB;
the 150 GiB free-space floor is unchanged. About 481 GiB is free.

The `density-2m-v1/` evaluation is implemented and queued after both 1M runs
and the annealing GPU queue. Its fixed 19 endpoints use the same queries and
250K reference prefix, plus 1.75M qualified references beyond the 12M training
support. It recomputes exhaustive source top15 against all 2M references,
uses fractional ties at budgets 15/250/2,000/16,000, and requires every original
250K per-query score to reproduce exactly. Independent full-distance witnesses
check the expanded maps. Synthetic coincident-point and simultaneous source/map
tie oracles pass; actual density truth/search/projection gates remain pending.
This is development reference-density stress, not a new test or full125M recall.

`overview.json` and `tradeoff-250.png`/`.svg`, `tradeoff-2000.png`/`.svg` now
refresh once per minute alongside the live dose plots. They retain complete
seed0 trajectories and show the tight/wider tradeoff on the original instrument.

At 01:37 UTC, the 2D trajectory has reached150K with 5.379%/39.065%/67.012%
recall; the 3D150K segment is live. The p1003D750 mode control scores
17.663%/44.228%/61.201%. Its1250 snapshot is slightly lower at all three budgets.

`partial-tsne-contract.json` registers one additional placement control after
the multiscale CPU queue: start from each p100750 mode map and optimize new
points against fixed anchors, with no interactions among new points. It uses
perplexity5 on the existing30 source neighbors, learning rate0.1, exaggeration1.5,
and scores50/250 steps. This is the fixed-reference method in the
[openTSNE API](https://opentsne.readthedocs.io/en/stable/api/index.html), not a
learned encoder. The corresponding older research notes have been corrected.
Standard2D FFT domain restriction is recorded explicitly;3D uses Barnes-Hut.

Both real256-reference pilots preserve anchors, reproduce coordinates under
split/reversed batches, and pass exact coordinate/momentum/gain checkpoint
roundtrips. The original pilot failed because `PartialTSNEEmbedding` does not
pickle its custom attributes. That worker/failure is preserved in
`partial-attempt-v1/`; `partial-code-v2/` explicitly saves coordinates,
affinities, optimizer parameters and the reference-grid state. The new control
has not produced full-panel quality results yet. Its3GiB allocation brings the
campaign storage plan to33GiB, with the150GiB free-space floor unchanged.

The `cohort-initial-v1/` diagnostic fixes the750-iteration t-SNE checkpoints
and100K native controls, reproduces saved cohort macros, and compares p100 with
p30 using a six-contrast paired-query family. In2D, p100 changes B15 by
−0.725pp (family95 interval −1.047 to −0.406), B250 by +0.783pp, and B2000 by
+1.804pp (+1.233 to +2.411). In3D, B15 changes +0.029pp (−0.237 to +0.300),
B250 +1.146pp and B2000 +1.233pp (+0.726 to +1.741). These intervals are
conditional on the fixed seed and anchors; they do not establish seed robustness.

Relative to the supplied2D atlas, p100750 has positive B15 point differences
in19/25 fields in2D and21/25 in3D among cohorts with at least20 queries. Those
cohorts cover4,985 queries. Group signs are descriptive, not significance tests.
The2D decade macro B15 gain is essentially zero, despite a positive overall
query-weighted gain; the3D decade macro gains2.355pp. Energy is a conspicuous
small-cohort regression (29queries), and Earth/Planetary Sciences also loses
tight recall. This motivates retaining cohort diagnostics rather than selecting
from a pooled metric alone. Field-difference PNG/SVG figures accompany the JSON.

At01:55 UTC, multiscale2D has completed2,250iterations with
16.915%/41.565%/57.956% recall. Relative to p30 at the same iteration, its tight
point estimate is almost identical and B2000 improves0.693pp; the wider gap to
the neural models remains. Multiscale3D is running. Both neural heads have
reached150K;3D now scores8.937%/44.981%/67.728%.

`tsne-replication-contract.json` queues eight additional CPU fits after the
placement-refinement queue: PCAseeds1/2 for p30/p100 in2D/3D, all stopped at750
iterations. Existing seed0 snapshots complete the three-seed comparison. All
anchors, graph and placement rules remain fixed. The analysis reports seed
ranges separately from a six-contrast query-bootstrap family conditional on
those fitted seeds; it does not claim support-sampling uncertainty. Compact
affinity checkpoint storage passes exact coordinate/momentum/gain/probability
and pickle checks for both backends/scales. Its10GiB storage allocation raises
the campaign plan to43GiB, with the150GiB free-space floor unchanged.

At October17 02:21 UTC, both neural heads have reached200K successful updates.
Their B15/B250/B2000 scores are5.496%/39.767%/67.075% in2D and
9.477%/45.725%/67.740% in3D. The next2D segment targets300K; both trajectories
continue toward1M. Recent50K segments take867.5/870.2seconds, supporting the
earlier estimate of roughly4.7hours of fitting per head from30K to1M.

The multiscale3D fit completes2,250iterations in1,604.2seconds with
17.387%/42.685%/59.980% recall. It improves B2000 over matched p30 by0.363pp,
but remains0.903pp below matched p100. Fixed-anchor refinement has started:
its2D250-step result is15.025%/43.395%/59.548%, versus the p100750 mode
initialization's15.622%/42.956%/59.292%. This is a small wider gain with a
tight-recall loss;3D and the registered paired comparison remain pending.

`large-tsne-2m-v1/` is implemented and queued as a support-size control. It uses
exactly the same2M training rows as the native heads, including the earlier
291,556-anchor prefix, with p100, seed0, both dimensions and750/1250/2250
snapshots. Canonical source IDs and evaluation exclusions pass. A new300-neighbor
source graph and mode-placement lookup must pass their full-scale accuracy
gates before fitting. Both the250K and2M reference panels use the same existing
development queries; the larger panel remains a density stress, not a new test.

GPU preparation waits for the1M, annealing and density GPU work. CPU fitting
waits for the seed-replication fit queue, then shares one nonrenewable6-hour
elapsed window across both dimensions. Missing milestones will remain marked
incomplete. Compact-affinity, checkpoint and5-versus25-step monitoring checks
reproduce coordinates, momentum and gains exactly in both synthetic backends.
Actual2M-scale memory, accuracy and fitting checks are still pending. The fits
use a separate namespace so the earlier scorer cannot apply its smaller lookup.

The initial45GiB estimate for this follow-up was superseded before execution by
`resource-admission-v2.json`:65GiB covers both sparse checkpoints, an atomic
replacement, graph, lookup and output arrays. The campaign storage plan is now
108GiB, with477.6GiB free at admission and the150GiB floor unchanged. No previous
artifact was deleted, and the final queries remain sealed.

The fixed-anchor comparison completes at02:24 UTC. All four50/250-step arms
lose tight recall versus their own mode initialization, with negative upper
bounds in the registered12-contrast paired-query family. At250 steps,2D loses
0.596pp B15 (family95 interval−0.908 to−0.286) and gains0.256pp B2000;3D loses
0.399pp B15 (−0.695 to−0.114), while its0.043pp B2000 gain remains unresolved.
All arms fail the1pp-tight-gain screen and still lose broader/cohort recovery
against the fixed native2M100K control. Both dimensions reach249,999 unique
reference positions, retaining only the known duplicate vector; eliminating
placement coincidences did not improve tight recall. CPU costs are10.84s/155.21s
for2D/3D through250steps, including scoring. The result, all contrasts and
PNG/SVG curves are in `partial-tsne/`. Seed replication is now running.

At02:44 UTC, all four seed1 t-SNE controls have completed750 iterations.
Their mode-placement B15/B250/B2000 values are16.437%/42.306%/57.965% for
p30/2D,15.584%/42.511%/58.819% for p100/2D,17.603%/42.996%/59.768% for
p30/3D, and17.654%/44.150%/61.329% for p100/3D. The second seed reproduces
the direction of the perplexity tradeoff; the full three-seed analysis remains
pending while seed2 starts. The native2D trajectory has passed286K updates.

One bounded objective transfer is now queued in `normalization-v1/`, after the
existing large-anchor GPU preparation. It branches each200K native checkpoint
into plain BCE, fixed-logit and learned-logit objectives, each with100K further
updates and250K/300K snapshots. All new arms share uniform nonself noise and
omit fog weighting/tanh capping. The fixed/learned pair differs only in whether
a global scalar is trained; its learning rate is0.001 without weight decay or
clipping. The network retains its parent optimizer state and3e-4 rate. Existing
300K ordinary continuations supply a practical comparison with the prior recipe.

This follows the contrastive-normalization connection in the
[primary study](https://arxiv.org/html/2206.01816v2), with explicit counterevidence:
Card024 gained recall on DINO but failed continuity, and grouped InfoNCE later
lost recall. The new experiment is a DenseOn2M transfer, not a reproduction of
vanilla t-SNE or NCVis. Only the learned-scalar candidate can pass its screen:
at300K it must gain at least1pp B15 with a positive family95 interval versus
all three controls, retain B250/B2000 within0.5pp and all8-budget cohort macros
within1pp, and lose no more than0.5pp continuity. The24-contrast paired-query
family remains conditional on the fixed trajectories and development queries.

CPU scalar/endpoint-gradient checks, fixed-versus-learned initial equality,
nonself sampler/RNG checks and continuity tie oracles pass. The continuity
calculation uses N disjoint reference candidates and the denominator
k*(2*N-3*k+1)/2; it averages the complete rank penalty across coordinate ties.
Real200K maps pass independent all-reference witnesses, scoring0.944717/0.955396
in2D/3D in0.61/1.92seconds. These are metric qualification controls, not outcomes
of the new objective. Fresh-process64+64-versus128 GPU restarts for all six arms,
scalar activity checks, and a measured full-dose time forecast gate training.

The six fits share one nonrenewable4-hour GPU-program window, including canaries,
setup and failures. CPU scoring is independent. An8GiB allocation raises the
campaign storage plan to116GiB;472.9GiB is free and the150GiB reserve remains.
No candidate has been trained or promoted from this new study, and final queries
remain sealed.

The complementary `validation/neighbor-distance-4m/` diagnostic reports pooled
source cosine-distance sums for the 15 closest map points divided by sums for
the true source top15: provider 1.257, 4M 2D 1.414, 4M 3D 1.342, random 1.791.
Thus the exact-ID gap also appears in source distances. These are geometric
diagnostics, not human relevance judgments or full125M results.

Provider implementation inspected at
[`ScholarsReadingList-v2` ac1df157](https://github.com/MaximeRivest/ScholarsReadingList-v2/tree/ac1df157e41381aceee7ac5fc25059bd215f807f/citewalk/science)
and [`srl-search` fbeec156](https://github.com/MaximeRivest/srl-search/blob/fbeec156d6fac6fa7b0c7bc5bea70727d6573d55/srl_search/atlas.py).
Pinned copies and hashes are retained under `research/provider-source/`.

`project_validation.py` uses full float32 network inference on the same
normalized-fp16 input values used during fitting. Casting an autocast output to
float32 had preserved coordinate quantization: the original 2D preview had only
244,585 unique reference positions. Float32 inference yields 249,999, matching
the one genuine duplicate vector. Original previews and weights are preserved.

`run_sampling_study.py` performs matched 500K pilots and a 2M confirmation, then
freezes a common nested sampler for both dimensions using the prospective rule
in `sampling-study-contract.json`. `run_scaleup.py` waits for that decision and
continues 4M/12M 2D/3D fits, requiring each graph's accuracy gate. The 12M graph
uses separately qualified overlapping source partitions and bounded per-cluster
scratch instead of a full float32 corpus copy. CPU scoring can overlap the next
GPU job. The final output is `full-projection-inputs.json`; full125M streaming
projection and the Latent Craft dataset package are still subsequent stages.

The sampling study has now retained **uniform**: at2M, cluster reweighting loses
1.099/0.919percentage points in2D at250/2,000;3D changes−0.507/−0.056points with
family-adjusted intervals crossing zero. Graph fidelity is matched. The4M graph
passes at99.7396% mean recall@15 over512 witnesses (p10 100%, minimum20%);
its paired training and validation are complete. The minimum is retained as a
tail diagnostic, not hidden by the aggregate. Current larger-run status is in
`scaleup-v2-progress.json`; `scaleup-progress.json` preserves the stopped attempt.

Run with the repository Python environment (NumPy, PyArrow, Requests):

```bash
.venv/bin/python experiments/openalex/prepare.py inventory
.venv/bin/python experiments/openalex/prepare.py baseline
.venv/bin/python experiments/openalex/prepare.py select
.venv/bin/python experiments/openalex/lookup.py build
.venv/bin/python experiments/openalex/lookup.py probe
.venv/bin/python experiments/openalex/render_atlas.py
.venv/bin/python experiments/openalex/cohort.py
.venv/bin/python experiments/openalex/lookup.py build --cohort
.venv/bin/python experiments/openalex/lookup.py probe --cohort
.venv/bin/python experiments/openalex/gather.py select
.venv/bin/python experiments/openalex/gather.py pilot --workers 2
.venv/bin/python experiments/openalex/gather.py run --workers 4
.venv/bin/python -m pytest -q experiments/openalex
```

As of October 14, the complete store contains 24.26M vectors. Its identity audit
found five pool vectors identical to evaluation inputs and 302 redundant pool
vectors. `qualify_selection.py` freezes a successor with 23,999,693 candidates,
preserves every evaluation ID, and refills the nested controls in priority order.
Only 3/10/77 rows change in the 2M/4M/12M controls. Original selections and the
failed audit remain intact. One duplicate vector remains within the evaluation
reference set; evaluation must handle source-boundary ties.

The initial 2M graph passes exhaustive comparison on 512 training witnesses:
99.84375% mean recall@15, with every node checked for invalid, duplicate or self
edges. It took 72.75 seconds including normalization and auditing; RMM tracked
13.312 GB peak allocated bytes. Graph quality is not map quality.

```bash
.venv/bin/python experiments/openalex/qualify_selection.py
/data/latent-basemap/cuml-env/bin/python experiments/openalex/build_graph.py --rows 2000000
.venv/bin/python experiments/openalex/train.py --dimension 2
.venv/bin/python experiments/openalex/train.py --dimension 3
.venv/bin/python experiments/openalex/cluster_sample.py
```

Existing graph outputs are immutable; do not rerun construction into a completed
directory. Training resumes only with the same graph, vectors, code and recipe.
Each head saves full model, optimizer, AMP scaler, sampler and CPU/CUDA RNG
states every 1,000 updates and on a graceful stop. The initial supervisor checks
fresh-process 64+64 updates against an independent uninterrupted 128 before
continuing 15K-update 2D/3D fits and then source-cluster discovery. Status lives
in `initial-training-supervisor.json` and each head's `progress.json` beneath
`training/uniform-2000000/`. Both GPU locks, a separate two-second memory/disk
watchdog, allocator limits and the 150 GiB disk reserve apply.

The default output is `/data/openalex-denseon/20261012T073823Z`, configurable
with `--root`. The importer keeps a 150 GiB free-space floor, uses at most four
concurrent readers by default, requests explicit Parquet column ranges, and
refuses whole-file HTTP fallbacks. `prepare.py` never downloads embedding columns or creates a Hugging Face/Datasets cache.
`gather.py` explicitly reads embedding blocks and retains only selected rows. An unchanged incomplete atlas resumes
from per-shard receipts after verifying the persisted output ranges. A completed
atlas rerun verifies all output hashes.

`inventory.json` is the pinned source contract; do not regenerate it during an
atlas build. `footers/` stores small source footers. Every footer's row range,
model revision, atlas identity and aggregate export count are checked. Actual
row IDs are checked again while importing. Source Parquet iteration order is
**not** source row order.

The completed atlas has these NumPy files:

| File | Array index / contents |
| --- | --- |
| `supplied-atlas/coordinates.f32.npy` | source row → original `(atlas_x, atlas_y)` |
| `supplied-atlas/work_ids.u64.npy` | source row → numeric part of OpenAlex W-ID |
| `supplied-atlas/flags.u8.npy` | bit 0 searchable, bit 1 retracted, bit 2 retraction unknown |
| `supplied-atlas/complete.json` | coverage, source binding, checksums, limitations |

Null retraction metadata is preserved as unknown; it is not silently rewritten
as a known negative. Searchable rows without a known retraction are eligible.
The selection files use source row IDs (uint32), not OpenAlex W-numbers.
`train_rows.u32.npy[:2_000_000]`, `[:4_000_000]`, and `[:12_000_000]` give exact
nested samples. The separate 250K references and 10K queries are excluded from
all three training samples. The provider atlas's own fitting overlap is unknown.

`lookup.py` creates a separate 2.28 GiB shared W-ID-to-row table. A 0.76 MiB
directory locates 48 KiB pages, so a browser need not load the full table.
The probe checks 10K random identity roundtrips and joins saved live search hits
to the supplied atlas. Serving still needs HTTP 206 ranges and a dataset-package
adapter. `render_atlas.py` exports full-count density plots and diagnostics;
these are not embedding-neighborhood quality scores.

Measured compressed column totals across all 502 source shards:

| Data | GiB |
| --- | ---: |
| All Parquet files | 276.65 |
| Embedding column alone | 264.22 |
| Supplied atlas, row/work IDs, searchable/retraction flags | 2.19 |
| Title column alone | 5.03 |
| Baseline output arrays, including work IDs and flags | 3.23 |
| Largest 12M float16 training matrix (768D) | 17.17 |
| 24M candidate pool + 260K evaluation vectors | 34.70 |
| Compact supplied atlas + source IDs/work IDs/flags | 2.45 |
| Compact W-ID-to-map-row lookup | 1.40 |
| All six 125.13M-work float32 coordinate arrays | 6.99 |

The title figure excludes page framing, offsets, IDs and other preview fields.
Shared title pages should serve all maps. Abstracts are absent from this release.
Inference can read a bounded source batch once and run all six saved heads;
there is no need for six embedding downloads or a persistent full-corpus ANN.

The source already embeds title + abstract. Displaying only the title does not
discard abstract information from the vectors used for mapping or clustering.

Sources: [pinned dataset card](https://huggingface.co/datasets/maximerivest/openalex-denseon-embeddings/blob/1f8903dca4664006d6c9ed633a4a017918ddf0c2/README.md),
[pinned export](https://huggingface.co/datasets/maximerivest/openalex-denseon-embeddings/blob/1f8903dca4664006d6c9ed633a4a017918ddf0c2/export.json).

`projection-cohort/` contains the supplied atlas restricted to exactly
`in_search_index=true`. Its dense **map rows differ from source rows**:
`source_rows.u32.npy` is the explicit ascending join. The cohort-specific
`work-lookup/` resolves W-IDs directly to map rows; use it for the new maps.
All 70,496 known-retracted searchable works remain flagged in the projection
population; training/evaluation continue to exclude them. Unknown retraction
status is preserved.

`candidate-pool/selection.json` defines one vector store: 250K reference rows,
10K query rows, then 24M candidate rows. The first 12M candidates exactly match
the earlier uniform control. The first 5K queries are validation; the remaining
5K are reserved for final comparison. Cluster discovery uses training candidates
only. An equal-budget capped cluster-density reweighting must beat the uniform
control on common source-space truth before it becomes the training strategy.
Both strategies use nested 2M/4M/12M IDs without duplicating vector stores.

`gather.py` reads row IDs alongside source vectors, verifies footer/selection
identity, preserves fp16 bits and text hashes, and saves title/cohort metadata
per shard. Each finished shard has output hashes; resumes verify existing
values before skipping a source file. `progress.json` reports completed shards,
transferred bytes, RAM high-water mark and free disk. A three-file pilot is a
transfer check, not a representative quality evaluation. Uniformly scattered
candidates touch almost every Parquet row group, so this pass transfers roughly
264 GiB of embeddings even though it retains only 34.70 GiB. The original
source blocks are discarded immediately; no full embedding cache is created.

The October source-balanced 500K experiment lost 0.965 overlap percentage points
against uniform, with graph-fidelity confounding. The later source-aware 500K
experiment's 3D difference was unresolved (+0.121 percentage points, conditional
95% interval −0.227 to +0.464), despite improved support distances. Earlier
MONET diversity work also withdrew a mislabeled cluster-coverage measure. These
are reasons to retain a matched uniform control and qualify graph recall;
they do not rule out a benefit from DenseOn cluster-aware sampling.

The optional local preparation supervisor waits for the recorded gather process
(start time as well as PID), then runs `audit_pool.py` and `cluster_sample.py`.
`preparation-supervisor.json` records its state. The identity audit checks exact
text and raw fp16-vector families across reference/query/pool roles; any overlap
stops the sequence for a new family-disjoint selection. This catches duplicate
encoder inputs that the publisher's full-text deduplication can leave behind.
The supervisor does not launch map fits or select a winning sampler.

`native.py` adapts the October graph-only residual-MLP baseline to 768D inputs.
Its synthetic checkpoint next-update replay passes, and CPU loss/gradient parity
with the historical loss implementation is exact in 2D and 3D. The first
algebraically equivalent reciprocal expression failed bitwise parity; the
corrected `pow` operation is qualified by the separate v2 canary. Synthetic
throughput is a preliminary cost estimate only. The 2M graph and first real
updates are now qualified; complete fit times and held-out quality are recorded
separately as runs finish. The prospective
starting dose is 15K successful updates per 2M support rows, with shared graphs
for paired 2D/3D fits and actual pair exposure recorded.
