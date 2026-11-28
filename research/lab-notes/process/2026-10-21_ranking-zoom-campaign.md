# Common-recipe correction, ranking and zoom campaign

**Machine:** GSV
**Window:** October 21, 2026 19:13 UTC through October 22, 2026 19:13 UTC.
**Assets:** `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/`.
**Code:** `gsv:/home/enjalot/code/latent-basemap/experiments/ranking_zoom_20261021/`.

The owner authorized execution of the four proposed research stages for the next
24 hours, then made correction of an inconsistent OpenAlex benchmark recipe
priority 1. The phase has a 20 GPU-job-hour cap including failed attempts, a
20 GiB new-output cap, one GPU, 24 CPU threads, an 88 GiB aggregate host limit,
and the existing free-space and GPU lease checks. No paid cloud is allocated.
Fits must end by 17:13 UTC on October 22, leaving two hours for evaluation and
closure. GPU execution and CPU evaluation are independent when resources permit.

## Priority 1: common recipe audit

The immutable October 21 benchmark contains 18 accepted neural fits. Four
OpenAlex fits use `openalex-native-oct2026-v1`; the other fourteen use the shared
ParametricUMAP champion. The seven other conditions have identical effective
constructor choices after accounting for output dimension, support-dependent
rank window, graph-derived training horizon, and memory allocation.

OpenAlex differs in more than dose: constant LR 0.0003 versus cosine LR starting
at 0.001, directed k15 versus symmetric fuzzy-edge positive sampling, uniform
negatives versus rank-window negatives with correction, model/sampler seeds,
and the inference precision path. Its 2M run received 15,000 updates; the common
edge-dose law on the same qualified graph gives **323,102**. The 512K correction
requires **83,153** updates instead of 3,932. This is a benchmark design error
for a common-recipe comparison, although the original receipts accurately
recorded the separate recipe. Historical outputs must remain identifiable.

Audit: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-recipe-audit-v1.json`.
The correction uses the unchanged qualified `parametric_fit.py`, source roles,
graphs, fuzzy edges, development queries and references. It starts from seed 42,
without native-model warm starts. Source, role and common-constructor checks
passed for 512K N2, 2M N2 and 2M N3. The existing 4M native result requires a
fuzzy-edge package before its replacement. Its historical comparison is excluded
from common-recipe conclusions meanwhile. No new test roles are opened.

The first corrected 512K attempt (`oa-524288-N2-common-v2`) stopped before
training because a randomized gather touched more than its 20 GiB host allowance.
Its 72 seconds count toward the campaign budget. Fresh revision v3 uses a 56 GiB
allowance for the 34.7 GiB corpus mmap plus transient gathers, within the unchanged
88 GiB aggregate ceiling. The trainer remains byte-identical. At 19:34 UTC the
replacement was training normally at roughly 63 updates/s. The 4M fuzzy package
completed in 21 seconds and implies 650,874 common-recipe updates.

Future template generation and neural recipe descriptions now use the shared
recipe for OpenAlex too. The 29 method/template tests pass. The bounded queue
reviews saved model state, successful update count, roles, graphs, coordinates
and source hashes before starting CPU scoring. It never opens sealed test roles. Existing source truth and UMAP
controls remain reusable; corrected neural coordinates need fresh exact scoring.

## Research sequence after the correction

1. Diagnose saved development rank distributions, fitted/unseen gaps, collapse,
   false-neighbor severity and supported cohort tails across all eight conditions.
2. Qualify one source-verified relative-ranking intervention numerically at 512K.
3. Compare a frozen candidate and matched-work control at 2M on OpenAlex, Jina
   FineWeb and DINO PCA; extend only when the measured development benefit and
   retention requirements justify it.
4. If useful detail/overview tradeoffs remain, test a shared two-level network
   against static residual and capacity/work controls. Preserve original source
   information and measure all levels at fixed eligibility, including transitions.

All research selection uses development data. Existing exposed benchmark test
results do not become fresh confirmation. A 512K result remains numerical
qualification, and a subset result is not an eight-condition generalization claim.

## Saved development diagnosis and frozen first intervention

The public diagnosis verified hashes and arithmetic for 288 saved panels across
512K and 2M. Some export entries omitted nested score-array digests; their bound
arithmetic reviews retained those witnesses, which were followed and verified.
No new test score arrays were opened. Output:
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/saved-public-diagnosis-v1.json`.

On the fixed 1M held-out reference panel at 2M, FineWeb's N2 has B15/B250/B2000
recall 4.45/39.58/70.05%; U2-n60 has 12.93/49.68/62.96%. DINO PCA's N2 is
9.98/61.48/85.30%, while U2-n60 is 9.50/39.58/50.69%. Fitted-minus-unseen
B250 gaps are 2.65 pp for FineWeb and 3.37 pp for DINO PCA. These baseline
patterns support a ranking intervention with a broader-recovery guard and a
strong-baseline condition. Historical OpenAlex N2 has 43.47% of true-neighbor
mass in exact map-distance ties; the other conditions have at most 0.38%.
The cause and corrected outcome remain unresolved until the common fit is scored.

The first experiment was frozen before candidate results in
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/flat-ranking-registration-v1.json`.
It compares matched additional training from the same common parent, with
8,192 updates at 512K and 32,768 at 2M, LR 0.0001 cosine and identical fresh
optimizer state. Both arms execute 1,024 extra triplets per update; only the
relative-ranking loss weight differs (0 versus 0.2). The pool is mined from
training rows only and shared across arms. A competitor must be among the
parent map's nearest 64 and exceed 1.25 times the source k15 radius plus 0.0001
in cosine distance. Independent FP64 witnesses validate the source separation.

Frozen exploratory gates on the fixed 1M panel are B250 gain >=2 pp, B15 gain
>=0.5 pp, B250 paired-family-bootstrap lower bound >0, B2000 loss <=1 pp,
supported-cohort B250 loss <=3 pp, zero-B250-query fraction increase <=0.02,
and inference latency <=1.25 times the matched control. All conditions retain
the same recipe; failures remain reported. This is additional-training research,
not a replacement common-baseline recipe. Existing exposed tests are not fresh
confirmation.

The 2M training pools for FineWeb and DINO PCA were built and source-verified
in about 36–37 seconds each on CPU while the baseline GPU fit continued.
512K materialized inputs had been cleaned up; they were reconstructed in the
new campaign from verified nested 2M prefixes and matched the original exact
file hashes, preserving the historical tree.

## 19:46 UTC checkpoint

The corrected 512K OpenAlex fit completed 83,153 successful updates in
1,332.71 seconds (22.21 minutes); scheduler wall time was 1,379.58 seconds
(22.99 minutes). Maximum fitter RSS was 23.54 GB. Saved-model reload replay
passed and all four public coordinate roles are finite. Independent review
and exact CPU scoring follow; the 2M common baseline takes the next GPU slot.

A remaining OpenAlex early-return in the deferred artifact binder was also
removed. Legacy native templates now fail explicitly and must be restaged in
a fresh tree. Direct-source memory estimates account for corpus mmap residency;
watchdogs now allow full edge-dose 4M fits. Four additional binder tests pass
(41 distinct targeted tests across the recipe, template, binder, scorer-spec
and ranking-objective checks). The experimental frozen-core extension also
reloaded the same model and gave bitwise identical CPU inference on 16 rows.
The reviewable source change is
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-recipe-code-change.patch`.

Future GPU order is corrected 2M 2D, then the frozen three-condition 512K
qualification pairs and 2M matched pairs, then the deferred OpenAlex 2M 3D
and 4M 2D replacements. Paired family/cohort reports start automatically after
independent scorer reviews. The two-level branch remains conditional on those
results. The numerical fits, CPU scores and comparison queues are separate
bounded services; the live phase paths are `correction-progress.json`,
`research-progress.json` and `comparison-progress.json` under the campaign root.

## Corrected 512K public scores

The corrected fit passed all six public-panel arithmetic reviews and eight
exhaustive FP64 rank/top15 witnesses per panel (720 true-neighbor intervals
in total). On the fixed 1M unseen-reference development panel, B15/B250/B2000
changed from 0.558/7.882/35.421% to 1.829/21.016/54.878%. Paired 95% intervals
for the differences are +1.136 to +1.413 pp, +12.516 to +13.719 pp, and
+18.600 to +20.292 pp, using the original 4,096 query families. True-neighbor
mass in exact map-distance ties fell from 29.679% to zero. This is a combined
recipe/inference correction, not an isolated causal test of dose or precision.
512K remains qualification scope.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-524288-N2-common-v3-historical-comparison.json`.
The seven other conditions were also checked across all fourteen 512K/2M
fits: trainer, complete PUMAP source tree, UMAP vendor tree and seed are
identical. Audit: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-implementation-audit-v1.json`.

The live benchmark article now labels the historical registration and its
OpenAlex timing/dimension/density claims explicitly, and includes the corrected
512K qualification table and downloadable comparison. The source download is
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/public/benchmark-20261021-correction/openalex-512k-common-v3.json`.

## 20:10 UTC — Population diagnosis and corrected geometry

The saved population audit completed 72 public 2M development panels and
24 registered geometry/collapse results, with source and query-family bindings
verified. It distinguishes exact coordinate collisions between distinct stored
source-vector digests from identical source duplicates. Historical OpenAlex N2
has 441,973 affected training rows (22.10%), 130,983 heldout-reference rows
(13.10%), and 2,476,826 union-reference rows (41.28%). The seven common-recipe
conditions have at most 0.0112% affected rows on these panels. DINO PCA contains
one larger collision group; these digest-based counts alone do not establish
semantic separation or its cause.

Supported cohorts also show why pooled recall needs retention checks. At B250
on the fixed 1M reference panel, Jina multilingual ranges from 19.14% for French
(116 queries) to 35.20% for Indonesian (114); MiniLM mix gives 15.02% for
RedPajama, 20.84% for Pile and 22.56% for FineWeb. These are descriptive values,
not new significance claims. FineWeb and Wikipedia each have a single registered
source label, so their semantic cohort coverage remains limited.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/saved-population-diagnosis-v1.json`.

Corrected OpenAlex 512K now has the original registered geometry and collapse
diagnostics, independently replayed. All three reference panels have **zero**
source-distinct coordinate collisions. The coordinate review, diagnostic
producer and independent replay took 2.02, 32.28 and 34.30 wall seconds on CPU.
Closure: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/diagnostics/oa-524288-N2-common-v3/complete.json`.
The same closure and historical-replacement comparison are now automatic for
the pending corrected 2M, 3D and 4M fits.

Future research score reviews compare every scored coordinate and ordered ID
against the reviewed model, in addition to the independent arithmetic and
exhaustive rank witnesses. Validation passed all six real corrected panels and
rejected internally hash-consistent copies with swapped query IDs or an altered
reference coordinate. The 2M experiment stage also waits for all six 512K arm
score reviews. These changes preserve the frozen numerical training recipe.

One redundant historical metadata alias (`manager_fit_review_sha256`) persisted
in the first corrected 512K summaries. The authoritative `fit_review_receipt`
and `fit_review_sha256` bind the corrected model and passed the original full
coordinate review. The historical alias does not affect numerical inputs or
results; future score specifications update it too. Existing outputs remain
immutable.

The seven other common-recipe 2M neural fits consumed 10.38 training GPU-hours,
83.45–102.52 minutes per condition. Corrected OpenAlex is running near 63
updates/s, implying roughly another 1.43 hours for that baseline. An eight-
condition 3D neural pass is therefore plausibly on the order of 12 GPU-hours,
and a 4M 2D neural pass on the order of 24, assuming similar update throughput
and graph growth. These are planning extrapolations excluding preparation,
UMAP controls, projection and scoring. The frozen three-condition ranking study
uses about one tenth of a full 2M horizon per arm and will replace its estimates
with measured pair completion times.
The eight-condition 4M estimate is hypothetical: Wikipedia still lacks 364,962
rows in its registered family-disjoint 8M projection role, despite having a
4M training role. That data-allocation issue must be resolved before a complete
eight-condition 4M benchmark can be admitted.

## 20:22 UTC — Parent comparisons and two-level structural qualification

The paired ranking reports now also compare both continued models with their
exact frozen parent, using the same query families and all six public panels.
This prevents an improvement over a degraded extra-training control from being
mistaken for improvement over the benchmark baseline. The original thresholds,
conditions and training recipe remain unchanged. All 30 available parent panels
were hash-checked against the exact parent fit and their saved arithmetic;
corrected OpenAlex 2M is the sixth pending parent.
Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/parent-evidence-validation-v1.json`.

The common 2M baseline snapshot will close 144 public panels, 24 method cells
and eight conditions after corrected OpenAlex's scoring and registered geometry
pass. Its builder was qualified on the six completed 512K panels and rejects
512K as a substitute for the required 2M baseline. The comparative 2M research
stage now waits for that complete snapshot as well as all six 512K arm reviews.
The existing 2M correction fit continued undisturbed while the waiting controller
was reloaded with this requirement.

The corrected OpenAlex 512K training-only ranking pool is also ready: 65,521
triplets from 65,536 sampled anchors (99.977% retention), built and independently
source-checked in 7.45 seconds. This removes its preparation from the later GPU
queue's critical path. Evidence:
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/triplets/openalex-denseon-524288/receipt.json`.

A minimal discrete source-residual adapter passed CPU structural qualification:
the overview's parameters and running buffers remain frozen, level 0 stays
bitwise equal after training, and distinct source vectors sharing a coarse
address can separate at level 1. Unsupported intermediate levels are rejected.
For this two-endpoint construction, `f(x,0)=b(x)` and `f(x,1)=b(x)+r(x)`. The
fine endpoint is exactly the static residual control; five matched optimization
steps produced bitwise equal outputs, gradients and parameters. Any endpoint
gain would therefore support a useful detail view, not a conditioning advantage.
This is implementation readiness only, not a benchmark quality result or
completion of the conditional stage-4 experiment. That decision still awaits
the matched 2M evidence.

Code: `gsv:/home/enjalot/code/latent-basemap/experiments/ranking_zoom_20261021/two_level.py`.
Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/two-level-structural-qualification-v1.json`.

The pending corrected OpenAlex 3D and 4M cells will also receive direct paired
comparisons against corrected 2M 2D. The dimension comparison holds training
rows, graph and successful update budget fixed across all six panels. The
growth comparison uses the fixed 1M reference set for both development and
fitted query roles; changed training/union reference populations are excluded
from its paired interpretation. Existing metadata confirms identical query,
reference and source-truth identities for that fixed panel at all three cells.
Growth still changes both support size and the common graph-scaled update
budget, so it is not an isolated test of added support.

The reports retain fit and full GPU-job time, projection time including source
I/O, elapsed time from fit start through registered diagnostic review, and
recall gain per additional GPU-job hour. These analyses are prepared but have
no dimension/growth result until the corrected fits and independent reviews
finish. Implementation:
`gsv:/home/enjalot/code/latent-basemap/experiments/ranking_zoom_20261021/compare_common_baselines.py`.

### Training-coordinate precision diagnostics, registered before research fits

The ranking runner records the fraction of auxiliary triplets whose anchor,
positive and negative outputs are all numerically equal. Squared-distance
ranking gives zero coordinate gradients for such triplets. A fixed 4,096-triplet
training-only sample is also evaluated after fitting with FP32 inputs/forward,
FP16-rounded inputs with FP32 forward, and FP16 inputs/autocast forward. These
diagnostics distinguish input storage and forward arithmetic when interpreting
an unsuccessful intervention; they do not change training or decision gates.
The five ranking tests pass, including unchanged zero-weight control gradients
and RNG state and the coincident-output zero-gradient case.

Registrations: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/training-coordinate-diagnostic-registration-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/training-precision-probe-registration-v1.json`.

## 21:22 UTC — Corrected 2M fit and first independently reviewed public panel

The common-recipe 2M fit completed 323,102 successful updates in 5,164.80
seconds (86.08 minutes); full GPU-job wall time was 5,213.47 seconds
(86.89 minutes). It had 141 AMP skips and zero nonfinite loss/gradient skips.
Saved-model and role review passed. Peak fitter RSS was 36.59 GB; allocated
VRAM peaked at 10.97 GB. Public-role projection took 24.40 seconds in total,
including source reads and normalization.

The fixed 1M development panel completed first and received a separate early
review: full saved arithmetic, all coordinate/ID bindings to the reviewed fit,
and eight exhaustive FP64 rank/top15 witnesses. Historical native versus
corrected common B15/B250/B2000 recall is 1.0045/13.6007/47.7487% versus
2.8483/28.3105/61.0465%. Differences and paired 95% intervals are:

| Budget | Difference, pp | 95% interval, pp |
| --- | ---: | ---: |
| B15 | +1.8438 | +1.6634 to +2.0287 |
| B250 | +14.7098 | +14.0035 to +15.3887 |
| B2000 | +13.2978 | +12.5689 to +13.9920 |

True-neighbor mass in map-distance ties fell from 43.4701% to zero. This is
a combined recipe/inference correction, not an isolated dose or precision
experiment. The early result covers one panel only; all six public panels,
registered geometry and the complete common 2M snapshot remain required.
Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N2-common-v3-primary-review-v1/review.json`.

The corrected 2M training pool is ready too: 262,127 source-verified triplets
from 262,144 sampled anchors (99.9935%), prepared in 32.86 seconds with 4,096
independent FP64 witnesses. All six experiment pools are now ready.

Both FineWeb 512K arms completed and passed saved-model review. Control and
ranking training took 151.70 and 156.40 seconds; full runner times were 197.47
and 183.22 seconds. Their public scores and paired comparison are pending, so
no quality conclusion is drawn from the reduced auxiliary training loss.
Future score plans start larger reference panels first, using unchanged
numerical jobs and worker limits. The already running corrected-2M scoring
schedule remains intact.

## 21:32 UTC — First two matched 512K pairs reviewed

FineWeb and DINO PCA have complete fit and six-panel score reviews for both
matched arms. These are numerical qualification and timing results only. The
registered loss, conditions and thresholds remain fixed for the planned 2M
comparisons; neither pilot selects a different recipe.

| Condition | B15 difference, pp | B250 difference, pp (95% paired interval) | B2000 difference, pp | Pair GPU-job time | First fit through final score review |
| --- | ---: | ---: | ---: | ---: | ---: |
| FineWeb | −0.3955 | −3.9893 (−4.4483 to −3.5531) | −1.6650 | 6.43 min | 10.39 min |
| DINO PCA | −1.4518 | −4.9154 (−5.4493 to −4.3375) | +0.0179 | 6.54 min | 8.41 min |

Differences are ranking minus matched extra-training control on the same
fixed-1M development panel. FineWeb B250 is 27.7653% versus 31.7546%; its frozen
parent is 31.1882%. DINO PCA B250 is 51.4274% versus 56.3428%. Reduced auxiliary
training loss has not translated into improved retrieval in these pilot runs.
The all-three-coordinate-coincidence diagnostic is limited: it does not count
all cases of zero ranking gradients, including an anchor coincident with its
negative. The precision probes therefore do not rule out numerical mechanisms.
No cause is established from these observations.

Elapsed pair time includes queueing and overlapping CPU/GPU work; it excludes
the separately recorded 9.15- and 9.23-second training-only mining steps and
sunk baseline construction. CPU evaluation consumed 1,315.83 and 644.84 worker
seconds respectively. These timings are measured on GSV and are not estimates
for fitting a new baseline from scratch.

Evidence:
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/jina-fineweb-en-524288-ranking-comparison-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/monet-dino-pca768-524288-ranking-comparison-v1.json`.

Corrected OpenAlex 2M has now passed all six score reviews. Its registered
geometry and independent replay are the remaining steps before the common
eight-condition development snapshot closes. OpenAlex's 512K ranking arm is
running; both 2M admission gates remain enforced.

## 21:34 UTC — Common eight-condition 2M development baseline closed

The corrected OpenAlex 2M geometry and independent replay passed. There are
zero source-distinct exact-coordinate collisions in the 2M training and fixed
1M held-out reference populations. The 6M union contains one two-row group
(2 / 6,000,000 affected rows), versus 2,476,826 affected rows under the native
model. A distinct source-vector digest is the registered collision criterion;
it does not by itself establish a semantic difference between those vectors.

The snapshot froze at 21:32:21 UTC with eight conditions, 24 method cells and
144 public panels. Native OpenAlex N2 is replaced, while the seven other neural
conditions and all UMAP controls retain their accepted identities. All public
score, supported-cohort and geometry evidence is bound in the snapshot. The
new campaign has opened no sealed-test arrays.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-2m-development-baseline-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/diagnostics/oa-2000000-N2-common-v3/complete.json`.
The local benchmark article now includes the corrected 2M values and exact
comparison/snapshot downloads. Its historical figures remain clearly labeled.
Content validation passes for all 19 articles.

## 21:43 UTC — All pilots qualify; comparative 2M fits started

OpenAlex's matched 512K pair passed saved-model and six-panel score reviews.
On the fixed-1M development panel, ranking minus control is −0.3890 pp at
B15, −3.6784 pp at B250 (95% interval −4.0561 to −3.2747), and −2.6725 pp at
B2000. The pair used 6.72 GPU-job minutes and took 10.78 elapsed minutes from
first fit to final score review, excluding its 7.45-second mining preparation.
All three pilots therefore show a decrease at B250. They remain qualification
results; the registered matched 2M protocol and decision gates are unchanged.

FineWeb's 2M control started at 21:37:40 UTC after the common baseline and all
six pilot score reviews passed. DINO PCA and OpenAlex follow it in the same
candidate/control sequence. This stage uses 32,768 additional updates per arm.

### Diagnosis after the OpenAlex replacement

These descriptive B250 means use the common 2M snapshot. The first two columns
use development queries and fixed 1M unseen references. The last two use the
same 2M training-reference set. Fitted and development queries are different
populations, so their difference is not a paired or causal estimate.

| Condition | Neural, fixed 1M | UMAP n60, fixed 1M | Neural fitted minus dev, pp | Neural minus UMAP n60 on fitted queries, pp |
| --- | ---: | ---: | ---: | ---: |
| FineWeb | 39.58% | 49.68% | +4.76 | −16.17 |
| Jina multilingual | 26.99% | 22.10% | +4.43 | −1.21 |
| MiniLM mix | 19.48% | 24.73% | +2.57 | −8.17 |
| MiniLM Wikipedia | 19.70% | 26.17% | +0.45 | −8.72 |
| CLIP | 36.87% | 42.06% | +1.99 | −10.75 |
| DINO full | 62.01% | 40.35% | +4.31 | +18.68 |
| DINO PCA | 61.48% | 39.58% | +4.62 | +18.83 |
| OpenAlex, corrected | 28.31% | 19.98% | +4.66 | +2.68 |

FineWeb, both MiniLM conditions and CLIP have a substantial fitted-row B250
deficit relative to n60 UMAP as well as a smaller fitted/development-query
difference. This motivates objective/representation investigation alongside
generalization; it is not evidence that added training support alone resolves
the deficit. DINO provides a strong neural control. Corrected OpenAlex no longer
has the historical B250 deficit on the fixed 1M panel, although its B15 remains
below n60 UMAP. The neural model has the highest B2000 mean on all eight fixed
1M development panels. These are point estimates, not significance or capacity
claims, and do not establish an irreducible dimensionality limit.

### Cost anchors and corrected density diagnostic

The eight actual common-recipe 2M neural fits sum to 11.82 training hours and
12.32 full GPU-job hours, with individual training times of 83.45–102.52
minutes. The earlier native OpenAlex timing is excluded. An all-condition 2M
neural 3D pass is therefore roughly a 12-hour GPU commitment pending the first
corrected measurement. Doubling the seven admissible conditions to 4M is
roughly a 22-hour neural GPU-job extrapolation before new graph/truth work and
UMAP controls; Wikipedia's registered 4M roles remain blocked. These are planning
estimates, not admitted jobs or guaranteed total turnaround times.

At 2M, default UMAP fitting plus public projection totals 7.47 worker-wall hours
across the eight conditions; n60 totals 20.05. CPU work can overlap GPU work
subject to the thread and memory grants. These sums exclude graph construction,
truth generation, scoring and failed attempts, and cannot be added directly to
GPU hours to infer elapsed campaign time. Source:
`gsv:/data2/latent-basemap-research/benchmark-20261019/reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv`,
with corrected OpenAlex's current fit/job receipts substituted for its native row.

The registered OpenAlex fixed-model density ladder is now being regenerated
from corrected coordinates and the unchanged accepted source truth. It scores
the 1M/2M/4M nested prefixes of unseen `proj_4m`, distinct from the fixed 1M
held-out reference population. It needs no additional GPU fitting. Actual-input
admission passed for all three prefixes, and an eight-query/full-1M replay of
the historical native coordinates reproduced all six recall budgets, every
truth rank interval and exact top15 IDs/distances bitwise. The first qualification
attempt omitted the sliced fixture's required query/reference identity hashes;
it failed before scoring and is preserved (6.08 CPU-job seconds). The corrected
fixture passed in 8.11 seconds. Numerical scoring routines are unchanged.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-density-qualification-v2.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-density-correction-registration-v1.json`.

Before any 2M candidate/control comparison existed, an interpretation addendum
made the plan's uncertainty requirement for retention explicit. The original
frozen thresholds and point-estimate checks remain unchanged. A retention claim
also requires the paired 95% interval lower bound to be at least −1 pp for
B2000 and at least −3 pp for every supported B250 cohort; the zero-B250-tail
increase must have upper bound at most 0.02. This was recorded after all 512K
qualification outcomes were known, and before comparative outcomes. Intervals
remain conditional on the fitted heads; no seed-replication or simultaneous-
interval claim is made. Frozen-parent effects also remain part of interpretation.
Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/retention-interpretation-registration-v1.json`.

## 21:49 UTC — Corrected fixed-model density curve passed

All three corrected density panels passed full saved-arithmetic review, exact
coordinate/ID and accepted source-truth binding, and eight exhaustive FP64
rank/top15 witnesses per panel. The model and queries are fixed. References are
nested unseen projection prefixes, each with its own source truth; these are
separate from the fixed 1M benchmark reference set.

| Unseen references | B15 | B250 | B2000 | 0.1% reference budget |
| --- | ---: | ---: | ---: | ---: |
| 1M | 2.7946% | 28.1185% | 60.9310% | 51.3590% at B1000 |
| 2M | 1.7269% | 20.2848% | 54.5166% | 54.5166% at B2000 |
| 4M | 1.0417% | 13.1755% | 45.9196% | 57.1029% at B4000 |

B250 query-level zero recovery increases from 19.36% to 38.62% over this
ladder. Family-bootstrap 95% intervals for B250 means are 27.32–28.94%,
19.61–20.94% and 12.65–13.72%, conditional on this model. Density sensitivity
therefore remains after removing the historical recipe/precision mismatch.
The rising proportional-budget curve describes a different retrieval budget;
camera magnification alone does not alter any ranks.

From first score start through the final reviewed report, elapsed time was
438.86 seconds (7.31 minutes), with 763.61 CPU worker-seconds and zero GPU
job-seconds. Qualification took a separate 14.19 job-seconds including the
failed fixture attempt. Existing model, projections and exact source truth are
sunk inputs. Source-distance excess and new source-neighbor search were not
part of this diagnostic.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N2-common-v3-density-curve-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N2-common-v3-density-cost-v1.json`.
The local article includes the new curve table and exact report download;
content validation passes. Historical native density figures remain labeled.

FineWeb's first comparative 2M control also completed 32,768 successful updates:
599.86 training seconds and 642.50 runner seconds. Candidate/control quality
comparisons are still pending; this timing is for one arm, not a reviewed pair.

## 22:17 UTC — FineWeb 2M ranking fails; surrogate improvement transfers without recall improvement

The first comparative pair completed all six public score reviews. FineWeb's
candidate and matched extra-training control each completed 32,768 successful
updates. The control stayed close to the frozen parent on the primary fixed-1M
development panel: B250 changed by +0.0700 pp (95% paired interval −0.1433 to
+0.2817). The ranking candidate loses against both the control and the parent.

| Budget | Ranking | Matched control | Candidate minus control, pp (95% interval) |
| --- | ---: | ---: | ---: |
| B15 | 3.2113% | 4.4971% | −1.2858 (−1.5153 to −1.0676) |
| B250 | 32.4495% | 39.6452% | −7.1956 (−7.7443 to −6.6340) |
| B2000 | 68.2568% | 70.2897% | −2.0329 (−2.3926 to −1.6634) |

B250 also falls on every other reference/query panel, by 4.75–9.56 pp,
including fitted queries. All five source-radius quintiles lose B250; the
smallest-radius quintile loses 11.62 pp. The zero-B250-query fraction increases
3.1006 pp (95% interval 1.9531–4.1748). Inference cost passes, at 0.9968 times
the control latency, but every other original scientific check fails. The
uncertainty-based retention requirements also fail. Independent decision review
reproduces the primary means, family-bootstrap intervals, parent effects and
cohort/tail checks; its passed status validates the calculations, not the model.

The pair cost 21.47 GPU-job minutes and 32.38 elapsed minutes from first fit
through final score review. CPU evaluation used 3,608.91 worker-seconds. Mining
took 36.11 seconds separately; the original 84.95-minute parent fit is a sunk
input. The candidate/control fit times were 598.34/599.86 seconds. DINO PCA and
OpenAlex continue under the same frozen registration; no recipe was changed in
response to pilot or FineWeb outcomes.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/jina-fineweb-en-2000000-ranking-comparison-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/jina-fineweb-en-2000000-decision-review-v1.json`.

### Posthoc mechanism diagnostics

Three separate checks distinguish an optimization failure from a task mismatch.
These are development diagnostics, not new candidate selection gates or fresh
confirmation. The 512K checks retain their numerical-qualification status.

1. A six-second bounded GPU job inspected the first 4,096 frozen training
   triplets for all nine 512K parent/control/ranking models, without optimizer
   updates. Model parameters and buffers are unchanged. AMP anchor-negative
   coincidences exist in the parent models (5.10–19.68%); FP32 forwards remove
   them. FP16-rounded inputs with FP32 forwards also have no coincidences, so
   input quantization alone does not explain this observation. Nevertheless,
   the trained ranking heads correctly order 78.20–90.65% of these triplets
   in FP32, versus 13.04–24.44% for controls. The diagnostic's unscaled mean
   loss gradients do not reproduce training's batch size, auxiliary weight
   and GradScaler, and are not estimates of actual training failure rates.
2. Exact rank checks on those same triplets show that most original negative
   examples are no longer close map competitors after ranking training. Their
   median ranks become 700 (OpenAlex), 359 (FineWeb) and 210 (DINO PCA), versus
   22, 29 and 15 in controls. Eight independent exhaustive FP64 witnesses per
   model validate these diagnostic target ranks. This describes fixed-pool
   staleness; it does not establish that refreshing the pool would help recall.
3. A separate CPU-only check selects source-verified competitors from the frozen
   parent's saved map top15 on wholly unseen development queries and the fixed
   1M unseen reference set. Selection uses no candidate coordinates. The
   relative-order loss improves on all three 512K conditions. On the completed
   **2M FineWeb** pair, the same check includes all 4,096 queries: loss falls
   from 0.9433 in the control to 0.5211 in the candidate, and the sampled true
   neighbor beats the selected false competitor for 42.63% versus 10.69% of
   queries. Yet full source-k15 B250 recall falls from 39.65% to 32.45%.

Improvement on the selected pairwise task therefore transfers to unseen roles,
but does not imply better global neighborhood recovery. Pure memorization of
training triplets is insufficient as the sole explanation. Surrogate alignment
and fixed-pool sampling remain hypotheses; neither a precision fix nor refreshed
negatives has been demonstrated to repair the result. The unseen diagnostic
uses top15 competitors and exact reference truth, whereas training mining uses
top64 competitors and the qualified training graph.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/training-precision-gradient-diagnostic-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/frozen-training-triplet-ranks-v1.json`,
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/jina-fineweb-en-2000000-dev-triplet-transfer-v1.json`.
The exact-rank diagnostic used 95.49 CPU-job seconds; the three 512K unseen
checks took about two CPU-job seconds each. The original training recipe,
benchmark scorer and sealed test remain unchanged.

## 22:22 UTC — Current common baseline figure; DINO fits complete

The article now shows the complete common-recipe 2M development comparison for
all eight conditions and three methods, using the fixed 1M unseen reference
population. All 24 plotted cells are hash-bound to their reviewed summaries and
the frozen baseline snapshot. Neural and rate-60 UMAP each lead on four B250
means; neural has the highest B2000 mean on all eight. The plot presents point
means only and does not claim significance. Its SVG was visually inspected;
the source data and exact report bindings are available with the figure.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-2m-overview-v1/data.json`.
The local article is `http://gsv.local:5194/explorations-benchmark`.

DINO PCA's candidate completed all 32,768 updates in 588.16 training seconds;
its score reviews and comparison are pending. OpenAlex's matched 2M control
is now training. No intervention or decision threshold changed.

The 22:19 supervised-cost checkpoint records 2.725 terminal GPU-job hours,
5.997 CPU worker-hours and 5.52 GiB of new output, including five earlier
failed jobs. The then-live DINO candidate is excluded from those terminal
receipt totals. CPU time includes CPU work within GPU jobs, so these sums are
not additive elapsed time. Evidence:
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/campaign-cost-checkpoint-20261021T221906Z.json`.

## 22:27 UTC — DINO PCA 2M also fails benefit and retention

The DINO PCA pair passed independent model, all-six-panel score and primary
decision calculation reviews. On development queries against the fixed 1M
unseen references:

| Budget | Ranking | Matched control | Candidate minus control, pp (95% interval) |
| --- | ---: | ---: | ---: |
| B15 | 7.5331% | 10.2316% | −2.6985 (−3.0306 to −2.3617) |
| B250 | 54.0120% | 61.7106% | −7.6986 (−8.2976 to −7.1077) |
| B2000 | 83.8997% | 85.3857% | −1.4860 (−1.7872 to −1.2125) |

Candidate versus frozen parent B250 is −7.4723 pp (−8.0730 to −6.8815).
The matched control gains only +0.2262 pp (+0.0097 to +0.4590) over its parent.
B250 losses extend to all six reference/query panels (6.89–10.28 pp), every
source collection (5.22–8.33 pp) and every source-radius quintile. All 13
supported primary cohorts fail the uncertainty-based retention criterion.
The zero-B250-query fraction increases 1.5381 pp (95% interval 0.8057–2.2949):
its original point check passes, but its interval does not establish retention
within the two-point margin. Inference latency remains essentially unchanged
(candidate/control 0.9990). Scientific advancement is rejected.

The pair used 1,312.82 GPU-job seconds (21.88 minutes), 1,711.39 CPU evaluation
worker-seconds, and 1,623.34 elapsed seconds (27.06 minutes) from first fit to
final score review. Earlier mining cost 36.96 seconds separately; the frozen
parent's 91.86-minute fit is a sunk input. The primary decision review finished
about 26 seconds after the final score review. This is the second comparative
negative result, now spanning text and image embeddings; it does not establish
that all ranking objectives would fail.

The posthoc unseen-triplet diagnostic selects 4,091 of 4,096 queries using only
the frozen parent. Candidate loss falls to 0.3833 from 0.8584 in the control,
and the true neighbor beats the selected false competitor for 52.77% versus
14.28% of the selected queries. Full-neighborhood recovery nevertheless falls,
matching FineWeb's task/metric mismatch. These conditional development checks
do not identify a causal repair and do not alter the frozen intervention.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/monet-dino-pca768-2000000-ranking-comparison-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/monet-dino-pca768-2000000-decision-review-v1.json`,
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/monet-dino-pca768-2000000-dev-triplet-transfer-v1.json`.
OpenAlex's control remains live; the final pair and common-recipe 3D/4M
corrections are still required before campaign closure.

## 22:56 UTC — All three 2M ranking comparisons reject the frozen intervention

OpenAlex's final pair completed six-panel scoring and independent decision
review. Its primary fixed-1M development result is:

| Budget | Ranking | Matched control | Candidate minus control, pp (95% interval) |
| --- | ---: | ---: | ---: |
| B15 | 1.9320% | 2.8532% | −0.9212 (−1.0921 to −0.7357) |
| B250 | 22.5293% | 28.3838% | −5.8545 (−6.3526 to −5.3515) |
| B2000 | 58.2096% | 60.9652% | −2.7555 (−3.1592 to −2.3844) |

The control remains close to its corrected parent: B250 +0.0732 pp (−0.1530
to +0.3011). Candidate versus parent is −5.7813 pp (−6.2810 to −5.3141).
B250 falls on all six panels by 3.15–7.80 pp, and B15/B2000 also fall on all
six. The primary zero-B250-query fraction increases 4.2480 pp (2.9053–5.5908).
None of the 80 supported primary cohorts establishes retention within the
registered three-point margin. Inference cost passes at 0.9996 times control;
all benefit and broader/cohort retention checks fail.

The OpenAlex pair used 21.71 GPU-job minutes and 33.80 elapsed minutes through
final score review, with 4,031.34 CPU evaluation worker-seconds. Earlier mining
took 32.86 seconds separately. Both arms completed 32,768 successful updates;
the control/candidate fit times were 588.35/593.51 seconds. Independent primary
review and the posthoc transfer check completed before the combined research
decision was written at 22:55:57 UTC.

The unseen-pair diagnostic selects 4,090 queries. Its relative-order loss falls
from 0.9202 in the control to 0.5440 in the candidate; the sampled true neighbor
beats the selected false competitor for 41.10% versus 12.89%. Thus all three
conditions improve this selected pairwise task on unseen roles while worsening
full neighborhood retrieval. The result concerns one frozen pair per selected
anchor, not all ranking losses or refresh schedules. Training pools cover about
13.1% of training anchors at 2M, in addition to the unchanged base objective.

### Registered decision and measured turnaround

Reject the frozen flat intervention on all three tested conditions. **Do not
trigger zoom quality training:** there is no demonstrated tight-budget detail
gain to reconcile with overview quality. This follows the original continuation
rule; it does not rule out a future zoom study using a better detail objective.
The source-conditioned two-level implementation passed CPU structural checks,
including exact frozen overview and static-residual equivalence, but those checks
are not a benchmark quality experiment or evidence that conditioning helps.

| Condition | 512K pair elapsed | 2M pair GPU-job time | 2M pair elapsed through score review |
| --- | ---: | ---: | ---: |
| FineWeb | 10.39 min | 21.47 min | 32.38 min |
| DINO PCA | 8.41 min | 21.88 min | 27.06 min |
| OpenAlex | 10.78 min | 21.71 min | 33.80 min |

Across all three conditions, the 2M phase took **77.65 elapsed minutes** and
**65.07 GPU-job minutes**, plus 105.93 seconds of earlier mining. The 512K phase
took 23.91 elapsed minutes and 19.69 GPU-job minutes, with 25.83 seconds of
earlier mining. These run timings exclude implementation, existing parent fits,
graph/truth construction and the preceding OpenAlex correction. Failures and
other diagnostics remain in the separate campaign ledger. The 512K results
support qualification and timing only; the three 2M conditions do not establish
an eight-condition result or seed robustness. No new sealed test was opened.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/flat-ranking-research-decision-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-denseon-2000000-ranking-comparison-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-denseon-2000000-decision-review-v1.json`,
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-denseon-2000000-dev-triplet-transfer-v1.json`.

### Corrected dimension/support measurements continue

All twelve matched research fits are complete. OpenAlex's common 2M 3D fit
started at 22:43:19 UTC. Its live binding matches corrected 2D in training IDs,
graph, core/runner/vendor code, seed 42 and 323,102-update budget; the sole
constructor difference is two output coordinates versus three. The 4M 2D
correction follows. Exact public query, reference and truth identities match
for all six dimension panels and the two fixed-reference growth panels.

An additional density comparison was frozen at 22:56:20, after all flat
comparisons and corrected 2D density results existed, before corrected 3D/4M
outcomes. It reuses the identical 1M/2M/4M unseen projection prefixes, existing
exact source truth and saved projections for corrected 2M2D, 2M3D and 4M2D.
The 4M model's first 4M projection IDs and physical selectors exactly match
the 2M model's projection population. All points in each declared reference
population remain eligible. This adds no fitting or source-neighbor search.

Qualification took 6.12 CPU-job seconds: eight queries against all 1M references
reproduced the corrected 2D scores/ranks/top15 bitwise, and independent exhaustive
FP64 witnesses checked all three dimensions using historical native 3D
coordinates solely as a numerical fixture. The adapter rejects native model
keys and unsupported prefixes. Each new panel must pass coordinate/truth/hash
binding, saved-arithmetic review and eight exhaustive witnesses before paired
density reporting. Family-bootstrap intervals are conditional and pointwise.
Growth changes support and optimization dose together; it does not isolate them.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/dimension-growth-density-registration-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/dimension-growth-density-qualification-v1.json`.
The bounded density queue waits for reviewed fits and shares the existing CPU,
memory and deadline limits. Campaign closure still requires the 3D/4M results,
their comparisons, these density reports and the final resource audit.

## 23:15 UTC — Expansion costs and current input readiness

A metadata-only inventory binds the eight accepted common-recipe 2M neural
fits to their fit/job/review receipts, current role manifests, fuzzy-edge
receipts and the exact graph/gather receipts used. OpenAlex's corrected
86.89 GPU-job minutes replace its historical native timing. The eight fits
sum to 11.82 training hours and 12.32 GPU-job hours.

| Neural expansion | Planning estimate, GPU-job hours | Remaining after the queued OpenAlex correction |
| --- | ---: | ---: |
| 2M 3D, all eight conditions | 12.32 | 10.87 for the other seven |
| 4M 2D, seven eligible conditions | 21.83 | 18.94 for the other six |

These are estimates, not measured expansion times or admissions: 3D assumes
roughly the existing 2D job cost, while 4M assumes roughly twice 2M. Actual
training dose follows fuzzy-edge count, not simply row count. The corrected
OpenAlex 3D/4M anchors remain pending. Preparation, exact truth, scoring,
review, UMAP controls and engineering are outside these estimates. A single
GPU serializes its jobs; CPU work can overlap, so CPU phase totals cannot be
added directly to predict elapsed campaign time.

The eight existing 2M default UMAP fits plus projections sum to 7.47 CPU phase
wall-hours; rate-60 sums to 20.05. These are measured sums of fit/projection
phase durations, not core-hours, full scheduler durations or 3D/4M forecasts.
For context, the historical campaign's distinct GPU support stages sum to
0.16 hours for training graphs, 3.65 hours for insertion source search and
4.06 hours for exact query truth. Those aggregates cover the old campaign,
including pilots and attempts; they are not per-cell expansion estimates.

### Reuse and storage

All eight 2M graph/gather inputs are present and bound to current manifests.
Changing only output dimension can reuse the source roles, training graph and
exact query truth, subject to normal identity admission. Layouts, projections
and scores still need to be computed. Fixed-1M truth can also be reused across
training sizes; the 4M training and 12M union populations need their own truth.
UMAP insertion into a larger training support also needs its source search.

OpenAlex's already completed 4M gather took 78.12 seconds, and its graph took
71.07 seconds. The six other eligible conditions have current-manifest plans
but no completed gather/graph receipts in the matching benchmark template
directories examined. This is a scoped inventory, not a machine-wide absence
claim. Wikipedia remains ineligible for a complete 4M cell because the
family-disjoint 8M projection role is 364,962 rows short; its embeddings and
exact 4M training selector already exist.

At their existing gather dtypes, retaining the six new 4M training-vector
files would require 45,056,000,768 bytes (**41.96 GiB**) before graphs,
models, coordinates or scores. CLIP and MiniLM-Mix gather to FP32; the other
four use FP16. At this snapshot only 35.00 GiB is available above the existing
100 GiB data-volume free-space floor. These gathers also exceed this phase's
20 GiB new-output cap by themselves. A later broad expansion therefore needs
a batching/cache-retention plan; this inventory launches no expansion and
deletes no existing artifacts.

The successful inventory job took 2.04 CPU-job seconds. Two earlier metadata
adapter attempts took 4.08 seconds combined and remain recorded as failures:
they assumed a standard spec/graph directory layout, whereas OpenAlex's
extension used separate job specs and DINO used a distinct accepted graph
directory. The final reader follows receipt hashes rather than those path
assumptions. No scientific result or fit was affected, and no score arrays,
source vectors or new sealed test were opened.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/benchmark-expansion-planning-v1.json`.

## 23:26 UTC — Common-recipe rank, density and support plots

The saved diagnosis already described ranks and source-radius associations,
but its original OpenAlex entries used the native recipe. A new descriptive
figure bundle now binds all 24 current common-recipe 2M cells on the fixed 1M
unseen-reference development panel. It plots full rank-recovery curves for
all three methods, neural curves by local source-radius quintile, and neural
B250 recovery by reference-radius and training-support-radius quintile.

The curves reconstruct expected recovery from exact saved map-rank intervals,
source-truth weights and fractional map-tie credit. They reproduce all
589,824 saved per-query scores (24 cells × 4,096 queries × six budgets) with
zero numerical difference. Same-dataset methods share identical query,
reference and truth identities. Every point remains eligible, and every curve
reaches full recovery at the full reference population. No new source search,
fitting or sealed-test access was needed. The bounded job took 2.04 elapsed
seconds and 1.92 CPU seconds, with zero GPU time.

| Neural condition | B250, smallest reference-radius quintile | B250, largest reference-radius quintile | Training k15 radius versus B250, Spearman rho |
| --- | ---: | ---: | ---: |
| FineWeb | 66.44% | 19.93% | −0.527 |
| Jina multilingual | 44.92% | 14.46% | −0.434 |
| MiniLM mix | 36.91% | 8.65% | −0.417 |
| MiniLM Wikipedia | 34.26% | 10.32% | −0.442 |
| CLIP | 49.00% | 23.80% | −0.344 |
| DINO full | 84.70% | 32.85% | −0.576 |
| DINO PCA | 84.54% | 29.53% | −0.590 |
| OpenAlex, corrected | 46.17% | 14.91% | −0.427 |

These are descriptive associations conditional on the fitted models, without
intervals or a causal interpretation. Radius is distance to the 15th source
neighbor: the training-support proxy is not nearest-neighbor distance. Local
source sparsity and increasing a fixed map's deployment-reference population
are different axes. Reference-radius and support-radius strata are closely
related; these plots do not separate their effects.

The data also retain map-distance-tie cohorts and mark groups below 30 queries
unsupported. Seven neural conditions have at most 15 affected queries;
FineWeb has 116. Map-distance ties are not the same as coordinate collisions
between distinct source vectors; the separate registered geometry reports
remain authoritative for the latter. Corrected OpenAlex has no true-neighbor
map-distance ties on this panel.

All three plots were visually inspected via PNG renders from the bound figure
code and saved data. The article includes the rank curves and links the density
and support companions; public copies match the source hashes and content
validation passes. This posthoc presentation does not alter the completed
ranking decision or its thresholds.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-2m-rank-diagnostics-v1/data.json`
and the figure files in the same directory.

## 23:30 UTC — Requirement checkpoint and retained regression evidence

The completion audit remains **incomplete**. It verifies the all-eight common
2M development snapshot, corrected 512K/2M 2D closure, saved diagnosis,
three 512K qualification pairs, three matched 2M pairs, their ordering after
baseline/qualification readiness, and the registered decision not to trigger
zoom quality training. The two remaining corrected fits, their public and
density comparisons, final resource reconciliation and final delivery are
explicitly pending. The running 3D trainer was checked through its live process
handle; no orphaned running job was found.

The earlier targeted regression result existed in console history. A bounded
CPU replay now retains machine-readable evidence: **42 tests passed** across
method/recipe consistency, matrix templates, artifact binding, score specs and
the ranking objective. The job took 28.51 elapsed seconds and 27.86 CPU seconds.
The tested source snapshot still matches the current trainer/core and changed
recipe/template/binder files. The benchmark guide now carries a dated common-
recipe correction and current development status above its historical plan.

At the checkpoint, 190 terminal jobs include seven recorded failed attempts.
Their costs total 3.2657 GPU-job hours and 7.9148 CPU core-hours, excluding the
live 3D job and interactive control/preview work. Recorded reservation peaks
are one GPU, 20 CPU threads and 88 GiB host memory. Across 15,504 resource
samples, host-available, data-volume free-space and VRAM limits remain within
their declared bounds. The only per-job memory overshoot is the original
20 GiB 512K attempt, which its watchdog stopped and the log already records.
Allocated campaign output is 6.26 GiB. These are checkpoint costs, not final
campaign totals or proof that pending work has completed.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/campaign-requirements-checkpoint-20261021T233006Z.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-recipe-final-regression-v1.xml`.

## October 22, 00:17 UTC — Corrected 2M 3D fit accepted; 4M 2D starts

The corrected 2M 3D fit completed at 00:10:12 UTC and passed independent fit
review. It performed all 323,102 positive-learning-rate updates. Its training
time was **86.072 minutes**, and the full GPU job took **86.879 minutes**.
The corrected 2D counterpart took 86.080 and 86.891 minutes respectively:
the third output coordinate has essentially no training-time premium here.
This measures one dataset and seed, not the cost of rendering or navigating
a 3D map, nor a guarantee for every condition.

Both fits bind the same 2M training identities, fuzzy graph, core implementation,
runner, vendor implementation, seed and optimization dose. The sole constructor
difference is `n_components: 2 → 3`. Saved-weight reload reproduces a development
projection bitwise. The runner reports 36,842,344,448 bytes maximum RSS and
10,969,458,688 bytes peak allocated VRAM. FP32 inference took 0.031 seconds for
4,096 development queries, 3.893 seconds for the fixed 1M reference set,
7.670 seconds for training rows and 12.367 seconds for 4M projected rows.

Six analysis/plotting modules changed while this fit ran; review finds no
changed execution dependency. Both source snapshots remain bound in the job
receipt. No new sealed test was opened. Public scoring and the registered
matched-density comparisons are running; fit acceptance alone does not establish
the 3D quality result.

The corrected 4M 2D job started immediately afterward, with its 650,874-update
edge-scaled horizon. Its actual trainer process is live and training normally.
The final figure worker waits for accepted dimension/growth comparisons and
their scoring receipts; it cannot publish placeholder or unreviewed results.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N3-common-v3-review.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/jobs/oa-2000000-N3-common-v3/receipt.json`.

## October 22, 00:20 UTC — 3D matched-density comparison passes review

All three registered density score reviews pass for the corrected 2M 3D
model, including coordinate/order identities, saved-array bindings, expected
tie-credit arithmetic and exhaustive FP64 rank witnesses using all three
coordinates. The paired report uses exactly the same development queries and
1M/2M/4M unseen projection prefixes as the corrected 2D density report.

| References | B15 change, pp | B250 change, pp | B2000 change, pp | B250 paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 1M | +1.986 | +5.024 | +0.407 | [4.443, 5.620] |
| 2M | +1.432 | +5.832 | +2.233 | [5.226, 6.427] |
| 4M | +1.037 | +5.752 | +3.874 | [5.243, 6.289] |

The 3D B250 levels are 33.143%, 26.117% and 18.927%, against 2D's 28.118%,
20.285% and 13.175%. The zero-B250-recovery query fraction falls from
19.360/27.563/38.623% to 16.699/22.729/30.664%. B2000 at 1M has interval
[-0.125, +0.939] pp and does not establish a gain; B2000 at 2M and 4M has
positive intervals. At 0.1% retrieval budgets, gains are +1.960/+2.233/+2.095
pp, with positive intervals at all three sizes.

All references remain eligible. These are conditional, pointwise, 2,000-draw
family-bootstrap development comparisons on one condition and seed, not a
claim about 3D across all datasets or its interface cost. Density still hurts
fixed-budget recovery in 3D. The standard fixed-1M benchmark population differs
from this 1M prefix; its six-panel score/geometry closure remains pending.

The seven bound CPU jobs took 505.033 elapsed seconds from first scoring to
the paired report and 888.803 CPU worker-seconds, with zero GPU time. Their
receipts and all six candidate/baseline review hashes were checked before
publishing byte-identical report/cost copies and a clearly scoped table in
the benchmark article. The 4M 2D trainer continues; no extra model was launched.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N3-common-v3-density-versus-2m2d-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N3-common-v3-density-model-cost-v1.json`.

## October 22, 00:26 UTC — Standard 3D closure and common-recipe comparison

The corrected 2M 3D model now has an accepted fit, six public score reviews,
registered geometry and independent geometry review. The common 3D-versus-2D
comparison job completed at 00:23:27 UTC. On the fixed 1M unseen-reference
development panel, B15/B250/B2000 is 4.757487/33.317057/61.692708%, against
2D's 2.848307/28.310547/61.046549%. Paired changes are +1.909180/+5.006510/
+0.646159 pp, with conditional 95% family intervals [1.676392, 2.148438],
[4.417318, 5.584310] and [0.118734, 1.191406]. The B2000 interval here differs
from the earlier 1M projection-prefix density result because the reference
populations differ.

All six public panels improve at all three budgets. B250 gains span 5.007
to 8.517 pp across the six panels. All 75 supported source cohorts on the
primary panel have positive B250 point differences; 57 have intervals above
zero and 18 include zero. These pointwise, conditional results do not establish
all-cohort or all-dataset generalization. No new sealed test was opened.

The training, fixed 1M and 6M union reference populations have zero exact
coordinate collisions between distinct source-vector digests. Fit through
registered development geometry review took 6,005.635 seconds (100.094 minutes),
excluding earlier data/graph/truth preparation. The accepted 2D counterpart
took 6,350.317 seconds (105.839 minutes); concurrent CPU scheduling differs,
so this is observed turnaround rather than an isolated dimension speed effect.
The new GPU job bought 3.458 primary B250 percentage points per GPU-job hour
relative to the existing 2D model; its full 86.879-minute fit cost is charged,
not the near-zero difference between the two fit durations.

Fit and score-review bindings were checked before copying the comparison to
the benchmark article. The final audit utility is prepared to reconcile all
16 accepted models, their public panels, every terminal job including the seven
known failed attempts, resource samples, unchanged tested source and final
dimension/growth figures. It has checked representative corrected/research
closures and this new 3D closure using metadata only; it will not issue a final
passed audit until the 4M work and synthesis are complete.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N3-common-v3-versus-oa-2000000-N2-common-v3.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/diagnostics/oa-2000000-N3-common-v3/complete.json`.

## October 22, 00:35 UTC — UMAP 3D saved phase costs and unfinished score staging

A metadata-only check found an additional completed phase outside the old cost
export's UMAP 3D row: OpenAlex's public frozen-reference insertion finished on
October 20. The source fit and public projection receipts are complete; the
fit review passes. No saved numeric score or source-vector arrays were read.

| Default UMAP | Fit phase, minutes | Public insertion phases, minutes | Sum, minutes |
| --- | ---: | ---: | ---: |
| 2M 2D | 20.417 | 23.210 | 43.627 |
| 2M 3D | 28.241 | 48.323 | 76.565 |

Both insert the same 5,004,096 public points (4M projection, fixed 1M references
and 4,096 development queries) with four query threads. Receipt comparisons
verify identical graph and role bindings, UMAP vendor implementation, source
neighbor IDs/similarities, insertion code, seeds and epochs. Fit parameters
differ only by method label and output dimension. The observed phase ratio is
about 1.755, but concurrency differs, so this is not an isolated timing effect.
These sums are phase wall time, not CPU core-time or full benchmark elapsed
time. Preparation, source search, reviews, scoring and queue gaps are excluded.

The later public score-staging job failed because it referenced the absent
`openalex-rowwise2m-N3-dev_queries-ref_train_2m-score-v2.job.json` template.
The accepted evidence snapshot contains zero UMAP 3D public panels. Its saved
phases establish cost evidence but not a completed UMAP 3D quality baseline.
Repairing and reviewing that staging is future benchmark-completion work;
the current corrected neural 3D comparison remains independently complete.
No additional fit or scoring was launched by this inventory.

The new bounded metadata audit took 2.038 elapsed seconds and 0.032 CPU seconds,
with zero GPU time. It records source/report hashes and the historical failure,
which belongs to the earlier campaign rather than this phase's seven failures.
A byte-identical public addendum and article note distinguish these CPU costs
from the neural-only expansion estimates.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-3d-umap-cost-addendum-v1.json`.

## October 22, 00:45 UTC — Queue the registered stability metric for corrected maps

The benchmark plan also requires Procrustes-aligned movement and map-distance
Spearman across training sizes. The existing published 2M-to-4M stability
result uses native OpenAlex, so it cannot describe the corrected models.
This diagnostic is now queued after the corrected 4M fit passes review.

The original growth adapter and report arithmetic remain byte-identical to
their qualified, pinned versions. The diagnostic retains both registered
4,096-row public panels (development and the first training-prefix IDs),
100,000 seeded distinct-index pairs, seed 20261019, the same alignment and
the same movement quantiles. No new threshold, fit, source search or sealed
query role is introduced. These sampled-panel stability statistics are
separate from source-neighbor recovery and are not a full-map stability proof.

The independent SciPy reviewer was copied with one receipt-schema adaptation:
training size and dimension may come from the common fit's `binding` fields
as well as the historical native receipt's top level. Its numerical checks are
unchanged. A bounded replay of the historical native fixture passes all twelve
movement quantile checks per panel, alignment scale and 100,000-pair Spearman.
The replay took 2.038 elapsed seconds and 0.546 CPU seconds, with zero GPU time.
The native fixture is qualification evidence only, not a corrected-model result.

A new immutable registration binds the original metric registration, the
unchanged adapter/report sources, the revised reviewer, the queue code, the
accepted common 2M fit and the already-running 4M spec. It froze before the
corrected 4M result. The queue will create a fresh input spec replacing only
the fit/review bindings, execute two bounded CPU jobs, and retain a separate
independent review and cost receipt.

The final audit's waiting service was replaced to require this stability
closure as well as the dimension/density figures. Only that idle metadata
waiter was stopped; the 4M trainer's PID and start identity remain unchanged.
The campaign is still incomplete. This finishes a registered benchmark
correction requirement and does not reopen the rejected ranking intervention
or trigger conditional zoom training.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-growth-stability-registration-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-growth-review-qualification-v1.json`.


## October 22, 03:09 UTC — Corrected 4M fit and registered stability accepted

The corrected 4M 2D fit completed all 650,874 successful positive-learning-rate
updates, making up 286 AMP skips, with zero nonfinite loss or gradient events.
Training took 10,406.147 seconds (173.436 minutes); the full GPU job took
10,486.093 seconds (174.768 minutes), from 00:10:14.943 to 03:05:01.036 UTC.
The fit review passed at 03:05:02.391. Its receipt SHA-256 is
`164acaa40b6d1f3ab295c757ff95acee0f85e169bdf1d572704f0f54b31dea04`.
The common implementation, seed, roles and edge-scaled dose law are preserved;
no execution dependency changed during the fit. Four added analysis modules
were outside the fit's execution dependencies.

Peak process RSS was 37,610,094,592 bytes, and peak allocated/reserved CUDA
memory was 14,876,609,024 / 17,882,415,104 bytes. Saved-model replay reproduced
32 development projections bitwise. Projection took 0.031 seconds for development
queries, 13.984 for training rows, 3.942 for the fixed 1M reference set and
24.011 for the 8M projection role. No sealed query role was projected.

The frozen corrected 2M-to-4M stability diagnostic and independent SciPy review
also passed. Movement is normalized by each 2M panel's 90th-percentile distance
to its centroid, after translation, rotation/reflection and uniform scaling.

| Shared panel | Aligned p50 | Aligned p95 | Aligned p99 | Distance Spearman |
| --- | ---: | ---: | ---: | ---: |
| 4,096 development queries | 12.535% | 68.695% | 93.305% | 0.844590 |
| First 4,096 fitted queries | 12.490% | 69.897% | 94.047% | 0.838354 |

Distance correlations use the registered 100,000 seeded distinct-index pairs
per panel. The reviewer reproduced both correlations, fitted scales and all
12 movement quantile checks per panel. The two jobs took 4.303 elapsed seconds,
1.117 CPU seconds and no GPU time. These are descriptive fixed-panel statistics,
not a full-map stability guarantee or source-neighbor recovery result.

The six standard public scores and matched-density comparisons are running on
CPU. Quality conclusions, geometry review, final figures and the campaign audit
remain pending. The article and benchmark guide now record the accepted fit
and stability results; six public JSON copies match the source files byte for
byte. This does not reopen the rejected ranking intervention or conditional zoom.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-4000000-N2-common-v3-review.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/jobs/oa-4000000-N2-common-v3/receipt.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-common-2m-to-4m-growth-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/openalex-common-2m-to-4m-growth-review-v1.json`
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-growth-stability-complete-v1.json`.


## October 22, 03:17 UTC — Corrected 4M matched-density comparison reviewed

The registered 4M 2D versus 2M 2D density comparison passed on the identical
nested unseen projection prefixes. All references remain eligible; each prefix
uses the same exact source truth across models. These populations differ from
the standard fixed 1M benchmark reference set.

| Unseen references | 2M 2D B250 | 4M 2D B250 | Difference, pp | Paired 95% interval, pp |
| --- | ---: | ---: | ---: | --- |
| 1M | 28.1185% | 30.4215% | +2.3031 | [1.7660, 2.8532] |
| 2M | 20.2848% | 22.2852% | +2.0003 | [1.4729, 2.5359] |
| 4M | 13.1755% | 15.1123% | +1.9368 | [1.5005, 2.3958] |

B15 gains are +0.4980/+0.3125/+0.1530 pp and B2000 gains are
+1.3053/+2.4089/+2.6286 pp, with positive paired intervals throughout.
At 0.1% of references, gains are +2.0231/+2.4089/+2.4495 pp.
Zero-B250 fractions fall from 19.36/27.56/38.62% to 17.85/24.90/35.50%.
Intervals are pointwise whole-family bootstraps, conditional on the fitted
models and these fixed reference populations, using the frozen registration.
The correction opens no new sealed test or source-distance-excess analysis.

The seven scoring/review/report jobs took 456.429 elapsed seconds (7.607 minutes),
810.882 CPU seconds (13.515 core-minutes) and zero GPU time, after the model,
projections and exact source truth were available. All six candidate/baseline
review hashes and seven job receipt bindings were verified before publishing
byte-identical copies of the comparison and cost reports.

For context, the reviewed 2M 3D B250 gains on the same populations were
+5.0244/+5.8317/+5.7520 pp after 86.879 GPU-job minutes, versus 174.768 minutes
for 4M 2D. Thus the observed tight-budget gains favor dimension over additional
training support/dose at this cost on OpenAlex. This is one condition and seed;
it is not an all-dataset claim or a direct head-to-head uncertainty estimate.
The standard fixed-1M comparison and 12M-union score reviews remain pending.

Evidence: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-4000000-N2-common-v3-density-versus-2m2d-v1.json`
(SHA-256 `6a1f7a1558c0eecb8939e0784613f8b20ad915407012ae56f33402ffc46ed80b`)
and `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-4000000-N2-common-v3-density-model-cost-v1.json`
(SHA-256 `8dfe2b15cb2493704f2af44f267f06fa19700e29c9936a1cd35d4e82480a9d63`).

## October 22, 03:45 UTC — Final 4M comparison, audit and delivery

All six corrected 4M public panels and the registered geometry review passed.
The fixed-1M development comparison is now complete:

| Budget | Common 2M 2D | Common 4M 2D | Difference, pp | Paired 95% interval, pp |
| --- | ---: | ---: | ---: | --- |
| B15 | 2.8483% | 3.4456% | +0.5973 | [0.3939, 0.8025] |
| B250 | 28.3105% | 30.2409% | +1.9303 | [1.4013, 2.4676] |
| B2000 | 61.0465% | 62.4870% | +1.4404 | [0.9033, 1.9727] |

Only the two fixed-1M panels have identical references across training sizes;
training and union populations change. On fitted queries against that same
reference set, B250 improves by 0.7780 pp [0.2832, 1.2712]. Of 75 supported
development source cohorts, 68 have positive B250 point differences; 23 intervals
exclude zero positively and none exclude it negatively. The seven negative point
differences remain reported. These are conditional, pointwise whole-family
intervals, not training-seed or simultaneous uncertainty.

Geometry review reproduced the 4,096-query diagnostics and source identities.
Distinct source-vector digests share exact coordinates in four training rows
(two pairs), zero fixed-1M reference rows and 40 union rows (20 pairs).
Fit start through registered diagnostic review took 12,019.100 seconds
(200.318 elapsed minutes), including the 174.768-minute GPU job.

The final cost and matched-density figures now include all three corrected
models. At B250, 2M 3D gains 5.0065 pp after 86.879 GPU-job minutes; 4M 2D
gains 1.9303 pp after 174.768 minutes. This is 3.4576 versus 0.6627 pp per
new full GPU-job hour when the existing 2M 2D model is a sunk cost. 3D also
has the higher B15 mean; 4M has the higher B2000 mean. OpenAlex and one seed
do not establish an all-condition winner or the usability of a 3D interface.
The 4M change combines training support with edge-scaled optimization dose.

The final audit initially stopped because the oldest corrected 512K score
review lacked the explicit coordinate-identity field required by the later
review schema. Its original arithmetic and map-rank witnesses were retained.
A separate six-panel supplement compared every scored coordinate and stable ID
bitwise with the reviewed fit and registered role order. It passed in 2.044
elapsed seconds and 0.266 CPU seconds, with no GPU or source-vector reads.
The original reviews were preserved. The first audit's error and source are
archived; the revised audit accepts the supplement only for that specific
legacy model and exact original review binding. The audit then passed at
03:34:11 UTC, without rerunning fits or changing scoring arithmetic.

The audit covers 16 models, 96 standard public panels, all four corrected
geometry closures, matched density, corrected stability, the frozen research
decision and the retained 42 passing regression tests. All 238 scheduler jobs
are terminal: 231 completed and seven failed attempts retained. Their costs
sum to 27,455.193 GPU-job seconds (7.6264 hours) and 52,125.665 CPU seconds
(14.4794 core-hours). These totals exclude interactive control, documentation,
preview and metadata-only auditing. CPU core-hours are not elapsed time.
Peak reservations were 20 threads, 88 GiB aggregate host memory and one GPU.
Sampled minima were 104.09 GiB host-available RAM and 134.16 GiB data2 free;
sampled peak VRAM was 17.30 GiB. The initial 512K attempt's memory-watchdog
failure remains explicitly recorded. Campaign output was about 7.10 GiB.
No active or orphan scheduler job or GPU process remained at the final check.

Stages 1–3 are complete. The candidate failed the registered benefit/retention
criteria on all three conditions; stage 4's quality-training condition was not
triggered. The two-level source-conditioned implementation passed structural
qualification only. No additional fit was admitted just to fill the remaining
24-hour window. No new sealed test was opened. Broader 3D/4M cells, historical
UMAP 3D score repair and any new intervention remain separate future work.

The benchmark article and both plan guides now reflect these outcomes. Both
final scientific figures were visually inspected; their PNG previews are
retained. Content validation passed for 19 Markdown files, 73 evidence records,
637 experiment/round IDs and 384 map routes. All 40 correction downloads match
their served HTTP bytes. Chromium verified the current result text and loaded
both final figures with no page errors. The final delivery manifest binds the
17 requirement outcomes, reviewed evidence, source/public mirrors, documentation,
publication checks and final resource state.

**Assets:** `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-4000000-N2-common-v3-versus-oa-2000000-N2-common-v3.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/diagnostics/oa-4000000-N2-common-v3/complete.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/dimension-growth-synthesis-v1/`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-524288-N2-common-v3-coordinate-identity-supplement-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/closeout-audit-attempt-v2-error.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/campaign-closeout-audit-v1.json`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/final-publication-preview-v1/`,
`gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/campaign-final-delivery-v1.json`.
**Article:** http://gsv.local:5194/explorations-benchmark.
