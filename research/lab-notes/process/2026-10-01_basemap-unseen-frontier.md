# Unseen-data and subset-training frontier — October 1–3, 2026

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/`

The owner authorized 48 hours of autonomous basemap research beginning October 1
at 01:49:58 UTC (September 30, 9:49:58 PM EDT), ending October 3 at 01:49:58 UTC
(October 2, 9:49:58 PM EDT). Peak-hour pauses are explicitly removed. GPU
experiments and CPU evaluation run independently. This is new authority; old
closed programs and their ledgers remain closed. Use the existing local RTX 5090;
no new cloud purchase is part of this execution plan.

## Evidence reviewed

- The Moonshine research summary and measurement article distinguish sparse-panel
  gains from fixed-budget retrieval at full corpus density. Earlier uniform and
  local-scale improvements did not establish better B250 at 103.8M references.
- The baselines/combination article establishes strong saved upstream UMAP and
  cuML transforms. On its exposed 250K-reference instrument, neural uniform finish
  led at B250 and neighborhood AUC; cuML led at B15 and B2000. Those values are
  not directly comparable with the subsequent dimension-study instrument.
- Coordinate warmup and strong teacher-distance supervision improved fitted
  results while hurting held-out retrieval. Weak supervision produced local
  improvements with wider-neighborhood tradeoffs; these deserve measurement on a
  frontier, not erasure through one conjunction of pass/fail gates.
- The completed 18-run dimension study favors a fourth output over three under
  its fixed recipe. Eight did not establish improvement over four. Its 2M and 12M
  full-map fraction scores use different reference populations and absolute search
  budgets; they cannot establish the subset-training gap by direct subtraction.

## Research questions and order

1. **Dose versus support.** Continue the three existing 2M 4D graph-only models
   from 60K to 120K updates with optimizer/scaler/sampler intact. Reuse the bound
   60K endpoints. Examine 240K/360K extensions only where the curve remains useful.
   Compare 2M- and 12M-trained models on identical unseen rows and reference sets.
   Existing graph differences across support sizes remain an explicit confound.
2. **Objectives for unseen neighborhoods.** Screen additions that preserve source
   relationships at more than one scale, with matched graph-only continuations.
   Prefer source-space relational targets over absolute coordinates from one
   fitted map. Include coefficients and ablations, measure actual extra compute,
   and retain negative outcomes. Do not claim a loss implementation is an upstream
   algorithm merely because it was inspired by one.
3. **Subset efficiency.** Test smaller support and/or compact heads when the first
   comparisons locate a useful regime. Charge graph preparation, training,
   projection, resident state and serialization separately. Training-step count
   is not a compute match. Reuse large read-only inputs and avoid duplicating them
   on nearly full volumes.
4. **Strong practical alternatives.** Restore the audited saved upstream UMAP and
   cuML endpoints, then obtain matched 4D fits where feasible. Compare unseen
   transform quality, small-batch latency, bulk throughput, startup, RAM/VRAM and
   model state size. Record actual transform batch policy and determinism. Distinguish
   full refits from subset fits plus transform and CPU upstream from GPU cuML/cuVS.
5. **Density and confirmation.** Advance development-frontier candidates to a
   common 12M reference, then the 103.8M corpus. Reserve fresh source-balanced
   queries before inspecting candidate outcomes; exclude both training supports
   and known SSCD duplicate clusters where provenance permits. Confirm selected
   candidates with additional seeds. A fresh query set is not a fresh training
   draw, semantic relevance test, or proof of unrestricted domain generalization.

## Evaluation and decisions

The quality vector includes encoder top-15 recovery at fixed B15/B250/B2000,
corpus-fraction recall reported separately, multiscale neighborhood overlap,
Trustworthiness/Continuity, encoder-distance distortion, local-radius correlation,
global distance-order correlation, and exact-collapse/effective-rank diagnostics.
Report source-balanced averages, every source, and sparse-radius deciles. Preserve
native dimensionality; any 4D-to-display projection needs its own evaluation.

Every size comparison must use the same reference identities, query identities,
encoder truth and budget. Old within-training-population scores are diagnostics.
The first CPU rescore reuses the dimension-study development queries; it is not
fresh confirmation. Its sparse log-k RNX integral is explicitly named and is not
numerically interchangeable with the historical all-k AUC.

Publish separate empirical frontiers for (a) quality versus total build cost,
(b) quality versus incoming projection latency/throughput and memory, and
(c) competing quality dimensions. A point-estimate frontier is provisional.
Use paired query/source bootstrap intervals within each matched population and
separate variation over model seeds. A practical target is a 0.5 percentage-point
fixed-budget gain or a material cost reduction at retained quality; do not turn
that preference into a claim of statistical significance. Candidates with losses
on other axes remain visible as tradeoffs. Final confirmation must be selected
without optimizing on the fresh query scores.

The initial allocation is approximately 8 hours to establish matched curves and
baselines, 24 hours to test targeted improvements, and 16 hours for replications,
full-density projections and confirmation. These are priorities, not filler-work
quotas. Adapt subsequent batches to observed evidence and keep the GPU lane fed
with independent useful work while CPU scoring proceeds.

## Operation

`basemap-frontier-gpu.service` owns both existing flock leases for each bounded
segment. `basemap-frontier-cpu.service` has CUDA disabled and scores completed
artifacts independently. Each training job binds its configuration and source
hashes; resumed state is checked; failures are retained and require diagnosis.
The GPU queue obeys the absolute 48-hour deadline and checks free disk before
segments. Preserve a 24 GiB reserve on data2. The owner can stop this campaign
with `gsv:/data2/latent-basemap-research/frontier-20261001/STOP`.

At launch, the first 2M continuation reached approximately 17.3 ms/update with
93% sampled GPU utilization. This is execution evidence, not a quality finding.
The CPU scorer's source labels required two fixes (string labels, then an object
array that cannot be mmap'ed). Failed receipts are preserved; provenance-derived
labels now match 1,000 independently read stored labels, and the CPU lane is
advancing. Rank metrics agree with independent sklearn calculations on tie-free
controls. Exact-tie handling still needs a dedicated check before collapsed
candidates or deployment claims.

Official baseline API references checked October 1:
[UMAP transform](https://umap-learn.readthedocs.io/en/latest/transform.html) and
[cuML UMAP](https://docs.rapids.ai/api/cuml/legacy/api/generated/cuml.manifold.umap/).
Installed, pinned execution sources determine each actual baseline contract.

## First development results — October 1, 02:15 UTC

The shared 12M-reference rescore closes the initial comparison gap. Across three
paired seeds, 12M-trained minus 2M-trained B250 is +3.60 percentage points in 4D
(three-seed t interval +2.49 to +4.71; conditional query bootstrap +3.04 to +4.18).
For 3D the difference is +2.81 points. These are practical pipeline comparisons;
training graph and dose also vary with support size.

Saved native upstream and cuML 3D endpoints have been restored and scored on the
identical 90K-reference/2,048-query development instrument. B250 is 76.24% for
upstream and 76.71% for cuML; the existing 2M 4D neural family is 78.65–78.99%.
cuML retains stronger local-radius correlation (0.6600) than these neural heads
(0.5911–0.6008). Native 3D versus 4D and historical recipe differences remain
explicit. The new measurements do not settle a cost frontier or fresh-query claim.

The first 2M 4D continuation from 60K to 120K updates improves 90K-panel B15 by
1.06 percentage points and B250 by 0.40 points, but radius correlation drops from
0.5911 to 0.5525. This is one seed on exposed queries. Its common-12M projection
is automatically queued; the other two paired seeds continue independently.

The confirmation set is frozen: 2,304 new queries, 256 for each of nine sources,
all outside the union of both training sets and their SSCD duplicate clusters.
Queries also use distinct SSCD clusters from each other. CPU exact truth
preparation is running. Selection excludes enumerated historical instruments,
without claiming a global audit of every prior query or semantic-family novelty.

Six prospective source-relational KL continuations are queued: weights
0.002/0.01/0.05 for two paired parents, each with 60K further updates. Each step
adds 512 anchors and one of their existing source neighbors, and preserves two
source-space similarity distributions (temperatures 0.05/0.15) against map-kernel
probabilities. The graph sampler stream stays paired. A dedicated 64-step GPU
pilot must verify numerical behavior and exact resume before each new objective
continues. CPU loss checks match an independent float64 NumPy/SciPy oracle.
This is a new regularizer, not a claimed implementation of an upstream method.

Live development report: `gsv:/data2/latent-basemap-research/frontier-20261001/REPORT.md`.
A one-minute local health service hands completed models to common-reference
projection/scoring, samples GPU use separately from stage occupancy, and writes
failures for review. It sends no agent messages. Confirmation scores remain
outside the adaptive development report.

## Scoring correction and first operational controls — October 1, 02:50 UTC

**Correction to the preliminary numbers above:** FAISS FP32 BLAS L2 produced
cancellation errors in dense maps. Across four fixed 12M-reference probes per
precision, some selected B2000 neighbors lay outside the exhaustive float64
cutoff. FP16 projected coordinates also create many exact distance ties:
505/2,048 B15 boundaries and 788/2,048 B250 boundaries for the original 2M seed-1
4D map. Arbitrary ID tie ordering is inappropriate for comparing small gains.

The released v2 scorer uses exact cKDTree searches in float64 and expected recall
under uniform ordering of exact squared-distance ties. Direct-distance ratios
integrate the same boundary ties. Tests match an exhaustive independent NumPy
oracle on random, integer-tied, constant and permuted controls, plus four fixed
12M probes per precision at B15/B250/B2000/B12000. RNX/rank metrics now use
float64 distances but retain stable index ordering of any rank ties; this is a
separate limitation, especially for collapsed maps. Scorer source hashes are
embedded in every new score. Earlier results are preserved under
`gsv:/data2/latent-basemap-research/frontier-20261001/scoring-v1-results/` and
excluded from the regenerated report. The numerical correction is not a model
improvement.

After correction, the original 2M seed-1 4D common-12M B250 is 25.259%; its
120K-update continuation is 25.696%, a +0.437-point development change. Panel
local-radius correlation drops from 0.5909 to 0.5523. Full-FP32 inference with
unchanged weights and identical inputs gives 25.475% common B250; FP16 trunk
with FP32 final head also gives 25.475%. Full-FP32 inference removes the measured
exact boundary ties but is slower. These one-seed findings are hypotheses for
replication, not a final frontier or confirmation result.

A stronger saved-model latency comparison keeps the 2M cuML training matrix
resident on the GPU. Its 64-row median is 28.49 ms, with bit-identical 90K and
2,048-query outputs to the host-backed model. It uses 12.288 GB just for raw
training vectors. The neural head's measured 64-row CPU-to-CPU latency is
0.184 ms and its lean saved weights occupy 56.697 MB. These numbers describe
specific residency, batching and precision contracts; artifact bytes are not
peak VRAM. The native 4D cuML graph+fit itself takes only 21.669 s, so a neural
inference advantage does not imply a construction-cost advantage.

The fixed shared-12M cuML projection is now running in resumable GPU segments.
It uses the identical half-dequantized reference inputs as neural projections,
raw reserved-query inputs, and a declared 65,536-point transform batch size.
Preparing a separate exact native 12M FP32 host input permits a host-batched
native cuML fit on this single GPU; success and quality remain unmeasured.
Host batching means the comparator cannot be dismissed by GPU-residency size.

Nested 500K/1M native-DINO source graphs passed CPU exact recall qualification
(1.000000 and 0.999870 recall@15 on 512 probes). Three-seed, matched per-row-dose
training controls are running. Six additional continuations to a common 60K
updates are prospectively registered, preserving parent optimizer and sampler,
to distinguish support effects from training-dose effects. The first 500K/15K
seed has panel radius correlation 0.6797 and common-12M B250 21.111%; this is an
expected tradeoff signal, not enough evidence to select a support size.

The fresh 2,304-query confirmation selection and both exact source-truth sets
are complete. No model has been scored on confirmation. Development reports now
expose source-balanced B250 and dense/sparse source-radius deciles. Cost receipts
include inherited parent training and explicitly leave unreconciled historical
graph costs unknown:
`gsv:/data2/latent-basemap-research/frontier-20261001/COSTS.md` and
`gsv:/data2/latent-basemap-research/frontier-20261001/cost-summary.json`.

## Full-density preparation — October 1, 02:57 UTC

The exact 12M native FP32 input is sealed (73.728 GB, 322.6 s preparation), and
`cuml12m-d4-md0-s42-clusters16` is now fitting on the single RTX 5090 with
16 host-side clusters and overlap two. Its saved state and fit receipt are
written before the host-backed transform probe, so a transform failure cannot
silently erase a successful fit. The generic 600-second execution segment is a
resource bound, not a claim that a longer-running method is infeasible.

A separate CPU service is now computing exhaustive native-DINO top-15 truth
across all 103,816,750 MONET rows for both development and frozen confirmation
queries. Every query's own row is excluded. This self-exclusion must also be
applied to projected-map retrieval when the full-corpus scorer is implemented.
The search checkpoints merged top-k state every million rows and does not score
any model on confirmation. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/full-truth/`.

The saved 2M cuML common-reference comparison will report both pure transformed
reference coordinates and a hybrid endpoint that reuses native fitted
coordinates for training identities present in the common reference. This is
an identity-lookup baseline, with the same held-out query coordinates, rather
than silently imposing re-projection on rows whose fitted coordinates are
already available. Native fitted 12M coordinates, if successful, will be
explicitly labeled as a practical pipeline comparison with exact original fit
inputs, distinct from shared-cache projection arithmetic ablations.

## Full-reference scorer and native resource-envelope retry — October 1, 03:10 UTC

The full-reference scorer now has an explicit per-query excluded row. Its
float64 search and exact-tie expectation match exhaustive NumPy controls with
query self-exclusion, external queries, integer/constant ties and permuted
references. A million-row collapsed-map test also exercises bounded-memory tie
counting. The released full scorer is separate from the earlier common-panel
scorer; source hashes and test receipts are under
`gsv:/data2/latent-basemap-research/frontier-20261001/scoring-full-v1/` and
`gsv:/data2/latent-basemap-research/frontier-20261001/full-scoring-validation.json`.

One streamed read of the original full corpus is projecting nine frozen heads:
the six paired 2M/12M 4D controls, seed-1 FP32-output-head inference for both
supports, and the first 2M120K continuation with that output precision. This
exports development queries only. A 12M subset of the same raw-input coordinates
will also be scored, keeping input quantization separate from the full-density
comparison. Increasing the reference changes the source-space nearest neighbors
as well as map crowding, so these remain practical reference-density comparisons.
New live density report:
`gsv:/data2/latent-basemap-research/frontier-20261001/DENSITY.md`.

The first 12M host-batched native cuML attempt hit the 600-second supervisor
limit while still inside native fitting, with no completed fit receipt. This
is a censored runtime observation, not an OOM or an infeasibility result. An
explicit retry retains the same fit parameters but raises the host-memory cap
from 48 to 88 GiB and runtime cap to 2,400 seconds. The observed prior host RSS
was about 47.85 GiB; keeping the 68.66 GiB input resident is a plausible reason
to test the larger host-memory envelope. The old failed arm and diagnosis are
retained. A supervisor handoff waits for both GPU leases before replacing only
the idle supervisor; it does not interrupt an in-flight projection. Training
jobs retain their 600-second/48-GiB defaults and the absolute campaign deadline.

The full-truth CPU service is live and advances about one million rows every
3.5 minutes on the current six-thread envelope. Its 4,352 queries comprise
2,048 development plus 2,304 frozen confirmation queries. No confirmation model
scores have been computed. Health checks now inspect systemd process handles
as well as artifact state and distinguish diagnosed attempts from unresolved
failures.

## Precision controls and CPU throughput — October 1, 03:26 UTC

All nine initial full-corpus projections completed in 365.85 seconds, sharing
one sequential source read. This is the aggregate cost of nine heads, not a
single-head latency. The raw-input 12M subset scores are ready. On seed 1,
FP16-to-FP32-output-head inference changes B250 from 25.065% to 25.436% for the
2M-trained head and from 28.708% to 29.170% for the 12M-trained head. These
paired arithmetic effects use unchanged weights. The first 2M120K continuation
with the FP32 output layer scores 26.185%, versus its 60K parent's 25.436%.
The raw-input 12M radius correlation is 0.6903 versus 0.6954; that differs from
the larger radius loss on the sparse 90K panel. Full-density evaluation is still
pending source truth, so no selection is based on these single-seed figures.

Seven additional full projections are queued: FP32-output inference for seeds
2 and 3 of each support, plus strict full-FP32 inference for the two seed-1
parents and first dose continuation. Two new paired training arms isolate
FP32 output-layer training from an inference-only change. They continue the
same 2M60K parents to 120K updates, preserve optimizer/scaler/graph sampler,
and keep the trunk in FP16. Initial parameters, forward values and gradients
match an independent manual mixed-precision reference on CPU. Each GPU arm
must pass a 64-step exact-resume pilot. Precision-aware common-reference
projection is bound into orchestration so a later exporter cannot silently
round these heads back to FP16.

A CPU native upstream 4D/min_dist=0 comparator is also fitting with the original
audited 2M native kNN/search index. It preserves the upstream parent's
`init=recursive` recipe, rather than claiming equivalence to cuML's spectral
initializer. The source-index inputs were checked against every original input
value. Its optimizer time will exclude inherited graph/index construction and
be labeled accordingly. Unchanged saved-state arrays can reference the sealed
original sidecar with hashes, avoiding another 26 GB copy. Changed arrays are
new artifacts, and the exact saved replay must pass before scoring.

The installed FAISS wheel links a single-threaded OpenBLAS 0.3.15 Barcelona
build even when FAISS OpenMP is set to six threads. NumPy's separate six-thread
BLAS improved this search only 1.44x, but six query-shard FAISS processes reached
5.88x: 20.595 s serial versus 3.503 s parallel on 4,352 queries × 100K rows.
The benchmark's similarities were bit-identical. The production transition
slab, starting at row 6.1M, additionally matched **every neighbor index and
similarity bit-for-bit** before advancing the retained checkpoint. Source
normalization, source rows, k, merge and self-exclusion policy are unchanged.
The six workers share the source slab and retain private flat indices, inside
the same six-CPU/12-GiB service envelope. Prior partial truth and provenance are
retained; continuation evidence is in
`gsv:/data2/latent-basemap-research/frontier-20261001/full-truth/parallel-continuation.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/full-truth/parallel-qualification.json`.

## Equal-size coverage controls and baseline repairs — October 1, 03:50 UTC

The population audit found that the original 2M is **natural-image-only**, with
zero examples from all three synthetic sources and diffusion-aesthetic-4k.
The existing 12M spans all nine sources. Original 2M represents 1,745 source
shards; 12M represents 10,862. Development queries include 1,730 complement rows
out of 2,048. The 12M sampling mix itself inherits nesting and overrepresents
the original pool relative to the full corpus. These differences rule out a
pure row-count interpretation of the old support comparison.

The gap is not confined to source labels absent from training: raw-input common
12M B250 seed differences favoring 12M are +3.517/+3.063/+3.786 points within
the five represented labels and +4.388/+3.762/+4.883 points across the four absent
labels. This motivates a matched test rather than assuming coverage explains
all gains. New controls rebuild both original natural-only 2M and a uniformly
selected 2M subset of existing12M with the same degree128 native source graph
recipe. Both pass strict exact recall@15 of0.9998698 on512 probes. Six fresh
4D/60K-update arms are published, preserving matched initialization seeds and
optimizer/sampling recipe. The globally drawn subset remains within the original
training union, preserving the frozen confirmation exclusion. Full details:
`gsv:/data2/latent-basemap-research/frontier-20261001/COVERAGE.md`.

**Development macro correction:** the diffusion-aesthetic source has only one
query. Nine-source macro values remain in raw score JSON but are descriptive;
the live adaptive macro and its source-stratified intervals now require at least
32 queries per source (eight sources). This threshold follows sample counts,
not model outcomes. Fresh confirmation retains256 queries per source for all
nine and remains unscored.

The extended native cuML12M run completed fitting and exported finite coordinates,
then failed in a serializer guard inherited from the2M branch: a32GiB logical
output ceiling rejected the already-existing73.728GB hardlinked raw matrix.
This was neither a fit failure nor a GPU-memory failure. A storage-only retry
keeps fit parameters and the88GiB host/2400s runtime envelope, raises the logical
artifact ceiling to96GiB, and enforces24GiB actual free space before writes.
A fit receipt now precedes serialization, preserving timing even if a later
stage fails. The previous411.441s stage is not an exact fit-time measurement.

The upstream4D native CPU fit completed in774.812s, excluding inherited graph
construction. Its default saved transform varied because the pinned optimizer
creates a fresh RNG when UMAP.transform omits the random_state keyword, as the
older sidecar investigation already established. New saved default and explicitly
labeled owning-RNG-fixed endpoints use the same frozen fit. Both retain identical
source-neighbor queries. The fixed endpoint now replays90K reference and2,048
query coordinates **bit-for-bit**, while the default's numerical differences
are retained as observed stochastic behavior. No native package files changed.
On the90K development panel the fixed4D endpoint has B25075.300% and radius
correlation0.6120; this is not a promotion result or a claim that four dimensions
universally improve the upstream recipe.

A native cuML baseline on the same new globally drawn2M inputs is also prepared
for fair comparison with the new neural family. Additional geometry receipts
now retain scale-fitted normalized pair-distance stress on the20K fixed
held-out panel pairs. This is descriptive fitted-scale distortion, separate
from rank, neighborhood and radius metrics.

## Native fit versus transform boundary — October 1, 03:59 UTC

The storage-corrected 12M cuML run **fitted in 329.464s and saved in 93.726s**.
Its first 64-row native transform failed when cuML requested a 73,728,000,000-byte
GPU allocation for the original 12M×1536 FP32 training matrix. This is an
observed native transform memory limit on the 32GB device, not a fit failure.
The fit receipt, fitted coordinates, serialized numeric state, failure log and
explicit diagnosis are preserved. Smaller query batches cannot reduce this
particular source allocation; no blind retry is scheduled. A future workaround
must be labeled as an alternative implementation and charged its own costs.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/cuml12m-d4-md0-s42-clusters16-storagev2/diagnosis.json`.

Cost reporting now inherits original neural training costs for precision-only
exports, attributes the directly measured CPU-to-CPU 64-row benchmark to the
exact historical head, and inherits native fit cost for its resident transform
endpoint. Partial native fits are listed separately and excluded from quality
frontiers. Existing model/graph/preparation scope caveats remain.

The fixed upstream4D endpoint has passed exact saved replay for both panels;
the parent diagnostic is now resolved to that explicit control. The default
stochastic endpoint remains separately measured.

Queue priority now puts the six matched rebuilt-natural/all-source 2M controls
and their identical-support cuML comparator ahead of the remaining small-support
and objective sweeps. This addresses the newly established coverage confound
sooner without discarding any planned arms or interrupting the active segment.
The all-source 2M is sampled from the existing12M, not uniformly from all103.8M.
Frozen jobs, scoring protocols and fresh confirmation remain unchanged.
Full-corpus source truth has passed51.1M rows with its qualified parallel kernel.

## Saved-transform density advantage and batch contract — October 1, 04:06 UTC

The native2M cuML common12M projection completed190 chunks, with1,584.335s
inside transforms and518.802s source input preparation. Its B250 is32.399%,
compared with29.391% for the12M seed1 strict-FP32 neural export and25.259% for
the original2M seed1 head. Reusing fitted coordinates for383,945 overlapping
reference identities changes native B250 only slightly, to32.454%.

The native method's query-call policy is material. Holding the12M reference
coordinates fixed and reusing the original canonical2,048-query saved call
raises native B250 to34.274% (hybrid34.391%). This is4.883 percentage points above
the strict-FP32 neural12M comparator, with paired-query95% interval[3.708,6.012]
conditional on these individual models and this fixed exposed instrument.
It is not a training-seed interval or confirmation. Native advantage is12.260
points in the sparsest source-radius decile, while neural leads by10.374 points
in the densest decile. At B12000 the native endpoint trails by0.622 points,
with a query interval crossing zero. These outcomes strengthen the need to
retain separate quality axes and density strata rather than declare a winner.

Query variants preserve exact reference coordinates and export/source hashes;
only the evaluated query rows change. New short GPU diagnostics measure native
single-row,64-row and reversed2,048-row query calls, with exact first-batch replay
and call timings. They precede the new coverage controls without retraining the
native model. Comparative evidence lives in
`gsv:/data2/latent-basemap-research/frontier-20261001/saved-baseline-contrasts.json`.

A full103.8M raw-input native saved-transform projection is now frozen and queued
after the initial training screens. It uses65,536-row bulk calls, original FP16
source values cast FP32, the canonical2,048-query call, exact saved-query replay,
resumable segments, and the same exclusion-aware full scorer as neural controls.
Expected transform cost is approximately four GPU hours; actual stage costs will
be measured. This is needed to test whether the12M-reference advantage persists
at actual corpus density. No confirmation queries are projected.

Storage remains above reserve. The73.728GB native12M FP32 input is a generated
cache with three hardlinks; all fit artifacts and source recipes remain intact.
If later projections require reclaiming it, preserve an explicit reconstruction
manifest and verify no active or pending native12M job depends on immediate access.
Do not silently remove a saved-state dependency or touch older user artifacts.

## Incoming query policy and full-density distance diagnostics — October 1, 04:13 UTC

Saved native2M cuML retains its common12M advantage with realistic incoming query
calls: B25034.463% at64 rows/call and33.519% at1 row/call. Reversing the canonical
2,048-row order gives34.150%. These are query-only changes against identical
reference coordinates; first-batch replay is exact for each. They expose a
material call-policy contract, not independent models or a new training gain.
Timing and coordinate-shift receipts are retained alongside each query-policy
artifact. The first rebuilt natural-only neural control is now training.

The broader-coverage native2M fit succeeded in22.831s with exact saved replay.
On the sparse90K panel its B250 is79.134%, versus78.001% for the original native2M
fit, while radius correlation is effectively unchanged (.65034/.65039). This
single-draw/single-seed result is not an isolated source-label effect. Its matched
12M projection is queued after the six neural coverage controls.

Reviewed previous local-scale, compact-width, broader-positive, degree-noise,
repulsion-component and full-density source-distance results. Those results
already show important tradeoffs and do not justify relaunching their recipes
as new ideas. In particular, source-distance quality and exact-ID recovery can
move differently at full density (Card087).

A separate CPU distance-quality lane is now active, waiting for the exact full
source truth. Five selected existing/pending maps will receive FP64 encoder
chord-distance remeasurement for direct map15, best15 inside map250, and a fixed
random250 control. It reports distance ratios/excesses and descriptive1/5/10%
radius coverage, by source and source-radius decile. Primary recall remains
expected-tie scoring; this diagnostic deliberately uses deterministic map-distance
then global-row-ID selection. The distinction is explicit in every receipt.
A brute-force oracle passed continuous, integer-tied, collapsed, self-excluded
and million-tie fallback cases. Source neighbor identities remain exhaustiveFP32
truth, not relabeled exhaustiveFP64 truth; distances are remeasured from original
stored FP16 vectors normalized in FP64. Fresh confirmation remains untouched.
Release and oracle receipts:
`gsv:/data2/latent-basemap-research/frontier-20261001/distance-quality-release.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/distance-quality-validation.json`.

## Historical graph fidelity and measured cache cost — October 1, 04:20 UTC

Historical graph audit completed208.587 CPU wall seconds with six query-shard
workers. On512 training-row probes, old2M has99.98698% strict native1536 top15
recall; old12M, whose graph was constructed in PCA768, has88.671875%. Both are
exhaustive FP32 native cosine comparisons with self exclusion. Strict-ID recall
can penalize equally distant alternatives. These are graph-fidelity results,
not a model-quality estimate or a graph-replacement causal effect.

The new rebuilt2M graph matches the old graph's unordered neighbor set on99.4134%
of all2M rows and exact neighbor order on96.72785%. It is close but not identical,
so the matched rebuilt controls remain necessary. The old12M comparison changes
coverage, graph metric/fidelity, and dose in addition to row count. New2M-global
models deliberately use a highly qualified native graph on the same broader
support as their native comparator.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/historical-graph-audit/result.json`.

A direct CPU cache-construction benchmark starts from the same exact2M FP32
native input matrices supplied to cuML. It builds int8 vectors/FP16 row scales,
flushes output, and verifies complete-file hashes against the existing training
caches. Both are byte-identical. Observed build times are30.426s for rebuilt-natural
and27.079s for broader coverage; separate hash verification3.347/2.128s. Temporary
duplicates were removed only after exact equality; all authoritative caches stay.
These are single concurrent-load observations with uncontrolled page-cache state,
excluding common source acquisition/encoding and graph/training work.

The cost report now retains those measured direct build costs separately from
old subset-preparation receipts, whose wall times were cumulative from one shared
script start. It does not treat the latter as standalone quantization times.
Measured graph worker time includes actual input gathering, normalization, graph
construction and reranking:42.760s rebuilt-natural and92.086s broader coverage.
The broader graph read rows from the12M parent, so its larger I/O time is not an
isolated contiguous2M graph benchmark. These scope distinctions remain explicit
when forming cache+graph+training component sums.

## Reusing the native12M graph — October 1, 04:24 UTC

The saved native12M fit has a row-sorted symmetric fuzzy graph with292,114,666
edges, but its `_knn_indices` and `_knn_dists` fields are absent/None. The retained
graph alone covers93.4245% of the audited native top15 identities; its union with
old PCA15 covers97.1224%. These are candidate-set upper bounds, not usable reranked
15-neighbor graphs. Some native rows have only14 nonself candidates, consistent
with a15-neighbor fit that includes self.

Adding neighbors-of-neighbors from the old PCA15 graph raises combined candidate
coverage to99.2839%, with128.07 unique candidates per probe on average. PCA two-hop
alone reaches96.8099%. This identifies a concrete possible low-cost repair using
already-built artifacts, without another native12M fit. Next steps are to test
native/quantized cosine reranking on the probe candidates, then qualify a complete
repaired graph on new training probes before any model uses it. The existing98%
strict-native recall floor remains; candidate upper bounds do not satisfy it.
No fresh confirmation queries entered these diagnostics.

The first read-only native-candidate audit was stopped after diagnosing repeated
whole-array promotion from scalar int64 searchsorted probes against an int32 COO
row array. Vectorizing probes with matching dtype completed the unchanged
candidate calculation in1.614s. The stopped attempt's source and resource evidence
remain in the audit directory. No graph array or training artifact changed.

## Qualified12M repair and full-corpus scoring — October 1, 04:40 UTC

Development-probe reranking of the combined native-fuzzy/PCA-two-hop candidates
retained99.2839% strict native top15 using original FP32 vectors, and98.7891%
using the compact training cache. The first GPU pilot reproduced98.7891% and
passed an8-query CPU cosine oracle plus exact repeated GPU selection, but its
runtime extrapolated to41 minutes for12M rows.

A separately released optimized implementation compacts unique candidates before
fetching feature vectors, precomputes code-vector norms, and cancels positive
per-row quantization scales algebraically in cosine similarity. It repeats the
same CPU oracle and98.7891% development result. The complete graph then finished
in132.983s, including4.551s upload, with24,822,051,328 bytes peak CuPy pool (<30GiB).
The graph's hash isb000021a5c7a5f264f57add665d7b70cfb328194a9bfde73a0cd1e903ded09bb.
This is repair-stage cost; the native candidate fit329.464s and historical PCA
source graph are additional inherited costs.

Independent qualification used1,024 new training probes selected before graph
construction, explicitly excluding the512 exploratory probes. Exhaustive native
FP32 source truth took236.619 CPU wall seconds. The repaired graph achieved
**98.92578% strict recall@15**, passing the unchanged98% floor. Three fresh12M/4D
60K-update arms are now released, matched in initialization/sampler seed, optimizer,
source support and input cache to the old12M recipe. Fresh model confirmation
queries were not used for graph selection or qualification.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/subsets/12m-repaired/graph-qualified.json`.

The historical12M60K checkpoints are preserved for all three seeds. New bound
exports will score them on the common panel and12M reference, avoiding refits.
Cost accounting now stops at the exact historical60K stage boundary:
1109.977/1110.079/1106.918s, instead of charging the later360K totals of about6656s.
These are training-stage costs, with cache/source graph and new projection stages
separate. They support a matched-update contrast; the old12M360K models remain
explicitly different dose endpoints.

Full103,816,750-row native source truth completed with self exclusion for all
2,048 development and2,304 reserved confirmation queries. Recorded work is5892.883s
including the retained serial prefix, with4217.808s in the qualified parallel
continuation. No model has been projected or scored on the confirmation queries.
The first full-reference neural result, original2M seed1 FP16, has B2509.14394%,
B151.23374%, B200031.28466%, fraction-budget B10381785.36133%, and radius
correlation.68178. It took143.261 CPU wall seconds; comparisons await matched heads.

The supplemental distance scorer initially failed at import because its process
lacked the campaign root on Python's module path. The four import-only failures
and diagnoses are archived under `distance-quality-import-failures`. The v2
service supplies that explicit PYTHONPATH; frozen scoring/data hashes and numeric
definitions did not change. It is now evaluating the first full-corpus map.

## Precision, serving policy and matched controls — October 1, 05:15 UTC

Full103.8M inference-only FP32-output comparisons now have all three training
seeds. Keeping the trunk in FP16 but the final linear layer in FP32 improves
B250 by0.40191 percentage points for2M and0.48294 for12M. Three-seed t95 intervals
are[0.11887,0.68495] and[0.26854,0.69733] points; paired query intervals conditional
on these heads are approximately[0.295,0.518] and[0.355,0.612]. Weights, original
inputs, reference identities and source truth are unchanged. This is an inference
arithmetic improvement, not evidence of better training. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-contrasts.json`.

The supplemental source-distance measure agrees in direction. For2M across three
seeds, FP32 output reduces the mean direct15 distance ratio by0.01091 and the
best15-within-map250 ratio by0.00356. Their three-seed intervals exclude zero.
The descriptive5%-source-radius coverage after reranking rises0.724 points,
three-seed interval[0.366,1.081]. Reranking requires the original embeddings;
these are encoder-distance diagnostics, not semantic relevance. The independent
production audit reproduced all250 map IDs on four complete103.8M enumerations
and72 scalar source-distance measurements to8.88e-16 maximum discrepancy. It does
not certify all queries or make FP32 exhaustive source identities FP64-exact.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/distance-contrasts.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/distance-quality-independent-audit.json`.

A matched input timing run provides identical original FP16 values as FP32 host
arrays to all arithmetic modes, matching the native baseline input contract.
Query2048 outputs reproduce the corresponding full-quality artifacts bit-exactly.
For2M seed1, hot CPU-input-to-CPU-output medians at64 rows are0.208ms FP16,
0.204ms FP32-output and0.238ms strict FP32; at90K they are44.605/45.980/78.243ms.
Thus the FP32 output costs about3.1% in this bulk end-to-end measurement. File
reads, model startup and training are excluded. Twelve small-call and six bulk
repetitions rotate arithmetic-mode order. The lean model is56,696,867 bytes.
The all-source2M native saved cuML baseline also passes exact GPU-residency parity,
with30.169ms hot64 latency and12.368s for90K, using12.288GB resident raw data.
Small-query timings must be bound to the corresponding query policy's quality.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-2m-s1-d4-host-precision/result.json`.

Batch shape changes some query coordinates even for identical input values. With
2M seed1 FP16,193/2048 queries move by more than their15th map-neighbor radius
between the2048-row query call and their own row in the16384-row corpus call.
FP32 output reduces this to10; strict FP32 to0. This coordinate diagnostic alone
does not establish a retrieval loss. Real padded16384-row query calls, without
coordinate lookup, now reproduce every stored query row exactly for both2M/12M
seed1 FP16 and FP32-output heads. Repeat, random row placement and micro64 versus
query2048 padded-call parity all pass. The original reference tail policy remains
unchanged. Padding costs2.64–2.90ms for64 real inputs, versus about0.2ms unpadded.

Padding's quality effect is small and mixed: at full density,2M FP16 B250 gains
0.1906 points, conditional query95[0.0111,0.3627], while2M FP32-output changes only
+0.0228[-0.0553,0.1042].12M FP32-output loses0.1074[-0.2051,-0.0194]. Thus exact
query/map numerical consistency is not a universal quality improvement. New real
micro64 projections are queued for six fixed heads (two support sizes times three
precision modes) so their latency and retrieval scores have the same serving
contract. The queries are exposed development only. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/batch-consistency.json` and
`gsv:/data2/latent-basemap-research/frontier-20261001/matched-control-contrasts.json`.

Archived12M60K exports and common scores now exist for all three seeds. Within the
same trajectories,360K minus60K gives common12M B250+1.1566 points, three-seed95
[0.0751,2.2381], conditional query95[0.6606,1.6821]. The first matched coverage
contrast, global2M versus rebuilt natural-only2M at60K, is just+0.1476 points,
conditional query95[-0.7227,1.0263]; source8 macro is+0.5621. This does not establish
coverage as the explanation for the old2M/12M gap. The other coverage seeds remain
scheduled. The first repaired12M graph, source-KL0.01 and FP32-output training
arms are interleaved earlier among replications to obtain evidence on distinct
hypotheses sooner. No prescribed arm was canceled or its parameters changed.

The snapshot scorer first failed because the registry requested the separate
projection receipt schema, while these artifacts use normal training exports.
Removing that redundant registry field restored the existing frozen scorer's
reference and query export-hash checks. All three original failures/worker logs
and diagnoses are preserved under
`gsv:/data2/latent-basemap-research/frontier-20261001/snapshot-score-metadata-failures/`.
No checkpoint, coordinate or scoring definition changed. GPU/full-CPU systemd
runtime ceilings were extended beyond the authority deadline without restarting
processes; their own absolute stop remains October3 01:49:58UTC.

The derived12M FP32 raw cache was consuming73.728GB across three hardlinked paths.
A complete independent hash-only reconstruction from original FP16 embeddings and
unchanged12M IDs reproduced SHA4dfacdccb54ddcd194209f6bd78acb20a1e836e26cdc360a222ede23959c6e2a
in247.684s. After verifying no live process or pending job used the inode, the
three links were evicted, reclaiming73,728,000,000 bytes. Original datasets,
checkpoints, fitted graphs and numeric manifests remain. The two partial native12M
saved fits now explicitly require raw-cache reconstruction before loading; their
sidecar dependency receipts and the cost report state this limitation. The restore
command recreates the exact NPY header/data, checks its full SHA and restores both
saved-fit hardlinks. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/shared/dino12m-reconstruction.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/shared/dino12m-cache-eviction.json`.

### 05:23 UTC — Microbatch serving follow-up

All six real micro64 neural query projections passed query2048 replay and fixed64
repeat/row-permutation checks in1.56s GPU-worker time. Common12M B250 versus the
original2048-query call changes by-0.175/-0.124/-0.003 points for2M FP16,
FP32-output and strict FP32; corresponding12M changes are-0.693/-0.843/~0.
At103.8M density, the first12M FP16 score changes by-0.621 points, paired query95
[-0.898,-0.345];2M strict FP32 B250 is exactly unchanged. Remaining full and
source-distance scores are being computed independently.

Two additional serving diagnostics reuse genuine strict-FP32 micro64 query
outputs against the unchanged FP16-trunk/FP32-output reference maps. They bind
fast bulk reference construction to precise small-query inference at the same
checkpoint, with each arithmetic policy explicit. These are real query outputs,
not query-coordinate lookups into the corpus. All derived maps hardlink existing
reference arrays and retain query/reference receipt hashes; they require no new
full-corpus projection. Frozen primary scoring is unchanged. Mixed-policy
results are not yet available.

The native12M transform limitation was cross-checked against the installed cuML
Python/C++ interfaces: transform accepts original source vectors and offers no
precomputed-query-neighbor argument. This supports the observed implementation
constraint, not a claim that a custom streamed transform or another backend is
impossible. No new native12M fit or raw-cache restoration was started.

## Independent-head ensembles reveal a density-specific frontier — October 1, 05:55 UTC

A prospective CPU-only screen combined the three existing independent4D heads
for each support size. Each head is centered and divided by its RMS radius on
50,000 fixed original2M training IDs, selected before inspecting ensemble scores.
The twelve concatenated coordinates are divided by sqrt(3), so squared distance
is the mean normalized squared distance across heads. Calibration excludes all
queries; no query-dependent weights are fitted. Inputs are original FP16 values,
using the already-recorded bulk16384 and query2048 FP32-output projections.
All six individual heads were re-extracted as matched sparse-panel controls.
The code verifies concatenated distances against independent head-distance sums.
This is a12D metric with three neural heads, not a single4D model or bagging over
independently sampled datasets.

Both ensembles failed the predeclared sparse-panel broad-recall/RNX screen:
B250 fell1.691/2.275 points for2M/12M versus mean constituent quality, with no
RNX gain. However, B15 rose3.879/2.496 points, radius correlation rose0.086/0.102,
and direct encoder-distance ratios improved. The negative primary screen remains
recorded. Since B15 and geometry are explicit important metrics, a separately
labeled secondary density experiment tested the same unchanged metric. This is
an adaptive development follow-up, not a retrospectively passed primary gate.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-panel-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-screen.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-secondary-plan-v2.json`.

At the fixed raw-input12M reference, B250 becomes37.2819% for2M and39.7786% for12M.
The2M ensemble gains11.8663 points over mean constituent quality, conditional
paired-query95[11.2966,12.4566], and8.2693 points over mean12M individual heads.
The first secondary worker stopped before scoring because the oracle expected
search(k) to return exactlyk values; the frozen exclusion-aware search deliberately
returns k+1 for boundary-tie inspection. The versioned correction compares every
returned rank against the corresponding brute-force prefix without relaxing any
numeric tolerance. Continuous, integer-tied and collapsed12D oracles pass.
The original source/plan and failure diagnosis remain preserved.

The full103,816,750-reference test confirms a large local-retrieval gain:

| Training support | Heads | Output dimensions | B15 | B250 | B2000 | B103817 | Radius correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original2M, each60K updates | 3 | 12 | 5.0195% | 21.6602% | 45.6999% | 84.1764% | 0.78892 |
| Original12M, each360K updates | 3 | 12 | 5.5273% | 23.1771% | 48.3919% | 86.3053% | 0.76940 |

For2M, full B250 improves12.1973 points over mean constituent quality, conditional
query95[11.5754,12.8266]. The fraction-budget metric falls0.9277 points versus the
same2M controls, so this is a real tradeoff. Versus the mean individual12M heads,
2M ensemble B250 improves9.9609 points while fraction-budget recall falls3.9280.
The models differ in training support, graph and dose; these endpoint comparisons
are not pure support effects. The three constituent heads are one ensemble, not
three independent ensemble replications. Full scoring excludes each query's own
row from both map retrieval and source truth. All12M overlapping reference rows
and query coordinates agree bit-exactly with the separate common-density build.
Full scoring took210.676/194.656 CPU wall seconds, separate from map construction.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-full-run.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-contrasts.json`.

Source-distance quality improves as well. At full density, the2M ensemble has
mean direct15 ratio1.408914 and best15-within-map250 ratio1.138418;43.8835% of
reranked candidates lie within the descriptive5% source-radius allowance. The12M
ensemble has corresponding1.384871/1.121533 and47.6465%. These compare with roughly
1.63/1.22 and21% for individual2M FP32-output heads. Reranking uses original
embeddings; the allowance is not semantic equivalence. The2M ensemble passed
four independent complete103.8M-row top250 enumerations and72 scalar source
metric checks, maximum discrepancy8.88e-16. Its audit wall time197.258s includes
waiting for production scoring and is not an inference/search benchmark.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distance-quality/`
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distance-quality-independent-audit.json`.

A separate compression plan prescribed unwhitened PCA4/6/8 and full-rank12 before
scoring any compressed variant. A single PCA is fitted per ensemble on the same
fixed50K training calibration rows, with canonical eigenvector signs. Original
raw12M B250 by output dimension4/6/8/12:

- 2M ensemble:27.7702%,32.0182%,34.2090%,37.2819%.
- 12M ensemble:31.3118%,34.7363%,36.8229%,39.7786%.

The full-rank rotation agrees with unrotated ensemble B250.2M PCA4 improves2.3546
points over mean individual4D quality on this population; it loses9.5117 points
relative to uncompressed12D. PCA changes output storage and retrieval geometry;
inference still evaluates all three heads. Full-density compressed-map scoring
and direct ensemble timing remain outstanding. Cost reports now inherit the sum
of constituent training stages, roughly56.6 minutes for2M and332.8 for12M, rather
than treating ensemble assembly as free training. Shared source-graph/cache costs
remain explicitly inherited/unreconciled. At full size,12D float32 coordinates
occupy4.983GB versus1.661GB for4D, before search-index memory.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-pca-plan.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-pca-run.json`.

Three fresh2M heads form independent ensemble groupB with initialization seeds
2026100104/0105/0106 and sampler seeds2026101104/1105/1106. They use the identical
original2M support, original graph, architecture and60K-update recipe. The same
training-calibrated RMS/PCA recipe is prescribed; this is initialization/sampler
replication, not a new training draw. The heads are queued after the first
source-KL and FP32-output training tests. A health helper releases their bound
full projections only when all checkpoints finish. All earlier prescribed arms
remain queued. In addition, bound raw full-corpus projections of all three old
12M60K snapshots are queued, enabling matched-update ensemble support comparisons
without new training. No confirmation queries have been projected or scored.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-replication-plan.json`.

Other controls continue: repaired12M seed1 at60K has common-reference B250 change
-0.0227 points versus its old-graph snapshot, conditional query95[-0.930,0.828].
Improving graph native-neighbor fidelity has not yet established a model gain.
Mixed strict-FP32 micro64 queries against FP32-output bulk maps now have three
seeds: mean full B250 changes+0.0206 points for2M (query interval includes zero)
and+0.4232 for12M (conditional query95[0.291,0.572]). Thus the strong seed1 serving
result is not universal. Independent GPU training and all CPU lanes remain live;
auxiliary ensemble services now participate in health checks with their completion
receipts. These findings remain development evidence, not a final Pareto frontier.

## 06:25 UTC — Ensemble serving, matched dose, shared-network qualification

The three-network serving benchmark passed exact replay of all 2,048 original
query coordinates and four separate 16,384-row tiles from the full corpus.
The saved inference-only ensembles occupy about 170.09 MB each. On this RTX5090,
CPU-to-CPU hot64 medians are 0.587/0.585/0.584 ms for 2M60K/12M360K/12M60K
ensembles, including shared host transfer, three forwards, output transfer and
CPU FP64 normalization/cast. Strict-FP32 query calls take 0.645/0.647/0.648 ms.
Bulk mixed-precision throughput is 1.10–1.11 million rows/s; file I/O and startup
are excluded from hot calls. Warm-file restore takes 0.109–0.227 s, not a cold
startup estimate. Repeat, row permutation and zero-padded singleton checks at64
pass exactly. Query64 quality is separately scored, not borrowed from query2048.
For the 2M ensemble, full B250 is 21.4941% with mixed query64, 21.6243% with
strict query64 against mixed bulk references, and 21.6602% with query2048.
For 12M360K, mixed query64 reaches 22.5293%, down0.6478 points from query2048
(conditional query95[-0.8724,-0.4134]).
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-ensembles-serving/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-contrasts.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/COSTS.md`.

The archived12M60K ensemble is built and scored without new weight training.
At full103.8M density its B250 is23.4408%, versus21.6602% for2M60K:
+1.7806 points, conditional query95[1.0319,2.5618]. The12M360K ensemble is
23.1771%, a dose change of-0.2637 points, query95[-1.0190,0.4557]. Thus sixfold
updates have not established a full-density B250 improvement in this ensemble.
Raw12M common-reference results differ:39.0267% at12M60K versus39.7786% at360K,
+0.7520 points, query95[-0.0295,1.5658]. Full local-radius correlation is0.79169
at12M60K versus0.76940 at360K. Support comparisons retain source composition,
graph and calibration-overlap confounds. All ensembles use the same50K original
2M training-union calibration IDs; these need not all belong to12M's own support.
Cost reporting now charges exact checkpoint stages, about55.45 minutes for the
three12M60K heads, rather than incorrectly inheriting their later360K trajectory.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-groups/12m60k-ensemble3-d12-rms-built.json`.

All six prescribed full-corpus PCA4/6/8 maps completed, with every12M overlapping
row bit-exact to the previously scored common-reference compressed maps. They
occupy about14.95GB total and are queued for CPU full-density scoring. A new
continuous derived-map CPU lane supports4/6/8/12D with the same frozen float64
expected-tie metric;12 brute-force continuous/integer/collapsed validation cases
pass. Free research-volume space remains about68GiB, above the24GiB reserve.
No compression or independent ensemble replication results are implied yet.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-pca-full-built.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/derived-full-validation.json`.

Conditional source-distance contrasts now compare ensembles with constituent
means under identical query IDs, source truth and random-candidate controls.
For2M, direct15 mean distance ratio changes-0.22227 (query95[-0.23341,-0.21122]);
reranked15 ratio changes-0.08177[-0.08628,-0.07757]; descriptive5%-radius coverage
improves22.5966 percentage points[21.6439,23.5898]. These are conditional query
intervals, not three independent ensemble replicates. Reranking needs original
embeddings, and source-neighbor IDs still come from exhaustive FP32 truth.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distance-contrasts.json`.

One-network12D controls are implemented as a joint12D loss, mean of three4D
losses, and three4D losses with different fixed negative-pair shifts. All preserve
initial weights and graph endpoint samples. The shifts reuse forward embeddings,
keeping positives fixed and rotating negative destinations by0/4915/9831. The
canonical4D/8D initial weight prefixes are unchanged. Eleven CPU loss/gradient
and initialization checks pass. All three GPU pilots complete64 retained updates
and exact twin model/optimizer/scaler/sampler resume, with identical initial
state and sampler hashes. Per-update timings are17.440/18.870/18.712 ms.
Full training and quality outcomes remain pending; these are first-seed screens.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/shared-heads-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/shared-heads-qualified.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/code-v4/`.

The first source-KL run exposed a Python scope error before any new updates:
assigning `end` inside the training function made the initial read local and
unbound. The failed job and frozen code-v2 remain intact. Code-v5 adds only the
missing global declaration; all six source-KL jobs have versioned replacements.
Symbol-table checks reproduce the old failure mechanism and verify the repair.
The corrected coefficient0.01 seed1 passed its mandatory64-update exact-resume
pilot and is now training normally, about19.94 ms/update. This is an orchestration
repair, not a loss change or discarded unfavorable quality outcome.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/sourcekl-scope-fix-release.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/sourcekl-scope-fix-qualified.json`.

The48-hour authority remains active until October3 01:49:58 UTC. GPU and separate
CPU scoring lanes continue. No fresh confirmation queries have been projected
or scored, and no final multi-metric Pareto claim is made.

## 06:31 UTC — Single-network full-density handoff prepared and qualified

A versioned full-corpus projector now loads both4D and12D checkpoints, sizes its
outputs from the bound model specification, and records network count separately
from loss-head groups. Its leased GPU qualification reproduced the existing4D
coordinates exactly on two16,384-row reference tiles plus all2,048 development
queries. On a frozen12D pilot checkpoint, both tiles and queries agree exactly
with the separate FP32-output inference implementation. This verifies the
projector contract; it does not establish trained12D quality.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-shared-full-projector/result.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/project_full_group_v2.py`.

Before candidate quality is available, the evaluation plan commits to raw full
maps for all three first-seed60K variants: joint12D, shared3x4 same negatives,
and shared3x4 shifted negatives. A health helper will bind final checkpoints and
release one shared-I/O projection job after all three finish. The raw maps need
about14.95GB; release requires that amount plus the24GiB reserve. No model gets
selected for this raw comparison by its exposed quality.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/shared-full-evaluation-plan.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/release_shared_full.py`.

An independent CPU lane will then construct block-RMS common12M views for all
three, including the joint12D control. It fits means and per-block RMS radii on
the same fixed50K original2M training calibration rows used by the independent
ensembles. It checks zero calibration means and equal block energy, records
covariance entropy/participation ranks, and scores with the frozen derived-map
oracle. This keeps loss effects distinguishable from rescaling effects. One
network with three4D loss heads is explicitly different from three independently
trained networks. Normalized full maps require later explicit promotion and a
storage check; PCA and fresh confirmation are not silently added.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/shared-normalization-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/normalize_shared_common.py`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/shared_normalization_queue.py`.

The12M360K ensemble's real strict-FP32 query64 calls now score23.1608% full B250,
versus22.5293% for mixed query64, a gain0.6315 points, conditional query95
[0.3939,0.8659], against the same mixed-precision bulk map. Measured64-call
latencies are0.647 and0.585ms respectively. The12M60K mixed query64 result is
23.4017%, only-0.0391 points versus its query2048 output, with an interval
crossing zero. Batch sensitivity therefore differs along the same training
trajectory. These remain one-ensemble development results.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-contrasts.json`.

## 06:38 UTC — Compressed full maps and measured retrieval costs

The first2M PCA full-density scores are available. PCA4 reaches B15/B250/B2000/
B103817 of1.4714/11.3607/34.3555/82.7604%, radius correlation0.71322.
PCA6 reaches2.7702/15.2962/39.3066/83.5970%, radius0.74920. Compared with
mean individual2M4D heads, PCA4 gains1.8978 B250 points, conditional query95
[1.490,2.309], while losing2.3435 broad-budget points. PCA6 gains5.8333 B250
points[5.336,6.351], losing1.5069 broad-budget points. These compressed outputs
retain three-network inference; they save coordinate/index dimensions, not
network evaluations. They are one fitted ensemble, not three ensemble replicas.

Against mean individual12M4D heads at the same output dimension,2M PCA4 changes
B250 by-0.3385 points, query95[-0.8236,0.1596], but loses1.6732 B2000 points
[-2.5196,-0.8149] and5.3440 broad-budget points[-6.0960,-4.6071]. Thus near-matched
local recall does not establish multi-metric equivalence. Fresh confirmation
and full native-transform scores remain outstanding.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-contrasts.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-full-evaluation/`.

A new CPU benchmark specifies seven raw-full cases before measuring their search
cost:2M single4D,2M ensemble PCA4/6/8,2M ensemble12D,12M60K ensemble12D, and the
pending native cuML4D full projection. All use the same seeded256 development
query identities in64-row batches. Query policies are explicit; compressed maps
currently use their scored2048-query outputs, not fictitious64-row projections.
Each case rebuilds the exact float64 cKDTree in a fresh child process, uses four
query workers, excludes the query's own global row ID and resolves boundary ties
by distance/global ID. Five lookup passes and three source-rerank passes retain
first observations separately. Source reranking measures actual memmap gather,
deduplication, FP64 normalization and best15 distance/ID sorting. Query-source
normalization is prepared outside that timing and explicitly identified. No
cold-disk, tuned ANN/cuVS, or complete application-latency claim is made.

The first12D2M case (strict-FP32 query64 against mixed-precision bulk references)
needs108.21 s for coordinate materialization and index construction, then36.30 ms
median warm-observed lookup64 (p95 54.66 ms). Source rerank64 repeat median is
927.94 ms; peak process RSS is16.39GiB. First-pass average source gather plus
normalization is3.128 s, dropping to0.859/0.928 s for subsequent passes; the
separate distance/rerank compute averages about24 ms. Therefore the reported
source-distance improvements obtained by reranking carry a substantial measured
source-access cost in this implementation. They must not inherit the roughly
0.645 ms neural projection latency as their whole serving cost. Concurrent GPU
training and independent CPU scoring remained active throughout.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark/`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/RETRIEVAL_COSTS.md`.

## 06:42 UTC — Compression curve complete; source-distance scoring extended

All six compressed full maps are scored. Full103.8M B250 by dimension4/6/8/12
is11.3607/15.2962/18.0827/21.6602% for the2M ensemble and
13.2715/17.0378/19.7396/23.1771% for12M360K. Corresponding compressed4/6/8 broad
B103817 values are82.7604/83.5970/84.0755% for2M and85.5013/85.8366/86.1458%
for12M. These are fixed training-calibrated PCA views of the same three-network
ensembles, not new fits or independent seeds. Radius correlation increases with
retained dimension:2M0.71322/0.74920/0.77068,12M0.68757/0.72350/0.74717.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-full-evaluation/`.

Exact CPU search costs make a concrete second axis. For2M PCA4/6/8, index build
is53.02/60.45/73.58 seconds and warm-observed lookup64 is3.10/7.32/11.50 ms.
The2M12D strict-query64 case is108.21 seconds and36.30 ms. Output/query policies
remain explicit: PCA timings currently use their scored query2048 coordinates,
so these cannot yet be added to the independent ensemble's query64 projection
latency as a matched end-to-end number. First observations, repeated batches,
source-gather costs and process memory are retained. Source-gather latency varies
strongly across cases and cache history; no causal dimension effect on disk I/O
is inferred. A report now verifies exact benchmark candidate IDs and reranked
source-distance means against matching completed production diagnostics when
available, and records unique candidate counts per64-row batch.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/RETRIEVAL_COSTS.md`
and `gsv:/data2/latent-basemap-research/frontier-20261001/map_retrieval_report.py`.

A frozen derived source-distance evaluator adds4/6/8/12D support by changing only
registry/output/release paths and the reference-shape assertion. A reversible
text comparison verifies that all source arithmetic, candidate selection, query
identity exclusion, fixed random250 controls and metric calculations are
unchanged. Twenty-four exhaustive top15/top250 selection cases cover all four
dimensions, continuous coordinates, integer ties and collapse; the identical
selector also inherits the existing million-tie bounded-memory test. A separate
CPU lane now scores all six compressed maps,12M60K ensemble, actual strict-query64
ensemble policies and the three shared-network rawfull candidates when ready.
The original4D lane will also score the pending full native cuML projection.
Paired source-distance comparisons are published automatically, retaining
conditional query uncertainty rather than inventing ensemble seed replication.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-code-parity.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-jobs.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distance-contrasts.json`.

Source-KL seed1 is beyond108K updates with GPU training live. Shared-network
training, groupB replication and the native full transform remain queued. No
fresh confirmation has been consumed, and the48-hour goal remains active.

## 06:47 UTC — PCA serving qualified; first source-loss model completed

The composed PCA serving benchmark passed. Both2M and12M360K ensembles were
restored from their inference bundles; fixed PCA4/6/8 transforms followed the
same FP64 block normalization/F32 cast used for quality artifacts. All six
variants exactly reproduced their original2,048-query outputs and two16,384-row
full-corpus tiles. Actual64-query calls pass repeat and row-permutation checks.
CPU-to-CPU64-row latency, including three network forwards, transfers,
normalization and PCA, is0.586–0.610ms for mixed arithmetic and0.654–0.667ms for
strict-FP32 queries. The resulting12 query-policy variants have hardlinked
unchanged full references and separate CPU quality jobs. No weights or PCA fits
were changed. Their quality cannot be inherited from the original2048-query
policy; automatic paired comparisons are now wired to the new score receipts.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-pca-serving/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/COSTS.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-contrasts.json`.

Source-KL coefficient0.01 seed1 completed120K total updates from the original
60K parent. On the90K development reference, B250 is79.4401% versus79.3945% for
the paired graph-only120K continuation: only+0.0456 percentage points. B15 changes
33.7296% to33.9194%, B2000 87.0378% to87.3796%, direct-distance ratio1.15185 to
1.14875, radius correlation0.55231 to0.57732, and covariance effective rank3.12825
to3.66929. Sparse log-k RNX AUC is nearly unchanged,0.315082 to0.315187; unique
coordinate fraction falls0.99751 to0.99570. This is a mixed, single-seed sparse
screen, not established generalization improvement. Common12M projection/scoring
is automatically queued; paired source-loss comparisons now require the same
parent, final update count, graph, support, inference policy and query truth.
Compute per update differs and remains charged separately.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/evaluation/2m-s1-d4-sourcekl0.01-scopefix/score.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/matched_controls.py`.

The first compressed-map source-distance diagnostics also completed.2M PCA4
has direct15 ratio1.60815 and reranked15 ratio1.20716; versus mean constituent
heads, changes are-0.02304 (conditional query95[-0.03081,-0.01491]) and-0.01302
[-0.01716,-0.00869]. PCA6 direct15 ratio is1.50879, change-0.12239
[-0.13150,-0.11338]; reranked15 ratio1.17310, change-0.04709
[-0.05150,-0.04220]. Direct15 gains use no source-vector reranking at serving.
For the4/6/8D PCA maps and single4D micro64 control, timed lookup candidates
match the separate production source-quality candidate IDs exactly on all256
benchmark queries; mean reranked distances agree with zero discrepancy.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distance-contrasts.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-costs.json`.

## 06:56 UTC — Weak common-reference controls advance; native12D gap addressed

Source-KL coefficient0.01 seed1 has common12M B250 change+0.0837 points versus
its paired graph-only120K continuation, conditional query95[-0.7039,0.8625].
B15 changes-0.2162 points[-0.5190,0.0919]; B2000+0.0104 and B12000+0.1530.
The source macro B250 change is-0.6532 points. Final graph-sampler state hashes
match exactly at120K; parent checkpoint, support, graph, seed, optimizer learning
rate and inference policy are explicitly checked by the contrast reporter.
Neither sparse nor common-reference results establish an improvement.

Coverage now has two paired seeds: global2M minus rebuilt-original2M common
B250 is+0.0341 points, seed deltas+0.1476/-0.0794, conditional query95
[-0.5954,0.6521]. Source macro change is+0.4854 points, with its stratified query
interval crossing zero. Native graph repair at12M remains similarly inconclusive
in the first seed. These controls are retained, including negative source-level
outcomes, rather than summarized as successful subset-efficiency improvements.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/matched-control-contrasts.json`.

Six bound original-input full maps are now being projected together: coverage
and rebuilt controls for seeds1/2, repaired12M seed1, and source-KL0.01 seed1.
All use FP16 trunks with FP32 outputs,16384-row reference calls and2048-query
calls. They advance despite weak common-reference scores because density rank
reversals have already been observed in this program. The six maps require
about9.97GB, with the24GiB storage reserve checked before release. Existing
same-precision original2M heads,12M60K snapshots and graph-only120K maps provide
controls. Raw12M, full103.8M and source-distance scorers are registered; a new
paired full-training reporter separates this inference policy from the earlier
shared-int8-reference/FP16 common scores.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/full-controls-release.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/full_training_contrasts.py`.

The ensemble's12D output exposes a comparator gap: the fresh native cuML baseline
was4D. A native12D fit is now queued on the identical original2M source rows,
with unchanged cosine/n_neighbors15/min_dist0/spectral/seed42/NNDescent settings.
Its dimension-general worker retains compact saved-state sealing and exact
whole-call development replay. It rebuilds its graph; equality is not assumed.
A follow-up helper will compare actual saved graph array hashes with the4D fit
and qualify the GPU-resident saved-transform option. Full-density native12D
projection remains required before claiming a matched-dimension frontier and
must obey the storage reserve. The original4D full native projection stays queued.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/native12d-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/cuml_fit_nd_worker.py`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/release_native12d_resident.py`.

Storage is an active constraint: after most of the six-map projection, the
research volume has roughly58GiB free. Other mounted data/root volumes have only
about2.9/6.0GiB available. Planned shared-network maps, groupB controls and native
full maps have priority. Further derived full maps, including matched60K12M PCA,
need explicit storage accounting or auditable eviction of reproducible, unused
map caches; original inputs, checkpoints and score receipts must remain intact.
No confirmation queries have been projected or scored. The48-hour authority
remains active through October3 01:49:58 UTC.

## 07:00 UTC — Native12D serializer repair; full control exports complete

The six full-control maps completed in330.86 seconds total, sharing one source
read. This group time includes all six networks and I/O; it is not a measured
per-network latency. CPU scoring is proceeding independently. On original-input
raw12M references with FP32 outputs, the two-seed coverage change is+0.0618 B250
points, conditional query95[-0.5470,0.6788]; source-KL seed1 changes-0.0846
[-0.9051,0.6641]. These remain inconclusive and are a distinct input/arithmetic
contract from the earlier shared-int8 common scores. Full-density paired scores
are still arriving.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/project-full-coverage-repair-source-controls/result.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/full-training-contrasts.json`.

Native12D fitting returned finite2M-by12 coordinates, then the existing closed
serializer rejected its explicit4D-only schema before saving a replayable model.
The41.89-second failed attempt is retained. It is neither a fit OOM nor a negative
quality result; exact fit time was not durably recorded before this failure.
The native library warned that NNDescent is nondeterministic, reinforcing the
need to audit graph equality rather than assume it from equal seeds.

A separate12D codec branch now changes only the explicit dimension constraints
and format tag, retaining numeric-only sidecars, exact key/type checks, streaming
bounds, path restrictions and hash seals. Seven CPU checks pass: valid12D schema,
rejection of4D/8D dimensions and mismatched source/output shapes, exact numeric
roundtrip, and tampered-sidecar rejection. A new fit worker records fit time
before serialization and still requires exact native/GPU saved-state replay.
The corrected job is queued under a new name. Its GPU-resident follow-up uses the
same12D codec, and the first failed worker/codec remain untouched.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/cuml2m-d12-md0-s42/diagnosis.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/native12d-codec-validation.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/native12d-repair-release.json`.

## 07:06 UTC — Stronger native12D endpoint and full-density release contract

The corrected native12D baseline passes exact whole-call saved replay. Native
graph+fit takes25.948 seconds, serialization14.943 seconds and measured restore
12.669 seconds. Sparse90K B15/B250/B2000 are37.292/79.831/88.831%, compared with
35.465/78.001/87.041% for the original native4D fit. Sparse log-k RNX AUC rises
0.281692 to0.312547; radius correlation changes0.650388 to0.645076. This strengthens
the native comparator. The pre-residency hot64 timing includes repeated training
matrix transfer and is not the optimized saved-transform latency; the explicitly
GPU-resident qualification is running separately.

The saved graph data, row and column arrays are each hash-verified against their
manifests, and none is byte-identical between4D and12D fits. Because COO edge
order can differ, this alone does not prove different mathematical graphs; it
also does not establish the graph-fixed dimension control. Equal seed/settings
are insufficient for that claim under the native NNDescent warning.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/cuml2m-d12-md0-s42-codec12/result.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/native12d-graph-audit.json`.

The native12D full projector is prepared with the same original103.8M input
order,65536-row reference calls and2048-query replay check as the4D native
baseline. It uses the closed12D codec and physically preallocates the roughly
4.983GB coordinate file on its first segment. Release requires successful
GPU-resident output parity and enough free space for this map plus outstanding
shared-network maps, normalized common views, groupB maps, the4D native full map,
a6GiB training/report allowance and the24GiB minimum reserve. If that budget is
unavailable, only this new projection remains unqueued; active training continues.
Raw12M/full exact scoring and source-distance scoring are bound at publication.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/cuml_full12_worker.py`
and `gsv:/data2/latent-basemap-research/frontier-20261001/release_native12d_full.py`.

Two-seed full-density coverage results now give global2M minus rebuilt-original2M
B250+0.1709 points, conditional query95[-0.2393,0.5664]. Rebuilding the original2M
graph gives+0.0863[-0.2947,0.4655] versus inherited original heads. Neither is an
established gain. The report column formerly called Heads now explicitly counts
neural Networks: a shared3x4 objective still uses one network, an independent
ensemble uses three, and native cuML has no neural network.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/full-training-contrasts.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/DENSITY.md`.

Next storage work should prioritize reproducible, fully scored FP16-only full-map
caches, with whole-array reconstruction proof, hardlink/open-consumer audit,
retained same-row diagnostic slices, hashes and restoration recipes before any
eviction. The live batch-consistency reporter currently reads these full maps,
so that dependency must be handled explicitly. Original data/checkpoints and
all score receipts remain protected. Matched60K12M PCA and an upstream CPU
full-corpus saved-transform baseline are further useful gaps once capacity and
remaining wall time are accounted for.

## 07:20 UTC — Projection caches proven reconstructable;9.97GB released

Six fully scored FP16-only reference maps,2M/12M seeds1–3, were regenerated in
hash-only mode from their original checkpoints and every original103.8M input
row, using the original16384-row call policy. CanonicalNPY headers and every
float32 coordinate byte match all six preserved SHA256 values. The proof takes
275.94 seconds for all six networks and one source pass; it does not write new
full arrays. Original checkpoints, embeddings and FP32-output maps remain intact.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/prove-fp16-full-cache-reconstruction/result.json`.

Before eviction, all ten hardlink paths were accounted for; completed raw/full
scores and applicable source-distance scores were checked, pending GPU jobs were
searched for consumers, and accessible process descriptors were checked. Same-row
coordinates for all2048 development query IDs were retained and verified exactly
for every alias. The batch-consistency reporter now supports these hash-checked
slices under a shared residency lock. After eviction, all previous diagnostic
fields across45 scored maps are unchanged; ten artifacts use retained slices.
Observed free-space gain is9,966,452,736 bytes. Inaccessible privileged process
descriptor directories are counted in the audit rather than claimed inspected.

Per-artifact residency sidecars identify missing derived coordinates, proof hashes
and the restoration entry point. The restoration worker reproduces the original
headers and policy and publishes hardlinks only after exact whole-map hash
agreement. Original data/models and all query, metric and candidate-ID artifacts
remain. This is cache eviction, not deletion of source evidence. The native12D
full projection now passes the conservative storage budget and is queued.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-eviction.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-diagnostic-slice-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/restore_projection_cache.py`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/native12d-full-release-state.json`.

The joint single-network12D control finished60K updates. Sparse B15/B250/B2000
are32.7214/79.1927/87.2689%, radius correlation0.60090, effective rank3.53968,
and sparse log-k RNX AUC0.31767. The original4D seed1 has32.7442/78.9909/87.1029%,
radius0.59094, rank3.16077 and RNX0.31457. This comparison also changes output
inference precision. The independent2M12D ensemble has sparse B15 36.3835% but
B250 only77.1191%, radius0.68185 and rank4.89860. Its sparse B250 is worse, while
its full-density B250 is much better; joint12D's dense outcome is not yet known.
Thus low effective rank is a diagnostic, not proof that dimension alone cannot
explain a dense retrieval gain. Shared3x4 variants continue training next.

A further inexpensive compression hypothesis is recorded before implementation:
fit a new12D linear output on one frozen constituent trunk to approximate the
smooth three-network ensemble. A fixed50K training calibration split selects
ridge strength from a prescribed grid, using whitened teacher error on its10K
held-out calibration portion, then refits on all50K. No development or confirmation
queries participate in fitting/selection. This inherits all three teachers'
construction costs and could reduce serving networks only. It differs from the
previously unsuccessful coordinate warmup against a nonparametric fitted layout;
its value remains unproven, and regression error alone cannot establish retrieval
quality. Implementation and actual evaluation remain outstanding.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-trunk-ensemble-compression-plan.json`.


### 07:33 UTC — Frozen-trunk ensemble compression implemented and released

The prospective linear-compression pipeline is now running. All50K fixed training
calibration rows reproduce the original constituent's bulk FP32-head coordinates
bit-for-bit when exporting2048-dimensional frozen features at16384-row calls
(last call zero-padded). Feature/target export took10.243s. Six independent CPU
checks cover ridge against augmented least squares, folded centering/scaling,
constant/collinear features, full-rank whitening, rank-deficient covariance flooring,
and calibration-grid selection/ties. The fit selected lambda0.0001 from the frozen
grid; its10K selection whitened MSE is0.1852568 and coordinate MSE0.00156820.
Refitting all50K and folding the output to FP32 took2.850s; maximum folding error
on selection coordinates is1.0162e-7. All10 trunk tensors are unchanged.

These are regression checks, not evidence of retrieval improvement. The resulting
inference-only12D checkpoint has its own full103.8M reference projection queued,
with raw12M/full CPU scoring and source-distance scoring registered. Sparse-panel
extraction and exact2048/bulk replay checks accompany a separate64-query serving
benchmark; actual mixed and strict64-query coordinates are registered separately.
No student queries search teacher references. All three teacher training costs
are explicitly inherited in the cost report; target reuse/materialization and
remaining unmeasured build components remain visible. No complete build-cost
frontier claim follows from the inexpensive regression fit.

The frozen pipeline has a16GiB/4CPU systemd lane alongside GPU training. Its new
full map passed a65.600GB accounting budget against69.273GB free, including24GiB
minimum reserve,6GiB training/report allowance, prescribed shared-network maps,
normalized common views, groupB individual heads, and native4D/12D maps. Future
groupB ensemble/PCA materialization still needs its own storage decision. Fresh
confirmation remains untouched.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-trunk-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-trunk-ridge-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/export-frozen-trunk-features/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/2m-s1-frozen-trunk-ensemble12-ridge/result.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-trunk-state.json`.


### 07:37 UTC — Student dense evaluation underway; saved CPU UMAP full comparator launched

The student full103.8M projection completed in192.370s including original source
I/O. Its raw12M development B15/B250/B2000/B12000 recall is6.0579/29.3197/59.6549/
80.2507%, radius correlation0.752275. The teacher ensemble has8.5026/37.2819/
67.5456/82.5944%, radius0.794390. Linear compression therefore loses substantial
teacher quality on this reference population; full-density and actual64-query
quality/cost outcomes remain pending. This is not a successful teacher replacement
based on the current evidence.

A40GiB/4CPU service now qualifies and then projects the saved upstream4D UMAP
comparator over all103.8M original inputs, concurrently with GPU experiments.
It retains the explicitly labeled owning-layout-RNG keyword intervention already
qualified on the sparse panel. Before full projection it must replay the original
2048-query endpoint, repeat and freshly restore65536-row bulk calls exactly, and
verify that native source-index RNG fields remain unchanged. Native source inspection
shows that search copies RNG state locally and resets visited workspace per point;
parallel batch queries must remain disabled. No extra source-search RNG reset or
new fitted model is introduced. References use contiguous65536 calls; the final
partial call records its native epoch count. This does not claim invariance to
batch size or equivalence to a single103.8M call.

The CPU worker flushes and checkpoints each tile, requires authorization before
each transform, and physically reserves the1.661GB output. Its release budget
accounts for existing shared/student/native maps and groupB individual heads:
64.290GB free versus62.212GB required at launch. Raw12M/full retrieval and derived
source-distance evaluation are registered. Graph/index construction is inherited
and remains outside the existing774.812s CPU optimizer-fit figure. The full run
has not yet passed its replay qualification or produced quality results.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/project-full-frozen-trunk-ensemble12-ridge/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-common-evaluation/2m-s1-frozen-trunk-ensemble12-ridge-rawfull/score.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/upstream-full-release.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/upstream_full_projection.py`.


### 07:41 UTC — Student full result and CPU UMAP environment correction

The frozen-trunk student's full-density B15/B250/B2000/B103817 values are3.7370/
16.0319/37.7507/82.7311%, radius0.750968. The teacher has5.0195/21.6602/45.6999/
84.1764%; individual2M heads average B2509.4629%. The student lies between them
for narrow-candidate retrieval, while sparse B25075.8366% and sparse RNX0.31079
remain weaker than the original constituent. Sparse radius0.68620, effective
rank4.75816, uniqueness1.0. No broad-metric dominance follows.

The measured student hot64 CPU-to-CPU median is0.210975ms for mixed trunk/FP32
head and0.241813ms for strictFP32. Hot bulk throughput is1.667Mrows/s, excluding
source I/O.2048-query and two16384-row bulk tiles replay exactly;64-query repeat
and permutation checks also pass. Actual64-query quality is scored separately.
The113.45MB current inference checkpoint also contains the original template's
initial weights; that packaging overhead is honestly included in the current
artifact size and warm-load measurement, and could be removed separately.

The first upstream full CPU attempt failed during its first qualification query:
I launched the basemap virtualenv instead of the original umap06dev environment.
The owning-RNG assertion rejected its optimizer before any full map was allocated.
This44.454s failed worker and original released source remain preserved. The
replacement uses the original interpreter and additionally requires the installed
UMAP source SHA to equal the saved fit's recorded SHA
922779e1ef8fd110eb337dbe440f89fdbc2d8923f46bd3dc949ba92c339d83f9.
Correct-environment source inspection confirms native query RNG is copied locally
and visited workspace resets per point. Replacement replay qualification is running;
no full CPU baseline quality is claimed yet. Health now includes full-projection
failure receipts, and the old unit remains visibly diagnosed rather than reset.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-full-evaluation/2m-s1-frozen-trunk-ensemble12-ridge-rawfull/score.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-frozen-trunk-ensemble12-ridge/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/full-projections/upstream2m-d4-md0-s42-fixedrng-rawfull/diagnosis.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/upstream-full-envfix-release.json`.


### 07:51 UTC — Exact PCA cache reconstruction and prescribed compression extension

The corrected CPU UMAP endpoint passed original2048-query replay, repeated and
freshly restored65536 bulk replay, and intervening-bulk query replay. Native search
RNG fields remain unchanged. It is now projecting contiguous corpus tiles at about
2.7Krows/s on4CPU; roughly10–11hours is an early throughput extrapolation, not a
completed projection measurement. The native call policy uses30 layout epochs for
65536 rows and100 for2048 queries. Saved-state replay is exact within this declared
batch policy; no batch-invariance claim is made.

All six prior2M/12M360K PCA4/6/8 full maps were regenerated as complete byte streams
without replacement arrays; all hashes agree exactly. Proof took47.507s. Eviction
then checked all18 hardlinks, completed raw/full/64-query/source-distance scores,
registered map-lookup benchmark receipts, pending GPU consumers, and accessible
process descriptors. All query artifacts, source/candidate receipts, exact same-row
slices,12D parents and PCA fits remain. Derived payload was14,949,612,768bytes;
observed free-space increase14,948,622,336bytes. Each residency sidecar records an
exact CPU restore command. Privileged inaccessible process descriptors are counted,
not claimed inspected. No original data/model/evaluation evidence was removed.

The prospective second PCA study materialized all4/6/8 full maps for the frozen
student and the12M ensemble at matched60K updates, plus raw12M full-rank12 rotation
controls. Fits use the identical50K original2M training-union IDs, centered unwhitened
FP64 covariance PCA, and canonical signs. Every full map's12M overlap agrees exactly
with independent gather-and-transform arithmetic. No query/source-neighbor labels
entered PCA and no sparse/common quality gate selected the dimensions. This fixes
the prior12M PCA comparison's360K-versus60K update-dose mismatch. All sparse/raw12M/
full/source-distance scoring is registered. The14.95GB replacement maps plus1.152GB
rotation controls passed a76.619GB budget against76.863GB free, including24GiB
minimum reserve and6GiB training/report allowance. GroupB ensemble materialization
still requires a separate storage action; its individual heads are already reserved.

Actual64-query student12D quality is15.9766%B250 for mixed precision and16.1133%
for strictFP32 (original2048 is16.0319%). Matching measured projection medians are
0.210975ms mixed and0.241813ms strict. The student's PCA4 is a negative result:
full B15/B250/B2000/B103817 =0.863/6.751/23.519/78.327%, below original4D heads on
B250. Raw12M student PCA4/PCA6 B25018.001/23.473%; their teacher PCA counterparts
are27.770/32.018%. These losses are retained, not hidden by the student's12D gain.

A compact student inference package removes only unused initialization-template
weights and is56,761,379bytes; every model tensor equals the original113.45MB
checkpoint. A separate GPU benchmark is queued for composed student/12M60K PCA4/6/8
serving, with2048/bulk exact replay and independently scored actual64-query policies.
Compact-package warm restore and PCA-call latency are not borrowed from older runs.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/upstream-full-envfix-qualified.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/pca-cache-reconstruction-proof.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/pca-cache-eviction.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/pca-phase2-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/pca-phase2-built.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/jobs/benchmark-pca-phase2-serving.json`.


### 07:52 UTC — Derived-distance registry race repaired

The original derived-distance queue exited at07:41:59UTC with a KeyError for the
replaced upstream CPU baseline. It held an old list of registry keys across a
long student score, then reread the now-updated registry for a later key. The
student source-distance score completed; pending jobs were delayed, not corrupted.
Systemd confirmed MainPID0, Resultexit-code, ExecMainStatus1. The replacement queue
reads each name/spec pair from one consistent JSON snapshot per scan, retaining
all score/failure gates and frozen scoring math. A new32GiB/4CPU unit resumes
pending work; original failed unit/source and a diagnosis receipt remain. The
health registry distinguishes diagnosed termination from unexpected inactivity.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-queue-v1-diagnosis.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/derived_distance_queue_v2.py`.


### 07:56 UTC — Composed PCA serving measured; matching lookup benchmarks running

The second PCA benchmark passed exact2048-query and two16384-row bulk replays for
all six maps;64-query repeats and permutations also agree. Student PCA4/6/8 mixed
CPU-to-CPU64 medians are0.22130/0.22014/0.21686ms, strict0.25999/0.24925/0.24990ms.
The compact student model plus PCA metadata is56.767MB. Matched12M60K ensemble
PCA4/6/8 mixed medians are0.60800/0.60793/0.60868ms; strict0.66242/0.66149/0.66073ms,
package plus PCA170.096MB. These measurements include the composed output transform;
they do not include map lookup, source-vector gathering or reranking.

A second exactCPU lookup benchmark now covers all six actual strict64-query PCA
policies plus the student12D strict64 endpoint. It uses the same256 query IDs,
B250,4CPU workers and source-rerank procedure as stage1, with a fixed shuffled
case order. Each benchmark checks candidate-ID parity against the corresponding
source-distance result when available; the reporter also verifies reranked mean
distance equality later. This removes the previous PCA query2048/latency64 policy
mismatch for these new models. Cold-cache guarantees and optimized ANN/cuVS
performance remain outside this diagnostic benchmark; separately measured component
sums will not be called observed end-to-end timing.

The student's original2048-query full source-distance direct15 ratio is1.488078,
reranked15-from250 ratio1.172231, and5%-radius reranked coverage32.0866%. Teacher
values are1.408914/1.138418/43.8835%. Thus lower serving cost trades away teacher
quality across distance and candidate recall. Student PCA6 full B25010.7357%
(versus15.2962% teacher PCA6), B200030.5957%, broad fraction81.2956%; these are
retained outcomes rather than promotion signals. Actual64 quality remains separately
bound to the serving policies.

All health checks currently show no unresolved failures or unexpected inactive
workers. New long-lived CPU units have48h service limits but retain the shared
absoluteOct3 01:49:58UTC authority deadline, avoiding an incidental earlier40h
service cutoff. GPU training continues the shifted shared3x4 control.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-pca-phase2-serving/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-v2-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-quality/2m-s1-frozen-trunk-ensemble12-ridge-rawfull/score.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/health.json`.


### 08:14 UTC — Controlled ensemble distillation released; observed frontier report added

Three prospective20K-update controls are queued after the shared-network and new
independent-ensemble-seed controls:12D head-only regression,12D full-network
regression, and4D full-network regression to the existing TEACHER PCA4 map. The4D
initial output folds teacher PCA into the ridge head; this is distinct from earlier
PCA fitted on student outputs and has its own zero-update sparse baseline. New
objectives reset AdamW/scaler/sampler explicitly. All arms use originalFP16 inputs,
4096-row batches, LR1e-4, weight decay0.01, gradient clipping1, the same fixed
sampling stream, FP16 trunk withFP32 head/loss, and teacher-covariance-whitened MSE.
Whitening affects training residuals, not the stored output metric. The primary
endpoint is fixed20K;5K teacher-function diagnostics do not select a query-scored
checkpoint. Overflow retries retain the sampled batch and count only successful
optimizer updates. Each arm must pass retained64-step exact resume qualification.

Preparation checked every one of the2M input rows against its recorded corpus ID,
verified all teacher target/calibration provenance, and took70.752s. Distillation
updates use1.95M rows;50K disjoint from the original ridge calibration are held out
only from the new regression updates. Those rows were seen in graph pretraining,
so their teacher-function error is explicitly not unseen-source quality. No
query/source-neighbor labels or fresh confirmation targets enter fitting. CPU
validation agrees with an independent Mahalanobis-loss expression and central
finite-difference gradients in4D/12D; folded4D output differs from independent
teacher-PCA composition by at most6.65e-8 on64 actual feature rows. All three
teacher training costs remain inherited; new regression/preparation costs are
additional. Full maps require a later storage release, with no favorable-quality
gate deciding which20K arms get reported.

A live observed-frontier report now binds actual64-query full-corpus quality to
its own CPU-to-CPU projection timing, exact query-policy lookup measurements,
coordinate bytes, source-distance quality, and inherited neural training stages
where available. Four two-axis dominance views match an independent ascending-cost
sweep.40 endpoints currently qualify; pending projected64-query scores and missing
axes are explicit. These are point-estimate development frontiers, not statistical
or independently confirmed dominance. Multi-metric views retain B15/B250/B2000,
broad fraction recall, source macro and radius correlation. Native full-density
64-query endpoints and ensemble replication remain required before final claims.
Reranking I/O is reported but excluded from dominance because cache/order effects
are large. Component timing sums are not observed end-to-end latency.

The new exactCPU lookup measurements show why projection speed alone is insufficient:
student12D strict64 lookup38.72ms versus the earlier2M/12M60K ensemble observations
36.30/32.00ms, despite the student's faster projection. Matched12M60K PCA4/6/8
strict64 lookup is4.06/5.99/9.97ms, while student PCA4/6/8 is4.47/9.01/11.06ms.
These are concurrent-load warm observations, not causal isolated timing effects.
The dose-matched ensemble's original2048 full B250 is13.4766/17.3438/20.1074% for
PCA4/6/8; student PCA8 is12.7116%. Actual64-query quality continues separately.

All three shared-network12D controls finished60K and their full maps finished in
289.543s as a shared-I/O group. Dense and block-normalized scoring is pending behind
registered work. The savedCPU UMAP full projection remains live, at about2.57Krows/s
through4.59M rows; the earlier10-hour projection estimate remains provisional.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distillation-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distillation-data/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distillation-cpu-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-distillation-training-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/observed-frontiers.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/observed-frontiers-validation.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/RETRIEVAL_COSTS_V2.md`.


### 08:18 UTC — Reference-only storage precision hypothesis recorded

A separate prospective experiment will retain all12 coordinates but store the
normalized reference map inF16 instead ofF32, with unchangedF32 query outputs.
Prescribed parents are2M60K,12M60K,12M360K independent ensembles and the frozen
12D student. This could halve reference payload to24bytes/row without removing
PCA directions. It is distinct from earlierFP16-output-head tests, which changed
network arithmetic and rounding before normalization. No quality advantage is
claimed yet. Every parent gets raw12M/full/source-distance scores; unchanged actual
mixed/strict64 query views are independently scored and must hash-bind to the old
projection timing. ExactF64 tie handling is retained and F16 inputs require a
brute-force oracle qualification before release.

The four new full arrays require9.966GB, so implementation waits for a concrete
storage-accounted release. Existing derivedPCA caches may be evicted only after
all consumers finish and exact reconstruction is proved. Serialized payload savings
do not imply smaller exactCPU cKDTree memory, which currently converts input toF64.
Lookup/tie costs and reranking remain separate axes. No fresh confirmation is used.
The live frontier arithmetic validation now retains its input report snapshot
(42 actual64-query endpoints at snapshot time) so later report updates do not erase
the evidence for the independent ascending-cost check.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-quantization-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/observed-frontier-validation-input.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/observed-frontiers-validation.json`.


### 08:20 UTC — Precision-training scope repair and pending-trainer regression audit

The seed1 FP32-output-training continuation failed before updates with the same
Python local-end scope error previously repaired for source-KL. Its4.372s failed
GPU stage and original code-v3/job remain. Code-v6 differs from code-v3 only by
adding end to the run function's global declaration. Both prescribed precision
seeds now use versioned scopefix jobs at their original queue positions; no loss,
precision, graph, sampler, optimizer or hyperparameter change was made. The
retained64-step exact-resume qualification remains mandatory. This is an
implementation failure, not a negative training-quality result.

A symbol-table audit of all seven distinct currently pending trainers found no
remaining instance of this particular module-end/local-run bug. It is a targeted
regression check, not a general static-correctness claim. Original failure is
diagnosed in health reporting. Independent ensemble seed4 continues its current
segment before the repaired precision-control job can take the next GPU lease.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/2m-s1-d4-trainfp32head120k/diagnosis.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-scope-fix-release.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/queued-trainer-end-scope-audit.json`.


### 08:23 UTC — Repaired precision-control GPU qualification passed

Seed1 code-v6 retained64 updates from60K and passed its exact next-update model,
optimizer, scaler and sampler replay. Training is now beyond66K; seed2 remains
queued and must pass its own qualification. No quality result is available yet.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-scope-fix-qualified.json`.

### 08:37 UTC — Reference-only F16 storage qualified; shared-network full results arriving

A prospective reference-storage experiment will cast four existing12D full maps
(2M60K ensemble,12M60K ensemble,12M360K ensemble, and frozen-trunk student) toF16,
after existing normalization. Their2048-query and actualmixed/strict64-query F32
outputs remain byte-identical. This isolates storage rounding from the earlier
network-head precision experiment. Serialized reference payload falls48→24bytes
per row; exactCPU trees still useF64, so no indexRAM or query-runtime reduction is
claimed. Six independent brute-force cases passed for F16 references/F32 queries,
including continuous, integer-tied and collapsed maps, budgets15/250, deterministic
candidate selection, expected-tie recall and identity exclusion. The actual
source-distance scorer's ExactMap file is byte-identical to the qualified copy.

All four prescribed maps and all three query policies will be independently
scored for raw12M/full retrieval and source distances. The materializer verifies
every stored coordinate in a second traversal and binds inherited serving costs
to unchanged query hashes and original timing receipts. No quality result exists
yet. Frontier reporting now accepts an explicit reference dtype/payload instead
of assuming every coordinate isF32.

Storage gating is explicit:15 fully scored4D FP32-head full caches (26hardlinks,
24,916,021,920bytes) are undergoing full GPU byte reconstruction. Original2Mseed1,
all12D parents, checkpoints, scores and exact same-row diagnostic slices remain.
An earlier preparation command included a nonexistent dose120Kseed2 full cache;
it failed before queue registration or deletion. The corrected audit names only
existing completed maps. Eviction is separate and requires successful proof,
completed consumers and a final open-file audit. The new9.966GB storage study also
reserves native4D/12D maps, groupB individual/ensemble outputs and8GiB operational
space; distillation/fullPCA outputs require a later storage audit.

Meanwhile full103.8M development scoring completed for the joint12D single-network
control (B15=1.2402%,B250=9.9740%,B2000=32.3047%,fraction=85.3125%,radius rho=.68431)
and same-negative shared-trunk3×4D control (1.3216%,9.8177%,32.1322%,85.2995%,rho=.68152).
These compare with21.6602%B250 for the independent three-network2M ensemble and
16.0319% for its frozen-trunk ridge student. These are fixed2048-query endpoints,
one fit/group each; actual64 costs and independent replication remain separate.
Increasing output dimension or splitting its loss alone has not reproduced the
ensemble's narrow retrieval improvement.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-f16-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-f16-oracle.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-audit-plan-v2.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-full-evaluation/`.

### 08:42 UTC — More reconstruction-qualified space and downstream replication automation

The six phase2PCA full arrays (student4/6/8D and matched12M60K ensemble4/6/8D)
passed exact whole-header/coordinate regeneration in48.628s. All18aliases had
completed raw12M/full scores; every registered source-distance endpoint and all
stage2lookup benchmarks had completed. The final pendingGPU/open-file checks
passed and the derived caches were evicted. Their12D parents, PCA fits, query
arrays, sparse/calibration panels, candidate IDs and score receipts remain.
Restore using the recorded CPU command;14,948,612,768 logical bytes were reclaimed.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/pca-phase2-cache-reconstruction-proof.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/pca-phase2-cache-eviction.json`.

The groupB pipeline now waits for the prescribed three new full-head projections,
then builds the identical training-calibrated12D ensemble, registers sparse/raw12M/
full/source-distance scores and queues its own actualmixed/strict64 serving replay.
It reuses frozen groupA materialization/benchmark code. PCA4/6/8 remains a separate
pending storage-gated stage; the pipeline receipt does not imply that all
replication analyses are complete. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/groupB-ensemble-pipeline-release.json`.

All three fixed20K distillation arms and the zero-update teacherPCA4 initialization
now have an automatic full-corpus publication hook once their training finishes.
It projects every prescribed endpoint irrespective of sparse quality and reserves
13.288GB plus other pending outputs and the24GiB minimum reserve. Sparse training
exports are50K calibration rows only, so no shared-int8 common-reference score is
inferred. Actual64 distillation serving still needs its own later benchmark.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/distillation-full-publication-release.json`.

The shifted-negative shared3×4D control finished full scoring: B250=9.8861%,
fraction-budget recall=85.5501%,radius rho=.70734. Narrow retrieval remains similar
to the joint/same-negative single-network controls, while local-radius correlation
is somewhat better. This is one development fit; no replicated improvement claim.

### 08:46 UTC — Quantized references built; exact-cache eviction and diagnostics verified

The15-map GPU proof passed every original header/output byte in535.283s. Final
consumer/hardlink/open-file checks passed;26derived full-map links were removed,
freeing24,916,131,840 observed filesystem bytes. All45 existing same-row diagnostic
records retained identical numeric values and score hashes after switching
removed caches to their exact saved query-row slices. Original data/models and
all scores remain. The new restore registration uses the active leasedGPU queue.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-eviction-v2.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/fp32-head-cache-eviction-diagnostic-validation.json`.

The four prescribed reference-onlyF16 maps then built successfully in73.950s,
including full independent cast verification, hashing and publication of all12
query-policy views. Raw12M/full/source-distance scoring is now queued/running for
every view. First available raw12M2M-ensemble contrast: B15−.06510pp,
B250−.15299pp,B2000 unchanged within precision,fraction−.00651pp. Full-corpus and
actual64 results are pending; this is not yet a storage-frontier conclusion.
Actual strict64 exactCPU lookup/source-rerank benchmarks also run for all four
quantized maps, using the same256 development query IDs as earlier measurements.
EarlierF32 costs are not contemporaneous randomized runtime controls. No F64
indexRAM saving or end-to-end latency improvement is inferred from smaller files.

GPU precision training has resumed beyond108K updates. GroupB and distillation
remain queued with automatic downstream publication. All monitored services are
healthy or completed with receipts; prior diagnosed failures remain visible and
there are no new unresolved failures. Available research-volume space is about
68GiB, with the24GiB reserve and pending-output allowances retained. Confirmation
queries remain unused.

Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-f16-built.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/REFERENCE_STORAGE.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-storage-plan.json`.

### 09:10 UTC — Precision intervention correction; covariance rescaling yields a new lead

**Correction of the08:23/08:46 precision-training interpretation:** the completed
seed1 scopefix model is not a valid FP32-output-training intervention. The4D
initialization builder replaced the intended PreciseOutputLinear with ordinary
Linear. Model, optimizer, scaler and sampler at120K are all exactly equal to the
existing graph-only dose control. The prior CPU oracle tested the layer directly;
the GPU resume test verified reproducibility but not the intended assembled-model
precision. Original runtime and score receipts remain, with explicit invalidity
in candidate reports; queuedseed2 was superseded before it ran.

Code-v7 preserves PreciseOutputLinear through the dimension-specific builder.
A new integration oracle verifies identical initialization, assembled-model dtype,
manual FP32-head outputs and all gradients. Every GPU segment checks the actual
loaded4D model on64 real canary inputs: trunkF16, headF32, exact manualFP32head
agreement, and a nonzero difference from the ordinaryF16head. The correctedseed1
passed this check and its64-update exact-resume pilot. Its first64 learned-update
state now differs from the oldF16 trajectory while the graph sampler state is
identical. It restarts from the prescribed60K parent with optimizer/scaler/sampler
preserved. No quality improvement is claimed yet. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-builder-v7-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-builder-v7-qualified.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/experiment-validity.json`.

The new covariance-power diagnostic asks whether existing weak12D axes contain
useful local information. It fits one covariance basis per model on the same50K
training IDs and tests fixedalpha0,0.5,1 with eigenvalue floor1e-4 of the largest.
Alpha0 is independently scored rotation/centering, alpha1 clipped whitening.
All12axes remain; rank equalization itself is not evidence of quality. Joint12D
and independent2Mensemble each get all three transforms and2048/mixed64/strict64
query policies. Sparse geometry is scored separately. The6reference variants use
only one576MB raw12M cache at a time; every byte is regenerated and all readers
finish before that cache is evicted. No confirmation is accessed.

For joint12D, raw12M2048-query B250 rises25.9375→31.4518%, B15=3.4115→6.0352%,
B2000=62.6042→64.3132%, fraction=84.0332→84.1439%, and radius rho=.6967→.76115.
The actualstrict64 whitening result is31.4225%B250 and rho=.76237. This supports
useful lower-variance coordinates, but still requires full-density checks. The
ensemble rescaling arm is still scoring. An explicit full follow-up plan now
prescribes all6transforms, with bounded one-map-at-a-time storage and exact
composed serving tests; implementation/publication remains pending. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_POWER.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-release.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-full-plan.json`.

The reference-onlyF16 experiment now has actualstrict64 full-density results for
the2Mensemble: B250=21.31185%, versus21.62435% withF32 references (−.3125pp,
conditional query95[−.4526,−.1725]pp). At the same24serialized bytes/row, existing
PCA6 strict64 reaches15.3190%. F16 storage therefore preserves much more narrow
retrieval than removing half the dimensions here; the12D exactCPU index retains
higher runtime memory/search cost, so this is not dominance across every axis.

Single-network serving qualification completed for all3shared controls, with
compact56.76MB packages and approximately.201–.203ms mixed64 or.233–.240ms strict64
CPU-to-CPU calls. New policies are being independently scored. GroupB ensemblePCA
and fixed distillation serving/publication now have automatic pipelines. The
native output names in pending distillation storage accounting were corrected in
an archived v2 publication release before any full distillation job was released.

### 09:36 UTC — Weak-axis ablation, full-density whitening pipeline, and matched precision publication

The full covariance-power follow-up is now running, with all six prescribed
joint/ensemble × alpha0/0.5/1 variants. Each map gets its own2048/mixed64/strict64
queries, full retrieval,2048/strict64 source-distance scoring and strict64 exactCPU
lookup timing. One4.983GB full-reference array is retained at a time. It must
match every byte of the earlier12M overlap, pass independent full-array
reconstruction, and finish its consumers before eviction. Original parents and
fits remain available for restoration. The first jointalpha1 map passed overlap,
whole-map and composed serving checks: mixed64=.23250ms, strict64=.26487ms.
Strict64 exactCPU lookup measured12.9117ms median; full quality is still pending.
Alpha0 lookup is also prescribed because an orthogonal rotation can alter an
axis-aligned tree's runtime without changing Euclidean distances. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-full-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_POWER_FULL.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/RETRIEVAL_COSTS_COVARIANCE.md`.

The raw12M covariance sweep completed. Whitening the independent ensemble is
negative for narrow retrieval: B250=37.2819→36.8262→33.1120% foralpha0/0.5/1;
alpha1 strict64=33.0632%. Joint12D behaves differently: its training covariance
has only four dominant eigenvalues and eight below the fixed1e-4max floor.
Whitening therefore does not create an isotropic12D representation. Sparse
joint effective rank goes3.540→4.729, with RNX.31767→.31506; improved retrieval
is not a universal geometry improvement.

A prescribed4/6/8D truncation ablation now reuses the exact jointalpha1 basis and
floor, without refitting. All nine raw12M query-policy views completed and their
small reference caches were exactly reconstructed before eviction. With2048
queries, B250 is25.3288/27.9655/29.7949/31.4518% for4/6/8/12 retained axes;
radius rho=.69534/.72781/.74859/.76115. Compared with4D, the12D gain is6.1230pp,
conditional query95[5.6836,6.5495]pp and eight-source macro gain5.9074pp. Every
adequately represented source improves. Actualstrict64 B250 is25.3581/27.9785/
29.7591/31.4225%. This supports useful weak-axis information beyond rescaling
only the dominant four coordinates. It is still one trained network on exposed
development queries; full-density truncation and independent model replication
remain necessary. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-truncation-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_TRUNCATION.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/covariance-truncation-contrasts.json`.

Corrected precision-training seed1 reached120K with all assembled-model checks
passing. A frozen publication release now prescribes both corrected seeds and
both matching120K graph-only dose controls at identical original-value inputs,
FP16trunk/FP32head inference,16384reference/2048query calls, plus ownmixed/strict64
serving. The archivedseed1 dose map must replay exactly under its new matched
name. Seed2 training was moved immediately after the already scheduled groupB
seeds, before distillation, to close this comparison. Publication waits both
training endpoints and storage reservations; it is not quality-gated. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-full-release.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-full-plan.json`.

A new4D/12D whole-byte reconstruction worker was cloned and released, preserving
all prior versions. It will audit two strict-FP32 4D caches and the two completed
shared12D controls (13.289GB, nine hardlinks). Their full/raw retrieval scores are
complete; shared strict64 source scores are still finishing. No eviction has
occurred: it requires successful full reconstruction and every registered source
consumer. Original2Mseed1 precision baseline, joint12D and ensemble parents are
retained. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-audit-plan-v3.json`.

The saved upstream UMAP projection has passed16.65M/103.82M rows, about2544rows/s
for bulk calls. All GPU/CPU workers remain under the original continuous48-hour
authority, with24GiB disk reserve. Confirmation queries remain unused.

### 09:47 UTC — Full truncation publication, cache recovery, and prospective confirmation

The4/6/8D whitened-joint truncations now have a released full103.8M pipeline,
independent composed GPU serving, exactCPU lookup, paired full/source contrasts,
and cost/frontier integration. It waits for the prescribed12D strict64 full
endpoint, then processes every dimension regardless of quality. Each variant
uses one temporary1.66/2.49/3.32GB reference array and must pass whole12M overlap,
wholefull reconstruction and all consumers before eviction. The released
transform function reproduces all nine priorraw query-policy/dimension arrays
exactly. Both new services are active. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-truncation-full-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-truncation-full-implementation-validation.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_TRUNCATION_FULL.md`.

Thev3 GPU cache proof completed in424.518s, regenerating every coordinate and
header byte for two strict-FP32 4D maps and two shared12D maps. All required source
consumers subsequently completed. Nine hardlinks were removed, recovering
13.289GB observed and leaving about74GiB free. All45 regular and68 derived
same-row diagnostic records remained numerically identical. Joint12D and ensemble
parents, original2Mseed1 precision baseline, all models/query arrays/receipts and
restoration recipes remain. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-eviction-v3.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/cache-v3-diagnostic-validation.json`.

A new derived-map same-row diagnostic extends the existing4D instrument to
ensembles, sharedheads, PCA, covariance metrics and referenceF16. It compares
query-policy coordinates with the stored coordinate of the identical source row,
relative to that endpoint's self-excluded map15th-neighbor radius. This combines
call arithmetic, transform and storage differences; it is not a causal precision
ablation or a measured neighbor change. For the originaljoint12D map, mixed64
median shift/radius=.17283 (110/2048 queries above1), strict64=.08267 (20 above1).
Whitening may amplify numerical differences, so its own rows will be recorded
when full scores finish. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-batch-consistency.json`.

A prospective confirmation protocol now sets the endpoint-selection deadline at
hour32 (October2,09:49:58UTC), reserving16hours for confirmation and final controls.
It specifies original neural/ensemble/native/upstream controls, at most six
additional families selected by explicit development quality/cost budgets,
matched untreated controls, available seed/group replicas, actual64 query calls,
all9sources and paired conditional-query uncertainty. Exact endpoint identities
must be sealed before model-specific confirmation. The existing exhaustive full
source truth already includes all2304 reservedqueries; no model-specific query
coordinates or scores have been produced for them. No tuning or endpoint
replacement may use confirmation results. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/prospective-evaluation-protocol.json`.

### 10:00 UTC — Whitening survives full density; replication and saved-model64 checks released

The joint12D whitening result survives103.8M density and actual64 serving. With
strict64 queries, B250=16.1979%, a6.1719pp gain over its matching unscaled control
(conditional query95[5.7292,6.6212]pp). B15 gains2.2038pp andB2000 gains6.7936pp;
fraction recall is essentially unchanged (+.0423pp, intervalcrosses0). Composed
CPU-to-CPU64 projection=.26487ms; mixed64 gives16.0091%B250 at.23250ms.
Source-distance strict64 improves direct15ratio by.15456 andreranked15ratio
by.04853;5%-coverage rises11.9076pp versus the originalnetwork.

Against the frozenensemble ridge student, strict64 B250 is similar (+.0846pp,
conditional interval[-.7065,.8366]pp), B2000 improves1.3281pp andfraction2.6237pp,
butB15 declines.3971pp (interval[-.7259,-.0846]pp). This is a tradeoff. Observed
exactCPU lookup64 is12.912ms versus38.720ms for the student; these are separate
concurrent-load observations, not randomized timing replicates or an end-to-end
sum. Originaljoint trainingstage=1239.605s versus3403.938s of inheritedteacher
training for the ridge student. Neither is a completebuildcost. The whitening
fit uses only50K trainingIDs; freshconfirmation and seedreplication are pending.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_POWER_FULL.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-full-contrasts.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/observed-frontiers.json`.

Two additionaljoint12D seeds are now queued with unchangedcode-v4 training,
original2M support/graph and60K updates; initial/sampler seeds match the established
seed2/3 recipe. Their fixedpostprocessing prescribesalpha0 andalpha1 atfloor1e-4,
fit separately on the same50K trainingIDs. Fullprojection andactual64 serving
have automatic storage-gated release; covariance replica publication remains to
be implemented before their endpoints finish. No winningseed selection.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/joint12-replication-plan.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/joint12-replication-full-release.json`.

SavedcuML4D/12D fullmaps now automatically queue ownactual64 query projection and
CPU-to-CPU timings, with original2048 and65536bulk replay plus freshrestored64
checks. The upstreamfixed-RNG CPU baseline has an active waitingservice that
performs the same actual64 publication after its fullmap finishes, using the
exactoriginalenvironment and qualifiedowning-RNG transform contract. Native
batch/order dependence is recorded rather than assumed absent. Three matching
actual64 exactCPU lookup cases are registered. No additional fullreference copies
are needed. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/native-full64-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/upstream-full64-release.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-saved64-plan.json`.

All4reference-F16 variants completed raw/full/source/lookup scoring. Their full
headers andcoordinatebytes were independently regenerated fromretainedF32parents
in28.052s, then12hardlinks were evicted (9.966GB logical). All73prior derived
same-row diagnosticrecords remain identical; parents,queries,scores andCPUrestore
utility remain. About81GiB is free after the newtemporarywhitening maps. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-cache-proof.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-cache-eviction.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/reference-storage-cache-diagnostic-validation.json`.

The next inexpensive sufficiency test is now specified before fitting:12D PCA
andfixedGaussian readouts of the original4D-trained frozen2048-feature trunk,
each centered only ortraining-covariance-whitened with the samefixedfloor.
The existing50K trainingfeature export can be reused, but fitting must never
readensembletargets orteacherweights. This asks whether useful directions can be
recovered withoutteachertraining or a new12D training run. It inherits only the
originalsingle-trunk training, with featureexport andnewfit/projection costs
explicit. Implementation/publication is pending; no qualityresult claimed.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-unsupervised-plan.json`.

### 10:10 UTC — Four teacher-free readouts fitted; sequential evaluation released

All four prescribed unsupervised frozen-feature readouts have been fitted on the
existing50K training-only2048-feature export. SharedCPU linear-algebra fit took
1.6015s; entire fit worker5.1017s. No ensemble target, teacher checkpoint, query
coordinate orsource-neighbor label was read. Originaltrunk tensors are unchanged;
only the12D FP32output weights/bias differ. Weight-folding relativeRMSE is
2.54e-8/1.81e-8 forPCA alpha0/1 and3.85e-8/8.41e-8 forGaussian alpha0/1.
These numbers validate folding, not held-out retrieval.

The top12 hidden-feature PCs retain86.67% of calibration variance; the12th
variance is.035596 of thelargest, much lesscollapsed than the trainedjoint12D
output. None of thePCA/Gaussian12D covariance axes requires the fixed1e-4floor.
Independent checks compare PCApair distances with an SVDoracle andwhitened
pair distances with a separately constructed covariance-inverse quadraticform,
including a rank-deficient synthetic case. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-readouts-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-readouts-fit/result.json`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-readouts-fit-release.json`.

A released sequential pipeline covers all four readouts, with one4.983GB ownfull
reference map at a time. Every variant gets its own sparsepanel, raw12M andfull
retrieval,2048/actualmixed64/actualstrict64 policies, base/strictsource-distance,
compact servingbundle andstrict64 exactCPU lookup. WholeGPU byte regeneration,
all registered consumers andFD checks precede cacheeviction; fittedheads,
originaltrunk, sourceembeddings, queries andall receipts remain. Parenttraining
cost is the singleoriginal4D trunk; the earlierfeatureexport's10.24s wholeworker
can be conservatively charged asshared work without inheriting unusedteachers.

The pipeline andlookup services are active. First projection currently waits for
its storage gate (about85.89GB free required, with only about85.80GB available).
This includes native/groupB/PCA/distillation/correctedprecision/jointreplication
promises and24GiB reserve. Existingcovariance/truncation scores andseed6 GPU
training continue; no newreadout quality score exists yet. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-pipeline-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/FROZEN_FEATURES.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-features-plan.json`.

The jointalpha0 full rotation reproduces the originalretrieval results toreported
precision, supporting the whitening comparison against its ownisometriccontrol.
Its measuredstrict64 exactCPUlookup is5.87ms, versus5.67ms forpartialalpha0.5
and12.91ms foralpha1. More useful weak-axis weight raises lookupwork aswell as
retrieval quality. These are concurrent-load measurements; smalltimingdifferences
and the large source-rerankI/O differences remain confounded bycache/order.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/RETRIEVAL_COSTS_COVARIANCE.md`.

### 10:19 UTC — Joint-seed whitening follow-up fully automated

The remaining covariance publication forjoint12D seeds2/3 is now implemented and
released. After both prescribed fullparents andactual64 bundles exist, the
publisher binds their exactreceipts into immutable raw12M/sparse plans. It fits
alpha0/1 transforms using the originalfixed50K trainingIDs and1e-4 floor, then
binds those fit hashes into the full103.8M follow-up. Owncomposed64 GPU serving,
base/strictsource-distance, exactCPU lookup, whole-byte proof andconsumer-checked
cacheeviction follow automatically. Numeric covariance fit/apply andregeneration
functions are unchanged from the qualifiedfirstseed workers. No qualitygate,
newtraining-support draw orconfirmation is introduced.

The replication report separates exploratoryseed1 fromprespecifiedseeds2/3.
It will report within-seedalpha1minusalpha0 effects, replication-only means and
all-three means. Query resampling averages eachquery's effects acrossfixedmodels
before bootstrapping; it does notflatten seed×query observations. Seed means,
standarddeviation andrange remain separate fromconditionalquery uncertainty.
Cost/frontier joins inherit eachreplica's owntrainingstage. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/joint12-replica-covariance-workflow-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/JOINT12_REPLICATION.md`,
and `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-joint12rep-plan.json`.

The native64 qualification worker was versioned before anynative64 job had been
released: an optionalzero-padded query diagnostic was removed because all-zero
vectors lie outside the nonzero cosineinput contract. Allactual64 repeats,
permutation diagnostics, original2048 and65536bulk replay, andfreshrestored64
checks remain. Originalv1 code/manifest ispreserved; healthnow usesv2. This is a
pre-execution qualification correction, not an observed nativefailure. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/native-full64-release-v2.json`.

Full truncation now has4D strict64 B250=9.9154% versus12D16.1979%. The6D base2048
result is12.3242% andmixed64=12.2428%; strict64 and8D arepending. These extend the
weak-axis finding beyond the12M diagnostic, but no smaller-map finalfrontier is
claimed before the remaining policies andcosts finish. Thefrozen-feature pipeline
remains live andstorage-gated while prior ephemeral maps finish; groupBseed6
training andCPU scoring continue. Confirmation remains unused.

### 10:29 UTC — Fixed covariance-floor sensitivity launched with automatic full follow-up

Three development-only floor settings (1e-3, 1e-5, 1e-6 times the largest
training eigenvalue) now reuse the exact original joint12D mean, eigenbasis and
eigenvalues at alpha1. The existing 1e-4 setting is the control. This changes
maximum axis amplification from about31.6 through1000 without retraining or
query-based fitting. The independently queued seed2/3 replication remains on
its original1e-4 protocol. An inverse-covariance quadratic-distance oracle on
actual query coordinates passed for allfour floors, and replay of the original
floor reproduced allthree existing query policies exactly.

The weaker1e-3 amplification has already scored on raw12M: strict64 B250=26.882%
versus31.423% at1e-4; base2048=26.868% versus31.452%. The stronger floors are
pending. These are development diagnostics, not full-density frontier claims.
Allthree new settings automatically receive full103.8M scoring, ownmixed/strict64
GPU serving, source-distance diagnostics and exactCPU lookup regardless of raw
quality. That bounded5GB workspace starts after original covariance and
truncation studies complete; pendingprecision/jointreplica maps and24GiB reserve
are accounted. Every derived fullcache requires exactwhole-byte reconstruction,
allconsumers complete, andopen-file audit beforeeviction.

An initial preparation script had an unmatched parenthesis, so no worker/plan
was created; the shell nevertheless launched a unit which exited2 for missing
worker. The terminal user-unit journal was inspected and preserved. The
corrected preparation, compilation andindependentvalidation succeeded before
launching a separatev2unit; no experiment was retried orlost. Diagnosis:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-floor-startup-diagnosis.json`.
Study evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-floor-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-floor-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-floor-full-workflow-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/COVARIANCE_FLOOR.md`.

GroupB's three training seeds have finished60K andtheir fullprojection job has
finished; ensemble/PCA consumers are advancing. Correctedprecision seed2 is
now72,064/120,000 updates. Fulltruncation6Dstrict64 B250=12.4707% versus
4D9.9154% and12D16.1979%; 8Dfull results remainpending. Frozen-feature evaluation
is still storage-gated. GPUleases remainheld, CPU scoring islive, andmodel-specific
confirmation remains unused.

### 10:34 UTC — Floor sweep complete; confirmation neural inference qualified on development only

Allnine raw12M floor-policy views finished. With strict64 queries, B250 at
floors1e-3/1e-4/1e-5/1e-6 is26.8815/31.4225/33.8932/31.0579%. Relative to the
existing1e-4 control, 1e-5 gains2.4707pp (conditional paired-query95%
[2.0182,2.9526]); 1e-6 changes−0.3646pp [−0.9928,0.3320]. B2000 at1e-5 is65.6901%
versus64.3587%, while1e-6 falls to62.3372%; fraction-budgetrecall similarly falls
from84.1536% to82.6693% at1e-6. Amplifying weak axes therefore has a measurable
limit on this development instrument. These intervals condition on the same
trainedmodel, and do not establish seedreplication or freshconfirmation. Allthree
newfloors retain their prespecified fullcorpus follow-up. Rawcaches were evicted
only afterwhole-byteproof andallscores; fullpipeline is live waiting forprior
covariance/truncation temporarymaps.

A reusable frozen neural inference module now explicitly binds checkpoint or
compactbundle, arithmeticpolicy, normalization, andPCA/covariancefit hashes.
Itsdevelopment-only GPU qualification passed all15cases: original2M4Dseeds1/2/3,
2M/12M60K/12M360K ensembles, frozenridge student, PCA4/6/8, full12D covariance
mixed/strict64, andcovariance-truncated4/6/8. Each reproduced all2048development
coordinates exactly in32actual64calls, plusrepeat/permutation checks; workerwall
was4.428s. This qualifies implementationbranches, notcandidate selection. It did
notopen confirmation inputs/truth. Thefuture confirmation worker must still
require a sealedendpoint manifest, andnative/upstream inference needs separate
adapters. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation_neural_inference.py`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/neural-inference-development-qualification-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-confirmation-neural-inference/result.json`.

Queue audit found about908,872 currentlypublished remainingtraining updates,
plus~8h estimated nativefullprojection anddynamicfollowups. A conservative42ms
pertrainingstep alone is10.60h, withabout23h untilhour32selection. These are
scheduling estimates, notmeasured completion promises; prospective smallsupport
continuations addwork. The twoexistingnativefull jobs were moved afterfixed
jointreplication/distillation, ahead ofremainingcoverage/smallsupport/sourceKL,
to protect the essential savedmodel comparisons. Jobcontents, budgets and
shortbenchmark preemption areunchanged. Audit:
`gsv:/data2/latent-basemap-research/frontier-20261001/queue-priority-audit-1034.json`.
Full8Dtruncation base2048 B250 is14.2546%; actual64policies stillpending.
GPUtraining/CPUevaluation continue; no confirmation endpoints havebeensealed.

### 10:42 UTC — Confirmation metric core matches archived full-corpus development scores

The query-agnostic CPU metric core passed independent brute-force checks on
quantized and completely collapsed maps: expected recall over exact ties,
deterministic distance/global-ID candidate ordering, and query identity exclusion.
It then reproduced archived results exactly for 32 development queries against
all 103,816,750 reference rows: all four recall budgets, map radius, selected250
candidate IDs, and every source-distance array. The seeded random250 control
matched all2048 archived development queries. Qualification took104.03s and used
no confirmation inputs or truth. A separate unequal-source-size example checks
that the paired bootstrap averages source means equally; an undefined source
is retained explicitly instead of silently dropped.

Draft neural projection and CPU evaluation workers now require a sealed endpoint
manifest before reading model-specific confirmation inputs. The missing-seal
check rejects execution. Their numerical cores are qualified; the production
wrappers are compiled but deliberately unreleased and have not run on fresh
queries. Native/upstream adapters, manifest selection/sealing, reference-cache
restoration, execution orchestration, and final comparison reporting remain.

The sparse geometry population is now explicit before fresh inference: mutual
neighborhoods among all2304 source-balanced confirmation queries, at k=5/15/50/
150/500, with source vectors normalized in FP64 and each map's own actual64
outputs. RNX uses the existing declared log-k trapezoid. Effective rank and exact
collapse describe these query outputs; they do not estimate corpus-wide collapse.
Absolute rank scores must not be equated to the old1800-reference development
panel. Full-corpus recall budgets, query selection, and endpoint-selection rules
are unchanged. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/metrics-development-qualification.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/contract-missing-seal-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/geometry-definition.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/implementation-readiness.json`.

Storage has released the frozen-feature pipeline: its first PCA12 alpha0 map
has been projected and is entering CPU scoring and actual64 benchmarking.
All strict64 truncation recall results are now available: B250 at4/6/8/12D is
9.9154/12.4707/14.3848/16.1979%. These use the same original joint12D model and
training-calibrated whitening basis. Wider outputs retain a retrieval benefit;
they also require more bytes per reference row. GPU and CPU services remain
active with no unresolved failure in the health receipt.

### 10:47 UTC — Saved-UMAP confirmation adapters prepared; second ensemble begins full scoring

Prepared explicit saved-model inference adapters for cuML4D/12D and upstream4D.
The cuML adapter uses the dimension-specific saved codec and restores the2M raw
training inputs to GPU memory. The upstream adapter uses its original Python
environment and the exact previously qualified owning-layout-RNG functions,
including the assertion that the native search RNG remains unchanged.

A frozen health hook now waits for each baseline's full-reference actual64
endpoint, then automatically runs development-only qualification: all2048 query
outputs must match across32 actual64 calls, with repeat and fresh-restore checks.
Native qualification uses the GPU queue and leases; upstream uses a separate
bounded CPU service. These adapters have compiled but are not yet qualified,
because the required baseline endpoints are still being produced. Draft fresh
projection workers require both a sealed endpoint manifest and the qualification
receipt. No fresh confirmation job has been released. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/saved-inference-qualification-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/implementation-readiness.json`.

Upstream full projection is live at26.21M/103.82M rows, with observed throughput
about2469 rows/s. The remaining77.60M rows imply roughly8.7h at that rate, before
actual64 qualification/scoring; this is an estimate, not a completion promise.
The GPU is proving reconstruction of the first frozen-feature full map while
CPU scoring advances through groupB PCA outputs. The first groupB ensemble
full-corpus2048 result has B250=21.6764%, close to groupA's21.6602%. Its actual64
policies and paired comparisons remain pending, so this is preliminary support
for replication across independently trained groups, not a new serving-frontier
claim. All truncation maps have completed their required consumers and exact
reconstruction proofs. Health reports no unresolved failure.

### 10:52 UTC — Ensemble gain and wide-budget cost both replicate in group B

Added a paired replication report that verifies score and per-query hashes,
checks identical query/source-truth identities, and compares each ensemble with
the per-query mean of its own three constituent models. It also compares groupB
with groupA and each PCA dimension with its own full12D ensemble. Query bootstrap
intervals condition on these fixed models; seed/group variation and the single
shared training-support draw remain separate.

At full103.8M density with original2048-query calls, groupA gains12.1973pp B250
[11.5061,12.8375] over its constituent mean; groupB gains11.6970pp
[11.0753,12.2765]. B2000 gains are14.1363pp and14.1374pp. The widest-budget
tradeoff also repeats: fraction-budget recall changes−0.9277pp
[−1.3683,−0.5164] forA and−1.0015pp [−1.4095,−0.5956] forB. GroupB minusA B250
is+0.0163pp [−0.7196,+0.7911]. This supports replication of the narrow-retrieval
benefit and its broader-neighborhood cost across two independently initialized
and sampled network groups; it is not a support-draw generalization claim.

Queued matched mixed/strict actual64 benchmarking for groupB's three individual
heads using the previously qualified single-network worker. This adds query
outputs and compact inference bundles while sharing existing reference arrays.
A new exactCPU lookup queue covers groupB ensemble12D, PCA4/6/8, and the three
strict64 individual controls, using the unchanged256-query/four-worker protocol.
Costs join their own projection receipts; concurrent-load/cache limitations and
separate source-reranking timing remain explicit. Reports are integrated into
health and observed-frontier updates. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/ENSEMBLE_REPLICATION.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/ensemble-replication-contrasts.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/jobs/benchmark-groupB-individual-serving.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-groupB-plan.json`.

GPU training has resumed correctedprecision seed2 at108,064/120,000 updates.
The fullCPU scorer is evaluating groupB strict64 ensemble queries. The new
lookup service is live, health has no unresolved failures, and confirmation
remains sealed-off pending endpoint selection.

### 10:56 UTC — Article review closes global-distance and sparse-region confirmation gaps

Revisited the measurement, research-summary, baseline-combination and scaling
articles. The existing text distinguishes sparse-panel geometry from full-density
retrieval, source-neighbor IDs from distance quality, rank preservation from
human relevance, and local-radius correlation from global distance ordering.
The current campaign's ensemble replication reproduces the same kind of metric
tradeoff: stronger narrow retrieval with weaker fraction-budget retention. The
articles' historical numerical results use different models/populations and must
not be subtracted from the current2048-query scores. Source articles:
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/content/explorations/measuring-quality.md`,
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/content/explorations/research-summary.md`,
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/content/explorations/baselines-and-combinations.md`,
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/content/series/01-scale.md`.

Two omissions in the unreleased confirmation wrapper were corrected before any
fresh model outputs: global distance-order correlation and source-radius-decile
breakdowns. The new fixed-pair helper samples100,000 distinct unordered pairs
uniformly from the2304 fresh queries, with seed202610011056 and identical pair
identities across models. Source and map distances use direct FP64 arithmetic;
Spearman uses average ranks. A constant distance vector is explicitly undefined.
Independent scalar-distance and rank-covariance oracles passed on synthetic data,
including exact-collapse handling. No confirmation query IDs or inputs were
needed for this validation. These pairs are dependent observations, so no naive
pair-bootstrap confidence interval is claimed.

The wrapper also reports each per-query metric across ten quantile bins of the
shared full-source-truth15th-neighbor radius. It retains the separate source
breakdown and allcounts. The original geometry definition is preserved; v2
records this prospective clarification and its reason. The worker is still
unreleased and requires endpoint sealing. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/geometry-definition-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/geometry-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/implementation-readiness.json`.

For final synthesis, preserve two scope boundaries from the articles: native12D
retrieval is not evidence about a rendered2D/3D map, and inherited training-stage
measurements with unresolved historical graph/cache costs are not complete
build-cost comparisons. The campaign continues to measure actual64 serving,
coordinate storage, exactlookup and full projection separately. GPU and CPU
services remain active; correctedprecision seed2 is in its final training segment.

### 11:00 UTC — Corrected precision seeds finish; matched full evaluation advances

Both code-v7 builderfix precision continuations completed120K updates. The
storage audit released the four-model matched full projection at a required
60.9368GB free-space threshold; the GPU is executing it. The two corrected
models and their own ordinary120K dose controls share their original60K parent,
sampler seed, training support and graph within each pair. The full maps use
the same FP16-trunk/FP32-output inference and matched2048/mixed64/strict64 queries.
No training-precision quality conclusion is available yet.

Added a dedicated report that checks these training contracts, excludes invalid
scopefix interventions, and reports within-seed effects separately from their
two-seed mean. Aggregate query intervals average each query's two effects before
resampling; seed differences and descriptive seedSD remain separate. A four-case
strict64 exactCPU lookup service is live, using the existing256-query/four-worker
protocol. Reports and exact-receipt cost joins are integrated into health/frontier
updates. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/PRECISION_TRAINING.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-contrasts.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-precision-training-plan.json`.

GroupB actual64 ensemble scores are now complete. Mixed64 B250=21.6146% with
observed projection64=0.5877ms; strict64 B250=21.6862% with0.6464ms. GroupA strict64
is21.6243% with0.6448ms. The paired strict64 group difference is+0.0618pp with
conditional query95% [−0.6610,+0.8496], so these measurements support a similar
replicated endpoint, not a speed or quality advantage between groups. The first
frozen-feature PCA12 alpha0 exactlookup has completed at18.9816ms per64 queries
and106.00s index construction under concurrent load; its full recall scores are
still queued. Lookup timing alone is not evidence that the new representation
improves the frontier.

Disk commitments remain tight. Further persistent full maps must respect the
existing native/distillation/replication reservations and24GiB reserve; completed
derived caches can be removed only after required consumers and byte-exact
reconstruction proof. No original data or checkpoints are candidates for cleanup.

### 11:07 UTC — Two CPU workers now drain the derived full-map scoring queue

The derived-map queue had32 pending scoring tasks, while the workstation had
about91GiB available memory and load near6.7 on32 logical CPUs. Replaced its
single coordinator with two cooperating workers. The numerical scorers, source
truth, budgets, tie arithmetic and output paths are unchanged. Each task claims
its output directory with an exclusive nonblocking flock, including shared raw
score aliases. A separate-process test verified claim exclusion and release.
Each worker has a24GiB memory limit and four-core CPU quota; new tasks require
at least32GiB MemAvailable. Failures remain explicit and are not automatically
retried.

Migration froze only the old queue parent, allowing its current child to finish.
The completed child's score hash was checked before retiring the old unit.
The migration receipt isPASS, the old unit is inactive with a successful result,
and both new workers are active on different groupB PCA4 query policies. No
active scoring task was canceled or duplicated. GPU training and other CPU
lanes continued throughout. The GPU is now training joint12D seed2 beyond12K
updates. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-full-pool-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-full-pool-claim-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-full-legacy-retired.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/derived-full-pool-migration-complete.json`.

A read-only persistent-storage audit now runs from health. At11:05 it recorded
56.47GB free and29.90GB remaining persistent native/joint-replica/distillation
commitments, leaving only0.80GB above the24GiB reserve before future common12M
exports and checkpoints. Existing per-pipeline gates remain authoritative; this
audit does not allocate space or authorize deletion. It tracks when matched
precision caches finish all full/raw/source/serving/lookup consumers so a later
byte-proven reclamation can recover6.64GB. Temporary covariance/feature caches
continue their existing sequential proof-and-eviction workflows. Asset:
`gsv:/data2/latent-basemap-research/frontier-20261001/persistent-storage-audit.json`.

### 11:17 UTC — Matched precision serving passes; automatic cache reclamation released

All four matched corrected-output-precision and ordinary-dose120K maps passed
their actual64 serving checks, including exact original2048/bulk replays,
repeat/permutation checks, and compact-package tensor restoration. Their strict64
median projection times were0.24336/0.25328/0.25272/0.24982ms in plan order;
quality scoring remains pending, so these establish no quality or speed win.

Prepared a frozen v4 cache plan covering four full103.8M F32 maps, twelve known
hardlinks and6,644,272,512 logical bytes. Each alias now retains an exact2048-row
same-reference diagnostic slice. The existing frozen v3 numerical worker is
reconstructing every coordinate byte under the active GPU leases, without
allocating replacement maps. At11:17 it had processed18.89M rows. Original data,
checkpoints, compact packages, query outputs and scoring evidence remain.

A released health hook waits for all twelve raw and twelve full policy scores,
eight source-distance consumers, four strict64 lookup results, the serving
receipt and seed1 dose replay check. It requires a matching whole-map proof,
rechecks hashes and all known hardlinks under registry/residency locks, and waits
for pending GPU consumers or accessible open readers before unlinking caches.
The restore registration uses the same frozen reconstruction worker and original
whole-file hashes. Synthetic missing-consumer and missing-proof guards passed;
all twelve actual diagnostic slices were independently checked against resident
maps. No caches were evicted during preparation. The hook and restoration code
are frozen by the release manifest.

GPU and both cooperative full-scoring CPU services remain active; the latter
are now processing frozen-feature readouts. Health reports no unresolved
failures or unexpected inactive services. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-precision-training-matched-serving/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-audit-plan-v4.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-state.json`.

### 11:23 UTC — Teacher-free frozen-feature result and confirmation analysis checks

The first prescribed unsupervised frozen-trunk readout, centered PCA12 without
whitening, completed full103.8M scoring for all query policies. Strict64 B250 is
15.3060%, versus9.7005% for its original4D output head: +5.6055pp, conditional
paired-query95 [4.9349,6.2403]. B15 improves2.4023pp [2.1224,2.6856] and B2000
improves2.8939pp [1.9107,3.8575], but the103817-candidate recall falls4.6549pp
[-5.2865,-4.0755]. Strict64 projection median is about0.241ms. The same model
trunk is reused and its12D linear head is fitted on50K training features without
teacher targets or another neural optimization run. It still trails the ridge
student by0.8073pp B250 [-1.4618,-0.1693], and whitened joint12D by0.8919pp
[-1.6180,-0.1399]. The other three prescribed unsupervised readouts remain
pending; this is one development seed, not fresh confirmation or dominance.
Evidence: `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-contrasts.json`
and `gsv:/data2/latent-basemap-research/frontier-20261001/FROZEN_FEATURES.md`.

Built pure confirmation analysis and a draft report that only consumes sealed,
explicit model-pair contrasts. It averages fixed model-pair effects per query
before source-stratified bootstrap, reports model-effect spread separately, and
keeps all primary recall/distance/coverage tradeoffs. Missing source groups make
the all-source macro undefined; incomplete prescribed pairs are withheld. The
0.5pp B250 practical target is reported against both point estimate and interval
lower bound. A scalar unequal-source resampling oracle, fixed-model duplication
invariance, missingness and query-alignment guards passed. A temporary synthetic
2304-query report fixture verified pending/completed behavior, source breakdowns,
model-pair aggregation and rejection of tampered score evidence. The seal gate
was stubbed only in that synthetic fixture; this does not qualify production
sealing or fresh inference. No real confirmation inputs or scores were read.

The unreleased evaluator now uses the strict all-source summary helper and
retains per-query log-k RNX area for paired analysis. Its average must equal the
existing geometry summary. No frozen numerical core changed. Manifest selection,
sealing, cache restoration and actual final assessment remain to complete.
Assets: `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/analysis-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/report-synthetic-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/implementation-readiness.json`.

The matched precision-cache reconstruction subsequently passed for every byte
of all four103.8M maps in345.685s. Reclamation still waits for CPU consumers;
no proof failure or model/reference mismatch occurred. Receipt:
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/prove-completed-precision-training-caches/result.json`.

### 11:27 UTC — Development endpoint catalog and expanded exact serving replay

Added a read-only catalog compiler for measured full-density actual64 endpoints
and the ten mandatory confirmation controls. At11:26 it held93 measured
endpoints; the three saved cuML/upstream controls are still pending. Each entry
binds its projection receipt, archived query arrays, inference checkpoint/bundle,
fixed transform, query precision, measured development quality/cost record and
current cache-residency evidence. It does not select families, seal endpoints or
read confirmation inputs. Missing cache files require explicit eviction evidence;
unsupported fullFP16 query adapters are recorded as such rather than silently
converted to another precision policy. Semantic deduplication and prescribed
family/seed/control closure remain later selection steps.

Recipe compilation exactly reproduced all15 previously GPU-qualified recipes.
Unsupported precision and altered checkpoint-digest guards passed. Released a
second immutable development-only qualification plan with74 additional supported
neural endpoints present at its snapshot, using the original unchanged numerical
replay worker. It will compare all2048 archived outputs in32 actual64 calls,
plus repeat/permutation checks. The catalog recognizes completed replay receipts
only after matching their plan, recipes, query hashes and release dependencies.
The health hook refreshes the inventory as scoring completes. Two newer scored
endpoints arrived after this frozen74-case snapshot and remain explicit pending
replay; no completion is inferred from a shared architecture.

The GPU is projecting the whitened PCA12 frozen-feature readout; both CPU full
scorers remain active, with matched precision scoring now underway. Exact
precision-cache proof isPASS, while reclamation continues waiting for consumers.
Assets: `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/development-endpoint-catalog.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/catalog-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/neural-inference-development-qualification-plan-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/jobs/qualify-confirmation-neural-inference-v2.json`.

### 11:31 UTC — Expanded inference replay passes; prospective selection guards prepared

All 74 additional development endpoints passed exact replay of all 2048 query
outputs in actual 64-row calls, with repeat and permutation checks. The released
worker completed in 19.120s. This brings the live catalog to 89 qualified
endpoints; three newer measured endpoints await replay and two old full-FP16
query policies still require their own adapter. This is implementation parity,
not independent quality confirmation. The GPU continued to the whitened
frozen-feature map reconstruction proof. Health has no unresolved failures or
unexpected inactive services.

Prepared a pure selection validator for the existing prospective six-criterion
rule: exact best development B250 under the three storage limits, two projection
latency limits, and overall. It requires all mandatory controls, all available
members of each explicitly prescribed selected family, matched controls,
evidence-bound exclusions and an explicit reason for unavailable members. A
vacancy fill must improve its stated axis against a selected comparator and be
nondominated on its declared measured axes. Family definitions remain an
explicit scientific judgment; they are not guessed from checkpoint names.

Synthetic validation passed three valid cases and rejected nine omissions or
rule violations, including dropped replicas, wrong criterion maxima, unexplained
extra endpoints and dominated vacancy fills. A draft sealer binds exact recipes,
qualification receipts, costs, restoration plans, selection evidence and worker
dependencies. It requires all primary and multiscale rank comparison metrics,
rejects existing fresh artifacts and waits for a validated confirmation
orchestrator. Its missing-selection guard passed without writing a manifest or
seal. The actual family-selection document, orchestration and full sealer
integration are not yet complete. No model-specific confirmation access occurred.
Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-confirmation-neural-inference-v2/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/selection-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/sealer-missing-selection-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/seal_confirmation.py`.

### 11:40 UTC — Confirmation lifecycle tested; matched training precision has no established gain yet

Prepared the seal-gated confirmation runner and inert launch hook. After an
actual seal, it generates exact-policy fresh queries through the leased GPU queue
(or the pinned upstream CPU environment), restores one reference group at a time,
and runs full-corpus scoring sequentially under a shared cache-residency lock.
Only arrays restored by this runner are eligible for its cleanup. It checks all
known hardlinks, preserved hashes, completed group scores, pending GPU consumers
and accessible open descriptors. Existing resident maps are retained. CPU jobs
record actual process handles and terminal receipts; failed/partial operations
are not automatically retried.

Seven synthetic lifecycle checks passed using real subprocesses, temporary
hardlinks and reader descriptors: exact duplicate job handling, changed-job
rejection, failed-child evidence, no automatic CPU rerun, resident-map retention,
open-reader detection, and cleanup of owned restored maps after matched score
completion. The first fixture used the root temporary volume and correctly hit
the24GiB free-space guard; the test was moved to a temporary directory on the
research volume, without weakening the production guard. No real map was
restored or evicted by these tests.

A separate synthetic full sealer-to-contract integration passed with ten fixture
controls. It rejected modified scorer code and changed manifest bytes after
sealing. The development inventory was stubbed only inside that test. The real
launch hook is attached to health but returns until a validated actual seal
exists; no runner service has been launched. Actual family selection, restoration
descriptors and production confirmation remain outstanding. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/orchestrator-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/sealer-integration-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation_orchestrator.py`,
`gsv:/data2/latent-basemap-research/frontier-20261001/release_confirmation_run.py`.

Both corrected precision-training seeds now have mixed64 full-corpus scores.
Against their own ordinary-dose120K continuations, mean B250 effect is
-0.10091pp, conditional fixed-two-model query95 [-0.48999,0.26855]. B2000 is
-0.07487pp [-0.71615,0.54045] and broad-budget recall +0.33529pp
[-0.13033,0.78300]. The corresponding2048-query B250 effect is -0.20996pp
[-0.61528,0.15959]. None establishes a gain; this is not an equivalence test.
Strict64 and source-distance pairs remain pending, and the invalid earlier
intervention is excluded. The numerical inference-precision gain previously
observed therefore should not be conflated with a benefit from changing training
precision. Evidence:
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-contrasts.json`.
Joint12D seed2 has finished60K and seed3 is training. GPU and CPU lanes remain
active with no unresolved failures or unexpected inactive services.

### 11:45 UTC — Direct source-PCA controls fitted without neural or graph dependencies

The frozen-trunk readout result lacks a matched direct-source linear control.
Prescribed four variants before fitting or scoring: source PCA4/PCA12, each
unwhitened and whitened with the existing1e-4 relative eigenvalue floor. Fit uses
the same50K calibration IDs, now directly verified to be a subset of the original
2M training support and disjoint from development queries. Source values are
unit-normalized inFP64 before centering and covariance eigendecomposition. All
four variants share the fit; upcoming GPU inference uses fixedF32 affine weights
and FP32 input normalization, with its own query outputs and timing.

Independent synthetic SVD, quadratic-distance and whitened-covariance checks
passed. The real fit completed in18.106s: source reads14.097s and shared CPU fit
2.312s, with process peak RSS3.052GB. The first4/12 PCs explain4.421%/9.746% of
normalized-source variance; neither retained spectrum clips at the prescribed
floor. These variance fractions are not retrieval-quality estimates. Training
canary relative errors from F32 parameters are1.82–1.91e-7 versus the F64 affine
calculation. The fit has no neural-training, graph or teacher dependency.

Released a leased GPU serving qualification for all four variants: FP64 training
canaries, independent development2048 and actual64 outputs, repeated64 calls,
permutation, fresh parameter reload and actual CPU-to-CPU timing. It does not
allocate any full map or read confirmation queries. Full raw12M/103.8M scoring,
source-distance, lookup and a sequential proof/restoration lifecycle remain to
implement and release behind storage gates. The24GiB reserve plus existing
persistent commitments currently leaves no room for another full map; the
precision caches are waiting for five remaining consumers before reclaiming
6.644GB. No storage guard was weakened. GPU training and both CPU full scorers
remain active with no unresolved failures.
Assets: `gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-fit-result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/jobs/qualify-source-pca-serving.json`.

### 11:53 UTC — Source-PCA full evaluation released behind existing workspace consumers

All four direct source-PCA serving cases passed GPU/F64 training canaries
(relative error1.09–1.15e-7), exact repeat/permutation/reload checks, and archived
both2048 and actual64 development outputs. Own64 CPU-to-CPU medians are
0.10153/0.09293/0.09241/0.09503ms in plan order. The largest64-versus2048
coordinate difference is1.78814e-7, so query policies remain separate. Timings
include finite-input and positive-norm checks, source normalization, GPU affine
projection and return to CPU; source reads are excluded. Quality is unmeasured.
Receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-source-pca-serving/result.json`.

Released the full source-PCA lifecycle and matching CPU lookup lane. Both user
services are active. The pipeline first waits for frozen-feature, covariance-floor
and joint12D-replica transform consumers to finish, avoiding competing temporary
full-map allocations. It then handles all four variants sequentially, reserves
24GiB plus2GiB operational room and pending persistent/common-map commitments,
projects original103.8M inputs in16384-row calls, and requires exact replay of
its own2048/64 query outputs. Sparse/raw12M/full/source-distance scoring uses the
existing released numerical scorers. Lookup uses the same256 development queries
and exact250-candidate protocol as the other cases.

Each temporary map must pass a second complete original-source regeneration,
including everyNPY byte, and all registered scoring/lookup consumers before
cleanup. Exact same-row slices, queries, parameters, scores, reconstruction job
and proof remain. Restore has a dedicated leased registration script. The new
reports retain paired controls and separate sharedCPUfit/source-read costs. No
full source-PCA cache or fresh confirmation output has yet been produced. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-pipeline-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-pipeline-state.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-sourcepca-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/SOURCE_PCA.md`.

During this integration, caught a receipt-schema mismatch in the new precision
cache reclamation helper before its remaining consumers completed: raw-common
completion receipts bind score.json but do not include perquery_sha256. The
original helper would require that absent field. A separately versioned helper
now verifies the score hash, checks a published per-query hash when present, and
always records the current per-query file hash. Synthetic missing-field and
wrong-present-digest checks passed. The original whole-map proof plan, worker,
release and restore path remain unchanged; health now invokes the revised
reclamation hook. No map was deleted on incomplete evidence. Receipts:
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-reclamation-release-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-reclamation-validation-v2.json`.


### 12:09 UTC — Precision comparison complete; source-distance CPU pool recovered

The matched two-seed training-precision comparison finished. Strict actual64
B250 recall changed −0.18066 percentage points, paired query-bootstrap95% CI
[−0.58110,+0.17908]; individual seeds changed +0.01953 and −0.38086pp. B2000
changed −0.11068pp [−0.74711,+0.48181]; fractional budget changed +0.33854pp
[−0.11584,+0.78292]. This does not establish a gain or equivalence; the intervals
condition on two fixed trained models on one training support. Strict direct15
source-distance ratio changed −0.0034045 [−0.0108238,+0.0048118], and reranked15
ratio −0.0003111 [−0.0043408,+0.0036231]. Original invalid-builder results remain
excluded. Receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/precision-training-contrasts.json`.

Frozen-feature PCA whitening versus unwhitened PCA changed strict actual64
full-corpus B250 only +0.00326pp [−0.30933,+0.30941], but improved B2000
+0.77799pp [+0.32878,+1.21419] and the fractional budget +0.95378pp
[+0.64128,+1.27287]. B15 changed −0.12370pp [−0.28971,+0.03906]. Source-distance
comparisons are still pending; the two Gaussian readouts are still prescribed.
Receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-contrasts.json`.

Four completed precision-training caches passed whole-map reconstruction and
all required consumers, then reclaimed6,644,301,824 observed filesystem bytes.
Post-eviction checks verified4 unchanged checkpoints,12 absent aliases and12
retained same-row/query-ID digests. All12 batch diagnostics read retained slices.
No pre/post numerical report equality claim: the completed-score set grew between
reports. Receipts: `gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-eviction-v4.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/precision-cache-v4-post-eviction-validation.json`.

Migrated source-distance scoring from one to two cooperative CPU workers with
exclusive per-task claims. The old worker finished its in-flight score before
retirement. Initial replacement launch omitted PYTHONPATH required by the frozen
scorer's data-reader import:3 tasks failed before any numerical outputs. The
covariance and frozen-feature coordinators consequently stopped and retained
maps. Original failure/log/claim evidence is archived under
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pool-environment-incident/`.
Corrected the launch environment, verified the exact data-reader import, and
explicitly retried only those import-only failures with unchanged numerical code.
Both new scoring services are active. Their initial stopped transient units were
removed by systemd, so recovery used fresh systemd-run launches, not start.

Created versioned coordinator resumes that preserve the original materialization,
scoring, reconstruction and cleanup operations. They bind retained receipts and
queued numerical-code hashes, verify both interrupted maps have3 same-inode
aliases and complete reconstruction/serving proofs, skip5 already-completed
covariance maps and1 completed feature map, and resume remaining consumers.
Both replacement coordinators are active; original failed units/evidence remain.
Recovery-assignment receipts distinguish operational supersession from scientific
completion. Assets: `gsv:/data2/latent-basemap-research/frontier-20261001/derived-distance-pool-environment-diagnosis.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pool-pipeline-recovery-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pool-pipeline-recovery-validation.json`.
GPU work continued throughout and is now projecting the full-corpus saved cuML4D
baseline. No confirmation selection, seal or fresh model outputs yet.


### 12:11 UTC — Operational recovery verified; direct-source PCA confirmation draft

Health reports no unresolved failures or unexpected inactive services. Verified
both source workers and the feature coordinator are live under the corrected
PYTHONPATH, and the numerical source scorer hash is unchanged. The covariance
coordinator completed all6 maps during verification at12:11:26, including the
retried source score and guarded cache cleanup. Remaining feature retry scores
are tracked individually; no blanket completion claim. Receipt:
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pool-recovery-live-validation.json`.

Prepared an isolated source-PCA confirmation adapter and versioned catalog. It
binds all4 real development serving qualifications, exact own64 query hashes,
parameters/fit hashes, original numerical release, repeat/permutation/reload
checks, and rejects24 deliberately wrong policy/hash/head/alpha inputs. The
extended catalog exactly matches the existing catalog for currently available
endpoints. Full source-PCA map receipt shapes were simulated for this check:
those full maps are still pending, and no full-quality claim follows. A drafted
seal-gated projection worker uses the already-qualified SourcePCAEndpoint, replays
all2048 development rows before reading any fresh IDs, and makes36 actual64 calls.
The original catalog, runner and sealer remain unchanged; versioned runner/sealer
integration and validation are still required before real selection. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation_source_pca.py`,
`gsv:/data2/latent-basemap-research/frontier-20261001/project_confirmation_source_pca.py`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation_catalog_v2.py`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/source-pca-adapter-validation.json`.


### 12:18 UTC — Source-PCA confirmation integration; completed covariance negatives

The previous turn made concrete progress: repaired the source-pool launch,
resumed two retained-stage pipelines, and preserved all original numerical
workers. All3 import-only retry tasks now have successful completion receipts.
The feature pipeline completed and reclaimed its second PCA map, then queued the
prescribed Gaussian alpha0 map. All4 fixed distillation endpoints and the third
joint12D seed have finished training; their full reference evaluations are still
in flight. GPU work remains live, alternating queued full projections at segment
boundaries; no peak-hour pauses.

Versioned the confirmation runner, sealer and release hook to support direct
source PCA. Query jobs use the dedicated source-PCA GPU worker; restore jobs
validate the source-PCA reconstruction schema, fit/parameter digests, exact alias
set and byte count.13 synthetic lifecycle checks pass, including temporary
hardlink restoration with simulated GPU completion,4 corrupted reconstruction
rejections and dedicated query dispatch. A real sealer-to-contract test uses10
mandatory synthetic controls plus a source-PCA candidate with an absent reference
map and bound GPU restore job. It accepts the matching temporary seal and rejects
changed scorer/manifest contents. These tests do not establish real source-PCA
fullmap or fresh-inference completion. The existing qualified numerical core is
unchanged. Health now invokes the versioned catalog and inert-until-sealed release
hook.106 endpoints are inventoried,3 mandatory saved-model endpoints remain
pending. No real manifest/seal or model-specific fresh output exists. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/orchestration-v2-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/orchestrator-validation-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/sealer-integration-validation-v2.json`.
Use the active versioned sealer recorded in
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/implementation-readiness.json`.

Completed full-corpus ensemble covariance follow-up is negative. Strict actual64
partial whitening(alpha0.5) versus the alpha0 rotation control changes B250
−0.92448pp, paired conditional-query95% CI [−1.27930,−0.55656]; full whitening
changes B250 −4.42708pp [−4.94792,−3.90299]. Partial whitening worsens direct15
source-distance ratio +0.016499 [0.013472,0.019363] and reranked15 ratio
+0.005403 [0.003753,0.006945]; lower is better. Full whitening worsens these
+0.058317 [0.053884,0.062666] and +0.025015 [0.022540,0.027595]. Reranked5%
coverage changes −1.950pp and −8.398pp, respectively. Thus the earlier joint12D
whitening gain is representation-specific, not a generic ensemble improvement.
These are fixed-model development comparisons, not independent-seed conclusions.
Receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-full-contrasts.json`.

The newly completed frozen-feature PCA source comparison adds a tradeoff:
whitening worsens direct15 ratio +0.004584 [0.001325,0.008014], while reranked15
ratio +0.001013 [−0.000879,+0.002912] and5% coverage −0.508pp
[−1.029,+0.0065] remain uncertain. Broader retrieval improved as recorded earlier;
B250 remains unchanged. Receipt:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-contrasts.json`.

One health/reporting invocation hit its60s covariance-report subprocess deadline
under concurrent work, delaying later hooks. The experiment services remained
live. Added a wrapper that hashes numerical inputs, completion receipts, code and
outputs, reusing only unchanged reports; original numerical report remains intact.
Plan changes, output mutations, new completion receipts and per-query mutations
all invalidate reuse in temporary fixtures. Real outputs were reused byte-exact
after synchronization; an initial assertion correctly observed recomputation
because new score inputs had appeared. Increased this reporting call deadline to
240s and the aggregate oneshot service deadline to600s. A subsequent uncached
report took3.31s, so sustained slowness or a precise bottleneck cause is not
established. Two complete health invocations subsequently succeeded, including
v2 catalog hooks. Receipt:
`gsv:/data2/latent-basemap-research/frontier-20261001/covariance-power-full-report-cache-validation.json`.


### 12:25 UTC — Exact restoration inventory covers106 endpoints; native projection forecast updated

The preceding turn made progress by integrating source-PCA confirmation support,
completing negative covariance/source comparisons, and validating unchanged-report
reuse. Revalidated live GPU, full-score pool and upstream projection service handles.
No unresolved experiment failures or unexpected inactive services are reported.

Compiled a development-only restoration inventory covering106 measured endpoints
in55 reference groups:25 CPU reconstructions,16 GPU reconstructions and14 groups
currently resident. All106 have descriptors; zero unresolved recipes. GPU specs
are stored as immutable planned metadata, never queued. They bind original
whole-map proof receipts and unchanged numerical releases, checkpoints/parameters,
NPY hashes and complete alias groups. CPU recipes bind original worker/plan/fit
proofs and retained parent receipts; parent coordinate files are currently present
and their whole hashes will be checked again by the restore worker. Covariance
restore argv preserves the original3-thread BLAS setting explicitly through env;
no shell interpretation. Maximum individual reference file is4,983,204,128 bytes.

Mutable residency sidecar hashes are deliberately excluded from sealed worker
files: restoring and re-evicting one selected map changes those bookkeeping files
and would otherwise invalidate the contract for unrelated later endpoints. Original
projection receipts, reconstruction proofs, checkpoints/fits, retained same-row
slices and query IDs remain immutable bound evidence. Residence is revalidated at
selection and runtime. Nine audit checks passed, including all real descriptor/file
hashes, all GPU schema checks, parent existence, invalid aliases, a corrupted GPU
whole-map proof and a changed CPU reconstruction worker. No coordinates were
restored/evicted, fresh IDs read, endpoints selected, or actual seal created.
Source-PCA fullmap proofs are still pending and are not included in the106 count.
The health hook refreshes the inventory as new completed artifacts arrive.
Assets: `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/development-restoration-inventory.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/restoration-inventory-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation_restoration_inventory.py`.

The first saved-cuML4D full projection segment completed2,490,368 rows in539.52s,
including186.16s source reads,318.43s transform and26.03s restore/upload. This is
~4,616 rows/s including segment overhead, versus~7,821 transform-only rows/s.
If that first segment rate persisted, remaining4D work would take~6.10h. This
single segment ran with concurrent source-distance I/O; it does not establish
steady-state throughput or the12D rate. The earlier8h estimate for both native
full projections may be optimistic. There are~21.4h until the fixed selection
freeze; queued training is~5.2h at the recent median,~10.9h at the conservative
42ms/update assumption, plus dynamic projection/proof work. Keep measuring before
changing scheduling; no freeze deadline or prescribed experiment budget changed.
Receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/native-full-first-segment-forecast.json`.


### 12:34 UTC — Distillation evaluation gap closed; incremental implementation qualification

The prior turn made progress by compiling and validating106 restoration
references. Live GPU/full/source/upstream service handles were rechecked. During
preparation of the family registry, found that the fixed distillation endpoints
had full/source scoring and own64 serving queued but no exactlookup cost lane or
paired comparison report. Added those missing consumers before any full-corpus
distillation score completed. Candidate-family mapping itself remains unfinished;
this gap took priority because the fullmaps are now being produced.

The lookup lane covers all4 prescribed endpoints:3 fixed20K variants and the exact
new teacherPCA4 initialization. It uses the same256 query indices, actualstrict64
outputs, exact250 candidate selection,4 CPU workers and source-rerank protocol as
other endpoints. Numerical lookup code is byte-identical to the existing worker
apart from registry/output identifiers; queueing additionally waits for32GiB
available host memory. The new service is active and waits for completed maps.
Its results join the observed frontier, and report output retains the original
separate-component/warm-concurrent timing limitations. No numerical lookup result
has yet been claimed.

Fixed13 model-control pairs before fullscores:12D head-only/full variants pair
with the original ridge student; full training also pairs with head-only to test
trunk adaptation. The4D20K variant pairs with its exact new teacherPCA4 initialization.
Older studentPCA4 is an alternative readout, not that initialization. Teacher and
original4D baselines remain visible. Reports cover raw12M/full populations and all
three query policies, plus source-distance contrasts. All3 teacher training stages,
ridge fit/feature export and target preparation remain inherited build costs;
50K teacher-function holdout rows were in pretraining support and do not establish
unseen-source performance. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-comparison-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-benchmark-distillation-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-evaluation-completion-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/DISTILLATION.md`.

Added a development-only incremental qualification hook for newly measured neural
actual64 endpoints. It copies exact bound recipes/receipts into the unchanged
qualified replay worker, batches at most24 endpoints sorted only by name, and
excludes every previously registered endpoint, including terminal failures, from
automatic retries. Unsupported/saved adapters remain separate and visible.
Pure registration checks confirmed quality values do not influence inclusion.
The first15 new recipes were queued under the existing leased GPU supervisor.
All2048 archived development outputs must replay exactly in32 actual64 calls,
with repeat/permutation checks. This is implementation qualification, not family
selection; no confirmation queries are read. It stops before the seal or fixed
selection deadline. The health hook keeps this current as replicas and distillation
scores arrive. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/incremental-neural-qualification-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/incremental-neural-qualification-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/jobs/qualify-confirmation-neural-inference-auto-0001.json`.

### 13:07 UTC — Training-family serving completion; random hidden-feature readout; allocation stalls

The fixed family registry now covers 127 configured families and all 110 measured
actual64 endpoints with no unmapped cases. It groups prescribed seeds/ensemble
groups, matched controls, mechanisms, support/dose, dimensions, transforms,
reference storage and query policies. It is a registry, not semantic deduplication
or final selection. Validation checks include 3-seed joint whitening, two ensemble
replicas and the exact zero-update 4D distillation control. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/family-registry.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/family-registry-validation.json`.

Found a material frontier-comparison gap: coverage/rebuilt/repaired/sourceKL and
small-support families lacked actual64 serving and exact lookup measurements.
Prescribed a uniform 30-parent completion pipeline including original12M60K
controls. Nine previously scored maps are archived with original whole-map proofs;
21 await training/projection. The active coordinator waits for the existing
source-PCA pipeline, then admits one 4D map at a time with a 26GiB base reserve plus
pending commitments. It restores the nine archived maps or projects newly trained
models with the unchanged numerical workers; measures own mixed/strict64 queries;
waits for full/raw/source/exactlookup consumers; proves every reference byte;
then snapshots and reclaims all three aliases. Pending GPU readers and live file
descriptors delay eviction under registry/residency locks. A dedicated four-CPU
lookup queue uses the identical 256 development queries and numerical worker.
No quality gate. The earlier ready-map hook was never activated and is superseded.
Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-full-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-completion-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-completion-activation.json`.

Restoration inventory v2 permits a validated expanded three-alias GPU proof to
supersede a legacy one-alias proof only when cache identity, full-coordinate SHA
and byte count match and the old aliases are a strict subset. During the transition
it explicitly reports pending reconstruction instead of exposing inconsistent
reference groups. An immutable proof pointer resolves the new recipe; mutable
residency files remain outside sealed dependencies. Sixteen coverage/negative
checks passed on 110 endpoints / 57 groups; a separate tiny real-hardlink lifecycle
verified reader-delayed eviction and exact retained snapshots. Original legacy
proofs/jobs remain unchanged. Asset:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/restoration-inventory-validation-v2.json`.

**New development result:** the fixed Gaussian12 readout of the original4D model's
frozen 2048D hidden features, without whitening, reaches strict64 full-corpus
B250 **18.46029%**, B15 4.71680%, B2000 39.63542%, broad-fraction 82.50000%, radius
correlation 0.810708. Against its own trained4D output, B250 improves
**+8.75977pp [8.06307,9.48250]** while broad-fraction recall falls
**−2.86784pp [−3.46680,−2.27865]**. Against the ridge ensemble student, B250 improves
**+2.34701pp [1.70890,3.02409]**; direct15 and reranked15 source-distance ratios
improve by **−0.049499 [−0.057349,−0.042064]** and
**−0.018203 [−0.022272,−0.014603]**; 5%-distance coverage improves
**+5.14323pp [4.06567,6.28581]**. Against the joint12 whitened map, B250 improves
+2.26237pp but broad-fraction recall falls −2.86458pp. This is one trunk and one
fixed random projection, conditional query intervals, not fresh confirmation or
training-support replication. No teacher targets or extra neural training are
causal dependencies. Serving and exact lookup completed; inherited trunk training,
feature export, CPU fit and full-map construction still count. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-contrasts.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/FROZEN_FEATURES.md`.

Prescribed Gaussian alpha0/1 on the existing independently trained original4D
seed2/3 trunks, the same fixed random matrix seed, calibration IDs and eigenfloor.
Four new readouts, no additional neural training, no search over random matrices,
all outcomes retained. This is development-motivated mechanism replication;
implementation is pending, and it must enter the family registry before selection.
Asset:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-replication-plan.json`.

Native saved-UMAP4D progress slowed: the completed-segment aggregate is about
2,565 rows/s and projects another 10.8h at that rate. Native12D remains unmeasured.
Added quality-independent queue ordering to divide remaining core leased time
approximately equally between native full projections and prescribed training,
with native maps alternating by service received. Dynamic projection/proof/
benchmark/qualification dependencies retain priority. Only queue order changes;
running segments, worker sources, job hashes and checkpoints are preserved.
Critical health handoffs now run before descriptive reports, so report timeouts
cannot delay new scoring/serving jobs. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/core-gpu-fairness-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/core-gpu-fairness-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/native-full-pre-allocation-forecast.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/health-critical-handoff-reorder.json`.

Investigated repeated 60s matched-control report timeouts. Host/cgroup memory
pressure was high despite available reclaimable cache; kernel compaction counters
were large and the report spent most CPU time in the kernel. Installed NumPy
explicitly enables madvise huge pages unless NUMPY_MADVISE_HUGEPAGE=0. Re-running
the unchanged report with this hint disabled and two BLAS/OMP threads produced
**identical scientific output fields in 4.27s**, versus the preceding wrapper's
144.99s. This is a warm observational comparison under concurrent work, not an
isolated causal speedup estimate (the preceding manual invocation also differed
in thread environment); the original health lane already used two threads and
had timed out. System THP settings remain unchanged. Added exact-content report
caching, validated byte-identical reuse, and applied the hint override to future
health invocations. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/numpy-hugepage-report-audit.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/matched-control-report-cache-validation.json`.

A lease-aware GPU environment migration is active, waiting for the current normal
segment to finish. It will acquire both existing GPU locks, verify the unchanged
supervisor has recorded the completed segment and is waiting for a lease, verify
no GPU process remains, then restart that same supervisor with the NumPy hint
disabled. It verifies unchanged job hashes, supervisor source and cumulative GPU
ledger before releasing the locks. No segment interruption, budget reset, peak-hour
pause or system-wide allocation setting change. Completion and throughput after
migration still need live verification. Asset:
`gsv:/data2/latent-basemap-research/frontier-20261001/migrate_gpu_allocation_environment.py`.

### 13:10 UTC — Health reports recovered; migration uses a queued lease waiter

The full health/report cycle completed successfully at13:07:58 after critical-hook
reordering, matched-control caching and the NumPy allocation-hint override. By
13:08:15, the registry/inventory covered113 measured endpoints, still no unmapped
families or unresolved restoration groups. The original GPU supervisor remained
live and completed the Gaussian-alpha1 whole-map proof, then advanced through
qualification into the saved global2M common12M baseline.

The initial migration coordinator polled for the locks and missed short normal
release gaps. Retired only that waiting coordinator while a GPU child was verified
live, then launched a blocking flock waiter. It will obtain the normal boundary
without terminating a live GPU segment. Migration still pending at this entry;
verify its completion/failure receipt before asserting environment activation.
Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/gpu-allocation-migration-v1-retired.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/migrate_gpu_allocation_environment_v2.py`.

### 13:25 UTC — Gaussian readout replicas fitted and full evaluation activated

Implemented the two prescribed hidden-feature replicas, retaining both alpha0/1.
GPU export used only the fixed50K training calibration IDs and the original
mixed-trunk policy. It reproduced all16,384 rows of the archived seed1 feature
canary exactly, replayed both seed2/3 original2048-query outputs exactly, and
matched the original projection function's head output for every50K exported
training row. No teacher targets or fresh queries were read. Exporting both
replicas plus the seed1 canary took15.647s as one shared worker.

All four fitted readouts completed. Seed2 shared fitting took2.445s (worker5.894s),
seed3 took2.230s (worker5.759s). Each readout preserves all10 original trunk tensors;
all use the byte-identical Gaussian matrix from seed1. FP32 stored-weight folding
relative errors range4.22e-8–1.20e-7, with zero covariance axes clipped. These
checks establish implementation consistency, not unseen-data performance.
Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/frozen-feature-replication-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-fit-complete.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-live-fit-validation.json`.

Activated all four full-map/serving/source/sparse/lookup evaluations, with original
numerical projection, serving, reconstruction and exactlookup workers unchanged.
The coordinator waits for source-PCA workspace completion, then uses one5GB map
at a time and a28GiB base reserve plus pending commitments. This also covers the
possible concurrent admission of the training-comparison coordinator's single
1.66GB map. Real tiny-filesystem tests verified1→3→0 hardlinks, reader and queued
GPU-consumer retention, sparse slices and exact retained self-coordinate snapshots.
No quality gate; every variant requires complete consumers and a whole-map byte
proof before reclamation. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-full-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-full-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-full-activation.json`.

Family registry v2 now carries all3 trained seeds for Gaussian alpha0/1 under each
query policy, with own4D and unwhitened controls. PCA readouts remain singletons.
The paired report averages within-seed per-query effects only when every prescribed
seed is available, reports separate seed SD and source-stratified query intervals,
and retains pending pairs. New generic paired reporting also covers all10 training
intervention families /27 within-seed matched pairs, including coverage, graph
repair, sourceKL and small-support/dose controls. Raw legacy completions lack an
archived per-query hash; the new reports verify their archived score hash and bind
the current per-query files explicitly rather than pretending an old hash exists.
Three-seed aggregates remain pending. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/family-registry-validation-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-report-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-paired-report-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/FEATURE_REPLICAS.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/TRAINING_COMPARISONS.md`.

GPU environment migration reached a verified normal segment boundary: the saved
common12M worker checkpointed25 chunks and its elapsed time was recorded. Stopping
the supervisor removed its transient systemd unit, so the coordinator's ordinary
start command failed. Recreated that same unit with the unchanged supervisor,
queue, checkpoints and cumulative ledger. New PID3716412 is active with
NUMPY_MADVISE_HUGEPAGE=0, OMP/BLAS4 and an8-CPU quota; per-job memory caps remain
managed by the original supervisor. Verified original source SHA, all queued job
hashes and historical elapsed accounting; no GPU worker was interrupted or failed
experiment automatically retried. The operational coordinator failure is retained
and linked to recovery completion. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/gpu-allocation-idle-boundary.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/gpu-allocation-migration-failure.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/gpu-allocation-migration-complete.json`.

Early observed allocation result in that savedglobal2M common12M worker: input
processing averaged10.347s/chunk before versus0.942s for the first33 chunks after
migration; maximum47.863s versus1.440s. GPU transform time stayed about8.36–8.43s
per65,536 rows. Different input chunks and concurrent load prevent a causal
speedup claim. This is not yet a measured full103.8M native-projection forecast.
Memory pressure recently fell near zero. Full health/report cycles completed
normally; registry/inventory reached119 measured endpoints without unresolved
families or restoration groups. Asset:
`gsv:/data2/latent-basemap-research/frontier-20261001/numpy-allocation-native-common-observation.json`.

### 13:40 UTC — Exact semantic inventory and selection preview; distillation negative controls

Implemented canonical inference identity for confirmation preparation. It hashes
all used model tensors/dtypes/shapes, architecture fields, ordered ensemble
members, normalizations and exact transform operation order. It ignores unused
optimizer/container metadata. Exact endpoint equivalence additionally requires
matching query arithmetic/batch policy, full-reference SHA, storage dtype,
query IDs and every archived development-query byte. Equivalent full-rank PCA
and zero-power operations can canonicalize together; a full GEMM followed by
truncation remains distinct from a smaller GEMM. Source fingerprints are cached
by source-file and fingerprinter hashes, with evidence checks each run.

The first real audit covered120 replayable neural endpoints and found **zero exact
duplicates**. Four covariance-alpha0 controls have square orthogonal transforms
and matching untransformed parents. They are explicitly classified as real-
arithmetic isometries, not exact numerical duplicates: FP64/F32 operations can
change quantization/ties and measured serving cost. Two legacy full-FP16 query
endpoints remain distinct with unsupported adapters, not silently excluded by
quality. Eighteen positive/negative checks cover packaging equivalence, parameter,
dtype, architecture, normalization, model count/order, query/storage/reference
identity, transform order and representative choice. All real evidence hashes
were checked. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/development-semantic-inventory.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/semantic-inventory-validation.json`.

Added a read-only preview of the six frozen development criteria, with prescribed
family replicas, missing matched controls and adapter readiness displayed. It
writes neither a family selection nor an endpoint seal and does not select vacancy
fills. Five fixture checks passed; health runs it after all critical handoffs.
Current strict64 leaders (still development only):
- At16 bytes/reference row:12M60K ensemble→PCA4, B250 **13.5612%**.
- At24 bytes/reference row:12M60K ensemble12 withFP16 reference storage, **23.2943%**.
- At48 bytes/reference row / below1ms / overall:12M60K ensemble12FP32 storage,
  **23.4733%**.
- Below0.5ms projection64:original2M seed1 frozen Gaussian12 alpha0, **18.4603%**.
The Gaussian family retains pending trained-seed2/3 readouts. All three mandatory
saved-model full-density actual64 comparators remain pending. By13:39 the main
registry/restoration inventory covered124 measured endpoints with no unresolved
families/restoration groups. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/development-selection-preview.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/selection-preview-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/semantic-preview-activation.json`.

**Fixed20K distillation results:** strict64/full-density head-only12D finishes at
B25016.0417%, versus ridge16.1133%; delta **−0.0716pp [−0.3060,+0.1596]**.
It improves B2000+0.3906pp [0.1400,0.6381] and direct15/reranked15 source-distance
ratios−0.007441/−0.002013 with intervals below zero, but has no established narrow
recall gain. Full-trunk12D finishes B25015.7487%, delta−0.3646pp with CI crossing
zero; B2000 **−1.8490pp [−2.7964,−0.8757]**, broad-fraction
**−1.7122pp [−2.4123,−1.0122]**, direct15 ratio
**+0.030141 [0.021672,0.038442]**, reranked15 ratio
**+0.005023 [0.000387,0.009393]**. Full-trunk4D finishes B2505.6283% versus its
exact teacher-PCA zero-update initialization6.6895%: **−1.0612pp
[−1.5530,−0.5990]**; B2000−2.4121pp and5%-distance coverage−1.9792pp also worsen.

The teacher-function objective did improve: whitened holdout MSE fell
0.189435→0.183946 (head-only12D), 0.189435→0.094840 (full12D), and
0.014007→0.004518 (full4D). Thus better coordinate imitation did not translate to
better narrow retrieval; the teacher-function holdout was previously seen during
pretraining and is not unseen-source evidence. Retain all fixed endpoints and
negative outcomes; do not add another distillation-dose/coefficient search now.
Prioritize the already-prescribed random-feature replicas and support/graph/loss
controls. This does not establish that distillation cannot work. Assets:
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-fixed20k-decision.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-contrasts.json`.


### 13:56 UTC — Distillation caches reclaimed; Gaussian whitening loses across budgets

Four completed distillation/initialization maps passed whole-coordinate reconstruction
on all103,816,750 rows in348.244 seconds. After all101 consumer files and immutable
receipts were checked, twelve hardlinks (four unique arrays) were removed, reclaiming
13,288,544,512 coordinate bytes; observed disk free increase13,288,579,072 bytes.
Checkpoints, scores and every diagnostic same-row snapshot remain byte-identical.
The eviction checks accessible process descriptors;426 privileged/inaccessible
process FD directories could not be inspected. Restoration inventoryv3 is active;
post-eviction validation covers128 measured endpoints/66 groups and16 checks. All
four evicted groups have GPU reconstruction descriptors for both actual64 policies.
No fresh endpoint selection or scoring occurred.

Seed1 Gaussian12 whitening now completes all full-density policies. Strict64 B250
falls18.46029%→15.79753%, delta **−2.66276pp [−3.02083,−2.29159]**. B15 falls
0.97005pp, B2000 falls3.93229pp, broad-fraction recall falls1.43555pp; all conditional
query95 intervals exclude zero. Direct15 source-distance ratio rises
**+0.038141 [0.034129,0.041956]**, reranked15 ratio rises
**+0.017401 [0.015524,0.019302]**, and5%-distance coverage falls
**−5.51432pp [−6.15560,−4.90226]**. The same transformation helped the jointly trained
12D representation, so this is representation-dependent. Both already-prescribed
Gaussian variants on training seeds2/3 remain in the workflow; no result-driven
cancellation. These are development results conditional on one fixed Gaussian matrix
and one training-support draw, not fresh confirmation or human relevance.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-cache-v5-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/projection-cache-eviction-v5.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/distillation-cache-v5-post-eviction-audit.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/restoration-inventory-validation-v3.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/gaussian-whitening-development-readout.json`.


### 14:03 UTC — Interactive development frontier added to Moonshine

Added the local article http://gsv.local:5194/explorations-unseen-frontier with a
frozen128-endpoint snapshot. The interactive figure changes quality (B15/B250/B2000,
broad-fraction recall or reranked source-distance ratio), cost (own batch64 projection,
coordinate bytes or separate exact CPU lookup), arithmetic and storage ceiling.
DefaultFP32 shows64 endpoints;16-byte filtering leaves23; completed lookup plus
source-distance coverage leaves44. Missing measurements are omitted explicitly,
not assigned zero. A selected endpoint exposes source-macro and wide-budget quality.
Point-estimate frontier outlines do not imply confidence-aware dominance.

The snapshot checks every point against its original quality score and own batch64
projection receipt, preserving original hashes in3.5MB of frozen public evidence.
The full existing article build passed historical182-claim/36-artifact checks,
27 publication-source checks, frontier128-point receipt checks, content validation,
TypeScript and static export. Desktop/mobile browser tests passed controls, empty
filters, linked evidence, no runtime errors and no page overflow; screenshots were
visually inspected. The test harness's initial relative-URL request error was fixed;
no article/runtime error was observed. Restored unrelated generated atlas changes
made by the normal build synchronization. The original narrative remains historical;
added dated cross-links from overview, summary and scale chapter. No public deployment.

The saved2M cuML model's12M common-reference projection completed; the queue resumed
matched rebuilt-support training and then entered its first full103.8M12D native
projection segment. Early12D checkpoint720,896 rows: source conversion4.675s,
transform92.589s, with startup/flush/segment wall still unsettled. This is early
throughput evidence, not a completed projection or reliable total-build forecast.
Latest health has no unresolved failures or unexpectedly inactive workers.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication.json`,
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/content/explorations/unseen-frontier.md`,
`gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/public/frontier-data/20261001T135550Z/manifest.json`,
`gsv:/tmp/basemap-frontier-ui/`.


### 14:14 UTC — Fixed Gaussian dimension study admitted; native12D runtime measured

Prescribed nine additional single-network endpoints before any prefix evaluation:
ordered first4/6/8 outputs of each seed1/2/3 unwhitenedGaussian12 head. This directly
tests16/24/32-byte storage points without additional neuralupdates, randommatrix
search, axisranking, whitening, rescaling or refitting. It is motivated by exposed
seed1 development results, not an independent discovery or fresh confirmation.
Allthree trainedtrunks shareone original2M support andone prescribedGaussianmatrix.
Each dimension is paired with its own12Dparent andoriginal4Dhead:18within-seed
contrasts; aggregates require allthree prescribedseeds under identicalquerypolicies.

Allnine heads published in0.978s CPU wall. Reload validation proves every hidden
weight unchanged and every outputweight/bias an exactparentprefix, with matching
FP64 fitmatrix prefixes. Changing outputshape canchangeGPUrounding; do not claim
that childcoordinates equal slicing theparentmap. Own2048, mixed64 andstrict64
coordinates, full/rawrecall, sourcedistance, sparsepanel, lookup andwholemap
reconstruction remain required.

Active sequential coordinator waits for allfour existing12D Gaussianreplica maps
to complete, then admits oneprefixmap at a time with28GiBreserve pluspending
commitments plusownmap payload. Existingtrainingcomparisonmap canoverlap; no
extra fit/export GPU job was added. Fullpipeline lifecycle validation passed a
real6D fixture with3hardlinks, openreader/pendingGPU eviction guards andretained
snapshots. Seven additional checks coverallnine actualcheckpoints, alloldfamily
entries unchanged, sixnew dimension×querypolicy families carryingthree seeds,
matchedowncontrols andunchangednumericlookup onthe same256queries. Costvalidation
preservesownparenttrunk/sharedfit construction anddoesnot assign parentserving
latency to anunmeasuredchild. Registryv3 andhealth/cost/frontier/report hooks active.

The firstnative12D fullprojectionsegment completed3,473,408 rows in499.636s,
including23.255s modelrestore/upload,21.669s sourceconversion and445.574s transform:
**6,951.9 rows/s** observedworkerwall. Atthat rate, remaining12Dprojection needs
about**4.01GPUhours**. Constantquarter-total-service would take16.04wallhours,
excludingutilityjobs; this is a scenario, not a deadline guarantee. Remaining
prescribedtraining includingnot-yet-releasedcontinuations totals908,872updates,
about5.05GPUhours at20ms/update beforestartup/export overhead. Native4D's oldrate
was allocation-stalled; awaititsown postmigration segment ratherthan equatingit
with12D. Scheduler remains50/50native-versus-training atnormalcheckpointboundaries.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-cost-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/native12d-first-completed-segment-forecast.json`.


### 14:26 UTC — Deterministic selection draft; whitening reveals another tradeoff

Added a development-only selection draft, leaving the actual family selection and
endpoint seal absent. The frozen six criteria open each winner's configured family,
including mandatory winners, and retain all available prescribed seeds plus their
own controls. Duplicate vacancies consider broad recall, reranked/direct source
distance, other recall/local-scale measures, then remaining measured costs in a
fixed order. Each fill must improve the best already-chosen endpoint on that axis
and remain nondominated on B250 plus that axis. Exact semantic duplicates require
bound original receipts. Unsupported or unqualified winners remain visible and
block readiness; they are not silently removed on quality grounds.

Fifteen checks passed: poorer replica/control retention, explicit unavailable
members, family limits, dominance and metric directions, best-selected comparator,
missing controls/restoration/mandatory baselines, and stale duplicate evidence.
The actual draft currently has six families and22 endpoints. Its six missing
required endpoints are the three saved-model baselines and three12M60K individual
strict64 controls already scheduled. The Gaussian family separately retains its
two pending prescribed replicas. Current vacancy fills are original12M360K4D
mixed64 for broad recall and Gaussian12 strict64 for radius correlation. These
are provisional development choices, not frozen endpoints or fresh outcomes.
Health refreshes the draft while unsealed; the worker becomes inert after a seal.
Actual input refresh, family-selection publication and sealer checks remain.

The second joint12D seed's whitening-versus-own-zero-power control now yields
strict64/full B250 **+5.2441pp [4.8111,5.6771]**, B2000 **+5.1855pp
[4.6907,5.6706]**, but broad recall **−0.4297pp [−0.6348,−0.2344]**.
Reranked distance ratio improves−0.042267 [−0.045269,−0.039343];5%-distance
coverage improves10.5534pp [9.8503,11.2533]. Seed3 is still pending; do not treat
two completed seeds as the complete prescribed replication.

For seed1, floor1e−5 improves over floor1e−4 at B250 **+2.4447pp
[2.0409,2.8223]**, B2000 **+3.4277pp [2.8971,3.9453]**, direct distance ratio
−0.026140 [−0.030669,−0.022089], and reranked ratio−0.016387
[−0.018636,−0.014219]. Broad recall difference−0.0195pp has an interval crossing
zero; this is not an equivalence result. The absolute strict64 B250 is18.6426%.

A separately labeled posthoc development comparison against the unwhitened
Gaussian12 seed1 shows **B250+0.1823pp [−0.5600,+0.9766]**: no established gain.
The floor variant improves B2000 **+2.9069pp [1.8911,3.9714]** and broad recall
**+2.8451pp [2.0117,3.6818]**, but worsens B15 **−0.5534pp
[−0.8919,−0.2083]** and direct source-distance ratio **+0.009031
[0.000946,0.016999]**. Reranked ratio and5%-distance coverage differences cross
zero. This supports retaining distinct frontier tradeoffs; it does not establish
one winner. The generic comparison's raw12M entries cannot resolve the floor's
separate raw12M artifact names; only its completed full-density contrasts are
interpreted. Replicating the smaller floor on seeds2/3 is a useful next research
priority, not yet a prescribed or released experiment.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/selection-construction-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/development-selection-draft.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/selection-draft-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/selection-draft-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/joint-whitening-development-readout-1414.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/floor-vs-gaussian-development-contrast.json`.


### 14:28 UTC — Native4D post-migration segment settles; source PCA begins

The same live native4D worker completed its normal checkpoint boundary without
restart:3,604,480 additional rows in500.726s, **7198.5 rows/s**.
Incremental source conversion13.360s, transform462.395s,
restore/upload24.353s. Earlier completed4D segments averaged
2,564.7 rows/s while host allocation was stalling. Different rows and concurrent
load prevent a controlled causal speedup claim.

Constant-rate remaining projection scenarios are4D **3.708 GPU-hours**
and12D **4.009 GPU-hours**, combined **7.717 GPU-hours**.
The previous5.05-hour remaining-training scenario is conservative by the updates
since its capture but excludes setup/export and utility jobs. This leaves useful
room before the hour32 selection cutoff under current throughput, not a guaranteed
completion time. The GPU queue immediately entered source-PCA4 alpha0 full projection,
showing the earlier covariance/replica completion dependencies have cleared.

**Asset:** `gsv:/data2/latent-basemap-research/frontier-20261001/native-full-post-allocation-forecast.json`.


### 14:44 UTC — Fixed covariance-floor replicas released; raw12M gains replicate

The floor1e-5 follow-up was prescribed at14:32 for joint12D seeds2/3 before
building their coordinates or reading their scores. Each reuses its own original
50K training-only covariance fit, changing only the eigenvalue floor; all12axes,
alpha1, parent models and calibration IDs remain fixed. No neural training or
additional floor search. The original exploratory seed1 is reported separately
from the two new replicas, with an additional all3 descriptive aggregate.

Both raw12M maps and all three query policies completed in270.1 CPU-worker wall
seconds. Whole-coordinate reconstruction was exact before their temporary caches
were reclaimed. Sparse-panel scoring is independent. Under strict64 queries,
replica-only mean B250 improves **3.4001pp [3.0208,3.7826]** versus own floor1e-4;
seed effects are **3.5352/3.2650pp**. B15 improves1.3053pp, B2000 improves2.0426pp,
and broad B12000 improves.2686pp [.1237,.4135]. These are conditional query
intervals on fixed models and12M references, not fresh confirmation or103.8M claims.

Full103.8M projection/scoring, own composed64 serving, source-distance quality,
exactCPU lookup and reconstruction/eviction are now released without a quality
gate. The full worker waits for the source-PCA temporary-map sequence and reserves
32GiB plus pending commitments and its own5GB map. Lookup and full services are
live and monitored. The 133-family confirmation registry retains all three seeds
and each own floor1e-4/zero-power controls under both query policies. Validation
checks the two own-fit distance oracles and exact control query replay, unchanged
numeric workers, all40 available per-seed mean effects,12raw aggregates, no
premature full aggregate, and the unchanged historical seed1 full effect.

The earlier floor1e-4 whitening replication has now completed on all three seeds
at full density. Compared with zero-power controls, replica-only strict64 B250
improves **5.9049pp [5.5534,6.2843]**, seed2/3 effects5.2441/6.5658pp;
B2000 improves6.0042pp, while broad-budget recall falls.2995pp
[−.4525,−.1481]. Reranked source-distance ratio improves−.04699
[−.05004,−.04398] and5% coverage improves11.4779pp. The all3 B250 effect is
5.9939pp. This supports representation-dependent whitening, with a measured broad
recall tradeoff; it does not establish the newfloor1e-5 full-density effect.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/FLOOR_REPLICAS.md`,
`gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-contrasts.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/joint12-replication-contrasts.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/family-registry-validation-v4.json`.


### 14:58 UTC — Correct prefix-worker dimension gap; deadline capacity audit

A dependency audit found that the new4/6/8D Gaussian-prefix orchestration reused
workers that did not actually support every prescribed dimension: the canonical
builder rejects6D and the single-network serving/reconstruction workers admit
only4/12D. The previous6D lifecycle fixture mocked the numerical workers. Its
file/consumer checks were valid, as were the exact fitted-prefix checks, but it
did not establish real6/8D inference support. No affected full-map job had started.

The waiting coordinator was retired and replaced by a versioned release. An
inference-only builder constructs6D heads, loading the exact existing fitted
state;4/8/12D still delegate to the original builder. Projection, serving and
reconstruction clones change only that import and dimension admission; prediction
arithmetic is unchanged. Allnine real fitted heads pass GPU checks against an
independently constructed same-shape model at64/2048/16384 rows under both mixed
trunk/F32 head and strictF32 policies, with exact repeat/permutation checks
(2.659s worker wall). A separate prefix confirmation adapter passes all18
head/policy cases on32 actual64 calls of the original development queries
(4.899s). These tests do not assume6D outputs equal the first6 columns of a12D
GPU call. Own full-map bytes, benchmarks, scores and restoration proofs remain
required. The v3 sealer/runner and incremental replay hook now route prefix heads
through this adapter;13 synthetic lifecycle checks and sealer-contract integration
pass, without reading fresh confirmation data. Original frozen workers remain intact.

Capacity scenarios using completed single-map projection/proof stages imply
**19.58–21.11 remaining GPU-hours**, against18.93 hours to the selection deadline;
884,872 training updates,13 feature maps and30 training-comparison maps remain.
These are planning proxies:4/6/8D map costs borrow observed12D single-map stages,
active source-PCA work is counted conservatively, and future startup/raw12M/export
plus CPU release delays are additional. The savedCPU UMAP projection is past52M
rows and remains live. No deadline extension or quality-based arm cancellation.

A scheduling plan now preserves all30 training-comparison parents but proposes
batches of at mostfour existing models per shared source pass. It reuses existing
multi-model GPU workers, retains each own64/scoring/proof obligations, and waits
for sourcePCA,12D feature replicas and floor replicas before overlapping only the
smaller dimension-prefix maps.30GiB plus pending commitments and own batch bytes
protects the24GiB reserve. **Implementation, validation and replacement of the old
waiting training-comparison coordinator are still pending.** Group timings will
remain shared costs, not be divided into purported measured single-model latency.

The first direct-source PCA control also finishes full-density development
scoring:4D alpha0 B250 **1.04818%**, B2000 **4.65169%**, broad recall **36.62760%**,
radius correlation.24005, projection64 **.10153ms**. Versus original2M4D strict64,
B250 falls8.65234pp [−9.27091,−8.08586] and broad recall falls48.74023pp.
It has no neural training or graph construction and uses the shared50K source fit,
but this one low-dimensional control does not match learned-model quality. The
otherthree source-PCA variants remain prescribed and continue independently.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-worker-gap-diagnosis.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/feature-dimension-correction-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-feature-dimension-workers/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-prefix-confirmation-adapter/result.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/remaining-work-scenario.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batching-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca4-development-readout-1458.json`.


### 15:11 UTC — Shared-source training-comparison batches activated

The waiting sequential training-comparison coordinator was replaced before it
submitted any full-map job. Its successor preserves all30 original parent arms,
chooses the first at mostfour ready parents in the original order, and does not
wait for an unavailable fourth model. Legacy restorations and new projections
use separate shared-source passes when both occur in a batch. The original
multi-model GPU projection and reconstruction workers are unchanged; their prior
four-model distillation run already passed whole103.8M-coordinate hash proofs.
That evidence supports reusing the mechanism, not claiming completion or a
speedup for these new batches.

Each model still gets its own actualmixed/strict64 benchmark and query outputs,
raw12M/full103.8M scores, source-distance diagnostics, exactCPU lookup, retained
self-reference slices and whole-coordinate proof. Each map stores the complete
shared proof specification; restoration inventory v4 selects the uniquely named
model, binds the original group proof, and narrows the later restore job to that
one model. All138 existing endpoint descriptors and72 groups remained unchanged
in the real-catalog validation.

The new coordinator waits for sourcePCA,12D Gaussian replicas and floor replicas
to finish. It then admits at most4×1.661GB of temporary maps with30GiB plus pending
persistent/common commitments reserved. Only one at-most3.323GB dimension-prefix
map can overlap. The real tiny-filesystem fixture passes11 checks covering
ready-order/cap, low-storage admission, mixed2+2 restore/project batches, twelve
hardlinks, independent reader/pending-job eviction delays, all consumers, retained
snapshots, own-model restore extraction, foreign/duplicate rejection, and live-audit
rejection of a modified consumer receipt. GPU and scoring are mocked in that
fixture; numerical evidence is the separate real prior four-model whole-byte proof.
Every new real batch must pass its own proof before any eviction.

A cost-mapping gap was caught before publication: a historical60K full-map name
could otherwise fall back to its parent360K training record. The new batch report
branch keys its cost by the exact immutable checkpoint and original ledger cutoff.
A test using allthree real12M60K receipts plus the repaired12Mseed1 receipt confirms
the exact costs and leaves every existing cost record unchanged. Serving reports
remain attached to their own models; group wall time is not divided and presented
as measured single-model cost.

The new full coordinator (PID3891488) and existing lookup lane remain live. The
source-PCA12 alpha0 projection is active; independent CPU scoring and savedCPU UMAP
projection continue. No unresolved experiment failure or unexpected inactive
service was present in the latest health record. The automatic completed-batch
auditor is currently waiting: it will verify all consumer hashes, proof pointers,
per-model restore recipes and observed group stage times. Its source-pass counts
refer to algorithmicF16 array traversal, not physical disk or network traffic.
**No new batch resource gain or quality result is claimed yet.**

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-audit-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-validation-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-cost-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-numeric-evidence.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/restoration-inventory-validation-v4a.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-live-audit.json`.


### 15:24 UTC — Confirmation freeze guards and immutable cost evidence

Prepared the execution window for the existing hour32 protocol: open30minutes
before the deadline (October2 09:19:58 UTC), prefer complete selected families
until10minutes before it, and never start a new automatic attempt in the final
minute. Available prescribed members, mandatory baselines, matched controls,
implementation qualification and valid restoration cannot be waived. Missing
prescribed family members may only be disclosed as the original protocol already
allows; late development outcomes cannot replace sealed endpoints. The deadline
and scientific selection criteria are unchanged.

The v4 sealer requires immutable copies of the development catalog, cost summary,
frontier points, current/historical GPU ledgers, family registry, semantic and
restoration inventories, and selection-construction policy. It checks selected
receipt/recipe/quality-cost equality and inherited training-cost agreement against
those snapshots. Live reports, ledgers and mutable residency sidecars are not
bound as if immutable. A staged proposal can be fully checked before writing the
canonical family selection. Changed archived cost evidence invalidates the seal.

A reference-lifecycle preflight rejects resident-only promises for temporary maps,
even during the gap before a reconstruction file is created. It also rejects
partial hardlink groups and CPU restores whose retained parent is absent or
scheduled for eviction. At actual freeze, registry then residency locks protect
the reference check and seal publication. The runner already pins maps while
scoring; it now explicitly checks its current-version lifecycle validation.

Ten focused preflight fixtures,13 runner lifecycle checks and the synthetic
sealer-to-contract integration pass, including staged validation without canonical
selection publication and rejection of changed archived ledgers. The current real
draft has only the six known absent selected endpoints: three12M60K individual
strict64 controls plus native4D/native12D/upstream saved baselines. No additional
reference issue was found. These are implementation/readiness tests, not fresh
confirmation or completed-baseline evidence.

The stronger sealer/runner and a read-only readiness report are active. **The
automatic finalizer that refreshes, stages and publishes within the prepared window
still needs implementation and qualification.** No actual family selection,
endpoint manifest, seal, fresh coordinates or fresh scores have been published.
The GPU is proving source-PCA12 alpha0, independent CPU scoring continues, and the
latest health record has no unresolved failures or unexpected inactive services.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/freeze-execution-plan.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/freeze-preflight-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/freeze-preflight-validation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/sealer-integration-validation-v4.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/freeze-preflight-state.json`.

## 15:43 UTC — Automatic confirmation freeze armed; direct-source PCA12 changes the tradeoff

**Machine:** GSV

The automatic selection finalizer is released and its independent one-minute
systemd timer is active. It remains inert until October2 09:19:58 UTC, with the
original 09:49:58 selection deadline unchanged. Sixteen synthetic integration
checks cover staged sealer validation, both publication locks, immutable evidence,
partial publication preservation, failure latching, report replacement retries,
and terminal timer retirement. A real current-development dry run completed in
16.88seconds with139 catalog endpoints; it actually observed a concurrent report
replacement, correctly identifying the need to retry before any canonical write.
The production invocation returned WAITING_FOR_FREEZE_WINDOW. No canonical family
selection, manifest, seal or fresh endpoint scores exist. Six selected dependencies
remain pending: three12M60K individual strict64 controls and the three saved-model
baselines. This updates the earlier15:24 implementation-pending note.

Direct normalized-source PCA12 alpha0 has now completed full-reference quality,
source-distance evaluation, actual64 projection, exact CPU lookup and whole-map
reconstruction proof. It uses the original training-only50K calibration draw,
with shared CPU fit2.312seconds plus14.097seconds of source reads, no neural
training, teacher or neighbor graph. On2048 development queries against103,816,750
references: B15=6.396484%, B250=23.356120%, B2000=44.166667%, broad-budget
recall83.115234%, radius Spearman0.678983. Projection takes0.092410ms per64queries;
reference payload48bytes/row. Full-map construction remains a separate cost.

Posthoc paired development contrasts against leading neural endpoints show:
- Versus12M60K ensemble strict64, B250 difference−0.117188pp, conditional query95%
  interval[−1.126383,+0.892090]; broad recall−2.112630pp[−3.434245,−0.820313].
  Reranked source-distance ratio is worse by0.077778[0.066120,0.089378].
- Versus seed1 Gaussian12 alpha0 strict64, B250+4.895833pp[4.007080,5.859375],
  while reranked source-distance ratio is worse by0.049274[0.037698,0.060709].
- Versus seed1 joint12 floor1e−5 strict64, B250+4.713542pp[3.746663,5.699951],
  broad recall−2.229818pp[−3.548340,−0.960042], and reranked ratio is worse by
  0.050350[0.038610,0.061743].

Exact CPU lookup is680.754ms per64queries for sourcePCA12 versus31.996ms for the
12M60K ensemble in their separate concurrent-load measurements. The projection
advantage therefore does not imply a complete retrieval-latency advantage. These
are development tradeoffs, conditional on fixed models/calibration and queries;
no ANN/cuVS retrieval speed or fresh confirmation claim. The cheap linear control
is competitive on local recall and build cost but does not dominate source-distance,
broad recall or measured exact lookup. Selection rules remain unchanged.

The GPU has resumed native cuML12D transform. Source-PCA12 alpha1 is next in that
pipeline; CPU scoring remains active. Latest health has no unresolved failures or
unexpected inactive services. The data volume has about49GiB available.

**Assets:**
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/finalizer-activation.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/finalizer-release.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/finalizer-validation-v2.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/finalizer-development-dry-run-v3.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca12-development-readout-1542.json`,
`gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-contrasts.json`.

## 15:46 UTC — Article adds direct-source PCA and freezes lookup evidence

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v2.json`, `gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/public/frontier-data/20261001T154330Z/`, http://gsv.local:5194/explorations-unseen-frontier.

The local running-study article now explains direct-source PCA12's23.36% B250,
cheap50K-row fitting, and losses in source distance, broad recall and exact CPU
lookup against the12M60K ensemble. The figure freezes139 completed endpoints at
15:43:30 UTC. Default FP32 now includes the distinctly labelled normalized-source
PCA operation, which previously would have been hidden by the neural precision
filter. Original13:55 evidence remains retained.

The snapshot verifier now binds displayed source-distance measures and lookup
timing to their own frozen original receipts, in addition to score and projection
receipts. All139 points pass these checks. The complete build, TypeScript and
content checks pass. Desktop/mobile browser checks exercise PCA and neural
selection,16-byte filtering, lookup/source-distance axes and the empty FP16 state;
71 FP32 points and51 completed lookup points are visible at the48-byte ceiling.
No browser errors or mobile overflow were observed. This is a development article
update, with no fresh-confirmation or end-to-end retrieval-latency claim.

GPU sourcePCA12 alpha1 projection PID3935681 and the four independent CPU scoring
workers were verified live. Training comparison batches still wait for sourcePCA,
Gaussian replicas and floor replicas; no queue worker was restarted.

## 15:50 UTC — Capacity review retains batching and confirms required controls are first

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/capacity-review-1550.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/remaining-work-scenario.json`.

The actual first-ready training comparison batch contains repaired12M seed1 and
all three original12M60K individual controls required by the current selection.
No quality ranking or queue edit was needed. The batch still waits on the
prescribed sourcePCA, Gaussian-replica and floor-replica pipeline completions.

At this review,872,872 training updates,13 feature maps and30 training maps remain.
The conservative serial-map scenario requires18.65–20.17 GPU-hours against18.05
hours to the original selection deadline, before startup/export/CPU delays.
Latest completed native4D and12D segments imply7.492 leased GPU-hours remaining
combined; this is an extrapolation, not a completion guarantee. Recent training
segments have a median19.30ms step time, supporting the20ms scenario assumption
for update work while leaving startup and final exports explicitly additional.
The parallel saved upstream UMAP transform has completed60.621M reference rows;
its cumulative-rate extrapolation leaves5.743 CPU-worker hours.

Retain the existing bounded four-map batching and checkpoint-boundary class
fairness. Their correctness is already qualified, but actual future batch savings
must be measured before claiming sufficient deadline slack. Audit the first real
batch receipts when available; add no new GPU sweep while these required
comparisons remain pending. The GPU supervisor, upstream worker, training batch
coordinator and all four CPU scoring services were verified active by systemd and
PID. Current GPU child is sourcePCA12 alpha1 whole-map proof. No process restart,
model membership change or deadline extension occurred.

## 15:57 UTC — Final fresh-query frontier report qualified before selection

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/frontier-analysis-release.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/frontier-report-validation.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/confirmation/frontier-report-activation.json`.

Prepared a descriptive final frontier report before any endpoint seal or fresh
scores. It must wait for the complete locked assessment, verify the sealed
endpoint membership, runner/analysis/score hashes and exact frozen cost equality,
and invoke the existing endpoint contract. It never selects, replaces or trains
models. All sealed endpoints remain in the output, including negative outcomes.

The report will expose36 views: nine primary retrieval/source-distance measures
plus local-radius correlation, global-distance correlation and log-k RNX area,
each against separately measured projection64, exact CPU lookup64 and coordinate
bytes/row. Primary metrics use the all-nine-source macro estimand; geometry uses
its declared statistic on the entire balanced fresh-query panel. Effective rank,
collapse and multiscale geometry remain attached without imposing an arbitrary
monotonic goodness direction on rank. Missing values are excluded per view with
explicit reasons; equal points are retained. These are point-estimate frontiers,
not simultaneous confidence claims or universal dominance. Construction-stage
cost evidence remains separate; training seconds are not renamed build seconds.

Twelve synthetic checks pass, covering opposite metric directions, ties,
missingness, partial completion, membership/cost mismatch, all36 views, complete
fixture publication, endpoint-hook invocation, idempotence and output-tamper
rejection. The publication fixture mocks the previously qualified endpoint
contract; it does not requalify real fresh evaluation. The actual precompletion
invocation returns WAITING_FOR_COMPLETE_LOCKED_ASSESSMENT and writes no fresh
frontier. The health hook is armed. The initial activation command used system
Python, which lacks NumPy, and stopped before any mutation; rerunning with the
campaign environment succeeded.

SourcePCA12 alpha1 source-distance scoring has completed, while its strict64
full recall and whole-map proof remain live. Proof PID3947301 and all four CPU
scoring service PIDs were verified present; no worker was restarted.

## 16:00 UTC — All source-PCA controls complete; whitening loses across budgets

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-completion-audit-1559.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-pipeline-complete.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-pca-contrasts.json`.

All four prescribed direct-source PCA variants have completed. Audited36 required
consumer receipts and their hashes, including exact whole-map reconstruction;
all eight aliases' reference arrays are absent and all retained self-reference
snapshots match their hashes. Cumulative temporary coordinate payload reclaimed
is13,288,544,000bytes; this is not a simultaneous disk-usage reduction.

PCA12 whitened actual64 full-density recall is B15=6.276042%, B250=22.496745%,
B2000=43.688151%, broad82.652995%. Relative to centered PCA12, paired differences
are B15−0.120443pp[−0.234375,−0.006510], B250−0.859375pp[−1.070964,−0.631510],
B2000−0.478516pp[−0.732422,−0.224609], broad−0.462240pp[−0.677083,−0.240885].
Direct source-distance ratio worsens by0.004733[0.001453,0.007952], reranked ratio
by0.005146[0.002756,0.007576], and5%-oracle-radius coverage falls1.119792pp
[−1.412760,−0.820231]. These conditional2048-query intervals do not estimate new
calibration-draw uncertainty or constitute fresh confirmation.

Actual leased projection/proof seconds by variant:4D centered505.060/549.126,
4D whitened502.919/539.746,12D centered542.372/665.364,12D whitened483.073/646.757.
They are GPU-lane occupancy per full pass, separate from shared CPU fitting,
index construction, lookup and queue wait. The entire pipeline wall time includes
other GPU jobs and CPU scoring and must not be used as isolated construction cost.

Keep all four outcomes and add no alpha sweep. Completing the sourcePCA pipeline
has released the already-prescribed Gaussian seed2/3 and floor1e−5 seed2/3 full
pipelines; the first floor replica map is already in CPU scoring, and Gaussian
seed2 projection is queued. Training comparison batching remains next after those
dependencies. No peak pause or running-job interruption occurred.

## 16:07 UTC — Separate construction stages and recover historical preparation evidence

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/construction-cost-dossier-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/construction-cost-dossier-activation-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/construction-cost-sourcepca-ledger-v1.json`.

An immutable supplemental cost dossier now links all four completed sourcePCA
variants to their own fit, full projection, reconstruction validation, serving and
lookup receipts.35 evidence files were verified and the dossier plus its generator
are registered as37 immutable final-assessment dependencies. Existing frozen cost
report workers and scientific selection criteria are unchanged; this supplements
the original report, whose generic sourcePCA panel rows lacked fitting-stage detail.

The shared four-variant fit took18.106seconds wall, including14.097 source-read
seconds and2.312 CPU-fit seconds. It must not be divided by four as a measured
per-model time, added to its own components, or multiplied for a joint build.
CenteredPCA12 full projection occupied542.372 GPU-lane seconds, while its CPU
index build took251.398seconds and index/search process peak RSS was15.140GiB.
WhitenedPCA12 corresponding values are483.073seconds,151.510seconds and15.143GiB.
Their separately measured exact lookup medians are680.754 and474.351ms per64;
concurrent load was not isolated. The quality loss from whitening therefore does
not establish dominance across every latency/cost axis. Whole-map reconstruction
proof is labelled research validation rather than mandatory first-build work.
No complete end-to-end construction time is claimed.

Historical preparation receipts recover original2M source gathering62.8seconds,
graph conversion/audit18.913seconds, neighbor repacking16.536seconds, and shared
quantized-cache/preparation16.046seconds. The original neighbor-search duration
remains unknown: conversion reused the old graph. Graph identities match from
Card018 through Card101 to actual current training-neighbor bytes. Original12M
shared preparation took406.111 worker seconds inside408.093 process seconds;
those durations describe the same run and cannot be added. OriginalPCA fitting
andPCA768 neighbor-search costs remain unreconciled. A historical865-second draw
log includes other materialization and was not assigned as an exact causal cost.
Shared preparation includes legacy teacher/anchor work unused by plain fresh
heads, so these observations are not presented as a minimal necessary recipe.

The Gaussian seed2 full projection has completed and is entering its prescribed
quality/proof consumers. Floor1e−5 seed2 full strict64 B250 is18.5384%, and the
seed3 pipeline has progressed to scoring/serving. Aggregate replication claims
wait for both replicas. GPU training has resumed at checkpoint boundaries; both
replica coordinators remain live and health reports no unresolved failures.

## 16:11 UTC — Training-source census separates coverage from support size

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/training-source-census-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training_source_census.py`.

Completed bounded provenance reads for six fixed training/calibration sets:
original2M, original12M, nested500K/1M, global2M and sourcePCA50K calibration.
Counts sum exactly to each support size and reproduce the existing original2M
and global2M source receipts. No fresh confirmation data was accessed. The census
and three aligned development endpoints completed in9.19seconds CPU wall.

Original2M, nested500K/1M and the50K PCA calibration contain five natural-data
sources and no diffusion-aesthetic, Flux Klein, Flux Schnell or Z-image rows.
The50K calibration counts are cc12m3,327; commoncatalog6,193; coyo10,375;
laion25,552; megalith4,553. Global2M and original12M contain all nine sources;
original12M includes1,366 diffusion-aesthetic rows. Its other source counts and
all supports' exact identity/provenance hashes are retained in the census.

Posthoc development source contrasts clarify the pooled PCA/ensemble near-tie.
CenteredPCA12 minus12M60K ensemble on commoncatalog(n205) is−4.0976pp B250,
conditional paired interval[−6.8293,−1.1374], while its reranked distance ratio is
worse by0.13855[0.10828,0.16902]. On laion(n908), the B250 difference is+0.8884pp
[−0.6021,+2.3421], with worse distance ratio+0.05968[0.04480,0.07590]. On Flux
Schnell(n92), B250+4.2029pp[−0.2174,+8.7681] does not establish a gain over the
ensemble. Relative to the original2M Gaussian12 seed1 head, PCA's B250 advantage
on Flux Schnell is+9.0580pp[5.0000,13.2627] and on Z-image+9.8321pp[6.3789,13.1906].

These are exploratory, non-simultaneous query intervals for fixed models; source
provenance is not a semantic-domain definition. Architecture and support size
remain confounded. The already-prescribed original/global2M controls provide the
matched coverage experiment. Diffusion has only one development query and is
explicitly given no bootstrap interval here. The final balanced nine-source
assessment remains necessary and its frozen protocol is unchanged.

Gaussian seed2 whole-map proof and floor seed3 full consumers remain active;
no extra GPU sweep or model fitting was added.

## 16:17 UTC — First full Gaussian replica repeats the local-recall gain and broad-budget loss

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-first-full-audit.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-full-progress.json`.

The seed2 centered Gaussian12 readout completed all11 required full/raw/sparse/
source/serving/lookup/proof consumers. Their receipts and score hashes pass an
independent lifecycle audit. Whole-map regeneration matches exactly; all three
coordinate aliases are reclaimed and retained self-reference snapshot hashes pass.
The coordinator has advanced to the prescribed whitened seed2 variant.

On full103.8M references with its own strict64 outputs, seed2 Gaussian12 scores
B15=4.508464%, B250=18.639323%, B2000=40.065104%, broad82.285156%. Relative to
its own original seed2 four-dimensional head, paired differences are B15+3.287760pp
[2.942708,3.606771], B250+9.225260pp[8.463542,9.961100], B2000+8.271484pp
[7.259115,9.228760], broad−2.721354pp[−3.268229,−2.151611]. Conditional query
intervals use the fixed2048 development identities; no support/calibration-draw
uncertainty is inferred. This repeats seed1's directional tradeoff, but seed3 is
still pending and the planned replica-only aggregate is not yet available.

The floor1e−5 seed3 strict64/full/source consumers remain live. Authoritative
process checks show the CPU scoring children progressing and the GPU moving from
Gaussian proof to training and the next Gaussian projection. No timeout was
interpreted as failure and no live worker was restarted.

## 16:23 UTC — Fixed covariance floor gain repeats on both full-density replicas

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-completion-audit-v2.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-full-complete.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-contrasts.json`.

Both prescribed floor1e−5 replicas are complete at full103.8M reference density.
Audited14 required consumers, both exact full-coordinate reconstruction proofs,
all six evicted aliases and retained self-reference slices. Independently
recomputed120 aggregate metric means and seed effects across all32 available
raw/full/policy report groups; every source score and per-query hash matches.
Cumulative temporary file bytes reclaimed are9,966,408,256. The v2 audit clarifies
that mixed64 source-distance comparisons were not prescribed; the original
wording-only version is retained. No missing prescribed strict64 result remains.

For seeds2/3 only, fixed1e−5 versus each own1e−4 floor, strict64 full-reference:
- B15+1.051432pp[0.900065,1.204468].
- B250+3.473307pp[3.191691,3.774414], individual seed gains3.750000/3.196615pp.
- B2000+4.433594pp[4.031576,4.837280].
- Broad budget+0.419922pp[0.278320,0.566447].
- Direct distance ratio−0.033920[−0.036897,−0.031033]; reranked ratio
  −0.020425[−0.022098,−0.018877];5%-oracle-radius coverage+5.903320pp
  [5.436117,6.391724].

Against ownzero-power controls, replica-only B250 gain is+9.378255pp
[8.883423,9.884481], individual effects8.994141/9.762370pp. B2000+10.437826pp;
broad+0.120443pp[−0.058594,0.297852] does not establish improvement or equivalence.
Reranked distance ratio improves0.067418[−0.071483,−0.063697] in difference
notation, and5%-oracle coverage rises17.381185pp[16.612630,18.156047]. Actual
replica B250 values are18.538411% and19.248047%, broad85.260417% and84.798177%.

Allthree-seed averages include exploratoryseed1 and remain separately labelled:
B250+3.130425pp versus1e−4 and+9.124349pp versuszero. The replica-only averages
are the replication readout because1e−5 was chosen from seed1's exploratory
floor sweep before being applied unchanged to2/3. Intervals condition on the
fixed models and2048 development queries; they do not quantify training-support
or calibration-draw variation and are not fresh confirmation.

Keep these outcomes and the originalfloor/zero controls; add no further floor
search. This affine change needs no additional neural optimization and retains
12 dimensions/48bytes per reference row. It does not automatically outrank the
PCA/ensemble alternatives on every quality/cost axis. Final selection continues
under the existing rules. Floor pipeline completion has released its storage;
training-comparison batching now waits only for remaining Gaussian replicas.

## 16:30 UTC — Replication, coverage and construction costs published in the development article

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v3.json`, `gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/public/frontier-data/20261001T162804Z/`, http://gsv.local:5194/explorations-unseen-frontier.

The article now includes the completed fixed-floor seed2/3 replication, first
Gaussian replica, training-source census, and separate construction stages.
Floor1e−5 versus1e−4 replica-only B250+3.47pp[3.19,3.77], broad+0.42pp,
and reranked source-distance ratio−0.0204 remain distinct from exploratoryseed1.
Gaussianseed2 B25018.64%, own4D difference+9.23pp with broad−2.72pp;
seed3 remains pending. Original2M/PCA50K coverage is5/9 sources, while12M
and global2M cover9/9. The posthoc commoncatalog loss and diffusionn1
caveat accompany pooled PCA comparisons. SourcePCA sharedfit18.11s,
full12D projection542.37s and separateCPU index251.40s are not summed as
an observed end-to-end build; original neural neighbor-search cost is unknown.

Frozen snapshot contains146 completed endpoints. All score/projection/source-
distance/lookup bindings and10 linked evidence documents pass. Full build passes
historical claim/publication checks, frontier verification, content validation,
TypeScript and Vite. Desktop/mobile UI checks pass:75 FP32 endpoints,25 under
16bytes/row,55 with lookup timing; no console errors or mobile overflow.
Screenshots and logs are retained under the publication artifact directory;
older evidence bundles remain. No fresh confirmation or external deployment.

Capacity refreshed:854,872 neural updates,12 feature maps and30 training maps
remain. Conservative serial single-map scenarios require18.12–19.61 GPUh with
17.33h until selection, before unmodeled overhead. Existing four-model shared
projection/proof batches are therefore important; their actual savings remain
unmeasured until the first batch completes. Keep prescribed controls and fair
queue; add no new sweep. UpstreamCPU projection has passed65M references and
GPU is proving Gaussianseed2 alpha1. Latest health has no unresolved failures
or unexpected inactive services; finalizer remains armed for its original window.

## 16:34 UTC — Fixed-floor source effects extend beyond original training provenance

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-source-diagnostics-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/floor_replica_source_diagnostics.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/floor-replica-source-input-v1.json`.

Posthoc development diagnostics average the paired effects of fixed replicas2/3
before resampling shared query identities. Recomputed140 means against the frozen
aggregate/source report; all39 bound source evidence files and per-query hashes
validate. Seed1 remains excluded. Bootstrap intervals use2000 draws, conditional
on fixed models, without multiplicity adjustment; no intervals for groups below32.
No fresh confirmation input, selection rule, GPU training or scoring changed.

Against floor1e−4, both seeds improve B250 and reranked source-distance ratio
in every one of the eight sources with at least32 development queries. Mean B250
source gains range2.2439pp(commoncatalog) to5.2998pp(Zimage); all eight conditional
intervals are positive. For sources absent from original2M training: FluxKlein
n65 gains4.6154pp[3.0769,6.2051], FluxSchnell n92 gains3.5145pp[2.3542,4.7101],
Zimage n139 gains5.2998pp[3.8609,6.7866]. Reranked ratio effects are respectively
−0.020349[−0.028628,−0.012568],−0.020690[−0.028608,−0.013748],
−0.030184[−0.037073,−0.023475]. These labels encode provenance, not semantic
domains or arbitraryOOD evidence. Diffusion has one query and remains unresolved.

Broad-budget source effects are less consistent: commoncatalog average is zero
with opposite seed signs; megalith and FluxKlein intervals cross zero. Relative
to centered/zero-power controls, all eight B250 and reranked-ratio intervals favor
the fixed floor, but all eight broad-budget intervals cross zero. Preserve these
tradeoffs; do not interpret an interval crossing zero as equivalence.

Authoritative process checks found GPU supervisor3716412, Gaussian coordinator
3722074, training batching3891488, dimension pipeline3868810, upstream projection
3126435 and all four full/source CPU pool leaders live. Seed2Gaussian alpha1
whole-coordinate proof passed exactly and both seed2 variants are now complete;
the coordinator advances to seed3alpha0. GPU training2M-global-seed3 is live.
Native4D has11,272,192 completed rows, upstreamCPU exceeds65.5M;48.17GiB free.
No unresolved health failures or unexpected inactive services. This turn adds
source-specific evidence while the existing full-density work continues.

## 16:45 UTC — Gaussian aggregation wording corrected against the frozen plan

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-gaussian-scope-correction.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-comparison-plan.json`, http://gsv.local:5194/explorations-unseen-frontier.

The originalGaussian comparison plan prescribes allthree seeds for each aggregate,
including exploratoryseed1. Earlier article and16:13 process wording referred to
a planned replica-only/two-replica aggregate; that wording was incorrect. Corrected
the article to identify allthree-seed aggregation and distinguish seeds2/3 as the
additional replication evidence. Added an exact frozen-plan download and archived
corrected prose, plan and successful fullbuild log. Per-seed findings and146point
snapshot are unchanged. The separately prescribed covariance-floor2/3 replication
average remains correct. Any future Gaussian2/3-only summary must be labelled a
supplemental diagnostic, not substituted for the original three-seed plan.

Scheduler inspection confirms class-service accounting includes completed training
members, avoiding credit resets; utilitywork remains ahead ofcore training/native
work. Native transforms are not stranded behind alltraining. Latest core-service
observation:2206.76s native versus1944.73s training sincepolicy start. Current
seed3centered projection has completed all103,816,750 rows, and allfour CPU
scorers are live; GPU whole-coordinate proof is running. Strict64 seed3 scores
remain pending, so no combined replication claim is made yet.

## 16:50 UTC — Centered Gaussian full-density replication completes across three seeds

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-centered-replication-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-centered-replication-contrasts-snapshot-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-centered-replication-lifecycle-snapshot-v1.json`.

Seed3 centeredGaussian strict64 full103.8M scoring is complete: B25019.143880%,
broad82.900391%, rerankedsource-distance ratio1.15175179. Seed1/2 B250 values
are18.460286/18.639323%. Allthree own4D-matched B250 effects are positive:
8.759766/9.225260/9.651693 percentage points.

Prescribedall3 aggregate, including exploratoryseed1, strict64/full:
- B15+3.383247pp[3.135824,3.626356].
- B250+9.212240pp[8.705485,9.728787].
- B2000+8.543837pp[7.886258,9.196072].
- Broad−2.543403pp[−2.961236,−2.113715], seed effects−2.867839/−2.721354/−2.041016.
- Directratio−0.192017[−0.203055,−0.181665].
- Rerankedratio−0.066939[−0.071652,−0.062802].
-5%-oracle-radius coverage+16.358507pp[15.545681,17.183187].
Source-macro n≥32 B250+9.142161pp[8.504401,9.848668], broad−2.899232pp
[−3.548811,−2.249491]. Intervals condition onfixedmodels/queries, notsupportdraw
uncertainty. Same2Msupport, calibrationidentities andfixedGaussianmatrix are shared.
The width/storage increase remains4→12D,16→48bytes/reference. No freshconfirmation.

Addedautomaticcompletion audit immediatelyafterthe existingfeature-replica report
inhealth orchestration. The realpartial audit verifies all11 requiredconsumer
receipts percompletedvariant, wholecoordinateproof, evictedaliases/retainedslices,
and independently recomputes availableaggregate means andseed effects fromactual
per-queryarrays. Validationpasses8 checks: realdata plus rejectionofmissingconsumer,
changedvariantorder, wrongproofhash, missingaggregateseed, changedmean, corrupt
per-queryhash andcorruptretainedslicehash. Noevidencefiles changedbyvalidation.
Currentauditcovers3/4 newvariants and30 aggregatemetricmeans. Seed3alpha1 remains
pending; onlycenteredreplication is complete, notthe entirefour-variantpipeline.
Auditworker/validation/activation receipts are under the same campaign assets.

## 17:01 UTC — Mandatory native transforms now receive a share of total GPU service

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-plan.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-validation.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-activation.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/balance_total_gpu_queue.py`.

Earlier core scheduling correctly balanced native transforms against neural
training, but excluded utility projection/proof/qualification work. Actualnative
service was only2206.76/14066.38=15.6882% ofallGPUlease seconds since that policy
began. The previous no-stranding inspection verified core ordering; it did not
establish enough total service to meet the mandatorybaseline deadline. This is
a capacity limitation, not a numericalworker failure or quality-based decision.

Replaced the health hook with a new tested scheduler targeting60% oftotalGPUlease
service for the two mandatorynativefull transforms untilbothfinish. It includes
utility work and completedjobs in service totals, clipsservice atpolicy start,
counts a live segment exactlyonce, and picks the less-served unfinishednativehead
when nativecredit isbehindtarget. Non-nativejob relativeorder ispreserved inside
the remaining share. Oncebothnativeheadsfinish, remainingwork receivesallcapacity.
Queue writes use registrylock; currentnative12D segment wasconfirmedlive andleft
untouched. Allscientificarms, numericaljob specs, querypolicies, CPUscoring gates
and frozenconfirmationdeadline remainunchanged. Dynamicjobinsertion andhealth
cadence meanthis is a measuredservice target, not an exact instantaneous quota.

Eleven pure scheduling/accounting tests pass, including completedservice credit,
currentsegment clipping/deduplication, utilitycounting, exact60% boundary, otherjob
order andterminal handling. Newworker/validation hashes are boundinimmutableplan
andactivation receipts; previouscorepolicy remainsarchived. Firstqueue publication
matches chosenjob while authoritativeGPUchildremainsrunning.

Atactivation, remainingnative work proxy is7.3946GPUh
frommeasured historicalrowrates, with16.8391h untilselection.
At60% service, nominalnativefinish plusassumed2h downstreambuffer uses
14.3244h. A20% longer
native-runtime scenario plusbuffer uses16.7893h,
leaving onlyabout3minutes inthatconservative scenario. This isnot acompletion
forecast guarantee: watch actualsegments andscoring, andmake furtherexecution
adjustments ifneeded withoutchangingthe scientificprotocol.

The finalGaussianvariant fullprojection is complete; CPU/serving checks and
wholemapproof remain. Sharedtraining-comparison batching still waits onthat
completion. Revisitedoriginal2M graphmetadata andscopedCard005/localtiming records;
nooriginalsearchduration recovered. Conversion/audit time andhistoricaltime caps
remain distinctfrom measuredsearchcost. No newcost claim oradditionalGPU sweep.

## 17:06 UTC — First native checkpoint handoff under total-service scheduling verified

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/native12d-total-service-boundary-audit-v1.json`.

Native12D advanced from7,077,888 to10,616,832 rows in511.456 GPUlease seconds:
6,919.36 rows/s,99.532% ofthe6,951.88 rows/s historicalforecast assumption.
The segment exited0 withPASS andthe queuedfinalGaussian wholemapproof started
normally afterward; authoritativeGPU child4068641 wasconfirmedlive. No jobwas
interrupted. This supports thecurrentrate assumption foroneobservedsegment,
notguaranteed futurethroughput orbaselinecompletion. Nativefull4D remains11.27M;
remainingGaussian CPU scores andproof stillgatethe firsttrainingcomparisonbatch.

## 17:12 UTC — All Gaussian replicas complete; shared batches and dimension prefixes released

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replication-complete-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-completion-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-complete-contrasts-snapshot-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-replica-final-evidence-bindings-v1.json`.

Allfour newGaussian seed2/3 alpha0/1 variants completed. Independentfinal audit
checks44 requiredconsumerreceipts,4 whole-coordinate reconstructionproofs,
12 evictedaliases and90 aggregate metricmeans/seed effects recomputedfromper-query
arrays. Sequentialtemporary coordinatefiles total19,932,816,512 bytes reclaimed;
this isnotasimultaneousdiskfreeincrease. Automaticreport keepsrefreshingitsepoch,
so the frozenaudit's originalreporthash isexplicitlybound toan exactimmutable
snapshot through the companionbindings receipt. Originalscore/proof files persist.

Seed3alpha1 strict64fullB25016.070964%, broad81.484375%, rerankedratio1.16962049.
Across theprescribedall3 seeds, whiteningminuscenteredGaussian is B250−2.809245pp
[−3.038194,−2.582438], broad−1.269531pp[−1.482259,−1.069878], rerankedratio
+0.017636[0.016439,0.018873]. Allseeds haveB250loss. WhitenedGaussian stillbeats
ownoriginal4D B250 by+6.402995pp[5.953722,6.857693], butbroad falls−3.812934pp
[−4.293620,−3.373454]; rerankedratio improves−0.049303[−0.053856,−0.045279].
CenteredGaussian own4D differencesremain+9.212240pp B250,−2.543403pp broad,
−0.066939 rerankedratio. This supportsrepresentation-specific covariance controls,
notuniversalwhitening. All3 summariesincludeexploratoryseed1; fixedsupport and
conditionalquery intervals are notfreshconfirmation orsupport-draw uncertainty.

Aread-onlypreflightverifiedthe firstfourreadytrainingparents andactualcheckpoints:
repaired12Mseed1 plusoriginal12Mseeds1/2/3, all exactlycheckpoint060000, currenthashes
matching priorwholemapproofs. Allfourarelegacyfullmaps torestore, notamixtureofnew
projectionandrestore. Actualfuturebatchspeed remainsunmeasured. AfterGaussian
completion, coordinatorsautomaticallyqueued restore-training-batch-001 (fourmodels)
and project-full-2m-s1-frozen-feature-gaussian12-prefix4 (firstdimensionvariant).
Firstbatchpreflight receipt: `gsv:/data2/latent-basemap-research/frontier-20261001/training-first-batch-preflight-v1.json`.
Native4D fullprojection isliveunderthenewtotal-service scheduler; no workerrestart
orqualificationgate bypass occurred. Remainingbatch/dimensionquality andcosts pending.

## 17:16 UTC — Article refreshed with complete Gaussian replication and floor-source diagnostics

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v4.json`, `gsv:/home/enjalot/.agent/moonshine/basemap-research-arcs/public/frontier-data/20261001T171318Z/`, http://gsv.local:5194/explorations-unseen-frontier.

Publishedaninterimlocal152-endpoint snapshot. Gaussiansectionnowshowseachseed's
B250 andown4Dpairedgain/broadloss, plusall3 aggregate+9.21pp B250/−2.54pp broad
andrerankedratio improvement. It explicitlyincludesseed1explorationandconditions
intervals onfixedmodels. Whiteningsectionnowusescompletedthree-seedloss−2.81pp
B250 and+0.0176rerankedratio, whilejoint12 floorcorrectionretainsreplica-only2/3
results. Addedposthocsource floor-diagnostics, absence-fromtrainprovenancecaveat,
multiple-comparison caveat anddiffusionn1 limitation. RemovedstaleGaussianpending
claims; separatefreshconfirmation andsavedfullbaselines remainpending.

All152 pointreceiptbindings and13 evidencelinks validate. Fullclaim/publication/
content/TypeScript/Vite buildpasses. UIchecks pass78 FP32 endpoints,25 under16B,
58 lookuptiming endpoints, desktop/mobile withnooverflow orconsoleerrors. Retained
articlecopy, buildlog, UIresult andscreenshots arehashedinpublicationv4; earlier
bundles remain. NativeGPU andupstreamCPU transforms stayedlive duringediting;
latestupstreamcount70,844,416, healthno unresolvedfailures/unexpectedinactive.

## 17:33 UTC — First shared restoration passes; serving-state dependencies measured

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/training-first-batch-restoration-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/serving-state-footprint-v1.json`.

The first four-model training batch restored the repaired seed-1 and original
seed-1/2/3 12M 60K checkpoints over all 103,816,750 rows. Every coordinate hash
matched its original full map. Worker time was 303.026 s; the independent GPU
lease event was 306.182 s. One source traversal covers 318,925,056,000 logical
float16 bytes. This avoids three logical traversals versus four separate passes,
but neither physical disk traffic nor a controlled serial speedup was measured.
Actual batch-64 benchmarks, query-policy scoring, lookup and final batch proof
remain pending; this receipt establishes only restoration correctness and cost.

The serving-state inventory binds existing inference receipts and saved-state
manifests. The Gaussian single-network 12D FP32 package is 56,762,097 bytes;
the 12M 60K three-network package is 170,090,421 bytes; source PCA12 alpha0 is
222,350 bytes including both F64 audit and F32 deployment parameters. These
packages do not retain training reference values. Saved cuML 2M array dependencies
occupy 12,941,466,912 bytes for 4D and 13,069,466,168 for 12D, counting distinct
inodes within each state. Both include 12,288,000,000 bytes of raw training-input
payload, which the full-transform workers upload once per process.

The upstream 4D saved-state dependency inventory is 26,807,048,417 bytes by
unique inode (26,927,048,545 logical array-file bytes). It includes two separate
2M-by-1536 FP32 input arrays with different recorded hashes, referenced by the
UMAP and nested search states. This is the actual saved dependency collection,
not a claim that two copies are the minimum needed. File sizes are separate
from peak RAM/VRAM, incremental physical storage, reference-coordinate storage,
index memory and runtime dependencies. Neural/PCA package content hashes were
checked; large baseline arrays received header/size checks against hash-bound
manifests without a new full content rehash. Saved-baseline full-density scores
and matched batch-64 timings are still pending, so no dominance claim follows.

## 17:40 UTC — First Gaussian 4D prefix loses matched retrieval quality

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix4-seed1-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix4-seed1-contrasts-snapshot-v1.json`.

Seed 1 actual FP32 batch-64 scoring against all 103,816,750 references is complete.
B250 recall is 6.777344%, broad recall 75.722656%; projection is 0.241603 ms/64
and warm CPU lookup 4.639658 ms/64 at 16 coordinate bytes per reference. Relative
to its original trained 4D head, B250 is −2.923177 percentage points (conditional
query 95% interval [−3.463542, −2.376302]), broad recall −9.645182 points
[−10.498128, −8.808594], and reranked source-distance ratio worsens by 0.084312
[0.077659, 0.091739]. Relative to its own 12D Gaussian parent, B250 is −11.682943
points and reranked ratio worsens by 0.145801. Fourteen paired metric means were
independently recomputed from hash-verified per-query arrays; source report and
all score/timing receipts are bound in the immutable readout.

This is one fixed seed and support draw, not a family aggregate or fresh test.
All three prescribed seeds and 6D/8D prefixes remain queued regardless of this
negative outcome. Whole-map reconstruction proof is still pending. The lookup
measurement uses the established warm CPU protocol; missing comparable original
4D lookup timing prevents a full lookup-cost dominance claim. This result shows
loss of quality at equal reference-coordinate storage, not universal domination.

## 17:49 UTC — First prefix proof closes; training batch enters CPU scoring

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/arms/prove-2m-s1-frozen-feature-gaussian12-prefix4-full/result.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/arms/benchmark-training-batch-001/result.json`.

The first seed's Gaussian 4D prefix now passes whole-map reconstruction over
103,816,750 rows with the original coordinate hash. Proof worker time is
234.864 s and GPU lease time 238.698 s. This resolves the proof-pending condition
in the preceding seed-1 readout. The dimension pipeline has advanced to seed 2.

The four-model 12M 60K batch passes compact-package tensor equality and original
query replay checks. FP32 CPU-to-CPU projection medians per 64 queries are
0.236829 ms (repaired seed 1), 0.241328 ms (original seed 1), 0.250710 ms (seed 2)
and 0.247128 ms (seed 3). These are projection-stage timings, excluding source
reads and lookup. Its own-policy CPU scoring has started with the repaired arm;
whole-batch scoring, lookup and shared final proof remain pending. Both native
GPU baselines and upstream CPU UMAP continue. Recent native segment rates imply
about 6.85 GPU-hours remaining, approximately 13.42 elapsed hours at the 60%
allocation target plus a two-hour scoring buffer, versus 16.07 hours available
at the capacity check. A 20% runtime increase leaves only about 22 minutes of
that margin; this is a forecast, not a completion guarantee.

## 17:57 UTC — Graph repair has no clear matched seed-1 retrieval benefit

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/graph-repair-seed1-strict64-readout-v1.json`.

The first repaired-versus-original 12M 60K pair now has full-reference FP32
batch-64 recall and source-distance scores. Repaired B250 is 11.471354% versus
11.477865% for original: −0.006510 percentage points, conditional paired-query
95% interval [−0.634847, 0.592448]. Broad recall changes by +0.166016 points
[−0.559977, 0.937581]. Reranked source-distance ratio changes by +0.001021
[−0.005581, 0.007901], where larger is worse. Seven paired metric means were
independently recomputed from hash-verified per-query arrays.

The repaired graph passed strict native recall15 of 98.925781% on 1,024 separate
training probes; this is graph-construction qualification, not heldout model
quality. Its probe panel differs from the earlier 512-probe exploratory graph
audit, so those values are not a matched graph-effect estimate. The model result
shows no clear seed-1 benefit at this dose; intervals crossing zero do not prove
equivalence. Seeds 2 and 3 remain prescribed, as does fresh confirmation for
selected families. This is one fixed support draw and the development panel.
The first batch's other members and final shared proof remain pending; CPU
workers have advanced to original seed 2 while native GPU projection continues.

## 18:05 UTC — Secondary cuVS map-lookup study prescribed; API qualification queued

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-plan-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-candidate-validation-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/jobs/qualify-cuvs-map-lookup-v1.json`.

The exact CPU lookup measurements do not establish a cuVS search frontier.
Prescribed a separate development-only GPU IVF-Flat lookup study on seven fixed
maps: original 2M 4D, centered Gaussian12 seed1, source PCA12 alpha0, 12M 60K
ensemble, native cuML 2M 4D/12D and upstream UMAP 2M 4D. This tests search within
existing map coordinates; it is not a source-space ANN or multi-GPU scaling
benchmark. Primary candidate selection and fresh confirmation remain unchanged.

The fixed protocol trains 4,096 lists on 1,048,576 uniformly spaced reference
rows, then extends the index over all103.8M references in1,048,576-row chunks.
Search probes are1/4/16/64/256; retrieve1,024 map candidates, exclude own identity,
deduplicate and order the returned set by FP64 distance/global row ID, then retain
250. Approximation is measured against stored deterministic exact-map250 results
and the same deterministic encoder-ID recovery metric. It does not claim to
recover boundary ties omitted by ANN or substitute for primary expected-tie
recall. Projection, map reconstruction, index build, transfer, search and CPU
candidate normalization costs remain separate; no sum is called an observed
application latency. Every probe setting remains visible.

Full runs are NOT ARMED. They require both native full transforms, the primary
fresh-confirmation runner, and prescribed training/dimension pipelines to finish.
Their maximum GPU allocation is2hours, latest start is hour44, and the48hour
expiry and24GiB disk reserve remain binding. Only one own-restored map may be
held at once, under the existing cache-consumer locks. Missing expensive baseline
maps must be diagnosed before any new restoration is authorized by the worker.
Implementation, GPU qualification and lifecycle validation remain necessary.

Installed only the1.5MiB cuvs-cu12==26.8.1 Python wrapper into an isolated target
directory. Existing libcuvs26.8.1, pylibraft26.8.0, numpy2.4.6, CUDA bindings12.9.7
and CuPy14.2.0 satisfy its declared dependencies; the active environment was not
modified. CPU validation covers self exclusion, duplicate IDs, sentinels, FP64
ordering,64-bit IDs and insufficient-candidate rejection. A120-second-capped
synthetic qualification is queued through the existing GPU lease, with95 source
bindings. It tests4D/12D,8,192 references, reversed extension chunks, IDs above
2^40 and exact all-list top250 recovery. API evidence:
https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-ivf-flat.

## 18:12 UTC — First shared batch fully audited; article updated to164 endpoints

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/training-first-batch-completion-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v5.json`, http://gsv.local:5194/explorations-unseen-frontier.

The first four-model shared batch completed all own raw/full/mixed64/FP32-64
scores, source-distance and lookup consumers, followed by whole-map proof and
cache eviction. The independent audit passes42 evidence bindings and generates
one-model restoration descriptors from the bound group proof. Its mutable
progress input is preserved byte-for-byte in a frozen snapshot. Observed shared
restoration/proof worker times are303.026/348.866 s; GPU lease times are
306.182/352.429 s. Two logical full-source passes replace eight serial protocol
passes, avoiding1,913,550,336,000 logical input bytes. These are no claims about
physical disk traffic, controlled speedup or measured per-model construction
latency. Batch002 is released and waiting for its restoration.

The article now freezes164 endpoints at18:10 UTC. Added the6-row serving-state
footprint table, its duplicate-state/runtime-memory limits, the completed shared
batch, the negative first-seed4D Gaussian prefix, and the inconclusive first-seed
graph repair. All remain explicitly developmental. The completed three-seed
Gaussian and fixed-floor replication claims keep their existing scope. No saved
UMAP full-quality or fresh-confirmation claim was added. All18 evidence links
exist; the full build and frozen point receipts pass. Desktop/mobile checks pass
with84 FP32 endpoints,31 at or below16 bytes and64 lookup-timing endpoints, no overflow
or console errors. Article, build log, UI receipt and screenshots are preserved
under `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-publication-20261001T181020Z/`.

## 18:23 UTC — Secondary lookup worker drafted with primary-work gates

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/run_cuvs_map_lookup.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs_lookup_contract.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-worker-contract-validation-v1.json`.

Drafted the separate cuVS map-lookup worker. Its fixed model-to-endpoint mapping
uses each existing actual64 query artifact, including native and source-PCA
aliases. It requires all primary completion receipts, a start before hour44,
remaining secondary GPU budget and the existing authority. Qualification,
restoration and search lease time all count toward the2hour secondary budget.
The worker holds a shared cache-residency lock while using a reference map.

The draft builds/extends the fixed IVF index, retains every prescribed probe
setting, records candidate overlap and deterministic source-ID recall against
the same exact-map candidate policy, and separates CPU-to-CPU lookup from GPU
search API timing. CPU-to-CPU lookup includes query transfers and FP64 ordering
of returned candidates. Invalid candidate settings are retained with failure
reasons and no pooled frontier point. Repeated candidate outputs are retained
so stability can be checked. Device use is sampled, explicitly not an exact
peak; host peakRSS and stage timings are recorded separately.

Fourteen CPU contract/syntax checks pass, including each missing prerequisite,
failed qualification, time boundaries and exhausted budget. This does NOT
qualify the full GPU worker, index memory, cache lifecycle or orchestration.
The worker remains a draft, no full job is released, and the small synthetic
API qualification is still queued. Next work is to inspect that qualification,
implement/validate the restore-and-cleanup coordinator and CPU summary, and
exercise the complete worker through a small fixture before arming its gates.

## 18:31 UTC — Shared cuVS lookup engine passes synthetic GPU qualification

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs_lookup_engine.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/arms/qualify-cuvs-map-lookup-engine-v1/result.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-worker-contract-validation-v2.json`.

Extracted the index/extension/search/timing/candidate-export/metric engine so its
actual implementation could be exercised independently of the full-run guards.
The synthetic GPU qualification passes for4D and12D,8,192 references and256
queries, in2.445 worker seconds (2.819 GPU lease seconds). Each case uses an
independent exhaustive FP64 top250 oracle, duplicate coordinates, query identity
exclusion and repeated timings. Searching all64 lists reproduces exact top250
and top15 ID recovery, with repeated candidates stable. The insufficient
one-list setting is retained as invalid rather than assigned a pooled score.
Candidate exports and recomputed ID-recall means are checked in the worker.

The eligibility contract now also requires this engine receipt and charges both
qualification jobs to the secondary GPU budget. Fifteen updated CPU guard/syntax
checks pass. The API qualification with reversed extension and IDs above2^40
is still queued. Full-scale index memory, restoration/cleanup lifecycle, the
coordinator and CPU summary remain unqualified/unimplemented; no full-corpus
lookup job is released. Files bound by this qualification are now frozen and
must be versioned if a correction is needed. The primary batch002 benchmark
also completed, releasing its own-policy CPU scoring while native projection
continues.

## 18:45 UTC — Secondary cache lifecycle and coordinator validated on fixtures

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs_lookup_cache.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs_lookup_coordinator.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-cache-validation-v2.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-coordinator-validation-v1.json`.

Fifteen cache lifecycle checks pass on temporary synthetic files. They cover
owned-only reclamation, retaining borrowed maps and all evidence, open file
readers, queued consumers, partial/unlisted hardlinks, same-size content
corruption, descriptor/ownership mismatch, altered lookup evidence, altered
self slices/query IDs, path escape and symlink rejection. The first validation
version remains preserved; version2 adds a true content-hash corruption case
rather than relying on a preceding ownership-hash mismatch.

Five coordinator integration checks pass with simulated GPU output/ledger events
and actual temporary registry/ownership/cleanup operations: one exact restore,
two searches, waiting for ledger settlement, owned cleanup versus borrowed
retention, preserved evidence, and aborting a corrupted restore before search
or deletion. No live queue or research map was changed by these fixtures.
A read-only real-input preflight resolves all four completed neural/PCA cases;
only the three saved-model endpoints remain pending. All17 existing lookup
plans share the same256 timing-query indices. Original2M4D currently has no
matched CPU lookup receipt; the coordinator preserves that missing comparator.

The API qualification was moved from queue position11 to the next eligible
natural boundary after waiting since18:04; every other relative order and job
hash remains unchanged, native60percent service balancing stays active, and
no running process was interrupted. Engine qualification already passes. Full
secondary work remains unarmed pending that API result, final release review
and a CPU paired-summary/source-distance path. The primary coverage batch is
still completing its shared proof; initial matched recall and distance pairs
are now available in the existing automatic training-comparison report.

## 19:00 UTC — Secondary lookup released; second training batch audited; deadline margin protected

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup/release.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-activation-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-cpu-validation-v2.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-second-batch-completion-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/native-full-1859-forecast-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness65-plan-v1.json`.

The API qualification completed at18:43:28 in0.363284 worker seconds. Its4D/12D
synthetic cases pass reverse-order extension, global IDs above2^40, duplicate
coordinates, identity exclusion, and independent all-list exact top250 parity.
This is API/candidate correctness evidence, not full-corpus speed or recall.
Together with the earlier shared-engine qualification, it clears both synthetic
GPU gates.

The separate CPU consumer now recomputes deterministic source-ID B15/B250 and
exact-map top250 overlap from exported candidates. Paired query intervals,
source strata and source-macro groups with at least32 queries remain explicit.
Optional original-FP16/FP64 source-distance reranking uses at most90 elapsed
minutes from the first completed case and stops5minutes before authority end,
in fixed model/probe order. It checks source-truth arithmetic and baseline
radius/mean parity, retains undefined ratios, and does not label diagnostic
scoring wall time as serving latency. Thirteen synthetic tests pass, including
independent FP64 vector/set oracles, corruption rejection, invalid probes,
missing CPU timings, exact comparator retention when all ANN settings fail,
optional-budget expiry, and point-frontier direction/ties. Version1's12 checks
remain preserved; version2 adds the all-invalid exact-comparator case.

Release verification freezes118 bindings and both GPU qualifications. The GPU
coordinatorPID45743 and CPU consumerPID45748 are active, waiting respectively
for primary completion and exported cases. Five primary gates remain closed:
both native full transforms, fresh confirmation, prescribed training comparisons
and dimension prefixes. No full secondary search has been queued. The7200GPU
second budget includes qualifications, restores and searches; latest start is
hour44. CPU scoring can overlap the next GPU index, using retained candidate
IDs after owned reference-cache cleanup. The original2M4D CPU lookup comparator
is still missing and remains null. Full-scale cuVS memory/performance remains
unmeasured. The released workers must now be versioned for further corrections.

Training batch002 has completed full scoring, own-policy timing, whole-map
restoration proof and cleanup. Its four models are global2M seeds1/2 and rebuilt
original-support2M seeds1/2. The cumulative independent completion audit checks
82 evidence bindings for8 of30 prescribed models; mutable progress is preserved
in an identical frozen snapshot. Batch002 restore/proof workers took308.962 and
315.765seconds, with312.744 and319.664GPU lease seconds. As with batch001, two
shared source traversals replace eight serial-protocol traversals; this is a
logicalI/O accounting statement, not controlled physical-I/O speedup. The first
two coverage-seed intervals still cross zero; the third seed remains prescribed.
Batch003 is advancing and includes the rebuilt seed3 and500K support cases.

The18:58 checkpoint forecast leaves6.121native GPU hours and14.858wall hours
until selection. At60percent service plus an assumed2h scoring allowance, the
nominal estimate is12.202h; a20percent lower throughput estimate is14.752h,
leaving about6minutes. Increased the existing boundary scheduler to65percent,
preserving its original accounting epoch and all accumulated service. Four
share-boundary/completion checks pass. The old plan is archived with its exact
hash; no numerical worker, job specification, non-native relative priority,
selection rule or running process changed. The same scenarios become11.417h
and13.771h, leaving about65minutes in the slower case. These are planning
scenarios, not completion guarantees. Upstream CPU projection was84,672,512
of103,816,750rows at18:55; health had no unresolved failures.

## 19:07 UTC — Coverage source diagnosis and full remaining-work capacity audit

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/coverage-seed12-source-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/coverage-seed12-contrasts-snapshot-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/development-capacity-1906-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/cuvs-lookup-health-registration-v1.json`.

Independently recomputed154 pooled/source/source-macro means for coverage seeds1
and2 under their own strictFP32 batch64 query policy. All match the stored
paired report;18 evidence bindings and its exact snapshot are retained. No
partial-seed aggregate is published. Source-macro B250 differences are
−0.14988pp[−0.84480,+0.55230] and+0.82684pp[+0.04847,+1.58210]; the effect is not
consistent across the two seeds. Wider support includes66,104 Flux Klein rows
versus zero in original2M. On its65 development queries, source-reranked distance
ratio improves by−0.03201 and−0.01935, with posthoc conditional source intervals
[−0.06263,−0.00518] and[−0.04616,+0.00613]. Other sources are mixed. Source
intervals are not multiplicity-adjusted or training-draw uncertainty; provenance
does not establish semanticOOD. Diffusion has one query and receives no interval.
The third prescribed seed and fresh confirmation remain required.

The comprehensive capacity readout counts current training checkpoints plus all
five not-yet-published dose continuations in the existing prospective plan. Their
release path is present in the live health worker and waits for final parent
checkpoints. Matched successful training leases imply about4.854remaining GPU
hours; native full projections need about6.046hours at the latest three segment
rates. Eight unfinished dimension lifecycles extrapolate to1.103GPU hours.
For22 unfinished training-model lifecycles, charging every model a whole pass
(including the already projected current batch) yields13.108total GPU hours
with ideal groups of four, or16.056hours with one model per group charged at the
observed four-model cost. These are accounting scenarios, not statistical bounds.
Future12M projections/qualifications, CPU scoring tails and fresh confirmation
are excluded. There were14.742hours until selection and30.742hours of authority
remaining at this snapshot. Therefore completing every development family before
selection is not guaranteed. Preserve the frozen deadline/missing-family rules,
required baselines and all prescribed experiments; do not add a speculative
sweep or promote an incomplete replica family. Completion of later development
families can continue during the remaining authorized window.

Both secondary cuVS service handles are now registered in the existing auxiliary
health registry. The next health snapshot reports them active with no unresolved
failures or unexpected inactive services. Native4D PID49957 and upstream CPU
PID3126435 were verified live before a35second observation wait. Batch003 has
finished its projection/restoration and waits for its own serving benchmark;
its subsequent source/retrieval scoring remains automatic and independent.

## 19:19 UTC — Balanced source-reranking repeat resolves a misleading cross-run cost spread

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-repeat-plan-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-repeat-v1/result.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-repeat-v1/samples.jsonl`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-repeat-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v6.json`.

Historical source-rerank batch64 medians for the article's three12D examples
were0.161499s(Gaussian),0.241452s(sourcePCA),1.009053s(12M60Kensemble), measured
at different times under concurrent load. Prescribed a CPU-only repeat before
collecting new timings: same256 query IDs and each endpoint's immutable250
map-candidate IDs, one four-batch warmup, then all six permutations of three
models interleaved within each query batch. Each model occupies each order
position eight times over24 measured calls. No GPU work or reference-map
restoration is needed. A four-thread/400percent-CPU,12GiB service has a900second
work budget and920second hard limit. Validationv2 explicitly forces ten tied
source vectors into the selected top15; the independent distance/global-ID
oracle, timing decomposition and balanced-order counts all pass. Version1
remains historical and is not the release qualification.

The actual experiment finishes successfully in39.434seconds. All84 calls,
including12 warmup calls, exactly reproduce saved reranked IDs and FP64
distances. Warm measured batch64 medians are0.215023s(Gaussian),0.213649s(PCA),
0.212681s(ensemble); corresponding p95s are0.227863,0.229363,0.224096seconds.
Gather/dedup/normalization component medians are0.190199,0.187503,0.187066s;
distance/global-ID sorting medians are0.024934,0.025518,0.025392s. Component
medians are not asserted to sum exactly. Every candidate batch has16,000 unique
source rows except one PCA batch with15,998. Query source normalization is
prepared outside the timing, as in the original benchmark.

The12 warmup calls take1.72459–2.12761s each, with228,724major faults and
936,853,504process read bytes total. The72 measured calls incur797major faults
and3,264,512read bytes total. These are process observations under concurrent
native/upstream projection, not compulsory-I/O or cold-cache measurements.
The old1.009s ensemble rerank does not repeat; no4.7x optimization or intrinsic
model equivalence is claimed. All historical primary timing receipts remain
unchanged. An independent audit recomputes120 timing/counter statistics from
raw samples and verifies all11 frozen release bindings and successful exit.
The original sourceF16 payload is318,925,056,000bytes; it is additional to
4,983,204,000bytes of12D F32 map coordinates and the retrieval index. Reranking
needs access to those vectors but not necessarily full in-memory residency.

Published this cost distinction in the existing local article, with a new frozen
19:16:30UTC snapshot of172 endpoints. The build and desktop/mobile figure
checks pass:88FP32 endpoints,35at/below16bytes,68with lookup timing. All21 prose
evidence links return exact retained bytes over localHTTP. Article, screenshots,
build/UI logs and hashes are retained. New links include the prescribed repeat,
all raw calls and the independent audit. No end-to-end timing is inferred by
adding stages; fresh confirmation and saved-model full-quality results remain
pending. Native4D reached29,229,056rows at its latest completed segment, with a
new segment active; upstream CPU projection reached87,949,312rows.

## 19:29 UTC — FP32 source reranking lowers medians; tail behavior remains mixed

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-precision-plan-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-precision-v1/result.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-precision-v1/samples.jsonl`, `gsv:/data2/latent-basemap-research/frontier-20261001/source-rerank-precision-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v7.json`.

Prescribed a separate two-policy CPU feasibility experiment before collecting its
new timings: FP64 versusFP32 conversion/normalization/chord-distance arithmetic,
originalF16 vectors and immutable250-candidate sets, same256 timing queries and
three maps. Six balanced model orders and alternating precision order produce
24 warmup plus144 measured calls. Each model/policy has24 measured calls; each
precision occurs first in three measured rounds. Query preparation and post-timing
FP64 quality remeasurement are outside serving-stage timings. No GPU experiment
or primary numerical worker changes. Seven synthetic checks pass, including
an independent remeasurement oracle, a deliberately worse valid neighbor choice,
invalid candidate rejection, undefined denominators and balanced schedules.

All168 calls finish in54.973seconds with deterministic repetitions; everyFP64
call exactly replays the historical result. FP64→FP32 median/p95 milliseconds:
Gaussian213.006/284.459→135.440/556.979; PCA213.013/253.624→135.420/195.752;
ensemble217.523/264.632→134.326/146.925. Median reductions are36.41,36.43,38.25
percent in this run. The GaussianFP32 tail is worse, so this is not a uniform
latency-frontier improvement. Its two slow measuredFP32 calls are0.6291 and
1.1173seconds and incur5,417 and10,874major faults with22.19 and44.54MB process
reads. All outliers remain in the distributions; concurrent source reads and
page-cache behavior are not isolated by balanced order alone.

All3×256 map-query pairs retain identical top15 sets. FP64 remeasurement of the
FP32-selected neighbors matches historical distances by ID exactly; mean distance
ratio and five-percent coverage changes are zero on this panel. Maximum reported
FP32 chord errors are1.56e−7,1.80e−7,1.29e−7. These meet the predeclared numerical
diagnostics (maximum per-query mean chord increase1e−6, pooled increase1e−7),
which are not semantic equivalence, production approval or fresh-data guarantees.
No primary score, historical serving cost or confirmation arithmetic is replaced.
The independent audit verifies204 timing statistics, the full168-call order and
all768 map-query comparisons against saved IDs/distances. Eighteen release
bindings and successful service exit are verified. Original source storage is
unchanged; no deployment or all2048/fresh-query precision qualification is claimed.

The article's19:27:11 snapshot adds the full median/p95 table, explicit Gaussian
tail regression and qualification scope.172 endpoints, the full build, desktop/
mobile figure and25 prose evidence links validate; article/build/UI/screenshots
are retained. Batch003's own serving benchmark also passed in2.4975seconds and
released its automatic source/retrieval CPU scoring. Native4D reached32,899,072
rows before its next active segment; upstream CPU projection reached89,194,496.
Health shows no unresolved failures or unexpected inactive services.

## 19:34 UTC — Three rebuilt-original2M seeds show a small source-distance benefit

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/rebuild-original2m-three-seed-strict64-readout-v2.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/readout_rebuilt_three_seeds_v2.py`, `gsv:/data2/latent-basemap-research/frontier-20261001/subsets/2m-rebuilt/graph-qualified.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/historical-graph-audit/result.json`.

All three prescribed rebuilt-original-support2M models now have own strictFP32
batch64 full-corpus retrieval and FP64 source-distance scores. Paired controls
are the original2M models with matching initialization/sampling seeds and fixed
training support. Recomputed91 pooled/per-seed/source means independently from
the retained per-query arrays. Version2 corrects version1's absolute-value unit
labels topercent/ratio (rather than difference units) and names the pending
whole-map proof separately from full cache-lifecycle completion; numeric results
are unchanged. Neither version is a fresh-confirmation result.

Average B250 is9.78407percent versus9.53559percent, a+0.24848pp difference with
conditional query95[−0.06196,+0.56752]. Per-seed differences are+0.04883,+0.22461,
+0.47201pp. Broad recall differs+0.01736pp[−0.39282,+0.41672]; source-macro B250
is+0.16612pp[−0.23768,+0.55973]. These intervals do not establish a retrieval
gain or equivalence. Reranked source-distance ratio is1.214314 versus1.219974,
a difference of−0.005660[−0.008950,−0.002215]. Each seed's mean ratio improves:
−0.000624,−0.009322,−0.007034. Source-macro ratio difference is−0.004651
[−0.008656,−0.000867]. Five-percent coverage changes+0.45356pp
[−0.11073,+1.00914], still unresolved.

This is a small fixed-model source-distance benefit, not a broad recall gain.
The rebuilt2M graph already closely matches the original: prior audit found
99.4134percent of rows have the same unordered neighbor set and96.72785percent
the same order. Its512-probe strict graph recall is99.98698percent. This differs
from the separate12M graph-repair intervention and does not show that original2M
graph fidelity was a large bottleneck. Conditional intervals do not cover new
training-support draws; source labels remain provenance rather than semanticOOD.
Batch003's whole-map proof and cache cleanup are still pending. Its sourceKL
seed1 own-policy scores have also completed, while500K own-policy scoring is
next in the existing CPU pool; all prescribed comparisons remain in the queue.

## 19:46 UTC — Batch003 complete; audited batching handoff protects remaining throughput

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/training-third-batch-completion-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-batch003-first-seed-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-fill-plan-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-validation-v3.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-batch-fill-handoff-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/training-comparison-full-release-v3.json`.

Batch003 completes rebuilt2M seed3, corrected sourceKL0.01 seed1 and500K seed1.
Every required own-policy full/raw/source/lookup consumer, whole-map proof and
cache cleanup has finished. The cumulative audit now binds114 evidence files
for11 of30 models. Its progress snapshot is retained as the exact coordinator
handoff input. This mixed legacy/new batch used three source passes versus six
for the serial protocol:956,775,168,000logical source bytes avoided. Restore,
projection and proof workers took247.121,265.534,278.380seconds; GPU leases were
251.035,269.253,282.188seconds. These are measured group costs, not per-model
latencies or a controlled physical-I/O speedup.

The first500K15K-update model's strict64 B250 is7.48698percent, versus9.70052
for2M60K. Difference−2.21354pp[−2.79956,−1.64714]; broad recall−3.71094pp
[−4.55737,−2.84172]; reranked distance ratio+0.040678[+0.033255,+0.048339];
five-percent coverage−5.01302pp[−6.03841,−3.96802]. Support count and totalupdate
count both differ; equal per-row dose does not isolate either, and fixed60K
continuations plus remaining seeds are required. Corrected sourceKL0.01 seed1,
compared with its own120K-dose control, changes B250−0.04232pp
[−0.60221,+0.49821], broad recall+0.19531pp[−0.49487,+0.88232], reranked ratio
−0.003151[−0.009023,+0.003225], and coverage+0.06510pp[−0.93115,+1.02865]. No
clear first-seed gain; the second seed and other fixed coefficients remain
prescribed. Fourteen first-seed means were independently checked; no partial
family aggregate or fresh-confirmation claim is published.

The remaining-work forecast made source-pass batching a concrete capacity issue.
Prescribed a scheduling-only revision before implementation: wait for
min(4,remaining) ready models until07:49:58UTC October2 (two hours before frozen
selection), then allow partial ready batches. Within a ready set, preserve the
original parent order. No quality-based admission or scientific arm changes.
Nineteen tests pass, including unchanged ASTs for every v2 lifecycle/queue/numeric
wrapper function, fill and deadline-boundary behavior, real temporary hardlink/
consumer/proof lifecycle, retained self slices, valid progress resumption without
duplicate jobs, and rejection of altered evidence/duplicate models/batch labels.

The handoff occurred only after the live v2 coordinator entered its idle
WAITING_FOR_PRESCRIBED_TRAINING state. Under the registry lock, every training-
batch job was terminalPASS; all11 real model receipts, aliases and retained
slices were validated; batch004 had no preexisting job. Stopped only coordinator
v2, verified its leader lock was released, retained its exact progress bytes,
and started v3 PID114746. GPU supervisor3716412 and upstream CPU3126435 remain
active with unchanged handles. Existing numeric workers/releases and native65
percent service remain untouched. The new coordinator resumes11models/3batches
and waits to fill batch004. Old v2 is recorded as retired in the health registry;
v3 is monitored against the same overall completion path. A future v3 completion
wall_s describes that coordinator invocation; cumulative GPU construction/proof
costs continue to come from per-job ledger events rather than treating resumed
wall time as the whole experiment.

### 19:55 UTC — Article adds graph rebuilding and smaller-subset evidence

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v8.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-publication-20261001T195438Z/`, http://gsv.local:5194/explorations-unseen-frontier

- Published completed original2M graph rebuilding: three-seed B250 +0.24848 pp [−0.06196,+0.56752], reranked distance ratio −0.005660 [−0.008950,−0.002215]. No clear recall gain; graph already close to original. Linked subsequent batch003 completion separately because readout preceded third-model whole-map proof.
- Added first500K seed: B2507.48698% versus2M9.70052%; support AND totalupdates change (15K versus60K). Fixed60K continuations and remaining seeds still required. Included sourceKL0.01 firstseed with matched120K control and unresolved B250/distance effects.
- Frozen snapshot20261001T195438Z contains178 endpoints. Verified55 new readout evidence hashes; all28 prose evidence links serve exact bytes; frozen-score/timing validation, build and desktop/mobile UI checks PASS. Retained article, scripts, figure, snapshot, logs and screenshots with hashes.
- GPU native4D workerPID120685 and upstream CPUPID3126435 remained live during checks; CPU passed93.26M rows. No worker, score or confirmation-selection changes.

### 20:00 UTC — Fix short-qualification fallthrough in GPU allocation

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-fallthrough-diagnosis-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-validation-v2.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-fallthrough-activation-v2.json`

- Actual GPU ledger showed ~500s native4D segments repeatedly following ~2s qualifications. Scheduler had correctly detected native surplus (~70.6% versus65% target), but moved only one qualification ahead of natives. That qualification finished before the next periodic tick, exposing another native segment while training waited.
- Released `gsv:/data2/latent-basemap-research/frontier-20261001/balance_total_gpu_queue_v2.py`: while above target, all pending nonnative jobs precede natives in their existing relative order. At/below target, existing less-served-native choice remains. Same65% target, original accounting epoch and credit; no numeric changes or quality-based selection. Periodic accounting still allows segment-scale overshoot; not an exact quota.
- Nine validation groups PASS, including captured live queue, explicit old-versus-new short-utility counterexample, exact target boundary, completed/live accounting, clipping, terminal states and1000 randomized schedules.
- Health hook changed atomically; old health invocation exited normally and subsequent invocation emittedv2 policy. Canonical plan now mirrors versionedv2. Existing job hashes unchanged. GPU supervisor3716412, native child132367 and upstream CPU3126435 remained live; no running interruption. Actual next-boundary handoff remains to be observed.

### 20:05 UTC — Corrected scheduler's first actual handoff verified

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/total-gpu-fairness-v2-first-handoff-observation.json`

- Native4D segment00492 finished naturally:47,382,528 rows checkpointed,501.095s worker /505.348s GPU lease, exit0.
- Qualifications0043 and0042 then passed in1.566s and1.767s. Supervisor next started seed2 Gaussian-prefix4 whole-map proof, GPU child143878 confirmed live. This observes the corrected nonnative priority across short-job completion; proof completion and subsequent training still pending.
- Upstream CPU3126435 remained live throughout. No process interruption or scientific setting changes.

### 20:09 UTC — Seed2 prefix4 lifecycle completes and training resumes

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix4-seed2-completion-audit-v1.json`

- Whole103,816,750-row proof PASS in232.133worker seconds; coordinate hash ac49fc284f08d0dee8ccabd58981601774ba12cbc0d0670602bc2f8239d103a1. All11 required raw/full/sparse/source/lookup/proof receiptsPASS; all3 temporary aliases removed, all3 self-query slices retained and hash-checked.
- Dimension coordinator advanced to seed3prefix4 projection;2/9 model lifecycles complete. No three-seed/dimension-family aggregate yet.
- GPU resumed global2Mseed3 training from48,064updates (livePID148975); upstreamCPUPID3126435 remains live. Confirms scheduler correction permits substantive training after short qualifications and proof work.

### 20:18 UTC — Fill original2M strict-query lookup gap on CPU

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-original-control-plan-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-original-control-release-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-original-control-activation-v1.json`

- Confirmed main original2Mseed1 strictFP32 query64 endpoint lacks lookup timing. Earlier benchmark covers mixedquery64 only; originalseed1 reference map remains resident, so this gap can be filled without GPU restoration. Originalseed2/3 are evicted and remain explicitly missing.
- Prescribed and launched oneCPU benchmark with exactly the existing256 timing queries, exactFP64 cKDTree,4queryworkers, deterministicselfexclude/globalIDties,B250,five lookup passes/threeFP64source rerank passes. Versioned worker differs only inplan/output paths andadded sharedresidencylock. Same actualcandidate andsource-score parity checks. CPUquota4,MemoryMax16GiB,THP0,1800s timeout,noautomaticrepeat.
- Five preflightchecksPASS,14releasedbindings. Combinedreport dryrun reproduces all7 existingrecords exactly plusonependingcontrol. Newversionedreportwrites existingcosts-v2 output; atomichealthhook switch integrates pending/result without editing frozenfrontier_report,cost_report,finalizer,or originalbenchmark plans/workers. cuVS discovery alreadyglobsmatching receipts.
- DriverPID162858/worker162860 confirmedlive buildingindex. GPU had resumed global2Mseed3 training; upstreamCPU passed96.60Mrows. Newbenchmark has no measured result yet.

### 20:22 UTC — Original2M strict-query lookup measured and integrated

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-original-control-audit-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/map-retrieval-original-control-integration-v1.json`

- Original2Mseed1 strictFP32 query64 exactCPU lookup median6.514322ms/p957.782413ms across16warmcalls (first4calls retained separately), full103,816,750 reference rows. Index build100.539296s; totalworker114.621662s; peakRSS8,067,997,696bytes. Separate source-rerank median330.413307ms; notadded toprojection/lookup asendtoend latency.
- Independent auditPASS:64000mapcandidate IDs,256rerankedsource means, all20lookup/12rerank calls andwarmstatistic recomputation. Same256querypanel, ownstrictprojectionreceipt, sameexistingnumericworker, exactsourcecandidateparity. All7previousreportrecords unchanged.
- Combined reportnow8records. Refreshed existingfrontier/catalog and verified originalseed1 carries exact6.514322ms/result hash.180available endpoints;3mandatory savedmodel endpoints pending. Originalseed2/3lookup costs stillmissing; no crosspolicy/seed timing substitution. Concurrentload/cache timing caveats retained.
- Benchmarkservice exitedsuccessfully. Global2Mseed3training iscomplete andready forsharedbatch004; CPUupstream andGPUdimension workcontinue.

### 20:26 UTC — Complete three-seed4D-prefix result and articlev9

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix4-three-seed-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix4-three-seed-contrasts-snapshot-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/moonshine-frontier-development-publication-v9.json`, http://gsv.local:5194/explorations-unseen-frontier

- All3prescribed Gaussian4-prefix models complete full-density strictFP32 actual64 scoring andwholemap/cachelifecycle. Independent readout verified196means,33requiredcompletionreceipts,9aliasesremoved/selfslicesretained. Fixedoriginal2Msupport/Gaussianmatrix/calibration; conditionalqueryintervals, no support/readoutdraw orfreshconfirmation inference.
- Prefix B2506.77734/7.04753/7.20378%; mean7.00955 versusoriginaltrained4D9.53559. Meanpaired delta−2.52604pp [−2.85701,−2.19073]; broad−8.60569pp [−9.21769,−8.03488]; rerankratio+.0755113 [.0705252,.0806281]. All3seeds worsen individually onthese metrics. Versus own12Dparent B250−11.73828pp [−12.26348,−11.23915], broad−6.06228pp,rerank+.1424503.
- Prefixlookup64medians4.63966/5.71735/5.84556ms; same16B storage asoriginal4D. Originalseed1 strictlookup6.51432ms nowmeasured, so firstseed showsobservedlookup/quality tradeoff, notfullcost dominance. Concurrency caveat; otheroriginalseed lookupcosts missing.
- Articlev9 frozen20261001T202545Z contains180endpoints, replaces firstseed-only prefixprose withall3pairedresult, addsoriginalstrictcontrol lookup evidence. Build,frozenreceiptvalidation,desktop/mobileUI and31proseevidenceHTTP exactbytechecksPASS; archivecontainsarticle/scripts/figure/data/logs/screenshots withhashes.6D/8D experiments remainpending.
- Dimensioncoordinatoradvanced toseed1prefix6. GPUrepaired12Mseed2training active; originalglobal2Mseed3fullytrained waitinginsharedbatch004. No schedule/numeric changesinthisreadout/publication.

### 20:42 UTC — First6D Gaussian prefix reveals recall/storage tradeoff

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix6-seed1-readout-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix6-seed1-contrasts-snapshot-v1.json`

- OwnstrictFP32 actual64 full103.8M firstseed score B25011.875%, broad80.328776%, rerankratio1.21797154,5%coverage23.977865%. Noadditionalneuraltraining, fixedfirst6 Gaussian coordinates;24B/reference row.
- Versus owntrained4D: B250+2.174479pp [1.591797,2.763835]; broad−5.039063pp [−5.732422,−4.326009]; rerankratio+.00272597 [−.00316429,.00835373], unresolved;coverage5+2.1875pp [1.054606,3.199951]. Source-macroB250+2.577713pp, broad−5.421083pp. Not equivalence orallmetrics gain.
- Versus own12DGaussianparent: B250−6.585286pp [−7.080078,−6.113200], broad−2.171224pp [−2.594401,−1.754557],rerankratio+.06421492 [.05989883,.06906586]. Its48Bparent retainsbetterquality;6Dserving measures0.242816ms projection64 and8.173788ms exactlookup64(p959.458666ms), separatelyunderconcurrentload.
- Readout independently verifies154pooled/source means and256timing-querycandidate/source-distance parity. All2048strictretrieval/source scorescomplete. Firstseed only; remaining2seeds,8Dcurve,wholemapproof/lifecycle andfreshconfirmation pending. No newseedselection,trainingarm orschedulechange.
- Native12Dsegment00507completed32,243,712rows normally(500.459s worker); subsequentsegment00508live. CPUupstream remainslive near98.8Mrows.

### 20:52 UTC — First6D prefix reconstruction andcleanup complete

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/feature-prefix6-seed1-completion-audit-v1.json`

- Full103,816,750-row six-dimensional regeneration PASS, coordinatehash1b74a4cdaed07f357979fd363f56c0f615785ffb9c97fcfa4becfd72602e4403,246.294782worker seconds. All11requiredraw/full/sparse/source/lookup/proof receiptsPASS.
- Threealiases evicted; three2048x6 self-reference slices retained andhashverified. Dimensionpipeline4/9models complete andadvanced toseed2prefix6. Earlierfirstseedreadout's pendingproof field remains historical; thisreceipt closeslifecycle.
- GPUresumednative12Dfullprojection from35,913,728rows,livePID211733. CPUupstream3126435 continues. No numerical orschedule changes.

### 21:03 UTC — Capacity review before adding a support/readout interaction

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/development-capacity-2101-v1.json`, `gsv:/data2/latent-basemap-research/frontier-20261001/global-support-gaussian-readout-feasibility-v1.json`

- Refreshed existing-work forecast:12.795h tofixedselection,28.795h toauthorityend; pendingtraining4.744GPUh,native4.688GPUh,remainingdimensionlifecycles.689GPUh.19training modelsstillneedfull lifecycle. Ideal4-perbatch existing-work scenario11.042h; one-perbatch chargedatfourmodelcost13.621h. These areplanning scenarios, notbounds; excludeCPUtails,future12Mprojection/qualification/confirmation work andI/O changes.
- Identified missing interaction: globalnine-source2Mtrained trunks withthe successfulfixedGaussian12readout, pairedwithoriginalsupportGaussian12andown4D. Currentcoverage/head experiments cannotidentifythatinteraction.
- Deferredaddingthatfamily. Idealremainingmargin1.753h alreadyexcludesworklistedabove; prioritize existingfull3seedcoverage comparison andprescribedtrials. Candidate isexplicitly NOTprescribed/released/queued. Reassessonlyafterfullglobal3seed scoring andupdatedcapacity; no checkpoint/selection/finalizer changes.


### 21:26 UTC — Saved CPU UMAP completes full map and actual64 comparison

**Machine:** GSV
**Assets:** `gsv:/data2/latent-basemap-research/frontier-20261001/upstream-full-completion-audit-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-actual64-completion-readout-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-full-scoring-handoff-v1.json`

The saved CPU UMAP 4D model completed all 103,816,750 reference rows: 46,890.641 s transform, 1,565.836 s source reads, 48,628.958 s total worker time (13.51 h). This excludes graph/index construction and fitting. The independent completion audit rehashed all coordinates, checked finite values, and matched the first 65,536-row tile and original 2,048-query replay exactly. All rows were transformed, including training rows.

Actual64 qualification, full-reference quality, source-distance quality, and exact CPU lookup have now completed. The workspace audit reverified released code hashes, the whole-map hash/shared inode, 1,300 score means, all 64,000 benchmark candidate IDs, 256 source-distance means, and timing summaries. Median projection is **5.438649 s per 64 queries**; exact map lookup is **4.999624 ms** (p95 6.449163 ms), and index construction is 107.768 s. Warm source reranking is separately 144.652 ms and remains cache/concurrency dependent. Waiting time in the benchmark driver is not build cost.

On the same 2,048 development queries, actual64 saved UMAP has B250 **4.970703%** versus the three trained4D controls' per-query mean **9.535590%**. UMAP-minus-control is **−4.564887 pp [−5.120470, −4.025553]**. Broad-budget recall is **83.463542% versus 85.105252%**, difference **−1.641710 pp [−2.552110, −0.753988]**. Reranked source-distance ratio is **1.261533 versus 1.219974**, difference **+0.041558 [0.028290, 0.056950]**; lower is better. Coverage within 5% is **14.680990% versus 21.408420%**. These are conditional query intervals for fixed models, not training-draw uncertainty or fresh confirmation.

The explicit owning-layout-RNG wrapper reproduces repeat and fresh-restore calls, but query permutation changes coordinates (maximum absolute difference 0.224002). Actual64 B250 is **0.244141 pp below** the 2,048-query policy, with conditional interval [−0.458984, −0.038981]; the two policies must remain distinct. Reference calls use 30 layout epochs at 65,536 rows and 100 on the final 7,726 rows; query64 uses 100. This is the recorded fixed-RNG, batch-dependent implementation, not a general result about every saved UMAP implementation.

The current turn's execution sandbox has an isolated PID namespace and read-only access to the host experiment directory. Audit code/receipts are therefore in the permitted workspace. Missing host PIDs in this namespace are not a failure signal; no workers were restarted. Host-written artifacts show five dimension lifecycles complete and the third 6D prefix projection dispatched; the latest health record has no unresolved failures or unexpected inactive services. Direct host-process liveness is not verified in this turn. The 48-hour goal and frozen confirmation schedule remain active.


### 21:35 UTC — Trained4D CPU serving closes the hardware gap in saved-UMAP comparison

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-original4d-v1/plan.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-original4d-v1/release.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-original4d-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-original4d-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-original4d-v1/candidate-sensitivity.json`

The earlier neural projection timings used a GPU while upstream saved UMAP used CPU. Prescribed and executed an additional CPU-only serving diagnostic for the fixed original2Mseed1 trained4D checkpoint: four intra-op threads, one inter-op thread, strict FP32, all 2,048 development queries projected in actual64 calls. The plan and ten code/input bindings were written before measurements. No training, registry, family selection, or confirmation changes. The existing GPU-built mixed-precision full reference map was read under its shared residency lock; all new outputs remain in the permitted workspace.

Projection median is **6.216929 ms per64** on the fixed 256-query timing panel (p95 **6.683827 ms**), and **6.182905 ms** for the 16 repeated first64 calls matching upstream input identities. Upstream's corresponding historical measurement was **5.438649 s**. These used different processes/environments under concurrent load; this is not a randomized, isolated speedup measurement. Exact CPU map lookup separately measured **3.844016 ms** (p95 **4.224796 ms**); index build **70.653950 s**, worker **179.567335 s**, peak RSS **8,206,438,400 bytes**. None of these separately timed components is an observed end-to-end sum.

CPU coordinates differ from GPU by at most **3.480911e−5**, RMS **1.576807e−6**. All own CPU queries were therefore rescored against the full103.8M map, with fresh FP64 source-distance measurement. Recall is identical per query at all four budgets: B15 **1.318359%**, B250 **9.700521%**, B2000 **31.757813%**, broad **85.367839%**. CPU reranked ratio is **1.215242352**, only **−0.000003220** from the GPU counterpart, with conditional interval crossing zero. Top250 sets match for **2,000/2,048** queries; 48 sets differ, and a further 1,552 queries change candidate order only. Exact coordinate or candidate equivalence must not be claimed. The independent audit replayed all2,048 CPU coordinates bit-exact after a fresh checkpoint restore and independently remeasured16 source-distance examples.

Against saved CPU UMAP's own64 queries, this single fixed trained model gains **4.729818 B250 pp [4.104411, 5.364583]**, **1.904297 broad pp [0.865723, 2.946045]**, and reduces reranked ratio by **0.046290 [0.032763, 0.061544]**. Coverage within5% gains **7.109375 pp [5.888590, 8.317220]**. These are development comparisons conditional on fixed models. Training and reference-map construction still use their existing GPU workflows; this result establishes a CPU query-serving option, not a CPU-only construction pipeline or fresh confirmation.

The saved-UMAP endpoint also passed a separate integration audit in `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-frontier-integration-audit-v1.json`: own64 quality and costs appear correctly, and every point-estimate domination list was independently recomputed. Its inherited-neural-training-cost axis stays missing. Frozen canonical reports were not edited. The new CPU serving diagnostic is supplemental evidence, not silently inserted into the frozen confirmation selection catalog.


### 21:40 UTC — Saved-UMAP and CPU-serving article addendum staged and checked

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2135/article.patch`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2135/preview.html`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2135/staging-receipt.json`

Prepared an additive update to the existing unseen-frontier article: replaces the stale saved-UMAP-pending sentence, explains completed full-map transformation, compares actual64 CPU serving and own-query quality, and documents numerical/candidate sensitivity. Seven frozen evidence JSON files accompany the patch. The interactive figure retains its20:25 snapshot, and the new prose explicitly dates its supplemental evidence21:35; no figure/catalog or selection-protocol changes.

Validation checked the canonical base hash, staged article hash, allseven source/asset hashes, six evidence links, table structure and key numeric values. React Markdown server rendering produced a standalone preview, and `git apply --check` passed against the canonical project. This is staged, **not published**: the canonical article/public directory is outside this turn's writable roots. No deployed-site or full-project-build claim. Applying later requires the same base hash or a reviewed rebase of the additive patch.

New host receipts independently establish native4D progress to **50,987,008 rows** after a498.616s segment, followed by completion of seed3Gaussian6's actual64 benchmark and confirmation inference qualification. Full scoring and reconstruction were still pending at21:39. The current sandbox also lacks NVIDIA-driver access; this is not evidence that the host GPU stopped. GPU liveness remains unverified directly; terminal artifacts are the evidence used here.


### 21:45 UTC — Six-dimensional Gaussian prefixes complete across all three seeds

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix6-three-seed-readout-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix6-three-seed-contrasts-snapshot-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix6-serving-and-frontier-audit-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix6-frontier-snapshot-v1.json`

All three prescribed6D prefixes now have their full lifecycle complete: **33 required receipts**, three exact whole-map reconstructions, nine coordinate aliases evicted, and nine preserved2048×6 self-reference slices hash-checked. The independent workspace readout verified **196 means** from immutable per-query data. A second audit checked **192,000 deterministic map candidate IDs**, **768 source-distance means**, and the lookup timing summaries. No GPU worker/release or canonical report edits.

B250 by seed is **11.875000%, 11.894531%, 12.320964%**, averaging **12.030165%**, versus **9.535590%** for their own trained4D heads. Paired three-seed average difference is **+2.494575 pp [2.117920, 2.872233]**. Broad recall is **80.322266% versus85.105252%**, difference **−4.782986 pp [−5.259332, −4.314209]**. Every seed gains B250 and loses broad recall. B2000 difference **+0.161675 pp [−0.463515, 0.761936]** remains unresolved. Reranked ratio averages **1.215488 versus1.219974**, difference **−0.004486 [−0.008308, −0.000759]**, but seed1 gets worse by0.002726; the ratio gain does not repeat in every seed. Coverage within5% gains **2.969835 pp [2.294895, 3.618734]**.

Against each12D Gaussian parent, the6D prefix loses **6.717665 B250 pp [6.384494, 7.056342]**, **2.239583 broad pp [2.011692, 2.463108]**, and worsens reranked ratio by **0.062453 [0.059757, 0.065698]**. The6D representation uses24bytes/reference, versus16fortrained4D and48forGaussian12. GPU projection per64 is **0.243, 0.253, 0.244 ms**; separately measured exact CPU lookup is **8.174, 8.925, 9.845 ms**. These are fixed-model development/query intervals, with the original2Msupport, fixedGaussianmatrix and50Ktrainingcalibration shared; not support/readout-draw uncertainty or freshconfirmation.

The audit recomputed all **18 canonical point-estimate frontier memberships** for the three new endpoints. None is on those current view-specific frontiers. That does not establish complete-cost/statistical domination: for example,12M60KensemblePCA4 has13.5612%B250,4.060mslookup and16bytes/row, but0.662msprojection and3,326.974s inherited training; the6D prefix serves through one original2Mnetwork. The F16-reference12D ridge readout has16.1198%B250 at24bytes and0.242msprojection, but38.566mslookup and inherited ensemble/teacher costs. These examples identify which axes remain relevant; they do not justify summing separately measured stages or ignoring missing construction costs.

The pipeline advanced to the first8D prefix. Host terminal receipts and fresh state updates also show the second repaired12M training seed resumed from6,064updates. Direct host GPU/process access remains unavailable in the current sandbox; no missing process was treated as stopped and no jobs were restarted. All new readouts are in the permitted workspace. Previous goal turn: progress (staged/validated article update); this turn: progress (completed three-seed readout and serving/frontier audits).


### 21:58 UTC — Balanced CPU repeat reveals an avoidable saved-UMAP fixed cost

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-balanced-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-balanced-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-serving-profile-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-reference-order-cache-feasibility-v1.json`

Completed a prescribed balanced CPU repeat with the originaltrained4D seed1 and savedCPUUMAP in their original software environments. Both persistent workers usefourthreads; calls alternate serially with equalAB/BAorder perbatch. Four contiguous actual64development batches start atindices0,512,1024,1536. Onewarmupround plus sixmeasuredrounds produce **56 calls**, all bit-exact to eachmethod's own previouslyscored outputs. Audit independently checked every output hash, callorder, count, timing statistic andfault total. No quality/model/selection changes.

TrainedCPU median/p95 is **6.366/7.843 ms per64**; upstreamCPU is **6.092/6.824 s**. All4batch medians show the large gap, but repeatedcalls are not independentqueries and these are concurrent-load observations, not isolatedintrinsic speedups. PeakprocessRSS is **0.828GB versus27.674GB**, including imports/restore andquerywork; not minimaldeploymentmemory oradditive systemusage. Measured upstream calls generate **37,970,377 minorfaults**, withzero majorfaults, versuszero fortrainedCPU. Restore time is separately0.834s versus47.447s. Timing excludes modelrestore, sourceinput reads, IPC, encoding, maplookup andreranking.

The fault pattern prompted profiling rather than treating the difference as inherent to savedUMAP. Inthis nativeAdam implementation, eachsmallquery transform reorders all2Mreference points by a randomprojection at everyepoch. Four instrumented64-query calls reproduced existing outputs exactly and verified **400 reference-order invocations**. Afterthefirstcall, referenceprojection/sorting accounts for **98.83%,98.50%,98.95%** oftransformwalltime; sourceKNN takes only **21–54ms**. The firstcall has additional initialization/JIT overhead and is retained. Referenceordering time is nested withinlayout time, not additive withit. The explicit owningRNG wrapper itself only supplies the existing layoutRandomState; it does not copy these referencearrays.

This identifies an implementation bottleneck in the measured savedbaseline. The next experiment should cache only fixed-reference orders/sortedprojections while consuming the identical RNGdraws and recomputing dynamicquery ranks. Estimatedcachepayload is2.4GB for100orders, so coldconstruction andmemorymust remain in the account. A workspace feasibility record specifies immutable-reference/source/owner guards, syntheticchecks, all2048ownquery bit-exact qualification, andbalanced uncached/cachedtiming. **No cache optimization has yet been implemented or measured.** Existing baseline/confirmation artifacts stay unchanged. This strengthens the comparison rather than assuming the6-second querycost is unavoidable.


### 22:15 UTC — Exact-output reference-order cache improves the saved-UMAP serving frontier

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-order-cache-v3/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-order-cache-v3/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-order-cache-v3/reference_cache.py`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-order-cache-v3/validation.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2135/new-cache-evidence-notice.json`

Implemented a separate, process-local reference-order cache for the qualified native2M4D savedUMAP actual64/100epoch/Adam policy. It consumes the sameRandomState draws and normalization, caches onlyreference-derived orders/sorted projections, and recomputes ranks for the current evolving query coordinates. Guards bind referencecontent/shape/dtype, nativeoptimizer owner, thread, queryshape64, fixednegative-range policy and100entry capacity. Per-transform referencehash checks detect mutation. No native source, hostregistry, frozenbaseline, or confirmationselection edits.

Seventeen synthetic andnativekernel checks pass, including cold/hit numerical andRNG equivalence, changedqueries, stale/mutatedreference rejection, owner/thread guards, capacity and isolatedcachedarray protection. **All2,048 developmentquery outputs match the existing actual64 coordinates bit-for-bit**, with100coldmisses followed by3,100qualificationhits. A freshnative model reload reproduces fourbatches (256queries) using the retained reference-only cache. The original103.8Mreference map and all developmentquality measures therefore remain unchanged onthispanel: B2504.970703%, broad83.463542%, rerankedratio1.261533. Freshconfirmation andotherbatchsizes remain untested.

Balanced same-model uncached/cached timing uses fourprescribed batches, oneexcludedwarmupround andsixmeasuredrounds, with equalordercounts perbatch. All **56 timingcalls** arebit-exact. Uncachedmedian/p95 **6.429587/7.559504 seconds per64** becomes **95.259/109.800 ms**, a descriptive **67.50× median reduction**. Eachpolicy has24measuredcalls; repeatedcalls are not independentqueries and no timingCI isclaimed. This is the same residentmodel/environment withfourCPUthreads underconcurrentload. Encoding, inputreads, restore, maplookup andsource reranking remain excluded fromhotcalls.

The retained reference-order/sorted-projection payload is **2,400,003,200 bytes**, including directionkeys. The firstcall takes **10.470601 s**, includingcachefill/native startup. Native modelrestore is separately27.095s (first) and25.717s (freshreload). To preserve the nativeNumba writable-array signature while protecting cachedentries, theimplementation returns a freshcopy ofeachorder: **800MB copied pertransform**, included inhot timing alongwithreferencehashguards. Across24measuredcalls, minorfaults fall37,777,666→145,998; neitherpolicy incursmajorfaults. PeakprocessRSS29.948GB includesqualification andtworestores, so it is notminimaldeploymentmemory. This prototype reduces animplementation overhead; it does not showthat95ms is a fundamental limit.

Two versioned failedattempts are retained. V1 omitted thehashlib import required by anAST-extracted nativehelper and stopped beforefirsttransform; v2 passed a readonlyorder view to aNumba dispatcher withanexplicit mutable signature and stoppedafterfirstepoch. V3 adds writablecopies; itsnative-kernel test covers thatfailure beforethe fullmodelrun. Bothfailedattempts producedno quality/timing result and changedno underlyingmodel orreferenceartifact. They are implementationfailures, notnegative scientifictrials orbaselinefailures.

The preceding articlepatch remains unpublished/historical. A newevidence notice requiresincludingthis optimizedvariant andthecompleted6D results in the nextcurrent-publication update; the earlier6-second measurementmust notbe presented asunavoidable. The training-subset CPU result remains6.37ms fromtheprior balancedrepeat, withhigherdevelopmentrecall, but the servinglatency gap is nowmuchsmaller. Do not treatseparate experimentmedians asone randomizedthree-method trial orsum components intoanobservedend-to-end cost.

At22:13, hostartifacts showed thefirst8Dprefix lifecycle complete andthesecond pending; native12D fullprojection hadreached50,331,648rows. Directhostprocess/GPU access remainsunavailable undercurrentpermissions, buttheexisting scheduledpipeline continues towrite newterminal receipts. This goalturn madeprogress throughcacheimplementation, exact-outputqualification, balancedmeasurement andindependentaudit. The48-hourgoal remainsactive.


### 22:25 UTC — Article supplement incorporates optimized UMAP and three-seed 6D tradeoffs

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2225/article.patch`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2225/preview.html`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2225/staging-receipt.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/development-capacity-2217-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix8-readout-preparation-v1.json`

Staged a new additive article update against the unchanged canonical 20:25 article. It replaces the stale saved-UMAP-pending sentence and includes the completed full transformation, CPU trained-model scoring, balanced serving experiments, optimized reference-order cache and completed three-seed Gaussian6 comparison. The new table reports trained CPU 6.37 ms and saved UMAP 6,429.59 ms uncached / 95.26 ms cached per64, with the cache's 2.40 GB payload. The text explicitly distinguishes the two balanced experiments, includes the 10.47-second cold call, and avoids presenting six-second projection as unavoidable or combining stage timings into end-to-end latency. The 6D section reports the replicated B250 gain and broad-recall loss, the non-uniform reranked-ratio gain, storage and lookup costs. Fresh confirmation remains pending; the interactive figure still uses its dated 20:25 snapshot.

Validation passed all eleven frozen source/asset hashes, eleven evidence links, six-column table structure, twelve numeric assertions, cache qualification flags and React Markdown server rendering. `git apply --check` passed against the canonical article, which remains unchanged. **Staged, not published:** the canonical article/public directory is outside current writable roots. No full-project build, browser-layout or deployed-site claim. This package supersedes the earlier 21:35 staged supplement for a current write-up; the earlier package and its cache-evidence notice remain intact.

The 22:17 capacity readout estimates 4.67 hours of remaining training GPU work, 3.88 hours of native projection work and 0.28 hours for the remaining dimensional variants. Including ideal four-model lifecycle batching gives **9.75 hours of known GPU work versus 11.54 hours until selection**, leaving 1.79 hours before uncounted CPU tails, future12M projection/qualification/confirmation, I/O and idle gaps. Charging a four-model lifecycle cost to each model separately gives 12.33 hours. These are scheduling scenarios, not finish-time bounds. Nineteen training models remain unfinished; this supports preserving capacity for existing prescribed families rather than adding a new GPU family.

Prepared and syntax-checked the 8D three-seed readout by adapting the validated 6D audit, with explicit32-byte storage and2048×8 self-reference checks. It is not executed yet: only seed1 has a completed lifecycle, with seed2 awaiting full projection. No8D aggregate is claimed. Host state artifacts continue to update and identify native4D segment00533; direct host GPU/process liveness remains unavailable in this sandbox. This goal turn made progress through a validated evidence-backed article update, capacity assessment and preparation of the next independent readout. The48-hour goal remains active.


### 22:29 UTC — Source heterogeneity and query-level failures of trained CPU versus cached UMAP

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-source-heterogeneity-v1/plan.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-source-heterogeneity-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-source-heterogeneity-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/host-progress-2229-v1.json`

Completed a posthoc CPU diagnostic comparing the original2M seed1 trained CPU query outputs with the saved upstream actual64 policy, whose cache has already reproduced every scored output. The source means were inspected before the diagnostic; it is explicitly exploratory and does not modify selection or confirmation. Eleven input bindings, query/source alignment, common truth and cached-quality file hashes pass independent checks. All2,048 queries use the same103.8M reference population and own output policy.

A20,000-draw paired bootstrap within each of eight source groups with at least32 queries computes approximate simultaneous95% intervals over **24 source-metric contrasts**: B250, broad recall and reranked source-distance ratio. It uses original paired standard errors and the95th percentile of the maximum absolute centered standardized error, critical value3.17331; split-half critical values3.14635/3.19190 show Monte Carlo variation. These are fixed-model/query-population intervals, not training-support uncertainty, semanticOOD evidence or an exact coverage guarantee.

All eight eligible source means favor the trained map on all three metrics, but simultaneous intervals resolve only **five of eight B250 gains, one of eight broad-recall gains and three of eight ratio gains**; the others remain unresolved, with none resolving a loss. Coyo and synthetic-flux-schnell include marginal interval endpoints, so the count is not a robust ranking of sources. Source-balanced differences remain +4.3327 B250 points, +3.0505 broad points and−0.046787 ratio. Diffusion-aesthetic-4k has only one development query: its−46.67 B250-point and+0.18324 ratio differences are retained descriptively and excluded from grouped inference. Fresh confirmation has its separately prescribed source coverage; no query or model selection changes.

The per-query failures expose a gap that average recall hides. The trained4D map returns zero true neighbors among250 candidates for **926/2,048 queries (45.21%)**, versus **1,224/2,048 (59.77%)** for saved UMAP. Trained B250 is better on857 queries, tied on778 and worse on413. Reranked distance ratio exceeds2 for10 trained queries versus36 UMAP queries; descriptive p99 is1.7922 versus2.3949. Ratio improves on1,176 queries and worsens on872, unchanged by a1e−12 numerical tie tolerance. These descriptive tails do not establish a uniform win or fresh-data improvement; they motivate checking how richer readouts cover the original head's missed neighborhoods without silently replacing the established mean-quality objectives.

The host native12D terminal receipt now proves **54,001,664 rows** checkpointed after a503.880-second segment. The current host state artifact advances to full projection of Gaussian8 seed2 (segment00534); this is indirect state evidence, not direct host-process liveness. The preceding goal turn made progress through validated article staging; this turn made progress through new simultaneous source inference and query-tail evidence. The48-hour goal remains active.


### 22:44 UTC — Failure overlap motivates a fixed-budget two-readout candidate experiment

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/neighborhood-failure-overlap-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/neighborhood-failure-overlap-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dual-readout-candidates-v1/plan.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dual-readout-candidates-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dual-readout-candidates-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dual-readout-candidates-v1/interval-audit.json`

Completed a descriptive failure-overlap analysis for twelve fixed endpoints on the same2,048 development queries and103.8M references: trained4D, Gaussian6 and Gaussian12 across three seeds, sourcePCA12,12M60K ensemble12 and its PCA4 compression. Independent set-based auditing checks72 bound input files, all144 pairwise transition tables, query/source alignment and source totals. Original4D zero-B250 counts are926/934/924; Gaussian6 gives858/884/856; Gaussian12 gives587/594/553. SourcePCA12 has545 zeros, ensemble12 has411 and ensemblePCA4 has716. Gaussian12 seed1 recovers479 of the original head's926 missed queries but introduces140 new misses. Across all twelve endpoints,64 queries have zero recall everywhere. This is an overlap diagnostic, not an executable oracle router or equal-cost portfolio.

Tail quality reinforces the distinction between recall and source-distance quality. SourcePCA12 has37 queries with reranked ratio above2 and p99 ratio2.2426, versus4/7/5 such queries for Gaussian12 and5 for ensemble12. SourcePCA12 and ensemble12 share204 zero-recall queries; each also covers queries the other misses. No thresholds or endpoint choices were tuned within this descriptive diagnostic, but it is posthoc and does not modify the primary objectives or confirmation selection.

The observed complementarity motivated a concrete CPU experiment fixed before its outcome: for each training seed, take the first125 deterministic map-distance/global-ID candidates from the own trained4D head and first125 from its Gaussian6 prefix, deduplicate without backfill, then source-FP64 rerank to15. The combined lookup fetches250 IDs total and reranks at most250 distinct vectors. It requires two indexes and **40 bytes of map coordinates per reference**; shared-trunk serving is possible in principle but was not implemented or timed. All three seeds are retained; no split sweep or model selection. This remains separate from primary expected-tie recall and the frozen confirmation catalog.

Combined deterministic candidate recall is **12.03125%,11.86523%,12.28841%**, averaging **12.06163%**. Mean reranked ratio is **1.195287** and coverage within5% is **25.26693%**. Against own4D, the paired three-seed mean gains **2.52604 recall points [2.24718,2.80824]**, lowers ratio by **0.024687 [0.022159,0.027512]**, and gains **3.85851 coverage points [3.41881,4.29145]**. Against Gaussian6 alone, recall difference **+0.03147 points [−0.17255,+0.23655]** remains unresolved; ratio improves **0.020201 [0.018188,0.022357]** and coverage gains **0.88867 points [0.51864,1.24352]**. Ratio improves in each seed, while recall decreases slightly in seeds2/3. Against Gaussian12, combined recall is worse by **6.68620 points [6.31936,7.07585]** and ratio worsens **0.042252 [0.039736,0.045011]**. This is evidence of useful neighborhood complementarity, not a demonstrated frontier improvement.

The union has mean245.83/246.03/245.85 distinct candidates, minimum183/184/169. Zero-recall queries fall to792/807/772, but the stronger12D readout still has fewer. The CPU experiment took437.86 seconds under concurrent load; this is offline evaluation wall time, not serving latency. Broad-budget behavior is unmeasured. The prescribed8D single-map result will be a useful lower-storage comparator once all three lifecycles finish.

Validation checks all6,144 union sets, query exclusions,250-ID cap, recall values and reranked-set membership;48 fixed queries receive independent raw-source FP64 distance/order/coverage remeasurement. A second auditor independently reproduces all72 pooled and source-macro interval endpoints-pairs across27 seed and9 aggregate comparisons. These are conditional fixed-model query intervals, without support-draw uncertainty or multiple-comparison adjustment. Imported dependency hashes were additionally captured after the run, explicitly not represented as pre-run release bindings. No GPU registry, frozen baseline, candidate-selection protocol or canonical article edits.

The latest terminal receipt confirms Gaussian8 seed2 projected all103,816,750 references in230.49 seconds; scoring and lookup subsequently completed, with whole-map reconstruction still pending at22:42. Host artifacts also show repaired12M seed2 training advancing beyond24,064 updates. Direct host GPU/process access remains unavailable, so receipts provide completion evidence without a direct liveness claim. The preceding turn made progress on source heterogeneity; this turn made progress on twelve-map failure overlap and a completed, independently audited three-seed CPU experiment. The48-hour goal remains active.


### 22:58 UTC — Construction dependencies reconciled; bulk UMAP cache gives a modest measured gain

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/construction-components-v2/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/construction-components-v2/audit-v2.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/construction-components-v2/bulk-cache-followup.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-bulk-cache-v3/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/upstream-bulk-cache-v3/audit.json`

Completed a dependency-aware construction account covering three Gaussian12 seeds,12M60K ensemble12, sourcePCA12 and the completed upstream4D map. Forty-nine receipt/snapshot bindings and ten shared GPU stages pass an independent role/duration audit. The original4D control participated in a **nine-model shared full projection**, so its observed371.54-second GPU occupancy is not a measured standalone head cost and is not divided by nine. The12M60K ensemble's **8.02-second combination** depends on three full parent maps built in one **225.72-second worker pass (230.27-second GPU occupancy)**; it is not an eight-second complete build.

Gaussian12 standalone reference-projection workers took **245.21,323.06 and256.29 seconds**, with corresponding GPU occupancies249.62/326.53/259.46 seconds. Their separate whole-map reconstruction passes are research validation, not an additional first-deployment construction step. Each readout still inherits its original network training stage and unreconciled historical graph costs. Feature export and fit are also shared: seed1's observed export included teacher-target work unused by this readout, while seeds2/3 shared another export; each CPU fit included multiple readout variants. The account retains these dependencies instead of assigning invented per-variant runtimes. Full end-to-end build costs remain explicitly unknown for all six records. CPU/GPU stages and concurrent-load observations do not establish a cross-hardware intrinsic speedup.

To check whether the67.5× batch64 UMAP cache gain could also erase its full-projection cost, ran a separate fixed bulk experiment on the first two65,536-row reference tiles. The same reference-only cache consumes the identical RNG draws and recomputes evolving query ranks. **All131,072 distinct reference outputs are bit-exact to the frozen full map**, and all12 balanced timing calls reproduce those tiles. Four CPU threads, the same resident saved2M4D model, one excluded warmup round and two measured rounds give four measured calls per policy, with equalAB/BA order within each tile.

Uncached median **23.462697 seconds per65,536 rows** becomes **21.229121 seconds** cached: a descriptive **9.5197% time reduction (1.1052×)**. Tile-specific descriptive ratios are1.0718× and1.1204×. This is much smaller than the batch64 result; repeated fixed tiles do not provide independent-query timing inference. No timing CI or tail quantile is claimed from four measured calls per policy. The test covers two adjacent initial tiles only, not a sampled corpus-wide throughput distribution, the final7,726-row/100epoch batch or arbitrary batch policies. No cached full103.8M projection was run, and neither this reduction nor the batch64 speedup is applied to the historical13.51-hour build as an observed optimized total.

The bulk cache retains **744,000,992 bytes** for31 reference orders; hot calls include248MB of order copies and content-hash guards. The first cached call takes25.624519 seconds, model restore25.240247 seconds separately, and experiment wall time346.94 seconds. Peak process RSS29.616GB includes model, two resident input tiles and cache; it is not minimal deployment memory. Measured minor faults fall2,430,049→441,488, with zero major faults in either policy. The independent audit verifies twelve released bindings, call order, every output hash, all cache hit/miss counts and timing summaries.

Two retained setup failures preceded the qualified bulk version. V1 omitted a writable Numba compiler-cache location and stopped during import before model restoration. V2 used30 cache entries for30 epochs; the native optimizer also performs an initial reference ordering for batches above1,024 rows, so the capacity guard stopped the final epoch. V3 binds the native layout source, allows exactly31 entries and passes cold/hot output qualification. Neither failed version produced a completed quality or timing result. The construction-account v1 also retained a parent-path lookup failure; v2 follows exact manifest names. Its first auditor used an unnecessarily strict1ns timestamp subtraction tolerance; the passing version uses1microsecond, consistent with epoch-float precision, without changing any recorded costs.

Eight of nine dimensional lifecycles are complete. The current host artifact identifies finalGaussian8 seed3 projection (segment00543) after native4D and seed2 reconstruction advanced. Direct host GPU/process liveness remains unavailable under this sandbox; terminal receipts establish completed work. No frozen cost report, selection protocol, full map, native source or canonical article was changed. Previous goal turn: progress through a completed three-seed CPU candidate experiment. This turn: progress through construction accounting and a separately qualified/measured bulk-cache experiment. The48-hour goal remains active.


### 23:05 UTC — Full confirmation draft verified, including Gaussian12 replication

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/confirmation-coverage-audit-2303-v2/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/confirmation-coverage-audit-2303-v2/recomputed-draft.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/confirmation-coverage-audit-2303-v1/full-draft-correction.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/development-capacity-2259-v1.json`

Independently recomputed the full development selection draft from captured catalog, family registry, semantic inventory, restoration inventory and construction policy. It exactly matches the host draft's **22 endpoint identities across six families**. Verified all31 frozen finalizer-release bindings and the protocol hash. The draft currently includes **all three centered Gaussian12 readouts plus all three matched original4D controls**, with no missing prescribed Gaussian member. Gaussian12 enters through the frozen vacancy rule on local-radius Spearman correlation; the other vacancy admits the original12M360K4D family for broad-budget retention. No adaptation or new selection rule was needed.

Correction to the initial commentary and limited v1 coverage interpretation: the six-criterion preview does not include vacancy fills and is not the full selection draft. Inferring absent Gaussian coverage from that preview was incomplete. The preserved v1 bundle now links to an explicit correction and the full v2 recomputation. Its catalog/family source files had also advanced beyond the preview hashes, so it was never claimed as a coherent frozen selection. The v2 audit works from its own captured inputs and checks against the independently observed full host draft. An initial audit assertion incorrectly expected no missing restoration at all; the passing audit requires exactly the same two missingnative endpoints, with no unqualified selected endpoint. Captured inputs and recomputed draft were not changed to pass.

Only the two native GPU UMAP full-map endpoints are currently absent from the selected catalog/restoration inventory. The finalizer is before its Oct2 09:19:58UTC opening window; the selection deadline remains09:49:58. No canonical selection or seal exists yet. The actual finalizer must refresh and lock evidence before publication. This workspace audit did not acquire host locks, infer process liveness, open fresh query/truth arrays, read fresh model outputs, execute model inference, edit the frozen protocol or publish a selection.

At22:59, the capacity readout left **10.84 hours until selection** and26.84 hours of authority. Known remaining GPU work was4.60 hours training,3.40 hours native projection and0.14 hours dimensional work. Including ideal four-model projection lifecycles gives **9.06 hours**, versus11.64 hours if every model is charged an entire four-model lifecycle. Nineteen training models remain unfinished. The1.78-hour ideal margin still excludes CPU tails, future12M projection/qualification/confirmation, I/O changes and idle gaps; these scenarios are not promised finish times. Existing prescribed work retains priority.

The final8D seed's full projection has completed and its actual64 benchmark is pending in the host pipeline; eight of nine lifecycles are complete. The cuVS coordinator continues to report its prescribed primary-work gates, including both native maps, confirmation completion, training-full completion and dimensional completion. These are indirect host artifacts; no stopped-job inference or restart was made. Previous goal turn: progress through bulk-cache qualification and cost accounting. This turn: progress through a full selection recomputation, corrected confirmation-coverage understanding and updated capacity evidence. The48-hour goal remains active.


### 23:27 UTC — Gaussian dimensional curve complete; CPU hybrid study released

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix8-three-seed-readout-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/feature-prefix8-serving-and-frontier-audit-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-bulk-feasibility-v1/audit.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/cpu-hybrid-readout-v2/execution-release.json`

All nine dimensional lifecycles (three seeds each at Gaussian4/6/8) now have terminal completion receipts. The final 8D readout verifies 33 required receipts, three whole-map reconstruction proofs and three retained self-reference slices. Mean B250 recall is **15.17795%**, versus **9.53559%** for the matched trained4D controls: **+5.64236 percentage points**, paired query-bootstrap interval [5.19518,6.08076]. Broad-budget recall moves **85.10525%→81.48655%**, a loss of3.61871 points [−4.08423,−3.17817]. Reranked source-distance ratio improves1.219974→1.181716; all three seeds share these directions. Relative to Gaussian12, Gaussian8 loses3.56988 points of B250 recall,1.07530 points of broad recall and increases the ratio by0.028681. These are fixed-support, fixed-Gaussian-draw development comparisons, not new training-support or fresh-query replication.

The completed Gaussian4/6/8/12 curve has mean B250 recall approximately **7.01/12.03/15.18/18.75%**, at16/24/32/48 coordinate bytes per reference. Independent8D serving audit checks192,000 candidate identities and768 source remeasurement means; own strict64 projection costs0.24574–0.25207ms, while exact CPU lookup costs18.009–22.504ms per64-query batch. All18 canonical frontier memberships were recomputed from a captured point set. Seeds1 and3 appear in the high-dimensional all-retrieval/geometry/storage/projection view, but none of the8D endpoints enters the four two-axis views or source-distance view. These observed point-estimate memberships do not establish statistical dominance or account for every construction dependency.

A bounded CPU feasibility test on65,536 raw reference rows took a median5.33531 seconds of inference across two opposite block-order passes; all outputs repeated exactly. Its arithmetic-only linear103.8M estimate is2.34771 hours, excluding reads, indexing and scoring. Independent audit checks six release bindings, retained finite coordinates, timing arithmetic and a fresh restored64-query canary. Workspace storage has only about5.3GB free, so a new full-map experiment must retain references in RAM and enforce explicit memory limits.

Released and started a single **trained4 + Gaussian8 hybrid head**, with matched CPUFP32 original4D and Gaussian12 controls for all three original2M seeds. The same50K training-only calibration IDs center each block and normalize its RMS vector norm; fixed squared block weights1/3 and2/3 follow their dimensions. No development labels choose weights and there is no sweep. This tests whether retaining trained coordinates can reduce the broad-neighborhood loss of the Gaussian feature readout. The heads share one frozen trunk pass per seed, and all three methods receive their own CPUFP32 full103.8M references plus actual64-query outputs. Historical GPU arithmetic is not borrowed for the controls.

V1 stopped before fitting because the original loader only supported3/4/8D. V2 uses the existing12D-capable loader; all three preparations pass exact trunk equality,16,384-row original/Gaussian full-forward canaries, folded-head tolerance and fresh hybrid-head reload. The execution release binds37 inputs and qualification artifacts (SHA256 `37b326e2bc41e1748ef1926ec82b8d355d40c58141bf57f6495a3166d2612aef`). The running study uses four CPU threads, RAM-only references totaling11.63GB, sequential exact indexes,64GiB start/48GiB pre-index/32GiB loop available-memory floors,2GiB disk floor, authority/STOP checks and a fixed time limit. Guard failures are retained without automatic retry. It saves raw coordinate hashes, self-reference slices, per-query scores, source candidates and separate serving/construction components; no whole-map reconstruction proof or end-to-end latency is promised. It is exploratory development work outside the frozen selection catalog.

At23:26 the CPU worker had passed540,672 seed1 reference rows with about108GB available memory. The host GPU state records native12D segment00549 beginning at61,210,624 rows; this is an indirect receipt, not direct process-liveness evidence. Training-full still reports19 remaining endpoints and one ready model awaiting its prescribed shared batch. The finalizer and fresh data remain untouched. The canonical article is still the20:25 publication; new evidence is not silently represented as published. Previous goal turn: full confirmation-draft audit. This turn: complete8D quality/serving audit, CPU feasibility validation and a new three-seed hybrid experiment running in parallel. The48-hour goal remains active.


### 23:31 UTC — Complete dimensional curve and bulk-cache evidence staged for Moonshine

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/gaussian-dimensional-curve-v1.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2330/preview.html`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2330/article.patch`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/article-addendum-2330/staging-receipt.json`

Built a combined table for fifteen fixed endpoints: three trained4D controls and three Gaussian readouts each at4/6/8/12 dimensions. Independently recomputed45 per-query means and bound the original score/completion/source-distance artifacts. Gaussian broad recall increases76.50→80.32→81.49→82.56% across dimension, remaining below the trained4D mean85.11%. Gaussian reranked ratios fall1.29549→1.21549→1.18172→1.15304; the trained head averages1.21997. This resolves the dimensional curve without confusing the trained head with the random-prefix family.

Staged a replacement23:30 supplement that retains the measured CPU/saved-UMAP serving comparison and adds the completed dimensional curve,8D confidence intervals and view-dependent frontier membership, the independently qualified bulk-cache experiment and dependency-aware construction accounting. It explicitly distinguishes the67.50× small-query cache result from the1.105× bulk result, states that no optimized fullcached build was measured, and explains the parent-map work behind the ensemble's8.02-second combination. The article retains the original20:25 interactive figure with an explicit timestamp; new evidence is in the later-dated prose and bound downloadable assets.

Validation passes eighteen source/copy hashes, eighteen evidence links, thirty-three numeric checks, two tables rendered with the project's ReactMarkdown stack, unchanged canonical-base hash and `git apply --check`. The standalone preview and patch are reviewable. No full-project build, browser-layout verification or publication is claimed. The canonical directory remains outside writable roots, so the published article at http://gsv.local:5194/explorations-unseen-frontier is unchanged. The23:30 staged bundle supersedes the22:25 staged supplement; previous bundles are retained.

Polled CPU experiment session65082: the process remains running, with seed1 reference projection reaching3,686,400 rows and about107.55GB available memory. This is a verified live handle plus progress, not a state-file-only liveness inference. No hybrid quality result exists yet, and no fresh-query data was used. Previous goal turn: completed8D audit and started CPU hybrid. This turn: independent combined-curve evidence and validated article integration. The48-hour goal remains active.


### 23:35 UTC — Gaussian gains hold across sources; broad-recall loss remains distributed

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/gaussian-source-robustness-v1/plan.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/gaussian-source-robustness-v1/result.json`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/gaussian-source-robustness-v1/audit.json`

Completed a posthoc source-robustness analysis for Gaussian6/8/12 versus their own trained4D heads, using all three original2M seeds. Average matched seed differences at each query before resampling, preserving the shared2048 query identities rather than treating6144 model-query observations as independent. Twenty thousand within-source paired bootstrap draws share query indices across dimensions/metrics. Approximate simultaneous95% intervals use the maximum absolute centered standardized error over all **72 source/dimension/metric comparisons** (8 sources ×3 dimensions ×B250/broad/reranked ratio). Critical value3.30623; split-half values3.30957/3.30232. The singleton diffusion source remains descriptive only.

After that joint adjustment, Gaussian8 andGaussian12 improve **B250 and reranked distance ratio in all eight eligible sources**. Gaussian6 improves B250 in5/8, with3 unresolved, while none of its8 per-source ratio changes resolves. Its broad recall is worse in all8 sources; Gaussian8 broad loss resolves in7/8, and Gaussian12 in4/8. The other broad differences remain unresolved, not equivalent. ForGaussian12 the resolved broad losses are CommonCatalog **−4.585pp [−7.183,−1.988]**, COYO **−1.882 [−3.531,−0.233]**, LAION **−2.237 [−3.250,−1.223]**, and Megalith **−2.721 [−5.212,−0.231]**. Every eligible source's Gaussian12 broad point estimate is negative. Its B250 gains range7.20–11.56pp, with all simultaneous intervals positive.

Descriptive tails also improve at12D. Per-seed zero-B250 queries drop **926/934/924→587/594/553**, out of2048 each. Queries with reranked distance ratio above2 drop **10/21/13→4/7/5**; per-seed ratio p99 drops **1.792/2.001/1.895→1.631/1.606/1.675**. At8D the zero counts are700/769/709 and ratio>2 counts9/5/8. Gaussian6 retains mixed tail behavior, including more ratio>2 queries in seeds1 and3. These counts and quantiles carry no tail-inference claim.

Independent audit verifies73 released input hashes, reconstructs all four three-seed model arrays, reproduces all20K bootstrap draws, checks72 intervals/directions and120 source/seed descriptive-tail rows. Internal95% resample coverage is a calculation check, not external coverage validation. Source provenance is not semantic OOD, fixed-model intervals do not cover new training-support/Gaussian draws, and this posthoc adjustment does not correct the entire adaptive research program. No fresh confirmation data, model selection or training changes were used.

The result strengthens the research motivation for the already-released hybrid: recover a broad-neighborhood loss that spans sources while preserving the narrow/distance gains. It does not authorize source-conditioned routing or weight tuning. The hybrid worker remains on its original fixed plan, with6.83M seed1 rows projected. Host artifacts show repaired12Mseed2 training at40,279/60,000 steps in segment00551. Direct host process liveness remains unavailable; the CPU experiment's live session handle was verified this turn. Previous goal turn: combined dimensional evidence and staged article. This turn: simultaneous source inference and independent validation. The48-hour goal remains active.


### 23:41 UTC — Standalone dimensional tradeoff figure exported and checked

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dimension-figure-v2/dimensional-tradeoffs.png`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dimension-figure-v2/dimensional-tradeoffs.svg`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dimension-figure-v2/dimensional-tradeoffs.pdf`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dimension-figure-v2/plotted-data.csv`, `gsv:/home/enjalot/code/latent-basemap-frontier-audits-20261001/dimension-figure-v2/audit.json`

Created a four-panel standalone Matplotlib figure for the completed dimensional comparison. Three panels place narrow recall, broad recall and reranked source-distance ratio against float32 coordinate storage; the fourth shows individual endpoint recall versus measured exact CPU lookup on a log time axis. Gaussian means connect4/6/8/12D, with the three fixed seed values shown separately. Trained4D is a mean control in quality panels and only seed1 in the lookup panel: seed2/3 lookup measurements are missing and remain missing. Seed spread is explicitly not a confidence interval. Captions retain shared support/readout/calibration, full103.8M references, separate under-load timing and no fresh/complete-cost/ANN/end-to-end claims.

Seventy-six source artifact bindings were checked before plotting. Export audit matches15 CSV endpoint rows,45 quality values and13 measured lookup values, preserves two missing lookup values, verifies five file hashes, parses SVG XML and checks the PDF header. Visually reviewed thePNG; v2 shortens crowded vertical labels and replaces a potentially causal lookup-panel title with a descriptive one. The original figure version is retained. This is an exportable research artifact, not a new publication or replacement for the canonical interactive figure.

Verified a45-second wait on live CPU session65082, then observed seed1 hybrid projection at11,026,432 rows after992 seconds with106.28GB available memory. No quality results are yet due; the job remains on the released single-mixture plan. The host GPU artifact records native4D segment00554 beginning at65,601,536 rows. Previous goal turn: source-robustness inference. This turn: validated visual evidence plus a verified live experiment wait. The48-hour goal remains active.
