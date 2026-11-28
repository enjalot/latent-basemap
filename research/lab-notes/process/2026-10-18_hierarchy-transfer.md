# Hierarchy transfer research campaign

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/`
**Code:** `gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy_transfer/`
**Plan:** [cross-dataset hierarchy](../../guides/plan-hierarchy-transfer.md)

## 13:58 UTC — new 24-hour campaign authorized

The owner asks for seam second-pass and zoom-policy research aimed at a
subset-to-corpus basemap recipe, prioritizing dataset transfer over repeated
seeds and identifying properties of embedding spaces that explain behavior.
The fixed deadline is October19 13:58:40UTC, or9:58a.m.EDT. The prior campaign
is complete; its artifacts, protected roles and final report remain intact.

Initial resources:359,256,633,344bytes free on/data and337,058,897,920bytes on/data2;
GPU compute idle. MONET has CLIP512 and DINO1536 in the same pool/complement
row layout. Numerous Jina and MiniLM document collections are present; some
other model directories contain token embeddings and require a different
analysis. Metadata/shape inventory precedes numeric sampling and comparison.

## 14:10 UTC — training draws and geometry profiles running

The header-only inventory finds32document/image embedding collections and records
one unresolved raw-header mismatch in FinewebMiniLM. Training-only262,144-row
draws cover MONETCLIP512/DINO1536, OpenAlex, JinaFineweb/Pile, MiniLMWikipedia,
and a paired Jina/QwenFineweb prefix. The paired Qwen producer preserves each
source parquet's row prefix; both representations' document-family hashes must
match. This is a producer/manifest-attested join, not an isolated architecture
experiment. Paired representations are not independent datasets.

The common65,536-row geometry profile measures normalized-source neighborhood
distances, effective rank, hubness, dimension estimates and graph connectivity.
FullFP32source search withFP64candidate reranking is checked against64independent
CPUFP64exhaustive witnesses per representation. The GPU queue consumes each
finished draw while CPU preparation continues. No held-out map quality has been
opened. The inventory's first attempt used an unavailable privateNumPyheader
helper; the preserved successor uses public readers and completes.

Added primary-literature notes0284hubness,0285TWO-NN and0286local-dimension
benchmarking. These motivate hypotheses, not conclusions about this campaign.

## 14:39 UTC — common fits complete; unseen and zoom evaluations active

All eight training reservoirs and held-out panels are complete. Each panel
has2,048 queries and262,144 references. Exact query-vector clone rejection
removes0candidate queries forMONET/OpenAlex/Wikipedia,8 each forfullFineweb/Pile,
and a jointly applied union for the pairedJina/Qwen panels. Document-family
exclusions precede these checks. The original sealed panels stay closed.

All16parent/local cases and fixed seam corrections are fitted. The quadratic
solver matches nine independent dense linear solves within1.43e-8 and preserves
zero residuals exactly. These checks validate the computation, not map fidelity.
All65K and262K source-graph qualifications pass. On the common65K sample,
MONETCLIP/DINO centered participation ranks are82.70/462.82, whileTWO-NN
estimates are20.65/14.73. Mean distinct-pair cosines are0.4826/0.0202.
The descriptive axes differ; no causal map-quality explanation follows yet.

Static evaluation projects all reference/query points through the same frozen
100-update insertion rule for12candidate/control maps in each dataset/dimension.
Serial, batch and parallel checks match; four fresh worker processes reproduce
the retained canary exactly. Zoom evaluation uses source-majority routing and
keeps truth outside the selected view in the denominator. The separate262K
coarse-map job fits both263Nflat controls covering the proposed three-level cost.

Preserved engineering failures: legacy optimizer seeds exceededuint32 and now
use a recorded modulo adapter; a legacy import-path prepend shadowed the new
campaign module in spawned workers and now appends after it. No quality scores
were read before either recovery. The numerical placement function is unchanged.
The current running studies and next actions are recorded in
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/progress.json` and
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/next-actions.json`.

## 15:15 UTC — first MONET seam results and an OpenAlex routing limit

Four MONET dataset/dimension cases have completed all12 static arms. The primary
seam1 changes B15 versus stitching by−0.205/+0.189 percentage points forCLIP2D/3D,
and+0.029/+1.003 forDINO2D/3D. Against the equal250N whole-map control, B2000
changes are−2.637/−1.699 forCLIP and−5.885/−2.835 forDINO. This does not support
a general seam-repair recommendation. The registered20K paired-query interval
analysis and descriptive cohort guards are implemented and queued; these are
preliminary means, not a completed inferential report.

OpenAlex2D's fine view reaches8.1315% B15 versus6.1654% forwhole250, but the
fine15/parent policy has55.6803% atB2000 versus59.1895%. Its source-route coverage
is70.1953%; omitted neighbors remain misses. The selected stronger4M OpenAlex
recipe has not yet been evaluated on these new reference identities.

MONETCLIP's262K coarse200 maps reach10.885%/14.541% B15 in2D/3D, but use3.2times
the row-epoch work of the65K whole250 controls. Larger-support gains therefore
do not isolate support size from total training work. Both263N cost-covering
controls and the three-level policy remain under evaluation.

New durable queues retain numerical inference, exact paired-model identity/task
comparisons, and centering/partial-whitening source preparation, fits and cross-task
evaluation. The metric transform matches an independent SciPy fractional matrix
power on a numerical fixture; actual held-out forward and placement checks remain
required at execution. No transformed-map outcomes exist at registration.
Reference-overlap and frame-translation seam follow-ups are registered, not launched.

The GPU is currently idle because all26 configured research CPU threads are
reserved by the four active studies. New work is admitted automatically when
aggregate capacity becomes available; it holds no GPU lease while waiting.
Both data volumes retain more than300GiB free. The inference queue's first
bookkeeping process was superseded before admitting any study to add the metric
stage to its queue; no scientific fit or score was restarted. Frozen releases
remain unchanged. Added primary-literature notes0287/0288, corrected an unsupported
anisotropy explanation in0138, and reconciled the index count to289 files.

## 15:58 UTC — frame/context ready; retained OpenAlex pipeline queued

Implemented and froze source-edge and shared-halo frame translation, then
qualified both against independent dense least-squares fixtures (maximum
translation difference1.33e-15). Actual-fit objectives, centroid preservation
and within-core distance witnesses remain execution gates. Reference context
keeps query routing fixed and adds at most one extra view per reference.
Targeted second-owner copies face an equal-copy random-view control. The
score fixture confirms that excluded truth remains a miss. Both pipelines
are queued across16dataset/dimension cases with fixed inference families.

Unified pending work under one live admission registry, code-v22, before
any superseded queue admitted a scientific job. Each task keeps its separately
frozen release. All26CPU slots remain reserved by the four original studies;
queued GPU work waits for capacity without taking a lease.

The strong OpenAlex comparison now has a frozen end-to-end implementation,
code-v25. Native inference uses the retained300K-update heads; source search
uses4M anchors; conditional placement and the selected2D85%local mixture use
the retained mathematics. Source calibration is512fixed current inputs, and
every local input receives exhaustive CPU FP64 neighbor auditing in64-row
blocks. The bounded audit matches its retained oracle on a73x137 fixture.
Direct legacy evaluation imports initially collided with the new common module;
the preflight repair loads unchanged pure function ASTs and pure modules only.
No scientific stage ran or new map score was read during that repair. Actual
cold/mixed reference replay remains mandatory.

At15:56UTC,8/16static cases,9/16zoom cases,8/16larger fits and6/16larger
evaluations are complete. Larger DINO fine/coarse B15 is15.8236%/19.9023%
versus20.8171%/23.9388% for continuous263N flat training. OpenAlex2D is
8.1315% versus9.4954%. These remain unadjusted development means. The larger
flat advantage makes a small-support dose control and larger reference-density
test more informative than another seed sweep.

## 16:23 UTC — reference-overlap correction and scale controls

A read-only ID audit found44,362 of the current262,144 OpenAlex references
inside the retained4M support; all2,048 queries are outside it. This invalidates
the proposed all-reference-disjoint assumption, not the initial common65K/262K
benchmark. Before any incumbent worker started, all five pendingv1 stages were
atomically superseded. Their terminal receipts mark pre-admission replacement,
not scientific failure. The successor, code-v27, first constructs the217,782
reference intersection outside both training supports, verifies that the4M
anchors equal the qualified prefix containing the native2M, and recomputes
FP64 source15 truth. Every global component and fine-view policy is rescored
on that exact population. Old queries stay development; original sealed roles
remain closed.

Frozen code-v26 adds65K dose controls matching the262K row-epoch budgets,
with12 fixed contrasts per dataset/dimension. Frozen code-v28/v29 adds the
1M-reference pipeline on MONETCLIP/DINO, OpenAlex and JinaFineweb. It saves
only786,432 extra vectors per representation, replays original query-pool
selection and source truth, and preserves original coordinates/routing exactly.
An in-place FP64 normalization adapter matches the original values on two
independent fixtures and reduces peak memory; actual-input search, placement
and distance witnesses remain execution requirements. Both pipelines are queued.

All eight completed larger-support evaluation cases currently favor continuous
flat263 atB15 over fine/coarse. JinaFineweb2D/3D is12.5165%/16.3129% versus
15.1595%/19.9513%; OpenAlex3D is11.4876% versus13.8574%. These are partial
development means, with fixed inference still queued. The immutable snapshot
is `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/interim-large-results-1620-v1.json`.

Training metadata reveals12,631 repeated-family rows in the65K Pile prefix,
7,185 in both pairedFineweb representations,665 in fullFineweb and1,439 in
Wikipedia. MONET andOpenAlex prefixes have none. Registered the first-per-family
and farthest-first support comparison before selecting alternative supports;
implementation remains next. Added Gonzalez1985 as note0289 after checking
the primary paper, bringing the library to290 files. Its clustering guarantee
is not a guarantee of low-dimensional map fidelity.

## 16:50 UTC — zoom inference completes; geometry mechanisms queued

All 16 zoom evaluations complete at 16:46 UTC. Their fixed 20,000-draw inference
passes actual scalar accumulation checks. Every representation/dimension has a
positive B15 interval and a negative B2000 interval for fine15 versus whole250.
OpenAlex 2D is +1.966 pp (1.342–2.601) and −3.509 pp (−4.696 to −2.355);
MONET DINO 3D is +2.676 pp (1.641–3.675) and −3.949 pp (−4.907 to −3.027).
Intervals cover each registered 16-contrast family conditional on the maps and
reference panel. Paired models and dimensions are dependent; this is not a
campaign-wide significance statement. DINO 3D boundary/interior descriptive B15
gains are +0.124/+4.150 pp on 750/1,298 queries. Small OpenAlex metadata groups
remain unassessable.

The paired-space stage verifies all canonical training/query/reference joins.
Shared query source15 mass is 15.889% for MONET CLIP/DINO and 51.641% for
Fineweb Jina/Qwen. The 262K training-neighbor overlaps are 15.672% and 52.125%.
Model recovery scores therefore address different retrieval structures. These
overlaps do not measure semantic quality or isolate architecture from other
representation settings.

Frame fits complete with their numerical invariants. The corrected strong
OpenAlex roles contain 217,782 references and 2,048 queries outside the retained
4M support. Native inference replays all 16,384 old reference outputs exactly
in both dimensions before producing the new 219,830-point panels. Search,
conditional/local placement and the final comparison still remain.

Code-v30 implements and queues first-per-family and farthest-first support
selection across eight representations. CPU greedy/tie fixtures and actual
family feasibility checks pass; runtime timing and independent source-distance
checks gate selection. Code-v31 implements local-insertion-before-assembly and
zoom interpolation diagnostics. All 16 saved local training alignments replay
with zero maximum error; translated training maps also replay. Actual query
geometry and score checks remain required. Code-v32 queues a compact figure/CSV
export of completed zoom contrasts, with no new score or policy selection.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/zoom-inference-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-spaces-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/assembly-transition-math-qualification-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/assembly-transition-implementation-v1.json`.

At 16:52 UTC the context source stage is complete in all 16 cases, with minimum
neighbor witness recall 1.0. OpenAlex 2D view coverage rises from 70.195% to
83.405% for targeted copies, versus 71.764% for the equal-copy random control;
mean copies are 1.5734 per reference. This is available truth mass, not map
recall. The context map evaluation remains queued. The fixed zoom chart/CSV
export is complete and the PNG was visually inspected for labels and intervals:
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/zoom-round-report-v1/`.

## 17:10 UTC — family geometry evidence and reference-gather repair

All 16 262K-support fits finish at 16:56 UTC. Both metric-intervention source
stages finish across eight representations at 17:01 UTC; their map fits and
quality comparisons remain queued. The longer 65K dose fits are running.

Registered the training-only family-neighbor diagnostic before calculating its
outcomes. It completes all 16 size/representation cases at 17:04 UTC, replaying
the original untrimmed TWO-NN profile exactly in every case and passing 64
independent scalar row witnesses each. At 262K, Pile has 30.906% same-family
first neighbors; on the same 261,549 eligible rows its estimate is 14.130 with
the original neighbors and 26.648 after excluding the row's own family. Paired
Fineweb/Jina has 25.433% same-family first neighbors and changes 13.234 to
20.661; paired Qwen has 23.754% and changes 14.810 to 21.960. Pile's excluded-
family estimate changes only 27.003 to 26.648 across 65K/262K. The 74 Pile rows
without two eligible outside-family neighbors in k50 are retained as missing,
not assigned synthetic distances. Family-unique MONET/OpenAlex controls are
exact identities. Added this local evidence, clearly distinguished from the
paper's results, to literature note 0285.

The wide-roles-v1 monitor stops its worker at 17:03:51 UTC for the 16 GiB RSS
limit. No role case completes and no quality is scored. The gather retained
faulted source pages until the end of an entire shard, alongside a full
candidate output. Replaced that engineering path with bounded source cast,
normalization, hashing and output writes, flushing/evicting mapped pages every
8,192 rows. FP16/FP32, C/Fortran and three batch-size fixtures match the old
gather's vectors, shard labels, hashes and norm quantiles bit for bit. Actual
64-row candidate and 32-row selected-source replays remain mandatory.

The frozen code-v35 successor uses the same role draws, order, exclusions,
clone buffer, metrics and resource caps. Registered all four wide-*-v2 stages;
the three old never-started dependencies are explicitly superseded and the
failed role receipt is preserved. No usable output was deleted. Code-v33 queues
the initial dependency-aware cost ledger; code-v34 owns the completed family
diagnostic. Farthest-first selection is active and has completed the MONET CLIP
selection; DINO is progressing under its timing and distance checks.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/family-geometry-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/wide-rerun-intent-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/wide-streaming-qualification-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-cost-qualification-v1.json`.

At 17:15 UTC registered the larger fine-hierarchy allocation test, before any
262K fine-window fits or quality. It uses MONET CLIP/DINO, OpenAlex and Jina
Fineweb in both dimensions, the existing 262K reservoir, and parent100/local100
versus parent200/local33 budgets. Controls are flat100+150 and retained
continuous flat263; the 20-contrast family includes a direct allocation contrast.
This addresses the initial comparison's 65K fine support versus 262K global
support. It complements the ongoing 65K dose study. The implementation remains
next, with an actual first-case timing gate and the original deadline.

At 17:15 UTC static inference completes all 16 cases. The strength-1 seam
correction remains below whole250 at B2000 in every case, with negative
conditional intervals and mean changes spanning −5.885 to −1.569 pp. Only
MONET DINO 3D has a B15 interval above zero versus stitching: +1.003 pp
(0.172–1.845). None has a B15 interval distinguishably above zero against
the equal-mass random-edge or whole-graph controls. The initial inspection's
literal positive-bound count for DINO/random was numerical noise: its lower
bound is 4.8755e-19 score units. The successor inspection applies the existing
2e-13 scalar-oracle tolerance when classifying signs; original scores and
intervals are unchanged. This is numerical resolution, not an effect-size or
noninferiority margin. Both inspection versions are retained.

At 17:20 UTC the streaming wide-role successor is gathering DINO after CLIP,
with a recorded peak of 3.44 GiB versus its unchanged 16 GiB cap. Final role
qualification is still pending. Frame evaluation and metric-map training are
active; representative selection has seven of eight case receipts complete.
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-inference-inspection-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-inference-v1/`.


## 17:43 UTC — scale allocation executing and spatial routing queued

The earlier note saying the allocation intent was registered at17:15 was a
rounded/stale status: the immutable receipt timestamp is17:18:05 UTC. No
262K fine-window quality existed at registration. Implementation is now frozen
in code-v36, with four immutable stages for parents/control, local source search,
local fits and fixed evaluation. The parent stage is running. The preflight
covers empty/small/tied views, 48 scalar query-budget checks, 32 router checks,
32 independently checked halo windows across two dimensions and frame arithmetic.
Actual graph/placement/score checks and first-case timing gates remain required.

Representative selection completes8/8 at17:23:21. The streaming wide-role
successor completes4/4 at17:26:46 with peak3.44GiB RSS; actual64candidate-row
and32selected-row replays pass. No wide-map quality is available. The strong
OpenAlex source stage completes at17:35:55, including the128 retained local
searches and global/source-truth qualification. Conditional placement completes
and retained local placement is running.

The large evaluation completes16/16 at17:36:12 and its inference at17:36:25.
Fine/coarse minus continuous flat263 has negative B15 means in all16 cases,
with negative conditional intervals in12. OpenAlex2D is−1.364pp
[−2.237,−0.468],3D−2.370[−3.382,−1.403]; MONETDINO2D−4.993
[−6.238,−3.797],3D−4.036[−5.267,−2.824]. MONETCLIP intervals
include zero. The65K middle level loses B250 in all16, spanning−8.971 to
−4.548pp. Using262K coarse at B250 yields−0.602 to+0.143pp, with all
intervals crossing zero, not an equivalence result. Original36-contrast families
and20,000paired query resamples are unchanged. All initial policy-cost ledgers
finish at17:36:20. A qualified chart/CSV export is queued in code-v38.

Registered the coordinate-router experiment at17:36:51, then implemented and
qualified it in code-v37. The original registration text used the last observed
15/16large status; the last case had actually finished39seconds earlier.
Its completed outcomes were inspected only after router registration and
implementation. The context correction is retained separately, with the original
intent unchanged. The two routers are recursive parent-partition cuts and
nearest training-core centroids. Both reuse the same parent/local fits, preserve
old local placements for unchanged routes, and qualify changed inputs. The
12-contrast family compares fine B15/B250 with source-majority routing plus each
fine15/parent policy with whole250. Fixed sparse-view denominators are retained.

Preflight includes six random/grid/all-tied2D/3D cases,301scalar route probes
per case, exact reconstruction of fixture cores/halos and sparse-distance
fixtures. The all-tied case intentionally exposes the impossibility of splitting
identical coordinates by a coordinate-only rule: all route left, and240/256
training-owner assignments differ. This is reported, not silently resolved with
evaluation identities. Every real parent reconstruction and actual-input replay
remains a runtime gate. No coordinate-router outcome exists yet.

At17:43, frame evaluation is8/16 and metric fitting28/32. The original deadline,
protected identities and resource contracts remain unchanged. No new recipe
has been promoted.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/large-inference-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-hierarchy-implementation-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/coordinate-routing-implementation-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/coordinate-routing-registration-context-correction-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-costs-v1/`.


## 17:50 UTC — scale canary passes; old OpenAlex mixture witness corrected

The first scaled-parent case (MONETCLIP2D) completes at17:46:27 in575.486s.
The gate estimates3,884.53sremaining with a1.5slowdown factor and two workers,
versus10,198.64sstage time available, while reserving10,800sdownstream.
Its source/graph/initialization bindings and exact16x16384core+8192halo
construction pass. Remaining parent cases are running. All32metric-fit arms
finish at17:45:19. The large-comparison plot is complete at17:43:12 and its
PNG has been visually inspected; a separate inspection receipt binds the output.

The retained OpenAlex local stage fails at17:43:02, with76window receipts
complete and52incomplete. The actual cold local2point insertion replay passes;
the old-mixture replay compared a window-specific coordinate with a mixture
assembled under a different routing policy. Original source code confirms
per-window search rows are the union of geometry/source-vote routes. A bound
256row diagnostic finds67wrong-window mixture disagreements, all outside the
selected geometry window. Using the actual assembled geometry coordinates
reproduces all256candidate witnesses exactly.

Registered the v3engineering successor before any retained-incumbent score.
Code-v39 requires a full2,005,000old-row mixture replay before current work,
retains per-window cold insertion and new-input/public/batch checks, and validates
all source/fit/file/position bindings before hardlinking76complete outputs.
The remaining52windows use the same serial kernels. Two independent workers
fit a2CPUreservation without changing math. The evaluator changes only the
local-output path to v3. The unused v2evaluation is explicitly superseded before
admission. No old task, failed receipt or completed scientific output is edited.

At17:50, the v3repair is waiting for resources; the wide source is3/4,
frame evaluation9/16, context evaluation1/16 and dose fitting8/16.
No retained-incumbent quality or new scaled-hierarchy quality is available.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-parents-v1/first-case-timing.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/large-round-report-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/incumbent-local-replay-diagnosis-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/incumbent-local-rerun-intent-v3.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/incumbent-local-implementation-v3.json`.


At17:51:14 the wide-source v2stage completes4/4. At17:51:38 the corrected
retained OpenAlex mixture replays all2,005,000historical rows bit for bit.
Local v3completes128/128windows at17:53:54, reusing exactly76qualified
windows and recomputing52; all219,830current input rows are assigned once.
The v3quality evaluator remains queued. This resolves the mixture-canary
engineering interruption; it is not a new quality result. At17:54 frame
comparisons are12/16 and context4/16. All code-v36throughv39 manifest files
are rechecked and match their frozen hashes.


## 18:20 UTC — completed context mechanism and practical baseline

**Machine:** GSV. **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/followup-round-report-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/context-budget-decomposition-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/budget-transition-report-v1/`.

Frame comparisons finish at 18:05, retained OpenAlex evaluation at 18:06,
local assembly at 18:07, context at 18:09, and interpolation at 18:11. The
follow-up report checks 50 case receipts and 968 fixed contrasts, including
files, score bindings, family sizes, query roles and distance witnesses.
Its PNG/SVG/CSV exports retain negative and positive comparisons together.

Neither translation-only frame rule has a nonzero adjusted interval against
stitched at any budget in any case. Local insertion then global assembly
improves B15 over whole250 in all 16 cases, +1.53 to +3.58 pp, but loses B2000
in all 16, −6.43 to −2.09 pp. Local versus global insertion into stitched has
14 positive B15 intervals; the two DINO cases cross zero. These are static
maps with all references eligible. Local versus global insertion changes
neighbors, negative context, halo geometry and frame together.

The code-v40 placement bridge separates those changes and reference ordering.
Its implementation manifest is
`ec50d025447ab0a1f788ad098fb1026f729feabd8eb2f81d9d32f021079b50f7`.
The 32 actual-window canary completes at 18:06:54. Positive coordinates/order,
membership bandwidths/schedules, FP32 initialization and initial random states
match exactly between the 65,536- and 6,144-negative-population arms. Serial,
batched, parallel and public placement calls match on the new inputs. Core
coordinates and raw-to-aligned transforms also replay exactly. The full
46-contrast sweep remains queued; no quality claim follows from the canary.

The common-reference OpenAlex baseline comparison completes after the earlier
mixture-check repair. Selected B15 recall is 17.9297% in 2D and 18.2715% in 3D;
continuous 262K flat263 yields 10.2930% and 14.6322%. The candidate-minus-
retained differences are −7.6367 pp [−8.6628, −6.5914] and −3.6393 pp
[−4.6720, −2.5962]. The retained recipe also exceeds those flat maps at B2000;
B250 intervals cross zero. It uses larger support and different training, so
this is an absolute practical comparison, not a matched-cost mechanism test.
All 217,782 reference rows exclude the retained 4M support; current query
families and newly computed source truth are shared across candidates.

After observing targeted-context B15 losses and B250 gains, the budget and
accounting follow-up is registered before computing its new outcomes. Frozen
code-v41 has manifest
`592dcf344a05271ef06125cf12725c257380ab296d74ba4498b7fae8297044ab`.
Fixtures cover ties, partial truth mass, recovered and displaced truth, and
identity when no points are added. An actual OpenAlex window replays both
original budgets exactly and passes independent full-distance witnesses.
All 16 cases then finish. The 48-contrast family uses 20,000 resamples of the
same 2,048 unique query families, seed 202610182300. All old B15/B250 scores
replay bit for bit; decomposition identities hold within 2e-13 and actual
full-distance/scalar-credit checks pass in every view.

Target versus exclusive has 16 negative intervals at B15, 14 at B30, two at
B60, 11 positive intervals at B120, and 16 positive intervals at each of
B250/B500/B1000/B2000. OpenAlex 2D newly recovers 0.9115 pp and displaces
1.4160 pp at B15; at B250 those quantities are 4.4173 and 2.3893 pp. Extra
points consume 26.08% and 28.34% of the respective candidate budgets.
MONET DINO 2D at B15 gains 1.2337 and loses 2.4349 pp; at B250 it gains
4.8145 and loses 1.1947 pp. This accounts for the recall change without
moving the original points. Extra-point placement quality is still part of
the intervention.

Against whole250, targeted B250 has six positive intervals and ten crossing
zero; targeted B2000 has three positive, six negative and seven crossing
zero. OpenAlex 2D remains −2.061 pp at B2000 [−3.551, −0.504], whereas 3D is
+0.602 [−0.660, +1.846]. Thus a replicated coverage/rank mechanism does not
imply a universal zoom recipe. The 48-family intervals are wider than the
original eight-family analysis; do not substitute one family's bounds for
another's.

Interpolation has no negative adjusted mean interval versus the per-query
endpoint minimum, but midpoint B250 losses affect 6.25–15.23% of queries for
fine-global/medium and 11.67–27.25% for medium/coarse. The oracle minimum is
not deployable and these samples do not certify all interpolation positions
or camera-filtered retrieval. The exact alignment, blend and endpoint-rounding
witnesses remain in each receipt.

Code-v42 exports all budget/transition contrasts and accounting values, with
four PNG/SVG figures; manifest
`d42c92ec067422f1686d7a1a7d4de4d463016629deeab38d2caebe86d891d2aa`.
The figures were visually inspected. The pure-result inspection hashes are
`b93f8cc36a0c51e228d3143f2b9dbcce9028f68e7582a8c009133873e6d77578`
(context) and `95f351d824b2772fbb366c65466d2faad6249a1443d509527aa8426fc5686198`
(transitions). The library's existing UMAP-loss and contrastive-neighbor notes
now include the current source audit with primary links; no paper result is
presented as proof of this insertion mechanism.

At 18:20 the scaled parents are 7/8, metric evaluation is progressing through
its first four cases, and dose/representative fits continue. Both wider source
searches and coordinate-router searches are complete. The queue continues
under the original deadline and caps; free space is about 289 GiB on /data
and 314 GiB on /data2. No original sealed roles or prior results were changed.


### 18:29 UTC — source gate and prospective density tests

The scaled parent stage finishes all eight cases at 18:23:50. Its local-source
first case completes in 91.6047 seconds; the conservative remaining estimate
is 1,786.29 seconds against 10,707.57 available, with a two-hour downstream
reserve. Initial wide evaluation is now running. Neither wider-reference
quality nor scaled fine-hierarchy quality has been inspected.

The direct static-blend comparison is registered before its new contrasts.
It reuses all three qualified interpolation scores, adds practical flat and
endpoint controls, and records the extra parent-insertion cost. Preflight
caught a legacy metadata field mismatch (`cases`, not `maps`). The v1 task
had been frozen prematurely despite that failed check, but was still waiting
for resources: it was explicitly superseded before admission, with no worker
or quality result. Code-v44 corrects that single cost lookup. All 16 cost and
five-alpha receipt checks pass before v2 is frozen and queued. Science intent
and 36-contrast family are unchanged. Manifest:
`5d870bac97db6cc56ae61ea5530424abe515ab76502a95ab08c1544a289304cd`.
Disposition and qualification:
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-v1-disposition.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-qualification-v2.json`.

Two larger-reference transfers are registered, with implementation still to
follow. Context retains the same fits and second-view rules on four
representations; 12 fixed budgets plus eight fourfold-budget interactions
form an 80-contrast family. The original 262K truth is scored separately to
separate additional competition from the changed full-1M neighbor task.
Scaled hierarchy reuses both 262K allocations on the same 1M roles and has
25 fixed policy/control contrasts. Neither permits tuning from wider outcomes.
Both require exact prefix/query replay, new-input neighbor/placement witnesses
and first-case resource gates. Their total additional artifact allowance is
18 GiB within the original cap. Intent hashes:
`d40b91e38faa291b7c88110e393dad7738278bf02dc13e33616a408ffc96da43`
(context density) and
`0ee3fd457699ddea5472435788bf112ec4c63bbb0b468a9efb9da2fa9187934e`
(scaled hierarchy density). This extends dataset and density replication,
without adding training-seed repetitions or opening sealed roles.


### 18:32 UTC — static blend outcome

Static-blend-v2 finishes all 16 cases at 18:30:48 with no execution failure.
The audit binds all input receipts, saved score arrays, existing coordinate/
distance witnesses and 20,000-draw, 36-contrast inference families. All alpha
values lose B2000 against whole250 in every case. B250 is negative in 15/16
for alpha 0.25 and 16/16 for alpha 0.5 and 0.75. Positive B15 intervals occur
in 13/9/3 cases respectively; alpha 0.75 also has two negative B15 intervals.
For OpenAlex 2D, alpha 0.25 gives B15 +0.514 pp [−0.127, +1.133] and B2000
−6.276 pp [−7.660, −4.922]. This practical comparison is less favorable than
the earlier endpoint-minimum diagnostic suggested. No blend is selected.
The extra parent insertion remains in its cost record.

Inspection SHA256:
`cd154c5f370d21bc76c0aa9379f2f46c943fc9c4c1a2b168ead0d41782a980e7`;
CSV: `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-v2/contrasts.csv`.
Representative fits complete 16/16 at 18:30:35; quality remains pending.


### 18:58 UTC — density-transfer implementation and actual-input gates

Context density is frozen in code-v45. Source/evaluation imports and dense,
sparse, empty-view, tie-mass and reference-ID remapping fixtures pass before
admission. The actual qualifier replays all eight original membership cases
and original budget scores in 16 windows. Search then completes all 128
windows in 280.93 seconds using the original exhaustive FP64 local backend.
Independent CPU witnesses have minimum recall 1.0 and maximum cosine error
3.33e-15. Original target/random memberships remain exact. This is input
qualification; wider map quality remains pending.

Scaled hierarchy density is frozen in code-v46 after source and evaluation
imports and both scoring-fixture suites pass. The actual qualifier completes
in 16.53 seconds, checking eight cases, 16 allocations and 256 local windows.
It replays the entire old global NN30/cosine prefix, query arrays, majority
fractions and routes, and verifies local window and neighbor lineage. New
reference search is admitted afterward. Evaluation retains both allocation
policies, flat250 restart and continuous flat263 controls at five budgets;
25 contrasts and 20,000 query-family bootstrap draws remain unchanged.
New placement witnesses, old-score replay and first-case throughput gates are
mandatory at runtime. No refitting or new role draw was introduced.

Manifest hashes:
- code-v45: `ab6e51a8c58e2798334bd14fd497869ba5c5b9455bad6f9dd2f292348f8b115e`
- code-v46: `5f13631a3a5844d602dbe77b1a8825f40bc543b1b6ebe87e1f5579e5c4397ebc`

Input audit: `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/density-inputs-inspection-v1.json`,
SHA `9613a7b1439d0737d2de89a676fa8508fd3d85bad1a93bb235fb2c45a5edb23e`.
Both source/evaluation artifact allowances and the original campaign cutoff
remain enforced. Wider reference projection is the slow stage; healthy workers
are progressing, with no restart for observation delays.


### 19:06 UTC — completed geometry interventions and library corrections

The metric sweep completes 16/16 at 19:01:45. A complete-stage report verifies
all source/fit/role bindings, saved score means, independent distance witnesses
and retained bootstrap intervals before exporting 128 primary contrasts.
All three map/truth cross-scores, original cohort receipts, 24 geometry
records and 32 measured cost records remain available. No new inference or
parameter selection is introduced. Code-v47 manifest:
`585c30ee850d7341bf267e37473c53fefb9336606b04a268d8e2a8baf84fb6fe`.
Both figures are inspected: complete labels, readable uncertainty/units and
scope, no clipped annotations. Inspection SHA:
`edfbaa482655f65dbab9134599d890c96704614456d81014bcf1c8c34059ef59`.

Centering's intervals all cross zero. Partial whitening has positive B15
intervals in five of 16 cases and B250 intervals in five, but all B2000 point
estimates are negative, four with negative intervals; seven B16000 intervals
are negative. MiniLM Wikipedia loses B2000 by −2.972 pp [−4.430, −1.528] in
2D and −2.826 pp [−4.059, −1.538] in 3D. Neither OpenAlex nor either MONET
representation has a positive B15/B250 interval for either intervention.
Original geometry remains the default. Covariance rank and mean direction
are descriptors; the observed changes do not establish why map quality moves.

Primary publication abstracts for alignment/uniformity and the two whitening
papers were rechecked. Notes 0137/0138/0287/0288 now include the local outcome
and its distinct task/transform. The overbroad claim in 0137 that contrastive
training guarantees uniform finite embedding or SAE decoder distributions
has been corrected. Source audit SHA:
`fafb64e826c138d691e9efad417da1076d681d790d1ffee41119f5d11aed4545`.
The detailed existing paper tables were not reaudited.

The larger-density source first-case gate passes: 106.4746 seconds observed,
2,076.2538 seconds conservatively estimated remaining, two downstream hours
reserved. Scaled local fitting is active; dose quality is 4/16; the initial
wide evaluation continues projecting references. No partial new scaled or
wide quality is used for redesign. Free space remains about 282 GiB / 314 GiB.


### 19:36 UTC — cost audit, support structure, and reserved validation queries

Code-v48 completes all 16 cost cases and 400 policy rows at 19:12:51. The
ledger records fit dependencies, row-epochs, CSR schedule checks, placement
passes and payload separately. It does not divide jointly measured context
projection time between arms or turn missing isolated costs into zero.
The same support and fit can produce one final coordinate map while requiring
two placement passes, as in static blends. OpenAlex 2D observed placement
seconds are 193.88 flat, 338.38 local assembly and 532.50 blend; shared-host
execution and excluded preprocessing limit their use as deployment estimates.

Code-v49 support-source diagnostics complete eight representations at two
support sizes at 19:20:54. Independent category/set fixtures, radius-boundary
fixtures and per-edge gained/lost reconstruction checks pass. Source receipt
checks cover existing NN/graph lineage, 64 direct nearest-anchor witnesses
per size, source-edge distance subtraction, and nearest-distance monotonicity
across every query and reference. The largest actual source-edge squared-
distance discrepancy is about 3.33e-15; nested nearest-cosine deficit is zero
in every representation. The queued map diagnostic retains three dose pairs,
four budgets, original inference families and the global denominator 15.

Coverage improves while shared-anchor overlap declines in all eight spaces.
OpenAlex's both-nearest-radius-below-edge fraction rises 66.15% to 89.64%,
while shared top-15 anchor mass falls 91.64% to 83.02%. MONET CLIP changes
66.32% to 89.89% and 96.50% to 89.53%. These are descriptive source geometry,
not a recall ceiling or causal explanation. Code-v50 renders all eight
representations; PNG is visually inspected for labels, arrows, units and
scope. Source figure inspection SHA:
`64628c64f3a6bad7734134f2f5628d7e4ded6a681b8b6e34b203bee9d597b379`.
Combined cost/source/wide-search audit SHA:
`169971cce373892510ce3c79cd8bffe55af809bc0d7e788580eb62f2917a7001`.

Scaled local maps complete 8/8 at 19:28:23; scaled additional-reference
search completes 8/8 and 256 windows at 19:20:47. All registered source
witnesses pass. Original and wider evaluations remain active/queued; no
partial quality is used to redesign them. Dose evaluation is 12/16 at
19:35. Healthy jobs retain their original PID/deadline monitors.

At 19:29:46 a new role-only intent reserves unused query families. Code-v51
reuses the original generators with a capture boundary before vector reads or
writes, replays all old rows/families/digests/vectors bit exactly, and applies
joint compatible-corpus exclusions before selecting the next 2,048 eligible
families. Input role files are byte-hash verified; raw corpora use prior
receipts and shard/header/stat identities, not full byte checksums. Streaming
casts/normalization, paired clone rejection, original-priority ordering and
capture restoration have independent fixtures. Preflight SHA:
`45d213de062f76ff6268e2c31f81cdb613498ea45ab5dcc598f0f2ad7eb29d8f`.
The bounded two-thread, 8 GiB stage starts at 19:36. No new truth/quality is
computed; insufficient pools require a prospective amendment. All future fits
and preprocessing must exclude these new reserved families, and quality may
open only after candidate/control/metric/inference choices are frozen.

Frozen manifests:
- code-v48: `0bc6a1c48cdd205ed78231be1694c5b0fd662eafcf2cc6e4d0c44d7baed45425`
- code-v49: `7d75e534299900ef81db20f17b8e8f4a81443de9ad2dfbf593e6abea65ce3944`
- code-v50: `eb97c9b45e70719d70c016698034be0952ab0217ea2a1e3f8c305152a5145384`
- code-v51: `54bb5a78a2a6d4ac766c14d4ff5f40a1a273c9a47fd94ad510baa9c90d3e7821`

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-costs-followup-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/support-bridge-source-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/support-source-report-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/validation-query-roles-v1/`.


### 19:40 UTC — fresh-query reservation completes; full dose report queued

Fresh roles complete at 19:37:21: all eight representations have 2,048
reserved queries, with all 16,384 development-query row/family/digest/vector
replays exact. After all exclusions, the original candidate pools still have
5,252–6,144 eligible unused families, so no draw amendment or reduced sample
is needed. Paired model families match; full and paired Fineweb fresh families
are disjoint. The output is 54.51 MB, with a sampled peak RSS of 3.23 GiB.
An independent inspection verifies all output hashes, 72 distinct input role
files, normalized vectors, vector digests, family uniqueness and pairing.
No new source-neighbor or map-quality outcomes are open.

Future fitting/preprocessing must enforce the reserved-role registry:
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/validation-reserved-role-registry-v1.json`,
SHA `90e027fe59aece3897b4f2fd8589ac69f03276626a86b8319fd2aff103fa4e3b`.
Inspection SHA: `12f036ec729f74b86e12f39c71b382b158ec6de4c24b0c4a16fd05e2456d66a4`.
The future-opening gate remains mandatory; reservation is not quality evidence.

Code-v52 now queues the complete matched-dose report after all 16 dose cases
are terminal complete. It will export all 192 fixed contrasts and 96
candidate/control cost rows, verify original 12-contrast intervals, saved
means, family/fit/source bindings and placement/distance witnesses, and retain
all cohorts. Preflight checks all 48 actual fit-dependency pairs: both
row-epoch equalities and seed rules hold. No partial quality was inspected to
design the report. Positive deltas favor the smaller subset trained longer;
negative deltas favor four times the support. Search work, graph work and
runtime are not equalized by row-epoch matching.

Release SHA: `3930cf8ea969915326360c3e5cf3295b84aadfbc13d5c10bc90ec949ef07aef3`.
Preflight SHA: `916c4bf28ede70ff7d7319a03c2b373a2dfe8099d95cab9138738235961a1938`.
The original campaign deadline and all resource limits remain unchanged.


### 20:12 UTC — complete dose and support decomposition; factorial fits start

Dose evaluation completes all 16 cases at 19:52:22; code-v52 reports all
192 contrasts and 96 cost rows at 19:52:29. Independent scalar arithmetic
reproduces means to 1.39e-17 and stored-bootstrap interval endpoints exactly.
All 48 B15 comparisons favor the 262K support, with negative intervals in
the original small-minus-large orientation. B250 has 43 negative intervals
and five crossing zero; every mean is negative. DINO alone has positive
intervals at B2000 and B16000 in both dimensions under every schedule.
The continuous-long OpenAlex 3D B2000 contrast is negative; other non-DINO
broad intervals cross zero. The twelve-contrast conditional families are
unchanged. Row-epochs do not equalize graph, search or wall work.
Dose inspection SHA:
`3a372cce22219e7bf32783a91f0f5088a8a595a018f282addea300e745cb4188`.

Code-v49 support decomposition completes at 19:56:01. Code-v55 reports it
at 20:05:12, retaining all 16 cases, three schedules and four budgets.
It reverses presentation to larger-minus-smaller, conserves global source15
mass and checks 1,536 direct per-edge query witnesses. The independent CSV
audit reconstructs raw gain/loss arrays, all 192 original contrasts and
intervals, and all 1,728 collapsed contribution rows; maximum scalar error
is 8.88e-14 pp. All four figures are inspected, including SVG labels and
identical nonblank PNG label regions across dimensions; a transient viewer
omission did not reflect a file defect. No plot or source revision is needed.
Support-report inspection SHA:
`5cc0c336897628b85ccdb163378194a27944232d2e0e24662dc9099438d26ee3`.

All 48 B15 comparisons have positive larger-support contributions in the
shared-at-both-sizes group and all three nonempty radius groups. DINO's
large200 B2000 loss relative to small800 is 2.5684/2.9622 pp in 2D/3D;
2.5553/2.5553 pp comes from already-close pairs at 65K. These are descriptive
decompositions, not causal support conditions. No outcome-dependent subgroup
tests or new confidence families were introduced.

At 19:57:18 the support-dose factorial is registered; code-v54 begins fitting
at 20:01:46. New small200/large800 cells complete the 65K/262K × 200/800
factorial with existing small800/large200 cells. All eight representations
and both dimensions are included. Five contrasts at four budgets include
the interaction, with 20,000 family bootstrap draws. Retained unpruned graphs,
initializations and seed rules are checked before every fit. All 32 actual
graph/initialization preflights and eight fresh-family exclusion checks pass.
Duration changes edge and learning-rate schedules; inference is about those
training schedules, not pure updates. The first-case runtime gate is pending.
Intent SHA: `418dab490e59e7b61991576522ffad185e37304d7b68db080bc28e71c78c8788`.
Preflight SHA: `c2f1056ebbd0afcbcd522df571fff535e928b20ef69f8ac229ad5bacef0f58e6`.

Code-v53 expands dependency-aware cost reporting to eight policy families.
The retained OpenAlex pair completes at 19:50:49: 128 local 2D fits contribute
2,409,420,800 row-epochs and 6,939.9204 summed fit-call seconds. Parallel/shared
execution means that sum is not wall time; native updates and global refinement
remain separate units and full historical cost is unknown. All 137 case-level
input bindings (134 distinct files) pass independent inspection. Other cost groups await
their quality stages. Inspection SHA:
`1a93c82a8d82a1264005350d138ccf388ae8821d44067b7c7e276c58fd258fc7`.

Frozen release manifests:
- code-v53: `b144d370f79d867033a1f046c92a369edbcb920084139fa1ec16f313faac71d9`
- code-v54: `8bb494781e4c8ea0a5ab9970e5684fb29d7a6afb35c4f79e73ba749558e9f466`
- code-v55: `bb97df0a278e676092d3541baf4eb887ffced13e64a2ed0e69b044b3bfde3129`

At 20:12, wider-reference evaluation has four of eight cases and representative
support eight of sixteen. Scaled evaluation has two of eight and factorial
fitting is active. Their partial quality is not used to redesign the studies.
The four workers reserve 24 CPU threads, leaving room for bounded two-thread
reports. No fresh validation outcomes are open; no new papers were added in
this interval. Original deadlines and resource caps remain unchanged.

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/dose-report-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/support-bridge-report-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/support-dose-factorial-maps-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-costs-retained-v1/`.


### 21:01 UTC — representative/routing results and the1M support pipeline

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-comparisons-representative-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/policy-comparisons-routing-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/million-support-source-v2/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v60/`.

Representative evaluation completes all16 cases at20:35:00; coordinate routing
completes at20:41:31. Code-v56 reports128 and192 contrasts with4,592 and6,888
cohort rows. It independently reconstructs every saved per-query difference,
scalar mean, original bootstrap interval and cohort macro/worst result.
All three figures have been visually inspected. Their artifact directories
use1.31 and2.21 MB, below their0.25GiB caps. Cost reports contain48 and96
policies; independent inspection verifies every CSV value against its receipt
and120 distinct input bindings. Audit SHA:
`6f73e9a94aa634fd1c881fae925e8a1838560741c06eeadcdc70275679e24fca`.

Farthest-first B250 loses in all16 cases, −15.04 to−7.18 pp. All B15 means
lose;15 intervals exclude zero, with DINO3D crossing. For every representation,
worst-case source coverage improves but mean common-unselected and held-out
query distance worsens. All dense/sparse and boundary/interior B250 means
lose. First-per-family is identity on MONET/OpenAlex; other B15 intervals
cross zero. Pile B250 gains1.5658/1.2207 pp, and pairedQwen2D B2000 gains
1.2077 pp; those are limited corpus-conditional gains, not a general recipe.

Parent-partition routing changes B15 by+0.5371/+0.5111 pp for DINO2D/3D,
while lowering source-route coverage across all16 cases. Both alternative
routers have negative mean B250 changes in all16 cases;5 partition and10
centroid intervals exclude zero. Multilevel fine15 policies retain positive
B15 changes against65K whole250, but lose B2000 in all16 cases. Their broad
components are unchanged across routers. Routing also changes placement
context; neither coverage nor route membership alone is a causal explanation.

The1M support intent is registered before new source/map quality. All four
role panels complete at20:44:47 in600.08s, with2.51 GB sampled peak RSS.
Retained artifacts are142,823,424 bytes. MONET row/family/shard files match
across CLIP/DINO; OpenAlex uses the existing12M training reservoir. Fineweb
rejects five candidate query clones and retains2,534 repeated training vectors
as a measured property, consistent with the uniform control. Other panels
retain zero repeated training vectors. All77 bound role input files and eight
PCA reproduction checks are independently inspected. Audit SHA:
`fd7952bf57463225171ee912cad5caa9c6b7c645303c7d2fab790499dc507d2a`.

Qualification v1 fails only the old PCA bit-parity assertion: one CLIP3D
coordinate differs by9.31e-10; neighbor search passes. An immutable amendment
sets the explicit absolute2-ULP-at-scale10 bound1.90735e-6. V2 passes all four
actual262K neighbor-ID/FP64-cosine replays and synthetic cutoff-tie cases.
PCA changed entries for2D/3D are CLIP0/1,DINO1/2,OpenAlex0/0,Fineweb0/1;
maximum difference2.98e-8. Cause beyond numerical reproduction is not isolated.
Old controls are untouched. Source-v1 is superseded before admission; failed
qualification-v1 remains. Qualification-v2 completes at20:48:50 in30.46s.
The full source-v2 first1M case passes at20:57:33 in517.23s; its remaining
width-weighted1.5-slowdown estimate is4,655.08s with8h downstream reserve.

Code-v60 now queues the source-dependent actual-input preflight,1M×200 maps,
evaluation against262K×200/800, and all18-contrast/cohort/cost exports. Training
has not started. Preflight must replay the retained262K graph exactly and
recheck1M role exclusions, NN self-exclusion, initialization and vendor hashes.
Evaluation preserves the exact old262K baseline coordinates/scores and query
placement when expanding references. It waits for factorial evaluation and
wide evaluation. Shared preparation is counted once across dimensions;
unknown isolated times remain null. First-fit and first-evaluation timing gates
reserve4h and1h respectively; combined incremental cap14GiB.

The factorial first case passed at20:44:29:2,545.13s, projected remaining
18,134.08s versus19,037.25s stage allowance. Its remaining15 cases continue.
No partial quality of the other running studies has been used for redesign.
No fresh validation outcomes opened; the original deadline is unchanged.

Frozen bindings:
- million intent: `6efc69dd2ee7cb3f3a237fc8f3788b493e10c2e7b4e0b5b0e5caa739027010aa`
- qualification amendment: `62cdfcb968fcdc0eff758be5e4103a14539185c59853ed76aea5248e131b3eac`
- code-v59: `863a25fe5835cb9f5aa61d75e10f296266a2c987e414c6c0ccf03ac58334060e`
- code-v60: `013879b4217c4dba3a4e1fb52c5d25bcc075ba0e0f3c0c0c8db13451fd114b48`
- million report intent: `067d1eebb3c8c46626025f4b6ad3febfafc0fd68431c347f3b8e2f3ca617d381`


### 21:10 UTC — complete scaled results and immutable implementation successors

The complete262K hierarchy study finishes at21:01:09 with eight cases across
MONET CLIP/DINO, OpenAlex and Jina Fineweb. Parent200/local33 versus flat263
has B15 gains of2.09–3.66 pp, all eight conditional intervals positive.
At B250 all eight intervals cross zero; at B2000 every mean is negative,
with DINO3D alone excluding zero (−0.9212 pp, interval−1.5169 to−0.3516).
All B16000 intervals cross zero. This supports neither equivalence nor
broad noninferiority. Parent100/local100 loses B250/B2000 in all eight
cases against both whole-map controls. Shifting allocation toward the parent
recovers1.25–5.89 pp at B250 and1.51–4.80 pp at B2000, with all eight
intervals positive at both budgets. Tight fidelity falls by0–2.13 pp in the
shift, with four intervals negative and four crossing zero.

Among162 eligible descriptive group entries for the mature-parent policy,
161 have positive B15 means. OpenAlex2D Health Professions has42 queries
and a−0.9524 pp mean change. At B2000,129 group entries have negative means;
OpenAlex2D Business, Management and Accounting has63 queries and−5.0794 pp.
These are descriptive conditional groups, not subgroup tests. Across-budget
nonmonotone-query fractions fall in all eight cases, from1.61–6.35% to
1.32–4.00%; the zoom policy still does not define one nested ranking.

The registered duration follow-up adds parent100/local33 and parent200/local100
to the existing two cells. Within a parent, source graphs, windows, routes,
local initialization and seed are fixed. Changing local duration also changes
pruning and the learning-rate schedule; the effect is not pure update count.
Parent-recipe effects continue to bundle geometry, partitions and routing.
The five fine-view contrasts atB15/B250 and two new-policy comparisons against
flat263 at four budgets give18 original-family contrasts per case. Report all
cohorts and forty recipe-cost rows. The cells have unequal total row-epochs:
149.5N,250N,249.5N,350N for the ordered parent100/200 × local33/100 table.

Code-v62 preflight checks256 actual graph/initialization pairs and reproduces
the first old local window for both parent recipes in all eight cases. Future
fits recheck fresh-family exclusions. Two one-thread fit workers and two
two-thread evaluation workers operate under the campaign admission queue;
first-case gates retain1.5 slowdown and2h/1h downstream reserves. Additional
artifacts are capped at2GiB. No newsource search or parent training is needed.

The1M pipeline's code-v60 tasks were superseded before any admission after
an import check found PyArrow absent from the frozen optimizer environment.
The source/preparation environment has PyArrow; fitting only needs NumPy role
arrays. Code-v61 uses a NumPy-only exclusion verifier, preserving all required
checks and scientific inputs. The actual-environment implementation check
completes at21:03:57: all imports, all four1M role checks, scalar membership
fixtures and eighteen-contrast arithmetic pass. The four unadmitted v1 tasks
remain recorded; v2 downstream tasks are queued. Source-v2 is unaffected.
No install or change to the frozen optimizer was needed.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-policy-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-duration-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-duration-preflight-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/million-support-implementation-check-v1/`.
The original deadline and fresh-query opening contract are unchanged.

Scaled report inspection verifies160 contrasts,48 cost rows, originalcohorts,
63 bound receipts and both complete figures. Artifact size2,163,778 bytes.
Inspection SHA `ff0fe79d52368ba8328f371c5d3e19012180d199d32617a238f45051f4ef3925`.
Code-v61 manifest `7975ade36983cb3f630df9fc963165d71638a83aaccdd53c519b8a20431458ee`.
Environment correction `f5d5c77bed2eadd011d047bae7e42ec85a1b74f91541d9802006d0acdb8b1d97`.
Implementation-check summary `f5c371dfde0d064c58a6a01a87746919fd111d4e9dd94b3d5996e4d40f32c762`.
Hierarchy-duration intent `7016d9f3bc67ba92647ba4fee2e19f8e1617fdcbb26890814ad42d095f9628df`.
Code-v62 manifest `2f3a6ae77c4cec876251c13375bd0c3a3148c8983eed2850d99462efbf31038f`.
Report intent `b9133783f72eee866aa80647a5b9763c5294b7732e5e9497e0cd769591207725`.


### 21:42 UTC — 1M-reference results and 1M-support training

The initial wider-reference evaluation completes at21:24:18, with eight cases
across MONET CLIP/DINO, OpenAlex and Jina Fineweb in2D/3D. Maps, original
reference coordinates and query coordinates remain frozen. Source top15 is
recomputed over1,048,576 references; only25.02–25.46% of that truth mass lies
in the original262K prefix. Absolute scores on the two populations therefore
measure different neighbor tasks.

AtB15, small_fine15 minus small_whole250 is+1.1361 to+2.0605 pp, with all eight
original conditional intervals positive. The larger flat263-long control is
harder: fine_coarse losesB15 with five negative intervals and three crossing
zero (MONET CLIP2D/3D and OpenAlex2D). Mean differences span−3.3171 to+0.3288 pp.
AtB250 and all wider registered budgets, fine_coarse versus flat263-long has
all eight intervals crossing zero; this does not establish equivalence.

The three-level policy uses the small parent atB250 and loses8.8835–12.9850 pp
against flat263-long, all eight intervals negative. All162 eligible descriptive
cohort entries lose there, by4.1414–18.3838 pp. The small_fine15 policy also
losesB2000 andB16000 against its same-size flat control in all eight cases.
Its fine B15 gain is not uniform across cohorts:153 eligible entries are
positive, seven negative and two zero, with the worst−0.7071 pp. These are
descriptive groups, not subgroup noninferiority tests.

Larger support's B15 andB250 advantage over small_whole250 persists in every
case:1.5755–4.7168 pp and8.8835–11.8945 pp respectively. Training cost differs.
The pending factorial and1M-support studies address duration separately.
The small hierarchy's source-route coverage rises in all eight cases when
references expand, despite its remaining deficit against the larger flat map;
coverage alone is not a fidelity explanation.

The audit checks160 fixed contrasts,8,160 cohort rows,56 policy-cost rows,
616 numeric cost fields and160 bound files. The existing report independently
reconstructs scalar means, bootstrap witnesses and all original interval
endpoints/cohorts. Original report artifacts total2,493,046 bytes. All four
figures were inspected at original resolution: the two one-column B64000
figures clip scope notes, and one overlaps its legend. Scientific data passes;
visual closure is pending. Code-v65 queues display-only successors for wide,
scaled-wide and1M-support reports, with width-aware wrapping and canvas bounds.
Original reports and inference are preserved.

Full1M-support preparation completes at21:30:04 in2,469.53 monitored seconds.
All four cases replay role digests and original262K vectors exactly. Each
has79 graph and83 placement CPU-FP64 witnesses with minimum tie-credit recall1.
The all-input preflight completes at21:30:56, rechecking exclusions and the old
actual262K graph. Code-v61 fitting then starts. No new1M map quality is opened.
The hierarchy-duration preflight completes at21:13:45 with256 graph/initial
checks and16 exact retained-fit replays. Its first new fit passes its timing
gate at21:22:16:485.16s, projected remaining3,274.81s with2h downstream reserve.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/wide-policy-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scale-and-context-readiness-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/narrow-policy-figure-repair-intent-v1.json`.
Wide data audit SHA `5f39f8a301eb8725c4fea3ca72a626e3d885bd6d7229e110a5f77a7f36680c18`.
Readiness audit SHA `b21420a1d05caa27da86cf29ec710f022c5e11bf24b7358b77908db0cc8d761f`.
The readiness audit verifies342 bindings and completed input/role qualification
receipts; it does not rerun large searches or inspect partial map outcomes.

### 21:43 UTC — bounded query-family reference context registered

The authoritative original panel builder excludes all query-family identities
from references. That is useful for unseen-family generalization but omits
related chunks or duplicate-family companions a corpus map may contain.
The new experiment freezes three existing recipes:65Kwhole250,262Kflat263-long,
and65Kfine-atB15/parent100-at-larger-budgets. No new map training occurs.

For each development query family, metadata scans select up to16 nonself
companions with fixed splitmix64 source-row priority. Paired models share
identities; previous protected MONET identities remain excluded. Fresh-family
and exact-vector exclusions apply jointly across compatible reserved panels.
Companions matching current query vectors are intentionally retained and
counted. Random additions match the final companion count, exclude all old
query-pool/training families and current reference IDs, and reject current
query clones. Fixed candidate draws and clone buffers fail rather than adapt
if insufficient. No abstracts or new full embedding stores are copied.

Roles complete at21:24:45 in95.91 monitored seconds, peakRSS3.37GB. Added rows
per population are8,933 for full Jina Fineweb,7,591 for Jina Pile,19,346 for
MiniLM Wikipedia, and3,860 for each paired Jina/Qwen Fineweb panel. MONETCLIP,
MONETDINO and OpenAlex yield zero companions under current family definitions
and serve as exact unchanged-input controls. This is not proof that those
corpora lack semantic duplicates. Current-query vector clones retained in the
family arm are86 for full Fineweb and1 for pairedQwen; all other panels have0.
Random arms have0 current-query clones, and all arms have0 reserved-family or
reserved-vector overlap. Retained role artifacts occupy220,217,414 bytes.

The source stage recomputes complete FP64 source15 cutoff ties on each augmented
reference population and prepares fixed-map insertion inputs. Existing query
and reference coordinates remain unchanged. Evaluation keeps the global
source denominator15 and separates total, within-family and outside-family
recovery, including lost truth outside a selected fine view. Three fixed maps,
two populations and four budgets produce36 original-family contrasts per case:
16 recipe comparisons, eight family-versus-random interactions, and12 population
comparisons. Use20K paired bootstraps with seed202610182810; retain all original
cohorts, plus descriptive retained-family-count and source-family-mass strata.

Code-v64 implements actual optimizer-environment import/schema checks,
independent component/tie fixtures, actual serial/batch/public placement
witnesses, full-distance score witnesses, zero-addition identity replays,
all contrasts/cohorts and48 frozen-recipe cost rows. These numerical checks are
queued, not yet passed. The source/evaluation/report stages depend on them.
At registration, all26 CPU threads are reserved by existing healthy workers.
The source uses2CPU/24GiB with both GPU leases; evaluation uses2×2CPU/12GiB.
First-case gates retain1.5 slowdown and3h/1h downstream reserves. Combined new
artifacts are capped at4GiB within the campaign's80GiB ceiling and150GiB volume
floors. Original deadlines remain unchanged.

The intervention is bounded context, not an unbiased full corpus or natural
family completion. Reference populations change the neighbor task. Equal
counts control added population size, not every semantic difference. Paired
representations do not count as independent corpora. Fresh validation remains
reserved and unopened; the candidate/control/reference/metric/margin/inference
contract must still be frozen before its outcomes are accessed.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/family-context-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/family-context-roles-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v64/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v65/`.
Family-context intent SHA `82c1f281e35953536885784c88ae9837351f0a10890e2c1e1f0d2bf897bf033f`.
Code-v64 SHA `c2fb789677ae730c15642f71643b8d031bc491bc8bdf09b319058770b36636e0`.
Context report intent SHA `561a28407ba26b03d8746bfdd17b8450b2d8702680e33e7d8a45266afedb81cb`.
Code-v65 SHA `e5922bb6510b08a8aa2d667f36b3bc7cd745f48c84fb4a39cf9ee310466d4eff`.
No new papers were introduced in this interval; existing literature notes
retain the earlier findings and their scope.

### 22:13 UTC — completed evidence matrix and a fixed support mixture

The matrix binds 112 completed case receipts and exports all 1,920 original
contrasts, 16 training-space descriptor rows and both matched-model comparisons.
Independent inspection matches every mean, interval endpoint and original
family size. The first attempt stopped because the original zoom inference
has 16 contrasts, not four; the successor keeps those original intervals.
All three matrix figures and all four repaired wide-reference figures pass
visual inspection. Original reports and the failed attempt remain intact.

At 65K support, Pile and the paired Jina/Qwen FineWeb panels meet the registered
descriptive family-sensitivity rule. DINO alone retains a broad-budget advantage
for smaller/longer training in both dimensions across all three matched-work
controls. Every representation shows the fine-view tight/broad tradeoff and
the full farthest-first maximum/typical-coverage tradeoff. These labels describe
the exposed experiments; they do not predict an unseen dataset or isolate an
architecture effect. The pending factorial, family-context and placement
experiments test possible mechanisms.

Code-v68 adds one preregistered support interpolation: 16,384 rows from the
qualified farthest-first sequence plus 49,152 original-priority uniform rows
excluding those selected IDs, sorted for fitting. Recompute the coverage prefix
and require exact retained identity. Measure observed selection time including
qualification, common-unselected and query coverage, graph search, fit and
placement costs. Fit the unchanged 100+150 schedule on 65,536 rows and compare
with both existing controls on the same 262K references and 2,048 development
queries. All eight representations, both dimensions, eight contrasts per case,
20K paired bootstrap draws and all original cohorts are fixed before outcomes.
The half-point retention screen is exploratory and investigator-chosen.

The complete source/preflight/map/evaluation/report chain is registered.
Environment imports, independent selector/contrast fixtures and report schemas
pass; actual CLIP full-FPS 2D/3D fit replay is running. Source uses 2CPU/12GiB,
fits 2×2CPU/8GiB, evaluation 2×2CPU/10GiB, with first-case timing gates and a
4GiB incremental artifact cap. The original 26CPU/96GiB, GPU, 80GiB campaign
output and 150GiB volume-floor limits and deadlines are unchanged.

Separately, the complete hierarchy-duration audit binds 256 new local fits.
Family-context readiness binds 170 qualified nonempty placement searches
(minimum witness recall 1.0), 102 empty inputs, ten augmented truth populations
and six exact unchanged-truth controls. These are implementation/input results,
not new map-quality findings. The evaluations remain queued; no partial-study
quality was used. Fresh validation remains closed and needs its final contract.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v2/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-matrix-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/wide-figure-visual-closure-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/duration-family-completion-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-support-pipeline-registration-v1.json`.
Mixture intent SHA `aa478ccce426e88649ea581b5cfabb8ebd6fd42ad77ebd0d9c032f1497879d19`;
code-v68 SHA `551860762707e7d1b4cf4bc536a3d204645495ac33a96bdea499871162f875d1`.

### 22:15 UTC — mixture replay passes and source search starts

The actual CLIP farthest-first 2D/3D replay reproduces all initial, parent100
and whole250 coordinates bit for bit. The preflight completes at22:14:12 in
232.10 monitored seconds, peakRSS0.83GiB. Summary SHA
`92073deea26cdd2d9944f7a2a38302d30b0c37f6d7cf06d1780ddc33edc290fa`.
The queue admits the source stage; workerPID2347952/startticks415802188 is
verified live at22:15. No mixture quality result is available.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-support-preflight-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-support-source-v1/`.

### 22:31 UTC — fixed mature hierarchy transfer and completed mixture source

The useful 262K parent200/local33 result currently covers three corpus
families: MONET, OpenAlex and full FineWeb. Code-v69 now carries that exact
recipe to Jina Pile, MiniLM Wikipedia, paired Jina FineWeb and paired Qwen
FineWeb in 2D/3D. The new panels use their existing development queries, so
this is a prospective recipe transfer test, not fresh-query confirmation.
Paired text models do not count as independent corpus replications.

Reuse each existing 200-epoch global parent. Form the same16 balanced16,384-row
cores with8,192-row halos, construct the same qualified local NN30 graphs,
fit33 local epochs with the original seed schedule and optimizer, and retain
the same source-neighbor-majority routing and frozen100-update insertion.
The policy uses exclusive fine views atB15 and its parent atB250/2000/16000.
Compare with the existing262K flat263 map,65K fine15 policy and65K whole250
map. Twelve contrasts per case,20K paired query-family bootstraps with seed
202610183000, all original cohorts and32 recipe-cost rows are fixed before
new outcomes. The comparison with small supports has unequal training work;
249.5×262K versus250×65K is reported explicitly.

The combined16-case flat263 comparison will preserve the original20-contrast
interval family for the eight core cases and the new12-contrast family for
the eight transfer cases. It will not recompute tighter old intervals or pool
representations as independent datasets. Parent preparation, source, fitting,
evaluation and reporting are all implemented and registered. The extension
has a4GiB artifact cap and keeps the original CPU/RAM/GPU/disk/deadline limits.
Source uses2CPU/12GiB; fits and evaluation use two2CPU workers, with8/10GiB
reserved. First-case gates reserve4h/2h/1h downstream time respectively.

At22:27:25, the parent/preflight stage completes in45.49 monitored seconds.
All32 old CLIP partitions, the first raw/aligned local fit in both dimensions,
32 retained-control score aliases and actual interpreter imports pass. All
128 new windows are bound to reused parents and fresh-family exclusions.
The source replay reproduces the entire old first-window graph and63 sampled
placement neighbor/cosine rows exactly. New source search starts; its first
Pile2D case takes61.56s, with a615.63s conservative remaining estimate and4h
reserve. This is input and implementation evidence, not new map quality.

The mixed-support source stage separately completes all eight representations
at22:26:35 in739.56 monitored seconds, peakRSS7.39GiB. Independent inspection
checks96 saved arrays, all eight exact coverage-prefix/priority selections,
48 shared-population coverage summaries and4,096 exhaustive coverage-witness
rows. Minimum graph and placement witness recalls are1.0; maximum coverage
squared-distance error is4.86e-15. New map fitting/evaluation remains pending;
no quota is changed from partial outcomes.

Fresh validation can reuse the already projected reference coordinates; it
needs new-query source searches, insertion, scoring and fixed cohorts after
its final opening contract. That contract and executable validation workflow
still require implementation. The reserved roles and earlier sealed sets
remain closed. Prioritize completing and auditing the active studies, then
freeze the final recipe rather than adding more untargeted fitting sweeps.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mature-transfer-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mature-transfer-pipeline-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mature-transfer-readiness-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-source-inspection-v1.json`.
Mature-transfer intent SHA `43a8e78329aad5abccbc75361dfd3db4cab83783e0e7ac494590b3c3d422b351`;
code-v69 SHA `7643328ed4fc117c614316643e9429c6c8bf8b2c7eb78a19f18b8e5042364b03`.
No new paper was introduced in this interval; the hubness note now points to
the completed descriptor matrix and distinguishes transfer tests from causal
interpretation.

## 22:58 UTC — placement frame, reference density and family context

All16 placement-mechanism cases are complete. Restricting the negative pool
with matched positive coordinates, initialization, initial RNG states and
schedules loses B15/B250/B2000/B16000 in15 of16 cases under the original
46-contrast conditional intervals; DINO3D is the unresolved exception.
Placing in raw local coordinates before alignment instead of placing in the
aligned frame gains B15 in all16 cases, +0.9245 to+8.8509 percentage points.
The later reference-order contrast crosses zero in all96 global/fine tests;
this is not an equivalence finding. Raw-frame placement still loses B2000
against whole250 in all16 cases. All736 contrasts,26,404 cohort rows,4,508
macro/worst rows,112 costs and256 matched-initialization windows pass audit.
All five placement figures have been viewed. Frame effects include scale,
rotation/translation, coordinate-dependent RNG and numerical effects.

The follow-up factorial holds the same raw local fits, windows, source
neighbors, reference order, kernel,100 insertion updates and60 negative
samples. It crosses applying the fitted scale before insertion with applying
the rigid rotation/translation before insertion, then delivers all four cells
in the same final frame. Raw/full endpoints reuse the completed experiment;
only scale-only and rigid-only insertion are new. Thirty contrasts per case
cover five factorial effects at four global and two exclusive-view budgets,
with20K bootstraps, all original cohorts and64 costs. It uses4CPU/8GiB,
a1.5GiB artifact cap, a first-case timing gate and2h downstream reserve. Bulk
work waits for the bounded wider-reference recovery. Both-dimensional old
endpoint replay and four new-arm numerical canaries pass at22:50:11. This
isolates frame recipes, not pure scale causality with RNG held fixed.

The1M-reference context study completes all8 cases and640 original contrasts.
Targeted context versus exclusive views loses atB15 in all8 cases, gains at
B1000 in all8 (+1.9010 to+3.7077 points), and gains atB2000 in all8 (+2.8906
to+4.4987). AtB250, two intervals are negative and six cross zero. The earlier
262K population had gains atB250 in every case. The registered comparisons
at fourfold candidate budgets mostly cross zero; they support testing
reference-relative zoom thresholds, not declaring exact scale invariance.
Keeping the old source15 truth while adding reference candidates preserves
the same signs atB15 andB1000 in all8 cases, so changing truth alone does not
explain the crossover. AtB1000,5.86–17.77% of queries still lose with context.
Targeted context versus whole250 remains mixed atB2000 (three negative, five
unresolved). A second view is not a universal improvement over a stronger
single map. The80-contrast family and all32,640 cohort rows remain intact.

The family-context experiment completes16 cases,576 contrasts,20,664 cohort
rows,1,152 additive component rows and48 costs. In all30 nonzero text
case/map combinations, adding family companions instead of matched random
references increases B15 total recall while decreasing outside-family recall
contributions. The same15-neighbor denominator is retained; this is a changed
source-neighborhood population, not evidence that semantic quality improves.
The small fine policy's relative B15 benefit changes significantly only for
Pile2D and Wikipedia3D; its broader losses persist. MONET/OpenAlex are exact
zero-addition controls under their available family identifiers. They are not
evidence that those corpora have no related items. Data arithmetic and cost
checks pass; two family and eight context figures still need visual review.

The original wider-reference hierarchy stage stops at22:31 after its completed
CLIP2D case takes3955.11s and the two-worker estimate fails its timing gate.
Code-v70 recovers the remaining seven cases with four2CPU workers, hardlinks
the completed first case, and leaves the original05:24:49 UTC deadline in
both monitor and worker. Eleven transitive numerical modules are unchanged.
The admitted recovery's conservative estimate is16,314.84s within23,940.04s
remaining stage time, with2h campaign reserve. No partial quality was used
for the recovery. The separate context-cost report stops on a schema mismatch:
its source counts primary plus secondary occurrences, while the ledger expects
secondary copies only. Code-v71 verifies secondary routing and subtracts the
primary count; all24 corrected cost rows pass. Original artifacts remain.

Mature-transfer source and all128 local fits complete; evaluation is running
with its first-case gate passed. All16 mixed-support fits also complete, with
quality evaluation waiting for resources. The first1M-support fit completes
in4059.30s and admits the remaining fits under its original deadline, reserving
four hours for downstream work. These are completion/timing observations;
no partial new map quality is interpreted.

Code-v73 prepares a hash-bound catalog of56 available recipes and eight
pending fine cases across all16 representation/dimension combinations. It
verifies compatible fresh-family/clone exclusions and existing reference,
raw-support, route and old-canary coordinates. It does not select candidates
or open reserved vectors. Implement the fresh query source, cohorts, placement,
inference and report stages next, then freeze the final nomination contract
from complete studies. The catalog currently covers the common262K population;
optional million/mixed-support or retained OpenAlex confirmation needs explicit
extensions. The stronger retained OpenAlex control remains part of the final
comparison and its historical costs remain unequal.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/placement-policy-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/context-transfer-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-wide-recovery-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/placement-frame-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-catalog-v1/catalog.json`.

### 23:26 UTC — fixed hierarchy transfers; validation workflow passes replay

The mature parent200/local33 hierarchy completes all eight additional cases
at23:16:58 UTC: Pile/Jina, Wikipedia/MiniLM and paired Fineweb/Jina/Qwen,
each in2D and3D. These use the same262K support size, sixteen windows with
16,384 core and8,192 halo rows,33 local epochs, source-neighbor majority
routing and raw-frame insertion as the earlier core experiment. Fine views
serve B15; the200-epoch parent serves broader budgets. No parameters were
selected from these additional outcomes.

Against the comparable flat263 map, B15 gains1.8066–3.5017 percentage points
with positive original12-family intervals in all eight new cases. Together
with the earlier core results, all16 cases gain1.8066–3.6556 points. B250
and B16000 intervals cross zero in all16 cases. B2000 means are negative in
all16; the negative intervals are DINO3D in the earlier core study and paired
Jina2D in the transfer study (−1.1426 pp, interval−2.0193 to−0.2767).
Original20-family core and12-family transfer intervals remain intact; these
are eight representations of five corpus families, not eight independent
datasets or fresh validation.

All156 eligible B15 cohort entries in the additional cases have positive
means, ranging+0.1667 to+7.0000 points. This does not imply each query wins:
20.75–27.44% lose B15 recall against flat263. Changing levels loses recall
at some increasing budget for2.00–4.00% of queries. Source-route coverage
is71.13–78.02%. The new recipe uses65,404,928 row-epochs versus68,943,872
for flat263, with two coordinate levels and two placement passes. Comparisons
with65K recipes have unequal support and work. The independent audit verifies
all96 contrasts,1,992 cohort rows,600 macro/worst rows,32 cost rows and64
original-family core/transfer comparison rows through1,548 bindings. The
complete figure is reviewed. Remaining family/context figure reviews also
close; their original data and intervals are unchanged.

Code-v74 implements the fresh-query workflow, including a strict opening
contract gate, FP64 source truth with complete cutoff ties, source-only
cohorts, raw local placement, global-denominator fine scores, per-query level
transitions and fixed-family inference. It reuses completed reference
coordinates. Before any reserved query is opened, sixteen fixed old development
queries per representation exercise the actual source and UMAP runtimes.
The source replay passes all eight representations in66.19s. The initial
placement stage fails before any score: the legacy compiled distance kernel
requires a writable array, while the catalog returns read-only memory maps.
Code-v75 explicitly copies fixed coordinates to writable contiguous FP32
arrays. It reuses the fully qualified source stage with identical catalog,
recipes and query positions; the failed release and task remain unchanged.
The successor replays all56 original catalog recipes exactly in55.60s.

The catalog refresh adds the eight newly complete fine recipes without
changing any prior descriptor. A separate replay tests those eight plus their
eight parent policies. All64 unique recipes therefore pass through72 recipe
replays including parent overlap. The code-v76 audit verifies3,867 bindings,
189 NN witness qualifications (minimum recall1), exact source truth, cohorts,
routes, coordinates and scores. The future report's cohort logic also matches
all full2048-query transfer cohort exports. No reserved vectors, source
neighbors, truth or quality are opened.

The implemented workflow currently covers the common262K reference population.
Final nomination must await relevant complete scale/duration studies and must
not be restricted to this first catalog for convenience. The retained stronger
OpenAlex control needs a separate common-reference confirmation extension,
including its normalized→FP16→FP32 native-model input cast. Any nominated
million-support, mixture or alternative-duration recipe also needs explicit
catalog and replay qualification. Freeze candidate/control contrasts,
reference identities, metrics, cohorts, margins, inference and costs before
the first fresh source outcome. The campaign remains active to its original
October19 13:58:40 UTC deadline.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mature-transfer-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mature-transfer-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/context-mature-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-replay-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-catalog-v2/catalog.json`.

### October19 00:03 UTC — local duration audit and retained-control validation extension

The crossed core hierarchy-duration study completed at23:26:59; its report
finished at23:27:10. A separate code-v77 audit checks1,305 bindings, all144
contrasts,7,344 cohort entries,864 macro/worst entries and40 actual-node cost
rows. Scalar means, original18-family intervals, alternative interaction
algebra, fine-policy identities and costs pass. All three figures are reviewed.

With parent200 fixed, local100 minus local33 raises B15 by0.2018–2.6204 pp:
five intervals are positive and three cross zero. Fine B250 rises0.5924–3.1901
pp, with seven positive intervals. All parent-by-local interaction intervals
cross zero; that does not prove no interaction. Parent200/local100 versus
flat263 is positive in all eight B15 comparisons (+3.1576–5.2018 pp). B250 and
B16000 intervals all cross zero; at B2000, DINO3D is negative and seven cross.
The latter three columns are exactly parent200 scores. The policy uses
91,750,400 row-epochs versus65,404,928 for local33 and68,943,872 for flat263;
its larger improvement is not an equal-work result. Parent comparisons also
change partitions/routes/initialization. Individual losses and nonmonotone
level transitions are retained in the audit diagnostics.

The prospective longer-local transfer uses the four additional representations,
with no new seed, sampling, parent, graph, partition or routing change. Its
preflight replays both CLIP first-window100 fits, all128 additional graph/init
inputs and eight first-window33 fits. Compatible reserved-family/digest
exclusions pass. All128 local100 fits finish at00:00:05; eight evaluations are
running. Six contrasts per case cover fine100−33 at15/250 and the fine15/parent
policy against flat263 at15/250/2000/16000. Their inference remains separate
from the original core18-family intervals. The shared fit/evaluation helpers
accept explicit allocation aliases; old defaults and frozen releases remain.

Code-v78 binds the retained OpenAlex engines and217,782 common references.
Code-v79 implements query-only native inference, exact common-population source
truth, qualified4M global/128-window local search, conditional t-SNE, local2D
mixture, common scoring, all-cohort inference and reporting. The normalized
FP32→FP16→FP32 native cast and fixed16384-row batch shape are preserved. The
native canary completes at00:00:46 with exact old-query and original16384-row
replays and exact recomputed common source truth. Later stages are still being
qualified; the implementation is not yet a completed confirmation.

Approximate-index rebuilding and numerical placement replay are separate tests.
The rebuilt index uses the retained source gates and512 fixed old calibration
queries, plus exhaustive CPU local witnesses. Its NN/cosine agreement with the
recorded search is exported. Old placement replay uses the recorded neighbors
and must reproduce native, conditional, local mixture and scores exactly;
fresh production always uses the qualified rebuilt search. This rule is frozen
before the canary. The main fresh opening gate now also requires the retained
control's completed qualification and a common-reference contrast/cost contract.
No reserved query vectors or fresh source outcomes have been opened.

The support-duration fits also finish at23:47:09 and their evaluation is live.
Mixture,1M-support,scaled-wide and longer-local work retain original monitors
and deadlines. At00:01, disk free space is267.65/313.91GiB. The campaign remains
active to October19 13:58:40UTC; original fits stop by11:58:40UTC.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-duration-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-duration-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-duration-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/long-local-transfer-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-incumbent-catalog-v1/catalog.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-incumbent-canary-registration-v1.json`.

### October 19 00:27 UTC — mixed sampling and retained-search sensitivity audited

The 25% farthest-first / 75% uniform mixture finishes all 16 cases. A separate
audit verifies 128 contrasts, 4,592 cohort rows, 784 macro/worst rows and 48
costs. Against pure farthest-first, all 16 B250 intervals improve, by
6.42–13.70 percentage points. Against uniform, no interval is positive at any
budget. B250 has seven negative intervals and nine crossing zero, with means
from −1.60 to +0.41 pp. OpenAlex 2D also has a negative B15 interval; Wikipedia
2D has negative B2000 and B16000 intervals. All eight spaces improve maximum
nearest-support distance on the common unselected reservoir population while
worsening its mean and the mean query distance. Uniform remains the default.
This tests one mixture quota. Fit work is matched at 65,536 × 250 row-epochs;
selection and search costs are additional. The complete eight-panel figure
has been inspected, including both controls and all budgets.

The evidence matrix joins 4,272 original comparisons, retaining each original
conditional family, reference population and cohort link. All 1,920 earlier
values, 16 geometry profiles and two matched-model comparisons are preserved.
The builder checks all 2,352 added means and intervals against case receipts;
the follow-up inspection verifies 96 assessed display cells and 32 explicitly
unassessed cells. A display-only repair wraps column labels without changing
data. Both axes and the scope footer are readable. An initial inspection using
strict zero found a roundoff endpoint; the corrected inspection uses the
original 2e-13 raw-recall sign tolerance. No result or sign was changed.

The strong retained OpenAlex replay finishes all stages. Recorded-input native,
source truth, conditional t-SNE, local mixture and common-reference scores are
exact on 16 fixed old queries. The rebuilt source gate passes on 512 old
calibration queries: NN30 mean 0.996549, p10 1.0, minimum 0.833333. All routed
local witnesses have exact neighbor recall. Rebuilt versus recorded neighbor
IDs match for all 16 global and local queries; cosine values differ by up to
3.57628e-7 globally and 3.33067e-16 locally. A separately frozen diagnostic
propagates the actual rebuilt inputs through both retained engines. Final
coordinate differences reach 9.53674e-7; local-only coordinates are exact.
All 128 recall cells remain exact. The independent audit checks 6,789 bindings,
recomputes the weighted calibration gate and verifies every sensitivity score
with exhaustive distance witnesses. This is implementation qualification, not
fresh-query evidence or a promise of exact approximate search for all queries.
The final opening contract must bind this diagnostic and audit.

Code-v80 through v83 add the evidence export, display repair, sensitivity
measurement and independent audits. The qualified retained implementation
remains unchanged. A catalog extension for the 16 local100 recipes is queued
behind the completed transfer audit; it preserves all 64 prior descriptors.
Longer-local transfer is at seven of eight evaluations and 1M support at five
of eight fits. Other original workers and deadlines remain intact. Reserved
query vectors are still closed; there is no final nomination/opening contract.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-support-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mixture-support-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/evidence-refresh-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/retained-replay-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/retained-search-sensitivity-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v83/manifest.json`.

### October 19 00:42 UTC — longer-local transfer completes; stronger parent launches

The longer-local transfer finishes at 00:27:57 and its independent audit at
00:28:13. All 48 contrasts, 996 cohort rows, 300 macro/worst rows, 24 costs and
64 combined original-family comparisons pass. Local100 minus local33 gains
0.21–2.82 pp at B15 and 0.39–2.14 pp at fine B250, with six of eight positive
conditional intervals at each budget. Additional 2D B15 gains are 1.25–2.82 pp;
3D gains are 0.21–0.77 pp. This dimensional pattern is descriptive. Across all
eight spaces, the local100 policy beats flat263 at B15 in all 16 cases, by
2.88–5.62 pp. The eight core18 and eight transfer6 families remain separate.

The broad policy scores are exactly the prior parent200 scores. All16 B2000
means remain negative. Three original-family intervals exclude zero (DINO3D
and paired Jina2D/3D), while the other 13 cross zero. Paired Jina3D previously
crossed zero in the 12-contrast mature-transfer family: its changed sign here
comes from the six-contrast adjustment, not a changed broad map. Local100
uses 91,750,400 row-epochs, versus 68,943,872 for flat263. All156 eligible
additional-space B15 cohort means are positive against flat263, but 13 are
negative against local33. Individual B15 losses against flat263 range from
17.63% to25.59%; policy transitions lose recall for2.15–5.18%. The complete
figure, including the legend and scope footer, has been inspected.

Catalog v3 adds the16 exact local100 recipes without changing the prior64.
The new32-recipe canary includes their16 coarse-parent dependencies. The audit
now covers80 unique descriptors,104 replay cases including parent overlap,
320 source queries,370 NN witness qualifications (minimum1.0),and5,613 bindings.
Source truth,cohorts,routes,coordinates andscores are bit-exact. This is still
implementation qualification,not nomination or fresh confirmation. Matrix v4
adds the128 mixture and48 longer-local comparisons,retaining all4,272 earlier
rows unchanged. Its4,448 rows and112 assessed display cells are inspected;
16 extra-space wide-context cells remain explicitly unassessed.

The completed duration evidence motivates a fixed stronger-parent experiment.
Use the existing flat263 map as the actual parent,then build the same16 local
windows and train local100. Its broad-view scores equal flat263 by construction.
A new uninterrupted flat413 fit from the same original PCA initialization and
graph matches its108,265,472 total training row-epochs. The11-contrast family
contains fine263−fine200 at15/250,policy−flat263 at15,policy−flat413 at all four
budgets,andflat413−flat263 at all four budgets. Broad identity is checked without
adding redundant inference. The parent change also changes partitions,routes
andinitialization; it does not isolate optimization duration. The policy is
multiview,not a single nested map. All prior cohorts,individual losses,source
coverage,training-only aligned transition distances andrecall transitions are
included. Row-epoch equality does not equate graph edges,search orprojection.

Code-v86 registers six guarded stages. All10 numerical kernel files are
unchanged fromv85; source/report andfit/evaluation imports pass in their actual
environments. The old CLIP2D/3D partition replay reproduces all32 windows and
owners exactly. All16 new training-only partitions complete at00:40:24. Source
qualification andthe first matched flat fit are live. The source andfit timing
gates preserve six campaign hours; evaluation preserves three. Incremental
artifacts are capped at6GiB,within the80GiB campaign cap and150GiB disk floors.
Original campaign/fit cutoffs remain13:58:40/11:58:40 UTC. Fresh queries remain
closed pending complete scale,frame andstronger-parent evidence andnomination.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/long-local-transfer-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/long-local-transfer-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-duration-replay-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/evidence-refresh-inspection-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v4.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-hierarchy-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-hierarchy-registration-v1.json`.

### October 19 01:07 UTC — wider-reference hierarchy completes; scale validation prepared

The wider-reference recovery completes at 01:02:43, before its original stop.
Its independent audit verifies all 200 original contrasts, 10,200 cohort rows,
1,200 macro/worst rows, 48 cost rows and 1,100 bindings. The original 25-contrast
families remain unchanged. All four figures are inspected. Holding the 262K
support fits and original query coordinates fixed, parent200/local33 gains
B15 over flat263 in all eight core cases on 1,048,576 references, by 1.38–2.89
percentage points. OpenAlex gains 1.38 pp in 2D and 2.38 pp in 3D. The 32
broader comparisons against flat263 all cross zero; they do not establish
retention or equivalence. At B16000 all eight means are still negative.

Nine of 162 eligible B15 cohort means are negative against flat263; 246 smaller
cohort entries remain unassessable. Individual B15 losses range from 19.24% to
28.76%. Moving between policy levels loses recall for 1.81–3.08% of queries.
Mean source-neighbor coverage inside the routed view is 76.70–88.12%. The
parent100/local100 allocation gains B15 but loses B2000 and B16000 against
flat263 in every case. Switching to parent200/local33 improves B2000 by
1.32–4.56 pp, with positive original-family intervals in all eight cases.
Allocation changes partitions, routing and initialization along with training.
The two policies use 65,536,000 and 65,404,928 row-epochs; flat263 uses
68,943,872. Search, projection and payload costs remain additional.

The 1M population has its own recomputed source truth. Absolute and relative
budgets differ from the smaller panel, so the result is not an isolated density
effect or fresh confirmation. Matrix v5 appends these 200 comparisons to the
unchanged prior 4,448 rows. Two additional columns show the 1M mature-policy
responses. All 128 assessed cells match their original means, intervals and
families; 32 cells remain unassessed. The full figure is inspected.

The stronger-parent source study completes at 00:57:29. Flat413's first fit
takes 846 seconds and passes its conservative gate with a six-hour downstream
reserve. The first parent263/local100 case takes 181 seconds and also passes.
Both training stages are running. The frame experiment starts after the
wider-reference evaluation. Support/duration evaluation reaches 13 of 16 cases;
1M-support fitting remains at five of eight. No partial quality from these
studies is used for decisions. Their original deadlines remain unchanged.

Code-v87 adds a RAM-only 1M-support source backend. The bounded gather reproduces
source casts and normalization on mixed FP16/FP32, C/Fortran fixtures at three
batch sizes. Actual reconstruction verifies every normalized digest, shard ID,
final-support norm distribution, exact original 262K prefix and all compatible
reserved-family exclusions. It writes no normalized vector copy. CLIP and DINO
old-query source replays pass; the four-space qualification continues. The first
case takes 238 seconds and passes the timing gate. This is implementation
qualification, not new map quality.

Code-v88 adds guarded support-size handling with the correct original 1M query
offset, preserves the placement/scoring kernels, and prepares catalog builders
for factorial, stronger-parent and million-support recipes. Builders require
whole completed studies and independent audits. An 80-recipe old-query replay
is queued to check compatibility after the workflow extension. A 1M-support
descriptor uses the common 262K reference population; fresh validation on 1M
references still needs its own qualified companion if that claim is nominated.
The six retained OpenAlex implementation files are unchanged. The eventual
opening contract must bind their qualified rebuilt-search sensitivity audit.

Code-v89 queues independent audits for the factorial, million-support and
stronger-parent studies; v90 adds the completed wider-reference audit. Code-v91
updates the evidence export and figure only. No new scientific contrast family,
candidate nomination or fresh-query outcome is introduced. Full corpus projection
remains outside this campaign's measured reference scale. The campaign still
ends at 13:58:40 UTC / 9:58:40 a.m. EDT, with its original resource limits.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-wide-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-wide-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scaled-wide-visual-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/evidence-refresh-inspection-v3.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/validation-scale-source-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-scale-compatibility-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/scale-controls-audit-registration-v1.json`.

### October 19 01:13 UTC — scale source qualification and compatibility replay pass

The RAM-only source qualification completes at 01:09:44 across all four core
spaces. It reconstructs 4,194,304 support rows in total and reproduces all 64
old-query NN30 lists and FP64 distances exactly. Every exhaustive witness has
recall 1. The independent inspection checks 191 bindings and every saved
neighbor/distance array. Sampled peak RSS is 21.84 GiB within the 32 GiB
reservation; no normalized support copies are written to disk.

The consolidated compatibility replay completes its audit at 01:13:12. All
80 existing recipe descriptors, source truth, cohorts, routes, coordinates and
scores remain exact after the workflow extension. It covers 128 source queries,
346 neighbor qualifications and 5,265 bindings. Counts differ from the prior
aggregate audit because this is one consolidated replay rather than several
overlapping extensions. The descriptor inventory is unchanged. Larger-support,
factorial and stronger-parent descriptors still need their own qualified replay
after whole-study completion; these checks do not nominate a recipe or open
fresh queries. The frame experiment also passes its first-case timing gate
(588 seconds), preserving the original deadline and two-hour downstream reserve.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/validation-scale-source-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-compatibility-replay-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v6.json`.

### October 19 01:39 UTC — factorial evidence, wider-reference extension and validation preparation

The crossed65K/262K×200/800 study completes at01:26 and passes its independent
audit:320 original contrasts,11,480 cohort rows,1,960 macro/worst rows and64
recovered fit costs. Larger support improves B15/B250 in all16 cases at both
durations. At200epochs the B15 gains are2.19–7.16pp; at800 they are2.01–6.79pp.
Increasing duration has no interval excluding zero at B15 for either support
size. At262K support all16 B2000 duration gains are positive (+1.16–3.68pp).
At65K,14 are positive and two cross zero. Interactions are mostly unresolved:
one positive interval each at B250/B2000 and none at B15/B16000. Crossing zero
does not establish equivalence. These results distinguish support coverage from
optimization time without treating paired representations as independent corpora.
Both figures were inspected against the audited CSV.

A separate retention inspection finds no negative B15 mean among318 eligible
cohort rows for larger support at200epochs, but19.04–26.51% of individual queries
lose. At800epochs one eligible cohort mean is negative. The larger-support
duration effect at B2000 has15 negative eligible cohort means even though all16
overall intervals are positive. Each contrast has256 cohort rows below40queries;
these remain unassessable. No subgroup confidence claim is added.

Matrix-v6 appends the320 contrasts, preserving every previous4,648 row and160
display cells exactly. It has192 assessed and32 unassessed cells, with unchanged
16 geometry rows and two matched-model comparisons. Four new columns show
support and duration effects separately at B15/B2000. DINO has large tight
support gains but weak broad support gains at200epochs, while longer training
raises broad scores. This describes these interventions; it does not establish
an embedding-only cause or predict a new corpus.

The new1M-reference experiment uses parent200/local100, parent263/local100,
flat263 and flat413 across four core representations and2D/3D. It preserves
the original prefix and query coordinates, projects only786,432 added references,
and freezes20 contrasts before new outcomes. It includes original cohorts,
individual losses, route coverage, recall transitions and full inherited costs.
Local200 projection starts separately while stronger-parent/flat evaluation
finishes. Source/evaluation guards reserve later validation time and limit the
extension to4GiB. Original campaign and stage deadlines are unchanged.

The initial source wrapper had a parameter shadowing bug: its allocation list
was replaced by an empty receipt dictionary. Eight case summaries were written
with no window arrays. This was caught by an independent artifact/cardinality
inspection before downstream quality, recorded as invalid and retained unchanged.
The corrected source-v2 requires a nonempty unique allocation list, the expected
allocation receipt,16 windows and786,432 assigned extra references per case.
Evaluation-v1 was cancelled before admission; evaluation-v2 uses the replacement.
The original local200 projection does not depend on this source and is unchanged.
All earlier frozen source implementations and results are unaffected.

Catalog-v4 adds48 factorial recipes, preserving the old80 descriptors. An
expanded128-recipe replay qualifies the additive opening gate and new recipes.
The1M-reference companion is now implemented: it binds exact main-recipe
digests, reuses query placements and cohorts, joins reference vectors only in
RAM, recomputes exhaustive FP64 source15 truth and scores five budgets. Its
first32 completed-map descriptors are queued for old-query replay. Future
long-local, stronger-parent and million-support descriptors require whole-study
completion, audits and their own exact replay before fresh nomination. The
main opening gate requires this qualified companion for a1M-support nomination.
The six retained OpenAlex numerical modules and RAM-only1M-support backend
remain byte-identical to their qualified releases. Fresh queries remain closed.

Code-v92 registered the projection study; v93 fixes source completeness and
adds the companion; v94 adds its independent audit, all extension reports and
the support-duration evidence refresh. No new paper was discovered in this
continuation, so no literature entry was added.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/factorial-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/evidence-refresh-inspection-v4.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-wide-extension-source-recovery-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-wide-extension-reports-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-wide-canary-registration-v1.json`.

### October 19 01:51 UTC — complete qualification of the expanded validation path

All128 main recipe descriptors pass old-query replay and independent audit:
128 source queries,346 NN witness qualifications with minimum recall1, and5,680
bindings. The old80 descriptors are unchanged. The additive wide-reference gate
rejects1M-support nomination without a qualified companion and rejects a wrong
reference count or budget set. The reserved-vector guard still denies access
without the full opening contract.

The initial32 wide recipe descriptors also pass independent audit:64 source
queries and5,145 bindings. Exhaustive source15 truth, main query coordinates,
routes, scores and transitions replay exactly at1M references. The source
stage takes80.4seconds, peaks at30,793,670,656bytes RSS (28.68GiB) and13.45GB GPU
memory, and writes no reference-vector copies. A metadata-only audit checks all
2,048 reserved query families/digests against compatible reference prefixes and
extras:14 checks, zero overlaps. Qualification is conditional on the original
16 replay queries per representation; it is not fresh quality.

The corrected development source completes all128 windows and6,291,456 extra-row
assignments in656seconds. Its independent inspection checks552 bindings and8,064
CPU-FP64 neighbor witnesses; minimum recall is1. The invalid empty source-v1
remains preserved and unusable. Local200 projection's first case takes836seconds
and passes its conservative gate with a six-hour downstream reserve. All eight
1M-support fits complete at01:46; their whole evaluation is running. The stronger
parent's16 local-map cases are complete; flat413 and frame comparisons continue.

The next validation inventory must include the completed stronger-parent and
million-support alternatives after their audits, plus their1M-reference results.
No nomination or reserved-query opening has occurred. The campaign remains active
through its original13:58:40UTC /9:58:40a.m.EDT deadline.

**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v7.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-wide-reference-exclusion-audit-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-wide-opening-gate-negative-checks-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/factorial-retention-inspection-v1.json`.

### October 19 02:14 UTC — all retained-control candidates qualified; stronger-parent static blends registered

The added common-population qualification covers all16 current OpenAlex recipe
descriptors on217,782 references and the original16 replay queries. Common truth
is recomputed over that reference population, never sliced from262K truth.
Independent full-distance scalar scores agree with the production kernel on
1,024 candidate cells. Six historical static scores replay; the other candidates
are qualified by their exact coordinate descriptors and oracle. Both retained
controls also replay. The independent audit verifies8,711 bindings and accepts
the qualified opening gate while rejecting four missing/mismatched cases.
The six retained numerical modules are unchanged. No reserved vectors or quality
were opened. Every future exact OpenAlex descriptor needs the same supplement.

A new static-map question is frozen before opening stronger-parent quality:
can the stronger parent improve fixed coordinate blends that failed with the
weaker parent? Reuse parent263/local100 fits and qualified raw-frame placements,
then apply training-only similarity alignment and local fractions0.25/0.5/0.75/1.
Score the exact stored FP32 coordinates against parent263 and matched-row-epoch
flat413:32 fixed contrasts per representation/dimension, all8 spaces, all cohorts,
individual losses, displacement, monotonicity and complete costs. Alpha0 replays
parent coordinates/scores. No fitting, source search or placement is added, but
both placement passes remain part of deployment costs. A1.25GiB cap and3-hour
reserve apply. Code-v96 queues evaluation/report/audit after the whole parent
study. The blend-composition fresh path is still to implement if a candidate is
useful; the contract explicitly forbids omitting it for implementation convenience.

At02:11, stronger-parent flat fits are15/16, frame evaluation11/16 and long-local
extra-reference projection5/8, with live inner progress. All1M-support fits are
complete and the first full reference evaluation is progressing. These partial
counts are execution status, not scientific outcomes. The subsequent02:16
check confirms local200 projection completed all8 cases at02:12 in2,692seconds,
and frame evaluation has reached13/16. The original end remains
October19 13:58:40UTC /9:58:40a.m.EDT. No new paper was discovered in this turn.

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v8.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-retained-candidate-audit-v1/summary.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-static-blend-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-static-blend-registration-v1.json`.

### October 19 02:41 UTC — frame mechanism resolves; route ceilings and composite validation audited

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/placement-frame-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/route-loss-decomposition-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v9.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-wide-blend-intent-v1.json`.

The whole frame factorial finishes at02:32; its independent audit verifies480
contrasts,17,220 cohort rows,2,940 macro/worst rows,64 actual-fit costs and80
alignment descriptors across16 cases. Scaling before insertion loses B15 in all
16 cases both with/without rigid transformation and for global/fine retrieval.
Global losses are1.46–8.95pp without rigid and0.99–9.10pp with it. All rigid and
interaction B15 intervals cross zero. Pile3D has isolated rigid-only B250 gains
of0.348pp global and0.358pp fine. Cross-zero is not equivalence. This supports
raw-frame insertion followed by display alignment, with no claim of pure scale
causality: coordinate-dependent RNG/initialization and FP32 rounding remain in
the intervention. Four figures are reviewed. Median fitted scales span0.294–0.320
in2D and0.378–0.478 in3D; these are descriptive, dependent observations.

The first standalone audit failed converting a blank delivery-time CSV field
to float. The original full-frame timing is null, not zero. Code-v100 preserves
that null, checks numeric times normally, and audit-v2 completes; the failed
v1 and recovery receipt remain. No experiment or score was rerun or changed.

The route-loss diagnostic retains every fine-policy descriptor from the fixed
main/wide catalogs:40 map cases,80 case rows and3,112 cohort rows. It independently
recomputes coverage from each population's weighted source15 truth and verifies
1-recall=(1-coverage)+(coverage-recall). At B15, within-view misses dominate all
40 cases. At1M references the within-view missed mass is68.54–78.28%, versus
11.88–23.30% outside the view. OpenAlex2D is5.47% recovered,71.23% missed inside,
23.30% outside. B250 varies across262K cases; all8 wide cases remain dominated
by within-view misses. This separates a route ceiling from ranking loss, but
not layout versus insertion versus crowding. No new inference is made. Both
figures are inspected, and185 zero-coverage entries are case/query pairs, not
unique queries. These cases share maps, families and matched representations.

Static-composite placement is implemented as a static-map subtype with exact
parent/local dependencies and training-alignment receipts. The training-only
preflight covers256 windows/6,291,456 rows; query-sized arithmetic replays
exactly. Existing128 paths also replay exactly, with5,682 audited bindings and
346 NN checks (minimum1). Six negative guards pass, including a newly tightened
wide gate: every nominated1M-support key must appear in the qualified wide
comparison, not merely some wide block. Retained numerical engines stay unchanged.
Actual64 blend descriptors still require whole-study completion and old-query
composition/score replay. No reserved query vectors or quality are opened.

To verify scale before nomination, a new fixed1M-reference blend intent keeps
all four fractions and four core spaces in both dimensions. It has40 direct
contrasts plus16 reference-expansion interactions against flat413, with the
same2048 queries, fixed fits/placements and population-specific source truth.
All old prefix/query coordinates must replay. No fitting, NN search or placement
is added; composition/scoring get a1GiB cap. Its implementation and registration
are next, after the dependencies' whole audits. The main and wide families stay
separate; expansion is not pure density causality.

The stronger-parent flat fits are complete. Both its evaluation and the1M-support
evaluation pass first-case timing gates. Original end remains13:58:40UTC /
9:58:40a.m.EDT. The evidence matrix still has4,968 original contrasts; the new480
frame contrasts must be appended in its next refresh, not silently treated as
already included. No new paper was discovered in this continuation.

### October 19 03:00 UTC — fixed wide blends implemented and frame evidence consolidated

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-wide-blend-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-wide-blend-preflight-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v7-inspection.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v101/manifest.json`.

Code-v101 registers the1M-reference static-blend evaluation, report and independent
audit. The intent was fixed before main-blend quality. All four fractions run in
all eight core representation/dimension cases, with40 direct contrasts and16
population-specific reference-expansion interactions. The preflight verifies952
values with scalar arithmetic and a differently grouped independent auditor.
Every old reference-prefix and query coordinate must match the main blend bit
for bit; stored FP32 composition, normalized movement and static monotonicity
are checked. The report retains both placement passes and all reused support,
fit, search and projection costs while charging only one final coordinate map.
The independent audit compares inherited timing fields to the separately audited
wide hierarchy costs. No new embedding copies, fitting, search or placement are
introduced. Evaluation reserves2CPU/8GiB, has a1GiB artifact cap and a two-hour
maximum bounded by10:58:40UTC, with a first-case gate preserving three hours
before the campaign deadline. Its two audited prerequisites remain pending.

Fresh wide-catalog construction now recognizes the exact static-composition
descriptor, requires the whole wide-blend audit, and checks all old prefix/query
coordinates before accepting it. This adds no opening permission or nomination.
The six retained-control numerical modules and qualified main evaluation math
are unchanged. Actual new-candidate replay remains required before fresh use.

Matrix-v7 is complete. An independent check verifies all4,968 prior contrasts
and224 prior display cells unchanged,480 unique frame contrasts appended, and
geometry/paired-descriptor files byte-identical. All4,634 input bindings verify.
The17-column/16-row figure is visually reviewed:240 assessed cells,32 unassessed.
The three new B15 columns show16 negative scale intervals and16 cross-zero
intervals each for rigid-only and interaction effects. The80-row/3,112-cohort
route-loss diagnostic is bound separately and adds no inferential comparisons.

At02:57, stronger-parent evaluation has6/16 complete cases and million-support
has2/8; neither partial quality set is interpreted. Both durable workers and the
admission queue are live, with8CPU/24GiB reserved. Fresh queries remain closed;
no new literature was discovered. The original13:58:40UTC deadline is unchanged.

### October 19 03:15 UTC — full scale inventory queued for implementation qualification

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-scale-validation-plan-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-scale-validation-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-scale-validation-pipeline-audit-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v102/manifest.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v103/manifest.json`.

Code-v102 adds only a preparation wrapper around the already qualified engines.
The immutable plan fixes all recipes and dependencies before the scale studies
finish. At execution, the wrapper binds actual completed artifact hashes into
new immutable root-level intents. Catalog-v5 adds32 stronger-parent recipes,
v6 adds64 static blends, andv7 adds8 million-support recipes. The original128
descriptors must remain unchanged. There are232 main recipes in total,104 with
completed1M-reference counterparts once the pending studies pass, and30 OpenAlex
recipes for common217,782-reference retained-control qualification.

All232 main paths receive the same16 exposed query families, including source
truth, metadata/geometry cohorts, routing, placement/composition and stored-score
replay. The104 wide versions reuse those query coordinates and recompute source
truth for the exact new intent. All30 OpenAlex descriptors receive the unchanged
production scoring and independent all-query scalar oracle. Source preparation
reserves2CPU/32GiB with the existing GPU lease and memory controls; evaluation
uses2CPU/8GiB. No normalized embedding copy is retained. The17 registered tasks
are in the durable queue, waiting for whole science audits. All task hashes,
release bindings and88 reachable dependency nodes pass the registration check.
The inventory fixture rejects missing, duplicate, changed-old and wrong-corpus
descriptors. It is a schema check, not actual pending-recipe qualification.

Code-v103 adds a final independent pipeline audit after the main, wide and
retained audits. It checks the17 task/launch/terminal bindings, actual worker
exits,232/104/30 exact coverage, original descriptor preservation, source modes,
embedding-copy receipts, sampled resource limits and the0.5GiB physical artifact
budget at completion. Its byte counter counts hardlinks once, including when
the supplied paths overlap; the fixture passes. This group budget is checked
at completion; each stage retains the live original80GiB campaign ceiling and
disk/RAM/GPU guards. Short resource peaks between monitor samples remain unmeasured.

No numerical catalog/search/placement/scoring engine changed, and the six
retained-control engines remain byte-identical. Neither the preparation nor
audit authorizes nomination or opens reserved queries. The entire qualification
pipeline has an11:28:40UTC absolute cutoff, leaving2.5 hours before the original
campaign deadline. Final selection still requires whole quality, cohort, cost
and transition review, then a joint main/wide/retained opening contract.

At03:13, stronger-parent evaluation has9/16 complete cases and million-support
has3/8. Both exact process identities and their monitors are live. Actual sampled
RSS is about3.8GiB in total against24GiB reserved; all original resource floors
hold. Partial quality remains uninterpreted. No paper was added in this step.

### October 19 03:33 UTC — coordinate-unit and literature applicability audit

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/placement-units-operator-audit-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/placement-units-operator-registration-v1.json`,
`gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-19-frame-scale-optimizer-audit.json`.

The completed post-result diagnostic separates implementation effects from the
embedding-space taxonomy. The insertion runtime holds kernel, step size,
repulsion stabilizer and coordinate clipping fixed under map scaling. Its RNG
initialization also depends on coordinates; axiswise clipping has an explicit
rotation counterexample. Compensating the four unit-dependent parameters
recovers512 synthetic operators across256 training alignment scales, maximum
error2.85e−14. These524,800 synthetic pair updates are not observed corpus
trajectories. The actual default compiled kernel matches a separate scalar
one-epoch replay to2.99e−8 in2D/3D, including exact RNG states. Independent
artifact review verifies697 bindings and all2,048 transformed parameter values.
The diagnostic takes17.1 worker seconds, with0.50GiB sampled peak RSS.

The literature review corrects applicability in notes0199,0204 and0220. A fixed
reference has a different isolated unclipped contraction bound from updating
both endpoints. The source/runtime distinction is recorded alongside an apparent
main-text/appendix repulsion-formula discrepancy; this does not invalidate the
paper as a whole. Iterative out-of-sample insertion is now relevant to this
campaign, while the earlier neural-inference limitation still applies. No
peripheral-accumulation result or universal parametric advantage is inferred.

Code-v104 adds only this diagnostic; all189 previous modules remain unchanged.
No fit, placement, score, candidate or fresh-query access is added. The5,448-row
quality matrix is unchanged. At03:30, stronger-parent evaluation has13/16 cases
and million-support has4/8; partial quality remains uninterpreted. The original
qualification and campaign deadlines are unchanged. The latest disk scan records
74.55GiB physically after counting hardlinks once, with259.93GiB free on
`gsv:/data` and313.91GiB on`gsv:/data2`. The80GiB campaign ceiling remains monitored.

### October 19 04:05 UTC — stronger parent and static blends audited; evidence matrix extended

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-hierarchy-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-static-blend-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v8-inspection.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-decision-qualification-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v12.json`.

Parent263/local100 gains B15 over flat413 in all 16 cases by 2.80–4.95 percentage
points; OpenAlex gains 4.95/3.26 pp in 2D/3D. All 318 eligible B15 cohort mean
entries improve, but 16.99–28.91% of individual queries lose. The comparison
matches 108,265,472 training row-epochs; hierarchy still needs 17 fit nodes and
two placement passes, versus one each for flat413. Broad policy scores are
exactly parent263 by construction. All B250/B2000 means are lower than flat413,
with 3/5 negative intervals respectively. Raising the parent from200 to263
under local100 has crossing B15 intervals in all16 cases; parent, partition,
route and initialization change together. The full audit preserves176 contrasts,
6,314 cohort rows and64 costs; both figures are inspected.

Static fractions0.5/0.75/1 gain B15 over flat413 in all16 cases. Fractions0.25/
0.5/0.75 lose B250 in all16 against both flat controls; all64 B2000 means are
lower than flat413. At B16000, fraction0.25 improves over parent263 in all16;
fractions0.5/0.75 each have8 positive and8 crossing intervals against flat413.
The 50/50 blend illustrates this without selecting a winner: OpenAlex2D/3D gains
B15 by1.72/1.74pp and B16000 by0.98/1.04pp, but loses B250 by3.30/2.05pp. Its
eligible negative cohort means against flat413 number13/318 at B15 and314/318
at B250. All64 static curves are monotone in budget and alpha0 replays the
parent exactly. Full reused work and both placement passes remain charged.
The audit covers512 contrasts,18,368 cohort rows and96 costs; three figures are
inspected. The preregistered1M-reference replication continues unchanged.

Code-v106 changes only the evidence join/figure module fromv105. The matrix
now contains6,136 original contrasts: all5,448 previous rows and272 display
cells remain exact, with688 contrasts and304 display cells added. Both figures
are visually inspected, geometry/pair files are byte-identical, and6,205 input
bindings verify. There are544 assessed cells and32 unassessed. No new inference,
causal classifier, best-fraction selection or fresh query access is added.

Code-v105's pure decision algebra passes24 semantic fixtures and18 completed
exposed cases:42 candidate paths,368 original intervals,16,872 independently
recomputed cohort cells and9,848 checks. Its887 bindings verify. Thresholds are
fixtures, not campaign policy; unknown costs never become zero, and insufficient
cohorts remain gaps. The final consumer, independent fresh report audit and exact
rules/cost sources still need binding before fresh opening. No numerical engine
changed. Catalog-v5/v6 have prepared224 recipes preserving all128 originals;
actual new-recipe replay awaits the registered232/104/30 pipeline.

At04:05 the1M-support evaluation has5/8 complete cases. The extended1M-reference
hierarchy is active but has no whole case yet; two child placement receipts are
not complete cases. Partial quality remains uninterpreted. Physical artifacts
are about75GiB after counting hardlinks once, leaving about5GiB under the80GiB
cap; both data volumes exceed150GiB free. Original13:58:40UTC deadline unchanged.

### October 19 04:14 UTC — actual final report functions replay all exposed cases

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-report-qualification-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-report-qualification-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-report-qualification-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v107/manifest.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v13.json`.

The actual main and wide case-report functions run on18 completed, previously
exposed2,048-query sets: eight main, eight1M-reference, and two retained-common
OpenAlex cases. The retained wrapper uses the main function with217,782
references; its source/native/placement wrappers are not rerun here. All368
original-family intervals and all saved bootstrap draws replay bit-exactly.
Fixture margins remain0 at B15 and−0.005 at broader budgets; these are not final
campaign thresholds. No new map scoring, placement, source-vector read or
scientific comparison is performed.

The new independent arithmetic verifier checks all map/contrast means and
quantiles,16,872 cohort deltas,16,016 cohort map means, eligible macro/worst
values and284 transition summaries. It reconstructs90 selected bootstrap draws
with scalar accumulation across1,840 values, covering the start, batch boundary,
middle and end of each original RNG stream. Every interval is checked against
its full saved sample array with independent linear order-statistic interpolation;
only those90 draws receive independent scalar reconstruction. All13 deliberate
corruptions are rejected, including dropped contrasts, altered intervals/margins,
duplicate families, cohort/transition damage and unknown cost changed to zero.
The resulting reports exercise42 decision paths and9,848 checks with explicit
unknown fixture costs. This does not establish lifecycle cost or recipe acceptance.

All1,232 bindings verify independently. The worker uses11.04 seconds and has
0.138GiB sampled peak RSS; both worker and monitor have exited. Code-v107 adds
two modules and leaves all192 prior files unchanged, including every numerical
engine and the six retained-control modules. The final artifact/gate/cost
consumer, independent fresh geometric scoring audit and exact rules/cost inputs
remain required before fresh conclusions. Reserved queries remain closed.

### October 19 04:36 UTC — final assessment and source wrapper qualified

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-assessment-qualification-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-assessment-qualification-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-assessment-qualification-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v14.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v108/manifest.json`.

Code-v108 adds the final consumer, lifecycle resolver, checked source wrapper
and qualification driver; all194 earlier modules remain byte-identical. The
consumer requires a joint assessment referenced by the main opening contract,
covering every selected main/wide/retained candidate and control. Its rules must
match all frozen contrasts, margins and cohort axes. All six lifecycle components
need bound evidence or explicit measurement gaps. Final geometric witness indices
are fixed to32 uniformly spaced query positions before fresh outcomes.

The consumer recomputes full-distance weighted tie credit on those witnesses,
retaining global source15 denominators for routed views. It independently checks
all report statistics, then applies the frozen decision algebra and records every
failure, unknown cost and small-cohort gap. Placement cost follows the complete
recipe dependency graph once: a composite needs parent, local placement and
composition, with the shared parent deduplicated. A static composite needs only
its own final map scoring; a multiview policy also needs its parent score. Shared
preprocessing/graph/reference work remains in the frozen evidence and is not
assigned zero merely because it is reused. Observed call sums remain distinct
from isolated end-to-end runtime.

Qualification uses six actual OpenAlex old16-query cases:2D/3D at262,144,
1,048,576 and217,782 references. All26 recipe/population paths and1,792 scalar
geometric score cells agree exactly, and20 decision fixtures retain unknown
lifecycle cost. These generated16-query inference fixtures are implementation
checks only; no scientific ranking or acceptance result is drawn from them.
The prior18 whole-query report qualification remains separate. The cost parser
checks1,912 numeric/unknown CSV cells, preserving60 blanks as unknown. All64
prepared composite dependency graphs preserve the shared parent once and
propagate unknown branch cost. Eleven cost/dependency corruptions, eleven design
corruptions and a changed-coordinate input are rejected.

The metadata fixture covers224 main/32 wide paths and28 current OpenAlex candidate
paths plus2 retained controls. This is not the pending232/104/30 actual recipe
qualification; after the million-support extension there will be30 OpenAlex
candidate descriptors plus retained controls. Four mock-engine fixtures check
wrapper ordering and summary preservation only. The actual source engines are
unchanged and retain their earlier qualification. Every eventual fresh main,
wide, retained-native and retained-source entry must use the checked wrapper;
the final consumer verifies the check preceded the engine's opening receipt.

An independent inspection verifies3,846 bindings and all six qualification
outputs. The worker takes12.58 seconds, with0.214GiB sampled peak RSS; worker and
controller have exited. Exact selected recipes, final margins, complete cost
sources and the joint opening contract are still unfrozen. Notes-v14 records the
artifact ordering needed to avoid hash cycles among assessment, contract, main
intent and companions. Reserved query vectors remain closed; no literature note
changed because this step found no new paper.

### October 19 04:52 UTC — larger support helps locally; reference population changes the verdict

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/million-support-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/million-support-audit-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/million-figure-repair-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-competition-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v109/manifest.json`.

The complete 1M-support study passes its independent audit: eight cases, 144
original contrasts, 7,344 cohort rows, 864 macro/worst rows and 24 costs. All465
audit bindings were rehashed, terminal receipts checked, and the three repaired
figures inspected at full resolution. No new intervals or parameter selection
were added. Both 1M/200 and 262K/800 fits use 209,715,200 row-epochs.

On 1M references, larger support beats both 262K controls at B15 and B250 in all
eight cases. Against 262K/800, gains range from 1.59–5.93 pp at B15 and 2.94–6.21 pp
at B250. OpenAlex gains 2.84/4.29 pp at B15, 6.10/5.65 pp at B250, and 1.60/1.39 pp
at B2000 in 2D/3D. DINO has negative B2000 intervals in both dimensions; the other
four B2000 intervals cross zero. B16000 has three negative and five crossing
intervals, and B64000 has one negative and seven crossing. Unresolved intervals
do not establish broad retention.

On the 262K reference prefix, B15 still gains in all eight cases, but B2000 loses
against 262K/800 in all eight (1.16–7.23 pp). The population-specific truth changes
along with reference density, so this is not a pure crowding intervention.
The comparison argues for validating on a large reference panel. It does not
establish a universal support size or full-corpus fidelity.

Cohorts and individual queries retain losses. On 1M references, 1/162 eligible
B15 cohort means and 3/162 B250 means are negative against 262K/800; 119/162 are
negative at B16000. Individual losses affect 16.70–25.44% of B15 queries and
27.98–32.96% at B250. Small cohorts stay unassessable, and cohort means are
 descriptive rather than extra independent inference. Four representations
cover three corpus families, with the same exposed development query families.

Observed fit seconds rise by 1.68–2.28 times despite matching row-epochs; edge
schedule checks rise by 1.021–1.043 times. Support coordinate bytes quadruple,
while final coordinate bytes remain equal for a fixed reference count. Source
preparation is shared across dimensions and not isolated into invented times.
Unknown smaller-control preprocessing costs remain unknown. These are shared-host
measurements, not an isolated runtime benchmark.

Catalogv7 is now prepared with232 recipes, preserving all224 prior descriptors.
The fixed old16-query source replay has started; reserved query vectors remain
closed. The larger-reference hierarchy study remains live at five of eight cases.

Code-v109 adds a registered descriptive competition diagnostic and independent
audit; all198 earlier Python modules remain unchanged. It covers all96 map cases
(16 cases × six arms), all384 case/budget cells and512 component contrasts.
Ownership is the exact parent263 route for every arm, including flat413. Holding
coordinates and weighted truth fixed, the owner-only counterfactual separates
within-owner ranking from displacement by other-owner candidates and recovery
of outside-owner true neighbors. It retains denominator15 and caps retrieval at
available owner size. All metadata/geometry/boundary cohorts are exported.

The synthetic preflight checks4,480 component cells across16 fixtures. A near-tie
fixture initially exposed spatial-tree versus explicit-distance rounding; the new
diagnostic now falls back to full-distance arithmetic for ambiguous bands. The
preflight passes with maximum error3.33e-16. Existing scoring engines are unchanged,
and every real global score must match its existing value within2e-13. The first
case takes19.28 seconds; the timing gate reserves four hours downstream. The job
is limited to2CPU/8GiB and0.25GiB of additional artifacts, with32 fixed full-distance
witnesses per map in the separate audit. This is post-result descriptive work,
not a new significance claim or a deployable retrieval policy. No new literature
source was found in this step.


### October 19 05:15 UTC — blend losses decompose; wider hierarchy and exact recipe replays finish

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-competition-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/static-blend-competition-inspection-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-wide-extension-findings-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/hierarchy-wide-extension-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v17.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v10-inspection.json`.

The post-result competition diagnostic finishes all96 maps and512 contrasts.
It preserves786,432 original global score cells; a separate full-distance scalar
oracle checks86,016 component cells with maximum error1.11e-16. All2,453 audit
bindings and2,456 report bindings were independently rehashed. Four original
figures were inspected. The descriptive study occupies55.09MiB and adds no fit,
query placement, new confidence interval or candidate selection.

All512 contrasts lose recovery outside the fixed parent263 owner, and all reduce
the fraction of other-owner candidates. For the50/50 blend atB250, within-owner
ranking worsens in every case against both flat controls, while displacement by
other owners improves in every case. OpenAlex2D against flat413 decomposes
−3.30pp into−1.53pp own-ranking,+0.43pp displacement benefit and−2.20pp outside-owner
recovery. AtB16000, own-ranking and displacement benefits can outweigh the
outside loss. Preserve cross-route neighbors; these losses do not justify more
separation. Ownership is an exclusive fixed route, not overlapping fit-window
membership. The counterfactual retains denominator15 and is not a delivery policy.
Inspectionv2 corrects a v1 count label:384 mean rows versus786,432 query-score
cells; all numbers and scientific outcomes are unchanged.

The main232 exact-recipe qualification completes on the same16 exposed queries,
with9,828 audit bindings and517 source-neighbor witness qualifications (minimum
recall1). All30 OpenAlex candidates also qualify on217,782 common references:
1,920 scalar oracle score cells,12,703 independently rehashed audit bindings,
two retained controls and four rejected malformed opening gates. These are
implementation checks, not16-query rankings or fresh evidence. The104 wide
paths and final qualification pipeline audit remain pending.

The wider-reference hierarchy extension now finishes all eight cases and its
independent audit:160 original contrasts in20-contrast families,8,160 cohort
rows,960 macro/worst rows and40 costs;4,480 bindings independently rehashed.
On1M references, parent263/local100 improvesB15 over equal-row-epoch flat413 in
all eight cases (+2.16–2.86pp), including OpenAlex+2.86/+2.22pp in2D/3D. B250
intervals all cross zero; B2000 has three negative intervals, B16000 two, and
B64000 one. OpenAlex2D's B2000 loss is1.10pp. Broad policy scores equal the
parent263 exactly, so longer local training cannot remedy these broad deficits.

Local33→100 under parent200 improves fineB250 in all eight cases (+1.17–3.94pp).
FineB15 gains have positive intervals in all four2D cases; all four3D intervals
cross zero. Parent200→263 fineB15/B250 intervals all cross zero. Againstflat413,
3/162 eligibleB15 cohort means are negative and16.31–28.08% of queries lose.
Transitions lose recall for2.10–4.54% of queries. These are dependent descriptive
cohorts and four representations of three corpus families, not eight independent
replications. Reference expansion changes source truth as well as density.

The hierarchy and flat413 each use108,265,472 row-epochs, but17 versus1 fit nodes
and two versus one placements. Recorded fit-call ratios range0.776–1.267 on the
shared host and do not measure isolated end-to-end costs. Two-level reference
coordinates plus routes occupy17/25MiB in2D/3D, versus8/12MiB for a flat map;
embedding indexes, identities and metadata are additional. All four original
figures were inspected; two narrow titles clipped. Code-v112 changes two plotting
helpers only, preserving199 earlier modules. The display-only successor preserves
all160 contrasts/intervals, passes canvas bounds, and all four figures are reviewed.

Matrixv10 preserves all6,136 earlier contrasts and576 earlier display cells,
adding144 million-support comparisons under their original18-contrast families.
Three figures show616 assessed and104 unassessed cells. All6,334 report bindings
are checked. Matrixv9's label-overlap guard failed before a complete report;
v10 wraps labels only. The newly completed wide extension stays separate until
the next refresh. Geometry16 profiles and two matched-model comparisons remain
identical; neither diagnostic is counted as new inferential contrasts.

The literature library corrects the densMAP objective and removes the unsupported
new-point-transform claim. A source guard probe, not a fit, verifies that the
checked UMAP implementation returns stored coordinates for identical training
input but raises for new densMAP input. The online example aliases training/test
arrays. Notes0005 and0235 now distinguish density or cluster separation from
source-neighbor identity retention and corpus placement. Primary sources and
local code SHA are recorded in
`gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-19-density-and-local-graph-placement-review.json`.
No fresh query vectors, truth or quality have been opened. The fixed wide blend
replication is running; final nomination and joint acceptance/cost rules remain
required before the checked fresh-source wrappers execute.

### 05:48 UTC — fresh comparison opened after final design audit; population mechanism isolated

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-opening-contract-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-design-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/backbone-wide-blend-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/blend-population-decomposition-findings-v1.json`.

The final design is frozen before fresh source access: 80 main, 48 wider-reference
and 14 retained-control paths, totaling 536 contrasts. The main source opening
receipt is 05:40:31 UTC, after the 05:40:21 checked-design receipt and the complete
independent design audit. The audit reconstructs 1,870 cost cells across 142
records, preserves 278 unknown cells, and its 5,753 bindings are independently
rehashed. All 232/104/30 available main/wide/retained paths first passed exposed-
query qualification; the whole-pipeline audit and resource closure also pass.
The 14 final tasks run the unchanged code-v116 numerical engines. Fresh results
are not yet interpreted; the complete main/wide/retained reports and assessment
must finish first. No recipe, margin, cost or control can change after opening.

Candidates cover a fine-only-at-B15 hierarchy with parent263/local100, a fixed
50/50 static blend, and million-support200 against large-support800. Flat263
and flat413 distinguish shared-parent and matching-row-epoch controls. All
2,048 fresh query families per representation are shared across dimensions and
reference populations. The fixed rule requires +0.5 pp at B15 and no worse
than −0.5 pp at other budget lower intervals, with cohort, query-loss, transition
and resource ceilings. These are explicit decision conventions, not estimates
of universal utility or equal total cost. Separate case-family bootstrap
inference and unknown isolated costs remain explicit.

The completed wider static-blend study retains 448 contrasts, 22,848 cohort rows
and 48 costs. Against flat413, the 50/50 map gains B15 but loses B2000 in all
eight cases. Reference expansion improves relative B250 for all 32 fraction/case
combinations, while all 32 B2000 means worsen. OpenAlex's 50/50 wide B2000 losses
are −5.06/−2.49 pp in 2D/3D. All seven repaired figure panels are inspected;
original intervals and comparison families are unchanged.

The fixed-old-truth diagnostic separates adding candidates from changing the
target neighbors in an explicitly ordered decomposition. At B250 and B2000,
candidate expansion alone has the same sign as the total relative effect and
larger magnitude than the target-change component in all 128 combinations
across both flat controls. Every map loses absolute fixed-target recall when
more candidates compete; a relative gain can mean the flat control loses more.
The audit checks 12,288 independent full-distance cells with zero error and
141,440 exported scalar values. All four figures are inspected. The components
are path-dependent descriptions, not unique causal shares.

Matrix v11 contains 6,888 original contrasts and 1,440 display cells, with
976 assessed and 464 explicitly unassessed. All earlier 6,280 contrasts and
720 display cells are preserved; all six figures are reviewed. The updated
implementation record is
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/fresh-validation-implementation-notes-v18.json`.
Original 80 GiB campaign and 150 GiB free-per-volume guards remain active.
Finish remains October 19 13:58:40 UTC, or 9:58:40 a.m. EDT.

### 06:40 UTC — fresh gains replicate, no complete recipe passes; confidence gating trades fidelity

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-closure-audit-v3/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-execution-amendment-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/confidence-blend-findings-v1.json`.

The complete fresh audit covers 536 original contrasts, 26 cases, 76 candidate
cases and 142 lifecycle records, with 19,712 independent geometry cells and
13,564 reconstructed decision checks. All 11,610 audit bindings are independently
rehashed. No candidate meets every frozen requirement: 70 have a failed guard
and six are unresolved. All 380 resource-ceiling checks and all transition
guards pass. Fidelity and eligible-cohort losses, plus unresolved broad
intervals, prevent promotion under these chosen requirements.

Hierarchy B15 gains over flat413 replicate in all 16 main cases (+2.46–5.33 pp)
and all eight 1M-reference cases (+1.53–3.24 pp). OpenAlex main gains are
+4.43/+3.48 pp in 2D/3D. Against retained OpenAlex, hierarchy is −3.45/−0.34 pp
at B15, with the 3D interval crossing zero, and −6.34/−3.74 pp at B2000, both
negative. Million-support200 beats large-support800 at B15/B250 in all eight
wide cases; OpenAlex's earlier B2000 superiority does not freshly replicate:
+1.06/+0.84 pp means, both intervals crossing zero, while clearing the specified
−0.5 pp retention margin. Separate case-family intervals remain separate.

The retained local ANN source failed its original gate in region79 (four fresh
queries, 94,118 supports). A source-only exhaustive diagnosis passed. Before
retained placement or map outcomes, an explicit amendment replaced local ANN
with exact FP64 search in all 128 regions and retained the qualified global ANN.
All gates pass without changing queries, recipes, margins or costs. This is an
amended source protocol; 3D global source is unchanged. Original failures remain
preserved. Closure audit v2 failed on filename-keyed hash resolution; v3 resolves
them against original code-v116 without changing any numerical result.

Confidence gating completes all 624 development contrasts, 27,264 cohort rows
and 72 costs; 9,984 independent score and 19,968 component cells agree within
1.12e−16. The intent predates the fresh-result read, and no fresh query is used.
Both figures are inspected; 3,685 audit and 3,694 report bindings are checked.
B15 loses versus the fixed half blend in all 16 main cases (−3.22 to −0.83 pp).
Wide B2000 improves versus that blend in all eight but remains below flat413
in all eight (−2.77 to −0.88 pp). Main B250 remains below flat413 in all 16.
All 24 B15 means lose versus a training-only constant weight. Gating beats
within-route shuffling at B15/B250 in all 24, so point-weight association matters,
but this rule does not give a generally better static map. These are exploratory
results on exposed queries, not additional fresh confirmation.

Next: test 16→64 nested regions at constant local row-epochs, separate narrowing
candidate sets from refitting neighborhoods, and compare a three-level policy
with a flat563 control. Both dimensions of the four core representations remain
required. Original 80 GiB artifact and 150 GiB free-volume guards remain active;
finish stays October 19 13:58:40 UTC / 9:58:40 a.m. EDT.

### 07:08 UTC — fresh figure review closes; nested64 training is underway

**Machine:** GSV · **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-findings-v2.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-figure-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-resolution-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/continuation-0707-fresh-figures-complete-depth-running.json`.

All eight fresh figures are reviewed. Their inspection checks all 536 original
contrast rows and 608 decision cells, including all failures and unresolved
cases, against the audited outputs. The second figure release fixes labels and
adds the omitted cohort-axis display; no inference or decision changed. The
second findings receipt records visual closure; the original numerical receipt
and source-search amendment remain preserved.

The new 16→64 depth experiment freezes 256 development contrasts across MONET
CLIP/DINO, OpenAlex and Jina Fineweb in both dimensions. Nested routing retains
the original ancestor assignment. Routing-only controls keep old coordinates;
refits change local support, graph and optimization at fixed local row-epochs.
A three-level policy is compared with flat563 at equal total row-epochs. Full
costs retain 65/81 fits and two/three placement passes, so these policies do not
inherit the completed fresh nomination's 17-fit ceiling.

All 512 local source windows passed their source accuracy checks. Seven of eight
local fit cases have finished; matching flat controls are training. First local
and flat cases took 149.91 and 772.02 seconds. Whole-eight-case evaluation,
independent audit and four figures are registered under immutable code-v128;
no depth quality result is read yet. Conservative flat timing leaves more than
five hours before the original deadline. Campaign artifacts are about 79.0 GiB,
with 255.4/313.9 GiB free on the data volumes. The depth increment is capped at
2.6 GiB; no deletion or full-corpus vector copy is needed.

### 07:30 UTC — same depth recipes registered at one million references

**Machine:** GSV · **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/continuation-0730-depth-wide-registered.json`.

All eight main local fits are complete, and five of eight flat563 controls have
finished. Quality is still unread. The fixed wide extension adds 320 contrasts
across the same four representations, two dimensions and five budgets on
1,048,576 references. It preserves original fits, query coordinates and all
262,144 prefix coordinates; only extra-reference placement is added. The nested
route-only control and three-level versus equal-row-epoch flat563 comparison
remain unchanged. Candidate population and source truth change together.

The local source stage streams at most two windows through memory IPC into two
CPU placement workers in the original placement environment. It retains full
coordinate arrays, routes, input/output hashes, original source gates and eight
source/placement witnesses per window, without a persistent neighbor cache.
Actual-input qualification matches all 64 checked old outputs across eight cases
exactly and checks mixed old/new, serial/parallel and public-wrapper parity.
Closed-form score qualification covers 140 cells, fractional source ties, capped
budgets and empty views. The audit rejects corrupted source scores and recall.
An initial synthetic fixture had nine CSR offsets for seven queries; its setup
assertion stopped before production input access. The corrected eight-offset
fixture passes, with the failed attempt preserved. No scientific code or source
rule changed in that correction.

Five immutable tasks are registered under code-v129, manifest SHA
`8b73c0b02e508330e5885e5e2ce5bfae34a486eb54dd86f41051563488b3a909`.
The 0.4 GiB extension cap, 100 MiB closure reserve, first-case timing gates and
original campaign limits remain enforced. Main and wide quality each require
their complete independent eight-case audit before interpretation. No new fits,
fresh query access or production promotion are added. At 07:28, campaign
artifacts were 79.05 GiB, with 255.4/313.9 GiB free on the data volumes.

### 07:45 UTC — matched images identify different support and duration responses

**Machine:** GSV · **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-response-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-response-figure-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-response-registration-v1.json`.

The complete paired-response analysis covers eight existing interventions, four
budgets, both dimensions and two matched corpus families: CLIP/DINO on MONET,
Jina/Qwen on the paired Fineweb corpus. Training/reference/query identities and
unique query families match. All 128 contrasts, 256 original model-effect means
and 5,632 descriptive cohort rows pass the whole independent audit. It rebuilds
524,288 model-effect cells and 262,144 interaction cells, checks 20 bootstrap
draws, and independently rehashes 252 input bindings. All four figures are reviewed.

For support65K→262K at200epochs, DINO's B15 improvement exceeds CLIP's by
3.5742 pp in2D (interval[2.1517,5.0012]) and3.2129 pp in3D ([1.8050,4.6692]).
Both models gain. For262Ksupport200→800epochs, DINO gains2.1094 pp more atB2000
in2D ([0.5595,3.5824]) and2.0768 pp in3D ([0.9025,3.2597]). Its B250 duration
response is also larger in both dimensions. Hierarchy and half-blend broad
losses are larger forDINO at2D B250 and3D B16000; their B15 differences crosszero.
All64MONET interactions give8positive,5negative and51crossing intervals.

All64Jina/Qwen interaction intervals crosszero, which does not establish equal
responses. The positive3D B250 farthest-sampling differential onMONET is a smaller
loss: DINO−7.5846 versusCLIP−11.4453 pp. The figure displays both effects so that
this is not mistaken for a useful sampling rule. Partial-whitening,25%mixed
sampling and confidence-gating differentials remain unresolved in both pairs.

These are exploratory comparisons specified after individual-study results, on
exposed queries. Their32-contrast interval families stay separate bypair/dimension.
Different representations define different source-neighbor tasks; architecture,
training and preprocessing remain bundled. The result supports measuring support
size and duration separately for each representation, without turning spectrum
or intrinsic-dimension descriptors into an unsupported recipe classifier.

The analysis adds no fits, searches or placements and uses about30MiB of artifacts.
Immutable code-v130 has228source files, manifest SHA
`d842810396833a25a441d95066426392e81743d33c440748e46802db96481f7d`.
Seven of eight depth flat controls are complete; main and wide depth quality
remain unread pending their whole audits. Finish remains13:58:40UTC /9:58:40a.m.EDT.

### 08:10 UTC — nested overlap with an exact copy-count control is registered

**Machine:** GSV · **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-qualification-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-registration-v1.json`.

All eight main local and flat563 fits are complete; the main evaluation has
finished three cases. No main or wide depth quality has been interpreted.
The overlap follow-up was frozen before either depth result was read. It reuses
64 local fits, original primary/query positions and the original global source15
truth. A reference receives its highest-vote nonprimary sibling when that sibling
has at least one support-neighbor vote. Query routing remains exclusive. The
control permutes secondary destinations among eligible references within each
primary child, preserving copied IDs and all primary-to-secondary counts.
This is a scale/control refinement of the earlier16-region overlap test, whose
results were already known, not a novel or fresh-confirmation method.

The192 contrasts include targeted/shuffled/exclusive64, targeted versus16,
and two-/three-level policies against matching-row-epoch flat413/563. Their
24-comparison interval families are separate by representation/dimension.
All original cohorts and boundaries remain. Fixed-coordinate accounting separates
old-truth candidate competition from newly eligible truth recovered; every query
retains the global15 denominator. New coverage must lie between the exclusive64
and original16 ceilings. Query motion remains exactly the main depth motion.
Full65/81fit costs and added coordinate/ID/destination bytes are explicit; union
search/placement times shared between arms do not estimate isolated arm runtime.

The frozen code passes896 scalar cells with fractional source ties, map ties,
empty views and capped budgets,2,048 independent routing rows, corruption rejection,
and112 fixed-coordinate competition cells. The stream worker and all insertion,
source, scoring and inference kernels match the already qualified release exactly.
Each production window still requires mixed old/new serial/parallel/public-wrapper
parity plus eight retained source/placement witnesses for independent audit.
No persistent NN cache or new fit is added.

Four immutable tasks wait behind the existing depth audit and wide local placement.
Release `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v131/`
has234 source files, manifest SHA
`a8020b84e568785680d1b614e1a4926b3e13cf3b6b0ea34f93283ae882f2781c`.
Qualification SHA is `96916ed4442ba28292b692aae4ecb5f648ad9f7de9d9b7011c0a5ed45ee70029`;
registration SHA is `6e06d494ef01f6f6029920ae9b3478c575ffaa0bdb5b92ef915c9db1ce6e110d`.
At admission qualification, campaign artifacts used84,965,916,672 bytes; the
0.2 GiB allowance plus remaining0.4 GiB wide allowance and100MiB closure reserve
fit within80GiB. Original resource floors and13:58:40UTC deadline are unchanged.

### 08:16 UTC — corpus storage calculation and overlap input preflight

**Machine:** GSV · **Assets:**
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/corpus-coordinate-storage-budget-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-input-preflight-v1.json`.

Reference-only preflight replays the frozen overlap routing and independent count
checks across all eight cases without truth or map-score reads. Eligible copies
are23.36–23.74% for DINO,38.87–38.99% for CLIP,56.36–57.09% for OpenAlex, and
45.12–47.72% for Jina Fineweb. The permutation changes50.85–60.12% of eligible
destinations; unchanged assignments are retained rather than selecting them out.
Coordinates, union IDs, secondary routes and bootstrap arrays total an estimated
55.45MiB before receipts/caches, within the0.2GiB cap. This describes workload,
not fidelity. The main depth evaluation has now completed five of eight cases.

The inventory-bound storage calculation gives2.33074GiB per float32 2D/3D pair
for125,130,657OpenAlex rows,6.99222GiB for the three training-size pairs, and
0.93230GiB for shared uint64 work IDs once. A persistent30NN cache would cost
27.96888GiB with float32 distances or41.95332GiB with float64 scores. MONET
coordinates require1.93374GiB per pair. Payload excludes headers, filesystem
allocation, metadata and indexes; title storage and full-corpus runtime remain
unknown. The qualified23,999,693-row OpenAlex reservoir is not local availability
of all125M embeddings. No full export or artifact-ceiling change was launched.

### 08:20 UTC — literature distinguishes affinity overlap from membership overlap

**Machine:** GSV · **Assets:**
`gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-19-hierarchy-overlap-distinction.json`,
`gsv:/home/enjalot/code/latent-labs/research/markdowns/0278-hierarchical-sne.md`,
`gsv:/home/enjalot/code/latent-labs/research/markdowns/0279-humap.md`.

Rechecked primary HSNE§§3.3–3.5/4.2 and HUMAP§§2.2–2.3.1/Algorithm1 online,
and verified existing pinned local source hashes. The library now separates
affinity construction from the campaign's reference membership and insertion
tests. Updated both existing notes and the index with current fresh outcomes,
pending depth designs and explicit non-replication scope; no duplicate paper
entry, author-code run or new map outcome claim was added. Review SHA:
`04f0a829d205da738c3eba3fda2fe930400bc3ffbe63500dd8ad0187538a71c9`.

### 08:49 UTC — depth improves tight recall but loses coverage; retained comparison registered

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-resolution-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-resolution-figure-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-retained-registration-v1.json`.

The whole eight-case depth audit and four figures are complete:256 contrasts,
13,056 cohort rows,64 costs and72 transitions. Refitting64 regions versus16
improves B15 in seven adjusted intervals; OpenAlex2D crosses zero (+0.60 pp).
All eight B250 intervals are negative. Refit versus narrower candidates with
unchanged coordinates improves B15 in all eight, identifying the local fit
bundle as necessary for this gain. Source-neighbor coverage at64 is60.52/63.06%
for OpenAlex and79.31/82.10% for DINO. All4figures are legible and6,466 report
bindings are independently rehashed.

Two-level64 gains4.55–7.56 pp B15 against flat413 but shares the parent at
broader budgets. The added16-region intermediate level has seven negative
B250 intervals against flat563; its B250→B2000 switch loses recall for4.00–10.64%
of queries. Costs remain explicit:65fits/two placements at108,265,472row-epochs
for two-level64,81fits/three placements at147,587,072 for three levels. No
production promotion or fresh-confirmation claim follows these exposed queries.

The1M-reference extension has passed both first-case timing gates. The queued
count-matched overlap study keeps all primary/query positions fixed. A new
common-reference retained comparison was frozen before main-depth quality and
is now qualified in immutable code-v132:239files,336 scalar geometry cells,
subset-identity/remapping checks and corruption rejection. Three tasks await
the overlap audit. They add no fitting, source search or placement and compare
all64 specified cells on217,782 common references. Unknown historical retained
costs stay unknown. The campaign deadline remains13:58:40UTC /9:58:40a.m.EDT.

### 09:03 UTC — complete budget curves registered without another fit

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-zoom-curve-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-zoom-curve-qualification-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-zoom-curve-registration-v1.json`.

The diagnostic fixes12 budgets, six maps, two reference populations and all
eight core representation/dimension cases:1,152 descriptive means,1,536
within-population differences and576 response comparisons at equal population
fractions. All eligible cohorts and individual-query losses remain visible.
No new intervals, threshold selection, policy nomination or interpolation is
introduced. Main-depth quality was known at registration; wide, context and
retained-depth quality remained unread. Full main/wide audits precede admission,
then all16cases and a new independent whole audit precede this diagnostic's
interpretation. Five complete figures are registered.

Immutable code-v133 contains244 source files. All672 scalar fixture cells pass,
including complete ties, empty routes, budget saturation and rejection of an
intentionally corrupted score. The eight main input cases pass identity/shape
preflight. The new allowance is0.03 GiB, with remaining wide/context/retained
allowances and100MiB closure reserve counted inside the original80GiB ceiling.
The preflight leaves15.55MiB beyond those full allowances before the new release
copy; no new fits, source search or placement are required. Both wide placement
stages have completed three cases, and the original deadline is unchanged.

### 09:38 UTC — stronger-backbone design frozen; production remains conditional

**Machine:** GSV · **Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-intent-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-implementation-contract-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-qualification-registration-v1.json`.

The final proposed allocation test uses parent413 plus64 local100 fits, at
563N row-epochs against the existing flat563 control. It changes partition,
routing and local initialization jointly and counts65fits/two placements.
All192 main,240 wide and24 common-reference retained contrasts are fixed before
the pending wide/context/retained-depth/curve results are read. Existing queries
are exposed development families; no fresh role or old nomination changes.

Immutable code-v134 now contains250files. Source arrays stream through two
bounded workers; only compact maps, routes, full-array hashes, eight graph and
placement witnesses per window, and complete window0training neighbors for
fit replay persist. The qualification must reproduce actual6144row window0
fits, training alignment and12old placements in all eight cases through the
actual source-interpreter→UMAP-interpreter worker path, and independently check
cost fixtures and intentional corruptions. No qualification or new production
fit has run yet. A draft syntax error in a fixture list was corrected before
freezing; all250 ASTs pass and all244 prior source files remain unchanged.

Only the qualification task is registered, behind all four currently pending
reports. The new0.31GiB allowance plus100MiB closure reserve must fit the original
80GiB cap after prior unused allowances are released. Latest production admission
is10:45UTC; all new fits stop before11:58:40UTC. The original final deadline is
13:58:40UTC. No deletion, larger cap or score-dependent dataset narrowing is
permitted. The existing wide local placement is complete in all eight cases;
flat placement is7/8 and the overlap stage has begun.


### 10:00 UTC — preserve report failure and reduce the conditional backbone allocation

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-closeout-resource-amendment-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/closeout-resource-recovery-registration-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v136/`.

Wide/context/retained whole audits passed; results remain unread at this checkpoint. Dense curves passed their whole audit, but the report exceeded its 0.03 GiB artifact cap after all figures/row ledgers were written. Recover via unchanged hard-linked figures and independently checked rows; explicit cap0.035 GiB, still inside80 GiB aggregate. Preserve failed terminal and every prior artifact.

Registered the fixed context-at250 policy before reading overlap quality: exclusive64 at15, overlap64 at250, parent above. Sixteen new B250 contrasts use2-family intervals;24 other differences inherit original32-family intervals and24 cells are exact construction identities. Query positions stay fixed at15→250. No new fits/search/placement. Cap0.015 GiB.

The original0.31 GiB backbone reservation plus closure/context could not fit. Compact JSON preserves all scientific values and permits a smaller0.28 GiB reservation, with0.145/0.12/0.015 GiB main/wide/retained caps. Register successor qualification only; production requires the recovered prior report, completed context-policy report, actual disk guard, and admission before10:45 UTC. No scientific selection, deletion, cap increase for backbone, or deadline extension.


### 10:10 UTC — complete depth evidence and admit the final stronger-parent test

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-findings-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-findings-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-retained-findings-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-zoom-curve-findings-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-zoom-findings-v1.json`, `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-production-registration-v1.json`.

All320wide,192overlap,64retained contrasts and19figures across five studies are now reviewed. Independently rehashed report bindings:7135/7650/14355/7284/7716 for wide/context/retained/curves/context-zoom. Dense curves retain1152means,1536descriptive differences and576fraction-matched responses, with no new intervals or selected thresholds.

At1M references,64-versus16refit gainsB15 in all8cases(+1.273–3.206pp). The three-level policy gainsB250 overflat563 in all8(+2.963–6.963pp), reversing the main-panel pattern. B250→2000 still loses recall for3.66–9.96%ofqueries. Nested64coverage remains lower; the route-only control does not reproduce the B15gain.

Targeted overlap losesB15 toexclusive64 in all8(−0.951to−0.342pp), but gainsB250(+0.612–1.729pp),B2000 andB16000 in all8. The matched shuffle losesB15too; target-minus-shuffle is positive atallbroaderbudgets, while allB15 intervals crosszero. Coverage gain and fixed-coordinate competition are separately accounted. The common217782-reference retainedOpenAlex map remains stronger: policy64B15−2.380pp2D and+0.592pp3D(crossing),B2000−6.436/−3.581pp(bothnegative).

The fixed context-at250 policy losesB250 versus parent-policy in all8(−2.721to−0.840pp) andversusflat413(−3.665to−1.263pp), underitsnew2-contrastfamilies. Firsttransitionmovementandlossarezero, butlaterparent-switchlossis6.54–16.41%. Keepthisnegativepolicyresult. No1M-overlap orcontinuouszoomclaim.

Backbonequalificationv2 stopped on exact floating-point alignment equality. Diagnosis showed identical rawfits/projections and only1.11e−16rotationdifference; source andworker package stacks differ despiteworkerexecutable. Explicitpreproductionamendment allows1e−13alignmentmetadata and1e−12alignedcoordinate differences, with rawfit/placementbitexact gatesunchanged. Successorv3passesall8old6144rowfits(122880coordinates),96oldplacements,140scalargeometrycells and312costchecks/corruptionfixtures. Maximumalignmentparametererror3.35e−16;alignedcoordinateerror3.55e−15. Failedqualificationpreserved.

Admitted all11productionstages at10:10UTC usingcode-v137:413parent+64localfits,main262K/wide1M/commonretainedOA. All8/8/2cases stayfixed;0.28GiBcombinedartifact cap,100MiBclosurereserve,80GiBaggregate and originaldeadlines remain. Quality mustwaitforwholepopulationaudits. No further experimental designs inthiscampaign.


### 10:29 UTC — final parent experiment passes timing; synthesis and literature reconciled

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-main-placement-v1/`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/inspect_depth_backbone_report_v1.py`,
`gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-19-hierarchy-late-results-synthesis.json`.

- The first complete fit/placement case took 237.0 seconds.
  The frozen 1.5× timing gate passed with downstream evaluation/audit time reserved.
  4/8 main cases are complete at this snapshot; quality remains unread.
- The living plan and execution readout now consolidate the completed findings,
  define neighbor budgets, preserve the negative fresh decision and retained
  OpenAlex challenge, and separate measured construction from full-corpus export.
  Source links and whitespace checks pass. Earlier long documents are preserved.
- HSNE/HUMAP notes and the literature index now incorporate the audited depth and
  overlap outcomes while preserving the affinity-versus-membership distinction.
  No author-code replication or new scientific design is claimed.
- Prepared a report inspector for all three final populations. It requires whole
  audit/report completion, rehashes all bindings, checks every original figure row,
  and requires an actual visual-review receipt before producing final findings.
  The original 13:58:40 UTC campaign deadline and 80 GiB artifact ceiling remain.


### 10:36 UTC — qualified lossless storage before final evaluation

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-amendment-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-successor-registration-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-qualification-inspection-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/continuation-1036-lossless-qualified-main-six-complete.json`.

- Measured completed placement sizes plus uncompressed bootstrap payload left
  inadequate headroom for final audits/reports under the unchanged per-population
  caps. Before any final evaluation launch or quality access, preserved the nine
  original pending tasks as superseded and registered v2 successors.
- Frozen code-v138 changes bootstrap persistence only: deterministic gzip of
  complete NPY bytes, with compressed, NPY and array hashes. All 20,000 draws,
  float64 values, comparison columns, seeds, cases, inference and deadlines stay.
  Main/wide placement still runs unmodified code-v137.
- Qualification passes 8,640,000 bit-exact float64 cells, deterministic bytes,
  full inference-record equality against code-v137, and six corruption checks.
  Sixteen already reviewed representative arrays compress to 27.5–30.7% of their
  original size, saving 49,255,986 bytes. Large test files were temporary; no
  prior research artifact was removed. All qualification bindings rehashed.
- Six of eight main placement cases are complete, including both OpenAlex
  dimensions. Final map quality remains unread. The combined 0.28 GiB study cap,
  80 GiB campaign cap and 100 MiB closure reserve remain unchanged.


### 10:54 UTC — longer parent leaves tight recall unresolved; retained OpenAlex gap persists

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-main-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-retained-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-wide-placement-v1/first-case-timing.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/continuation-1054-main-retained-reviewed-wide-running.json`.

- All512 new local fits and main placements completed at10:42 UTC. The main and
  retained populations passed whole audits, binding/row checks and all seven
  figure reviews. Main audit:192contrasts,8192source witnesses,5120geometric score
  cells,10240placement scalar cells and eight full6144-row fit replays.
- Main longer-parent versus previous64-region hierarchy: all eight B15 intervals
  cross zero (means−0.260 to+0.407pp). Against flat563, the new policy gains B15
  in all eight (+4.404 to+7.174pp), but DINO3D loses B250/B2000. Broad gains
  over the old policy are selective; exact broad equality to flat413 is by
  construction. All original24-contrast case families remain separate.
- Common retained OpenAlex: new policy B15−2.516pp in2D (negative interval),
  +0.361pp in3D (crossing). B2000−5.202/−3.604pp and B16000−5.062/−2.676pp,
  all negative intervals. The2D B2000 change versus old policy is+1.234pp
  [0.216,2.227];3D remains unresolved. Retained historical work stays unknown.
- New main B15→250 transition loss ranges1.855–4.980%; retained loss is
  4.639/2.881%. Cohort losses remain: retained2D Health Professions B2000
  −11.905pp (42families). These are exposed-query results, not fresh promotion.
- Figure review caught a generic retained coverage subtitle referring to two
  coordinate choices where only one arm is displayed. Reportv3/code-v139 corrects
  that caption; other figures, source rows and bindings are unchanged hardlinks.
  Previous report preserved; all24 comparisons unchanged. New immutable release
  hardlinks253 unchanged source files, avoiding redundant disk allocation.
- Million-reference first-case placement took426.9s and passed the1.5× timing
  gate at10:50 UTC, with2700s downstream reserve. All8cases/240comparisons stay
  registered; that population's quality remains unread. No new design admitted.



### 11:53 UTC — final wide comparison reviewed; campaign execution closed

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-wide-findings-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-final-evidence-index-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-task-dispositions-v1.json`,
`gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-execution-closeout-v1.json`.

- All eight million-reference placements finished at11:41 UTC; evaluation,
  whole audit and report finished at11:46. Independent inspection rehashed
  9,202 bindings, checked all240 original rows and reviewed all four figures
  at original resolution. The original30-comparison case families remain.
- Longer-parent versus previous64-region hierarchy: all eight wide B15 intervals
  cross zero, matching the main-panel conclusion. New policy versus flat563
  gains B15 in all eight (+3.861 to+5.576pp); all32 broader wide intervals cross
  zero, which does not establish equivalence or noninferiority. OpenAlex wide
  B15 gains are+4.219/+3.861pp in2D/3D. Versus the old policy, OpenAlex2D
  B2000 improves+1.100pp [0.010,2.160]; both DINO dimensions also improve.
- Fixed-route local refitting gains wide B15/B250 in all eight cases, but loses
  B2000 in CLIP2D/3D (−1.120/−1.488pp), gains OpenAlex2D (+0.967pp), and
  leaves five cases unresolved. The main-panel B2000 comparisons were all
  positive. This distinguishes within-view ranking from membership exclusion.
- New wide first-transition query loss is2.344–6.006%, including6.006/4.248%
  for OpenAlex2D/3D. Query movement is exactly the main-panel movement because
  query positions are reused. Wide OpenAlex2D local eligibility is66.904%,
  B15 recall8.258%, inside-view misses58.646%, outside-view loss33.096%.
  Source truth changes with reference population. Cohort losses remain: wide
  Environmental Science2D B2000−3.400pp versus flat563 (100families).
- All13 evidence groups and54 current figures are bound in the final index.
  Its9,480 original comparison records include dependent populations/budgets
  and exact construction identities; there is no pooled significance. The
  fresh outcome remains0met/70failed/6unresolved. All later depth results use
  exposed development queries. Retained OpenAlex remains the earlier selected
  2M-neural/4M-refined recipe, with unequal historical training resources.
- The idle admission queue was deliberately stopped at11:48 UTC after every
  scientific worker exited. Its generic interruption terminal is preserved
  and explained by `gsv:/data/latent-basemap/sandbox/hierarchy-transfer-20261018/queue-shutdown-v1/summary.json`.
  Execution closure verifies342 registered tasks,118 immutable releases,
  17,084 source-file hashes and327 launched terminal studies. All49 historical
  failed/superseded/unadmitted entries have completed dispositions. No owned
  worker or GPU lease remains; original task files and failures are unchanged.
- Closure artifacts occupy79.867GiB under the80GiB cap; /data and /data2 have
  about254.59/313.91GiB free. Published reservation peaks remain26CPU/96GiB/
  oneGPU stage. Resource observations are sampled, not continuous guarantees.
- Final plan/readout and HSNE/HUMAP notes reconcile all three populations,
  population-dependent budgets, insertion units, retained-map provenance and
  measured geometry classes. Pre-update living documents are archived. The
  research supplies a reproducible experimental construction recipe, with no
  new universal production replacement, continuous-camera guarantee or full
  125M-row validation. Full-corpus deployment still requires streaming/sharding
  or a separate storage plan. No further experiment was admitted.
