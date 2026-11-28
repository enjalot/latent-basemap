# First MONET clustering screen alongside basemap evaluation

**Machine:** GSV  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/`  
**Date:** September 16, 2026; owner-facing times are Eastern.

The owner requested useful GPU experiments during CPU scoring. The active Card104
held-out release now permits a distinct, fixed GPU resource lane: 8 GiB host RAM,
8 GiB device memory, two CPU cores and a 600-second per-job ceiling, under both GPU
leases. Card104 has separate two-core/12-GiB limits. Each GPU job still requires
its own immutable scientific release and actual settlement. CPU metrics are not
a GPU dependency. The effective initial GPU program ceiling is 1,200 stage-wall
seconds, not a claim of kernel utilization or a full screening allocation.

## Artifacts completed

All four recipes use the exact same 100,000 uniformly sampled global row positions
(seed 41) from the 103,816,750-image MONET CLIP-512 corpus. Pool and complement
manifests bind the concatenation. Selected FP32 vectors and uint64 positions are
hashed. Complement publisher IDs and duplicate families are not yet joined; this
is exploratory discovery, not locked confirmation.

| Recipe | Groups | Assigned discovery rows | Comment |
| --- | ---: | ---: | --- |
| Spherical centroid tree, branching 8/depth 4 | 3,340 leaves | 100% | 3,817 nodes, exact count conservation |
| PCA32 + cuML HDBSCAN, EOM or leaf | 0 | 0% | 46.43% retained variance; all noise preserved |
| PCA64 + cuML HDBSCAN, EOM or leaf | 0 | 0% | 59.07% retained variance; all noise preserved |
| UMAP10 + cuML HDBSCAN, EOM | 488 | 61.117% | 38,883 noise points |
| UMAP10 + cuML HDBSCAN, leaf | 644 | 44.137% | 55,863 noise points |

These are different granularities and coverage. Counts alone cannot select a
semantic winner. Density uses Euclidean distances in the analysis representation,
minimum cluster size 25 and minimum samples 5 including self. UMAP uses cosine
neighbors, explicit NN-descent, spectral initialization, 200 epochs, minimum
distance 0 and serial epochs; its graph remains nondeterministic despite seed 41.
PCA is centered, unwhitened, fitted on row-normalized discovery input, with no
post-PCA normalization. Every native condensed tree passed integer, membership,
parent and exact mass-conservation checks. A separated synthetic cuML/sklearn
fixture had identical partitions; this does not prove full-data backend parity.

The first density launch failed during root preflight, before GPU execution,
because its 128-MiB wrapper used whole-file hashing on a 205-MB input. Its measured
0.069797 seconds remains in the ledger. The isolated successor streams hashes;
the frozen GPU supervisor and CPU release were not changed.

Original-embedding neighbor retention on 2,048 fixed discovery queries completed
with a separate root terminal. The first tiny GPU gate rejected an unsupported
CuPy lexsort axis; that1.536-second attempt is preserved. The successor sorts
uint64 IDs first, then scores stably, with exact duplicate/self controls. It excludes self, uses global IDs to order ties,
and reports both all-query and assigned-only retention. Noise contributes zero
to the former. Larger nodes trivially retain more neighbors, so this is screening,
not a matched-granularity semantic comparison.

## Remaining

EVOC's complete E0 hierarchy/adapter tests are not complete. The first GPU exact
neighbor primitive and spherical tree checks do not substitute for them. Publisher
IDs, duplicate-family exclusions, representative content review, calibrated
assignment and a scale decision remain separate work. Do not call this a full
103.8M fit or use exposed basemap panels as confirmation.

Card102 held-out and Card104 fitted are independently audited and published. Card104
held-out is now audited (462,945 new checks), with its seed-43 B250 effect
−8.97 percentage points [−9.43,−8.51]. Its two maps, both metric populations and
the article are published and browser-verified. The report is available at
http://gsv.local:5194/baseline-comparison-data/research-continuation-20260916-report.md. The final report and article/site
update remain due at 4:11 PM Eastern.

The completed neighbor diagnostic gives UMAP-EOM45.62% all-query retention and
75.47% assigned-only retention, versus46.34% all-query at the512-node spherical
cut. These are unmatched size/coverage distributions, not a winner/equivalence
test. Eight exhaustive FP64 reference-query checks had identical neighbor order.

### September 16, 12:57 PM EDT — nested sampling, assignment controls and partial native EVOC

**Machine:** GSV  
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase2/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase3/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase4/`.

- Native 100K GPU neighbor graph passed 32 exhaustive FP64 query probes; compact indices retain a separate uint64 global-row mapping. No external EVOC equivalence claim.
- Actual native EVOC 0.3.1 synthetic 2,048-point fit produced 9- and 8-group layers with point-set nesting checks. Missing `tqdm` stopped the first attempt; an isolated copy of the existing dependency fixed the environment without changing installed environments. All costs retained.
- Native self appeared in all 2,048 neighbor lists but first in only 2,043, exposing a tie/duplicate difference from the prospective GPU self-first adapter. This adapter remains unqualified.
- Nested 250K sample retained the original 100K payload exactly. Spherical tree: 4,005 leaves, full coverage. UMAP10 density used minimum sizes 25 and 63, fixed min_samples=5. Shared-row depth3 spherical ARI=0.308, depth4=0.193. EOM63 ARI=0.674 on 44.786% jointly assigned rows, versus 0.373 including noise. Leaf63 ARI=0.886 on 29.912%, versus 0.380 including noise. These are exploratory stability measures; no semantic winner. Analysis was fixed during execution before inspecting labels/results, not preregistered before fit.
- Masked teacher-fidelity development test at 512 coarse nodes: centroid top1 76.86%, linear 62.05%, fixed 20-epoch flat MLP 76.13%, diverse multi-exemplar 41.77%. Same 80K/10K/10K split; teacher saw all inputs. Exemplar recipe used 8,048 vectors, nearest-eight inverse-angular-distance votes. Independent output/identity audits passed; 16 FP64 exemplar-ranking probes had zero boundary gap. No parent-conditional routing, abstention calibration, family-clean confirmation or semantic claim.
- Actual native edge-case observations completed. Zero and duplicate vectors returned groups, with degenerate numerical warnings preserved. The oversized-minimum fixture returned one group: the failed all-noise assertion was a harness assumption, not a native fit exception. Pinned leaf extraction leaves the root eligible and does not consult its `allow_single_cluster` argument. Separate `phase4/edge-review.json` corrects the producer's misleading completion flag without changing old evidence. Full E0 remains incomplete.
- Remaining: disconnected native graph seam, degenerate internal-state checks, external-graph normalization/self/tie equivalence, publisher-ID/family joins and content review. Do not infer full qualification or promote to full-corpus assignment.
- GPU jobs are short; sustained utilization was not achieved. GPU and CPU queues remain independent. All current stages terminal, reaped and settled; no active holds. Publication and preparation use their own explicit records.
- Article updated and browser verified: http://gsv.local:5194/explorations-baselines-and-combinations . Exact values: http://gsv.local:5194/baseline-comparison-data/clustering-progress-20260916-v4.json . Article commit `ef0bfe9`; prior comparison Card104 commit `cad9a1b` retained.


### Native and hybrid 100K fits, adapter arithmetic and seed stability · 1:30 PM EDT

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/adapter-seam/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase5/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase6/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/phase7/`

- GPU cosine rounding alone changes zero-distance status and native smooth-kNN rho: tiny same-index weighted-graph discrepancy reached 0.677. CPU rescoring with pinned native scalar arithmetic and explicit native self score matches tiny native scores and graph exactly. Full100K k15/k30 hybrid graphs pass32 exhaustive FP64 neighbor probes each; no full ANN equivalence claim.
- Original native EVOC100K, k15/4D/50epochs/seed41: six layers, finest509 groups,36.668%coverage,22.711%all-query neighbor retention. Hybrid k15: six layers,486 groups,35.680%,22.686%. Hybrid k30/fixed4D: four layers,446 groups,33.729%,21.208%. Counts/coverage are not exactly matched; no effect/equivalence/winner claim. Original native ANN took3.525s; full GPU system speedup is not established.
- UMAP10 seed42/43 coarse groups494/491;coverage60.685%/61.176%; conditional joint-assigned ARI versus41 is0.9896/0.9894 on55.099%/55.097% ofrows. Noise-inclusive ARI0.6852/0.6719. Centroid seed42/43 depth3 retain46.455%/46.628% neighbors at512 groups/allcoverage, but ARI0.3499/0.3666; finestARI0.2159/0.2310. Stable aggregate scores are not stable partitions.
- Independent saved-output, identity, containment and statistics audits passed. Whole groups can become coarse noise, so EVOC coverage need not increase monotonically; no detected child split across assigned parents. Partial E0 and exposed-development evidence only.
- GPU UMAP seed stage9.575s ran during CPU k30 stage56.821s. Subsequent centroid GPU seed stage14.607s completed; all holds settled. These are outer stage seconds, not sustained GPU occupation. Content-review thumbnail route is identified; human semantic review and publisher/family-clean confirmation remain pending.
- [Comparison](http://gsv.local:5194/baseline-comparison.html#clustering-screen) and [article](http://gsv.local:5194/explorations-baselines-and-combinations) now show the separate100K population. The4:11PM EDT owner closeout remains scheduled.


### Thumbnail provenance reader · 1:34 PM EDT

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/content-review-code/`

Five bounded reader controls pass. Actual numeric provenance arrays have19344847 and84471903 int32 rows in each shard/local pair; header/stat inspection only, no object pickle or real thumbnail read. Missing spans remain missing. Gallery sampling/controller/extraction are still prospective. Corrected the prior design wording: a tree-only sibling A/B panel can hide child order, not method, and cannot support a blinded multi-method claim.


### Content-review gallery and fixed MLP dose follow-up · 1:48 PM EDT

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/content-review-release/`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/content-review-final/`; http://gsv.local:5194/clustering-review-20260916/index.html

The frozen tree-only gallery contains30 sibling pairs (8/10/12 at child depths2/3/4),360 slots and355 distinct images. Selection precedes image reads; typical/diverse/sibling-boundary examples retain exact IDs and missingness. All355 images decoded and exact membership/byte checks pass. Browser verifies360 rendered images, local ratings persistence/export/reset and mobile layout. No semantic ratings submitted. This is not a method-blinded comparison. Initial attempt failed on absentPillow before reading images, charged1.028885s; isolated successor used the existing CPU environment and settled1.526604s.

A separate GPU200epoch MLP follow-up preserves the exact80K/10K/10K split,512-class teacher,seed41 and architecture. First20 loss values exactly reproduce the earlier run. Test top1 rises76.13→78.25%, prototype76.86%; macro76.1225%,top5 98.14%. Calibration top1 78.83%. Independent saved-logit metrics pass; GPU outer11.075s/training7.816s. Fixed exposed-development dose, no early stopping, confidence interval, semantic/inductive or cost-advantage claim. Flat classification remains separate from planned parent-conditional routing and abstention.


### 2:03 PM EDT — parent routing holds across three training seeds

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/parent-routing/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/parent-routing-seeds/`

- Fixed100K teacher and exact80K/10K/10K label split; 200 epochs, 512->256 shared trunk with73 parent-specific8-way heads; true-parent cross-entropies at3 depths. All transductive development data.
- Seeds41/42/43: greedy terminal fidelity87.66/87.42/87.66%, paired flat78.25/78.31/78.09%; gains9.41/9.11/9.57pp. Width2 beam gains0.01/0.09/0.11pp. No confidence-interval claim.
- Calibration-selected0.7 threshold yields91.40-91.50% test terminal coverage at90.99-91.18% fidelity; unresolved points remain at ancestor or root. No statistical guarantee or clean confirmation.
- Source controls and independent saved-output greedy/reference-beam/stopping/joint-probability/split checks PASS. Five new fits in two reaped GPU jobs13.1043+42.7657s; cumulative463.1264 stage seconds, no holds. This is not continuous GPU-utilization.
- Published comparison/article/report v8; served browser checks PASS, sitecommita58b042. Semantic review and measured conditional inference remain pending.


### 2:09 PM EDT — selected-head inference parity without a speed gain

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/routing-inference/`

- Fixed seed41 parent model, all100K normalized rows: selected-head gathers preserve every canonical path and threshold0.7 stopping decision. GPU logits differ by at most0.0000458 within combined2e-5 absolute/relative tolerance; not byte-equal floating outputs.
- Seven alternating warm-host complete passes: dense median43.7208ms, selected46.0761ms. Includes host-to-device input, shared trunk, routing, predictions returned to host; excludes separately charged source loading/normalization/checkpoint load. No measured speed advantage, no full-corpus throughput extrapolation.
- Independent saved-output ID/ancestry/stopping/prior-test metrics and timing summaries PASS; actual numerical kernel parity labeled producer evidence. GPU job4.0484s, cumulative467.1748 stage seconds/no holds. Article/comparison/report v9 and browser checks PASS, sitecommit36614b3.
- Next fine-grained teacher target has3340 terminals (108 depth3 and3232 depth4), minimum support1. Any further training must report unsupported and rare classes, and retain the exact existing row split. This is source preparation, no new fit or allocation.


### 2:26 PM EDT — finer groups and calibration transfer failure

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/fine-routing/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/native-routing-recovery/`, `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/assignment-transfer150k/`

- Fine3340terminal seed41/200epoch: parent74.30% versusflat60.93%; rare1-5trainingexample cohort27.36% vs17.45%, both0/19 unsupportedtestrows. Parent0.95 calibration threshold gives90.47% fidelity at57.38% coverage. Independent66metric/cohort/coverage checks PASS.
- Recovered native centroid model by observer-only replay; strippedAST exact. Every original node/assignment/fittrace matched; fresh process assigned file SHA equals original.477parent centers occupy7,815,168 bytes; native grouped100K inference median74.34ms including GPU normalization, not directly comparable to earlier neural timing. This is teacher reconstruction, not generalization.
- Transfer to exact150K rows excluded from original100K, drawn earlier for250K development. Frozen models/thresholds, no new fitting/tuning. Parent versusflat coarse85.56% vs75.88%; fine70.44% vs55.47%. Frozen parent thresholds achieve89.51% at90.59% coverage and88.62% at52.70% coverage. **Neither90% calibration target transfers.**
- Exact ID exclusion,64nativeFP64 decisions and256saved-model canaries PASS. Exposed development, no publisher/family exclusions, no semantic accuracy or promotion claim. NewGPUjobs24.6630+13.5956+4.5518s; cumulative509.9851stage seconds/no holds.
- Article/comparison/report v10 and browser checks PASS, sitecommit9fa2fb8. Next resource-reviewed preparation should address finer seed sensitivity or scale; never silently recalibrate on reported150K outcomes.


### 2:33 PM EDT — fine transfer seed repeats and preserved probability discrepancy

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/fine-seeds/`

- Additional flat/parent200epoch fits at seeds42/43, same100Kteacher/split; allthree seeds reported on fixed exposed outside150K. Parent70.44-70.71% vsflat55.46-55.58%; paired gains14.97-15.13pp.
- Each parent model selects0.95 on its own original10Kcalibration rows. Outside fidelity88.50-88.62% at52.70-52.92% terminal coverage: allthree miss90%. No threshold tuning on outside rows, no best-seed selection, no confirmation.
- Initial strict probability canary audit failed.64row vs1024row batches differ up to2.08603e-6; failure/source/log preserved. All256new canary paths and selected-threshold decisions exact. Saved-output metrics/split/calibration checks PASS; strict probability equivalence remains unclaimed. No GPU rerun or tolerance relaxation.
- GPUstage48.8024s, cumulative558.7875stage seconds/no holds. Publicv11/article/comparison/report and browser checks PASS, sitecommit219b15f. Root accounting includes failed audit and diagnosis.


## 2026-09-16 — Fresh clustering calibration (2:48 PM EDT)

A new 100K uniform draw excludes the prior 250K rows and freezes 50K calibration/50K evaluation before gathering. Fixed seed-41 parent models, prospectively frozen threshold grid and binomial lower-bound screen: coarse threshold0.80 gives91.39% teacher agreement at85.58% coverage; fine0.975 gives91.15% at45.30%. Nominal95% intervals91.12–91.66 and90.77–91.51. Prior thresholds stay below90%; old150K findings unchanged. Exact ID/split,24 metric/interval checks,64 native FP64 routing canaries and128 model-path checks pass. Semantic/family-disjoint confirmation remains open.

Initial launch stopped before data at infrastructure cap (review watcher held10.43GB clean cache). Scoped9GiB reclaim restored existing3GiB cap; no gate bypass or global cache drop. Failed1.535s plus successful32.206s settled, GPU cumulative592.528s/no holds. Comparison/article/report updated and browser-verified, site commitc35e40e. Receipts: `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/fresh-calibration/`.


## 2026-09-16 — Withheld-group rejection (2:53 PM EDT)

Sixteen coarse groups selected by seed47 are excluded from training/calibration. Paired flat/parent200epoch seed41 fits use the same77,673 training rows and known512-class schema. Parent threshold0.95 selected from retained calibration reaches96.24% agreement at74.67% retained test coverage, but accepts164/283 withheld test rows(57.95%), all wrong. Flat has no eligible95%-bound calibration point; no rejection success claim. This exposes confidence-only novelty rejection failure. Earlier90% fresh calibration was a screening target, not the plan95% coarse confirmation criterion.

Full40K scalar calibration/test-output audit,24 metrics and exclusion checks PASS. GPU stage22.646s, cumulative615.174s/noholds. Site/article/report/browser updated, commita05806d. GPU ledger remaining584.826s cannot reserve current600s controller; a useful next stage needs a coherent narrower release. Receipts: `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/withheld-groups/`. Semantic review, family joins and full EVOC qualification remain open.


## 2026-09-16 — Distance rejection comparator (2:59 PM EDT)

Training-only496 normalized centroids supplement frozenparent0.95 confidence. Nearest and predicted centroid cosine thresholds use0/1/5/10/25th accepted-retained calibration percentiles, frozen before comparator test metrics; all10reported, no testselectedwinner. Strictest predictedcentroid: withheldwrongaccept70/283(24.73%) versus164/283(57.95%) confidenceonly; retainedcoverage55.35% versus74.67%, acceptedagreement98.01%. Helps but leaves substantial missing-group failure; exposed-development sensitivity only.

Audit all496centroids,128FP64cosinecanaries(maxgap1.73e-7),20cohortchecksPASS. Isolated300s controller preserves unchanged1200cap/leases/resources; stage5.050s,cumulative620.223s/noholds. Stalewatchernotice from1:06PMEDT, liveGPUempty. Article/comparison/fulltable/reportbrowserPASS, sitecommita05468b. Receipts `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/novelty-distance/`.


## 2026-09-16 — Exemplar rejection and matched coverage (3:06 PM EDT)

ExactFP32 blocked cosine compares all77673 retained training examples, nearest overall versus within predictedgroup. All five retained-calibration-defined floors reported. Strictest predictedexamplewrongaccept62/283(21.91%) at55.95% retainedcoverage, versus confidenceonly34.28% at55.72% when calibration counts match; centroid24.73% at55.35%. Eightimage difference fromcentroid is not a generalwinner. Other thresholds mixed, all exposeddevelopment.

Trainingexclusions,16 exhaustiveFP64queries(allnearestIDs matched,maxgap2.33e-7),20cohortcounts and80 matchedcoveragechecksPASS. CPUtinycontrol initially failed duehardcodedCUDA scratch; fixedtoinputdevice beforeGPUrelease, failurepreserved. GPU3.538s,cumulative623.762s/noholds. Article/comparison/reportbrowserPASS,site2e996e3. Receipts `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/novelty-exemplar/`; matchedcontrols in sibling `matched-rejection-coverage/` and `matched-exemplar-coverage/`.


## 2026-09-16 — Rejection group-draw replication (3:14 PM EDT)

Prospective draws48/49 each omit16groups disjoint from original47. Fixed200epoch parenttrainingseed41 and0.95confidence; nearest-example floors frozen from retainedcalibration, allfive reported withmatchedcalconfidencecontrol. Strictest predictedgroup rule: draw48wrongaccept40.65% vsconfidence37.80% at55.30/55.17% retainedcoverage; draw49 28.28% vs29.97% at56.05/55.71%. Originaldraw47 21.91% vs34.28%. Mixed directions; confidenceonly has higher acceptedretainedagreement inall3. No consistent extra distancebenefit, no winner orsemanticnoveltyclaim.

Audit40K scalaroutputs,32FP64exhaustivequeries(allIDs match),120cohortchecks,exactdisjointdraws/trainingexclusionsPASS. GPU28.180s,cumulative651.941s/noholds. Article/comparison/reportbrowserPASS,siteaf3b034. Receipts `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/rejection-replication/`. Remaining priority semantic/family evidence and fullEVOCqualification; avoid further tuning this exposedchallenge.


## 2026-09-16 — Native EVOC internal state (3:23 PM EDT)

Actual native downstream disconnectedring seam now measured: two64-nodecomponents produce two64-pointgroups, finite graph/init/embedding/MST. Connectedringcontrol threegroups/23noise. Zero128x16input returnsonegroup/finite strengths despite512NaNs ininit,512NaNs inembedding,127NaN MSTweights. First observednonfinite return islabelpropinit; graph/knnscoresfinite. Identicalnonzerorows finite but87/41 split, no semanticinterpretation. No upstreamfix/fullE0claim.

Saved20arrays/layers audited,3 observer/allnoisereader controlsPASS. Prospectiveguardcandidate3tests rejectsactual savedNaN arrays andzeroinput; nativeintegration notexecuted. CPUstage53.338s settled(cumulative370.764/630), noGPUwork; peerGPUlane preparedindependently. Article/comparison/reportbrowserPASS,site012ea25. Receipts `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/e0-internal/`. Future release should guardinputs and internals; finaloutputvalidityalone isinsufficient.

### 3:29 PM EDT — Guarded EVOC adapter prepared; native integration pending

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/e0-guard-integration/readiness.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/preparation-settlement-20.json`

Seven bounded CPU controls pass for an isolated adapter that rejects zero input
and nonfinite native intermediates, preserves returned object identity, restores
entry points on exceptions, and refuses missing boundary observations. Three
saved native NaN arrays are rejected by the corresponding guards. No native
integration, fit or GPU work ran. Full EVOC E0 remains incomplete. Existing
article, comparison, report and progress asset hashes still match publication.
The queued idle notice was from 1:10 PM EDT; live inspection at 3:26 PM found
no GPU process or active clustering unit. CPU/GPU stage ledgers have no holds;
root preparation is 14,026.951 seconds of its 15,000-second envelope, counted
as conservative elapsed time rather than consumed CPU time.

### 3:33 PM EDT — Actual native EVOC guard integration passes

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/e0-guard-native/audit.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/e0-guard-controller/cpu-root-terminal.json`

A fresh 120-second CPU release ran the pinned native guarded and unguarded
128×16 synthetic fits. Seven saved arrays are byte-identical; all five internal
boundaries were observed. Zero input stops before native fitting. Independent
saved-output audit and live comparison/article browser checks pass. No full E0
qualification or upstream repair claim. Actual stage50.318386 seconds; cumulative
CPU421.082420/630, GPU651.941331/1200, no holds. No GPU allocation.
Article/comparison/report updated; site commit3aa6ed3, public progressv18.

### 3:36 PM EDT — Continuation synthesis published ahead of deadline

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/closeout-synthesis/publication.json`; http://gsv.local:5194/baseline-comparison-data/research-continuation-20260916-report.md

The report now opens with decisions across basemap local/global tradeoffs,
teacher imitation, recalibration, omitted-group rejection, discovery stability
and EVOC correctness. Article and comparison link to this synthesis. Historical
results remain unchanged; no new numerical experiment or allocation. All prior
artifact seals checked before editing; content validation, live browser claims
and exact served report/progress checks pass. No continuous GPU-occupancy claim.
Final window reconciliation remains due4:11PM EDT.

### 3:41 PM EDT — Fine selected-branch inference is slower on GPU

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/fine-routing-inference/publication.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/clustering-20260916/gpu300-controller/fine-routing-inference-attempt1-root-terminal.json`

A distinct fine3340-group inference test followed the earlier coarse-only check.
Frozen model/input,477parentheads,100Krows,7alternating warmed passes. Dense
median174.70ms versus selected191.98ms; no speed advantage. All100Kpaths and
stopping decisions at0.95/0.975 agree; independent CPU walk reproduces20Ksaved
calibration/test paths. Variable-depth terminal-padding and ties have2CPUcontrols.
Both leases held; stage8.078618s, GPU cumulative660.019949/1200, noholds.
Published comparison/article/report, browserPASS, commit3a6d1dc. No retraining or
semantic claim; loading/normalization excluded from medians and charged separately.

### 4:11 PM EDT — Owner starts another24h research program

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/authority.json`; `gsv:/data/latent-basemap/sandbox/overseer-codex/program-20260916T2011Z/PLAN.md`

Explicit owner authorization extends useful basemap/clustering research through
September17 at4:11PM EDT. New budgets and deadline are separately recorded; old
program ledgers remain unchanged. Watcher authorities updated and new closeout
timer scheduled. The old preparation pause is resolved by this new authority.
First distinct GPU work: linear flat/parent classifiers at fine and coarse cuts,
same frozen rows/objectives/200epochs; quality evaluation stays separate. Next
priorities are discovery scale/novelty, targeted basemap loss-conflict experiments,
and validation. Clustering is unfinished; no semantic or full-corpus winner claim.

### 4:11 PM EDT continuation closeout — audited report finalized

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/continuation-20260916T1410Z/final-report.md`; `gsv:/data/latent-basemap/sandbox/overseer-codex/continuation-20260916T1410Z/final-closeout/receipt.json`

All old stage ledgers reconcile with no holds. Basemap continuation8996.736s,
including publication719.412s (prior report snapshot omitted a recorded187.431s
closure charge). Clustering660.020GPU/421.082nativeCPU stage seconds are separate.
Final report explicitly distinguishes approximate root-preparation accounting,
unfinished semantic/family/E0 work and the new24h program. Comparison/article
updated, live browser and exact served report checks pass. New authority remains
active through September17 at4:11PM EDT; this delayed reminder does not revoke it.
