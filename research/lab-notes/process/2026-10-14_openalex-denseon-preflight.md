# OpenAlex DenseOn: supplied atlas, nested sample IDs, search feasibility

**Machine:** GSV.
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/`,
`gsv:/home/enjalot/code/latent-basemap/experiments/openalex/`,
`gsv:/home/enjalot/code/latent-craft/frontend/src/text/ScienceMadeReadable.ts`.

## Completed

Pinned `hf:maximerivest/openalex-denseon-embeddings` at revision
`1f8903dca4664006d6c9ed633a4a017918ddf0c2`, data release `20261012T073823Z`.
All 502 Parquet footers agree on 203,725,202 rows, DenseOn revision
`cb9947ebccb33862d24e3c7ca2edb25e51acd887`, 768D embeddings and supplied atlas
`20261009T190750-tsne-mode`. Source Parquet bytes total 297,046,557,153
(276.65 GiB); embeddings alone occupy 264.22 GiB compressed.

Downloaded every supplied `(atlas_x, atlas_y)` pair, preserving original
float32 coordinates and explicit source-row identity, alongside uint64 work IDs
and searchable/retraction flags. Sorted file order is not source-row order.
All source intervals and actual row sequences were checked; final files have
SHA256 receipts. The reconstructed work-ID NPY hash independently matches the
Hub's published `index/work_ids.npy` LFS hash:
`cbaacd72d7dcb403b18f9aaa40efe34f399fae908550ed2019dd9da4d7454c06`.

The atlas arrays occupy 3.2255 GiB. The selected source columns total 2.1901
GiB compressed; coalesced range reads transferred 2.2302 GiB across completed
shards, excluding footer traffic and failed-attempt traffic. No full source
embedding matrix, NN index or abstract corpus was retained.

Searchable membership is 125,130,657 rows. Excluding known retractions leaves
125,060,161 eligible publications. The entire source contains 88,255 known
retractions and 120,030 unknown retraction values; unknown is preserved in a
separate flag, not silently converted into a known negative.

Selected one deterministic 12M training-ID ordering; its 2M and 4M prefixes are
nested. Separate 250K reference IDs and 10K query IDs are excluded from training.
Selection uses source-row SplitMix64 priorities over the provider's deduplicated
publication membership, avoiding a year-ordered prefix. Only IDs are prepared;
the selected embedding vectors have not been acquired. This interprets the
requested sizes as training rungs; that scope question remains open.

Built a shared sorted W-ID-to-row table (2.277 GiB) with 49,738 ranged pages,
a 0.759 MiB directory and pages no larger than 48 KiB. All W-IDs are unique.
Ten thousand random ID roundtrips pass. Five live semantic-search results join
to valid source rows and supplied-atlas coordinates. Wide IDs remain uint64 on
disk and must use BigInt or decimal strings in JavaScript.

Total task data is about 5.6 GiB; observed free space after these artifacts is
about 548 GiB on `/data`, 314 GiB on `/data2`, and 43 GiB on `/`. The importer
enforces a 150 GiB free-space floor on its target filesystem.

## Supplied atlas as a comparison

The provider documents an openTSNE reference layout with each paper placed using
ten nearest reference papers. No supplied 3D coordinates were found. Keep the
original 2D coordinates as an external comparison against all six requested
2D/3D heads. Use common source rows, exact normalized 768D source neighbors and
the same candidate budgets (initially 250 and 2,000 of a fixed 250K reference).
Do not substitute the provider coordinates for a trained head.

Provider fitting-reference membership is unavailable, so our queries cannot be
called held out for that external atlas. Our own training sets exclude those
queries. A 250K-reference score is not full-203.7M retrieval quality; a separately
streamed full-reference panel remains a later stage. Subject labels provide
cohort diagnostics, not semantic truth.

Full-count 1024² density plots are saved at
`gsv:/data/openalex-denseon/20261012T073823Z/supplied-atlas/atlas-density.png`.
All-record density has 374,274 occupied cells and a largest cell of 3,789,757
records (1.8602%). Eligible-publication density has 367,957 occupied cells and a
largest cell of 100,404 records (0.0803%). These are count diagnostics, not
neighborhood-quality scores or proof of which individual records cause a pileup.

## Search and preview contract

Use the JSON API at `https://api.sciencemadereadable.com/api/data`, not a parser
for the `ask` site's plain-text response. Live `/search` and `/similar` requests
with `abstracts=false` returned HTTP 200, omitted abstracts, and supplied
`Access-Control-Allow-Origin: *`; OPTIONS returned 204. This is a small
functional check, not a load or availability guarantee.

The public API needs no key and documents 30 requests per minute per address,
up to 100 results per request and no search pagination. Browser calls avoid a
shared application-server quota but still share the caller's NAT/IP limit.
Use explicit submission, cancellation, bounded caching and Retry-After handling.
The provider also exposes keyword search and applies a junk penalty to default
semantic ranking; its ordering is not an exact NN guarantee. Keyword BM25 scores
must not pass through the existing Jina cosine-bound validator unchanged.

The client module and seven tests are added, with no registry entry for an
unfinished map. The current Jina controller is still unchanged. All 236 frontend
tests, TypeScript checks and the text production build pass. Connecting the
provider into navigation awaits the dataset release/lookup adapter. Returned
OpenAlex IDs must resolve through our selected map, and newer/outside-map hits
must retain source links instead of being reassigned to another paper. The
service's own `map=true` coordinates are not coordinates in our trained maps.

The API guide's current release is newer than the pinned dataset: 125,137,391
semantic-search records and 203,732,039 keyword/lookup records, versus the
pinned source's 203,725,202 total and 125,130,657 searchable rows. Preserve this
version distinction. Saved guide, OpenAPI spec, probes and timings live under
`gsv:/data/openalex-denseon/20261012T073823Z/search-probe/`.

Titles occupy 5.03 GiB as a compressed Parquet column across the whole source.
That excludes preview-page framing, IDs and other metadata; estimate the actual
pack from representative pages before a full build. Abstracts are not in the
downloaded dataset. Its existing embeddings already include title + abstract,
so title-only display does not remove abstract information from geometry.

## Proposed continuation

The exact large-dataset mapping playbook was not located. The local Jina/MONET
ladder workflows and stable-clustering pack contracts were inspected as
precedents. A concrete comparison/storage plan lives in
`gsv:/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json`.
No DenseOn model fits, graph builds or neighborhood-quality measurements have
run, and no GPU allocation was made.

Once the recipe is identified, gather the shared 12.26M training/evaluation
vectors by bounded streaming: 17.54 GiB fp16, with no separate copies for each
training rung. Build one audited graph per rung and reuse it for that rung's
2D/3D heads. Benchmark approximate candidate generation plus source-space exact
reranking against exact sampled truth before choosing the large graph strategy.
Run all accepted heads in one later source pass; six full coordinate arrays
need 11.38 GiB, versus 291.43 GiB for another dense full-corpus fp16 matrix.
An initial 80 GiB project envelope leaves ample headroom but is an estimate;
the current enforced safeguard is the 150 GiB free-space floor.

Use a separate shared cluster pack under the existing stable-assignment
contract. Start with 100K discovery representatives, testing the spherical
centroid hierarchy and EVoC/HDBSCAN variants with a qualified frozen source-space
assigner; consider 500K after measuring coverage and stability. EVoC's public
estimator cannot be assumed to provide incoming transform/predict. Compare
source768 and train-fitted PCA192/PCA384 separately, preserving explicit
unassigned/internal states and typed scores. Display-map changes must not alter
cluster IDs. Typical, diverse and boundary title exemplars are sufficient for
an initial semantic review; fetch a small abstract sample only when needed.

## Importer failure and recovery

The first attempt stopped on nullable retraction fields before completing any
shard. The original contract is retained, and a new flag preserves unknowns.
A later attempt exhausted the Hub's resolver quota after about 107M rows because
each column range repeated the Hub redirect. The corrected reader resolves each
shard once to a reusable CDN URL, honors Retry-After, and validates exact HTTP
206 ranges. Resume verified already-written shard hashes before proceeding.
All 502 shards subsequently completed; failed stages were not counted as a
successful full download. Eighteen preparation/lookup tests pass.

Primary sources: [pinned dataset card](https://huggingface.co/datasets/maximerivest/openalex-denseon-embeddings/blob/1f8903dca4664006d6c9ed633a4a017918ddf0c2/README.md),
[pinned export](https://huggingface.co/datasets/maximerivest/openalex-denseon-embeddings/blob/1f8903dca4664006d6c9ed633a4a017918ddf0c2/export.json),
[API guide](https://api.sciencemadereadable.com/api/data/llms.txt),
[OpenAPI spec](https://api.sciencemadereadable.com/api/data/openapi.json).


## Owner clarification and execution update — 2026-10-14, 13:45 UTC

This addendum supersedes the original scope assumption and missing-playbook
question above. The owner confirmed 2M/4M/12M **training sizes**, with each
2D/3D pair projecting the selected corpus, and then reduced that corpus to the
provider's deduplicated publication index. There is no separately named
playbook; derive an effective strategy from the basemap subset/clustering
research.

The target is exactly **125,130,657** pinned `in_search_index` works. Projection
retains 70,496 known retractions as flags; training/evaluation use the existing
125,060,161 not-known-retracted population. Unknown retraction status stays
explicit. The supplied atlas is now compacted to this target, with a separate
dense map-row namespace and an ascending map-row-to-source-row array. Original
coordinates are copied bit-for-bit, not refitted. The old full-source acquisition
is retained as immutable input history.

The compact cohort at
`gsv:/data/openalex-denseon/20261012T073823Z/projection-cohort/` occupies 2.4473
GiB including source IDs, work IDs and flags. Its new ranged work-ID lookup is
1.3984 GiB with 30,550 pages; 10,000 random roundtrips pass, as do all five saved
live search-hit joins. Consumers must use this map-row lookup, not the earlier
full-source-row lookup. Six projected coordinate arrays now need **6.9922 GiB**
(previous source-wide estimate 11.3840 GiB); one uint32 cluster assignment needs
0.4661 GiB. Revised storage accounting is recorded separately at
`gsv:/data/openalex-denseon/20261012T073823Z/storage-plan-deduplicated.json`.

The older uniform 12M selection remains a control. A deterministic extension
to **24M training candidates** preserves that control exactly, plus the same
250K reference and 10K query rows. The candidate store requires 34.7042 GiB of
fp16 vectors, 0.3615 GiB of exact-text hashes and selected title/cohort metadata.
The first 5K query rows are prospectively validation, the remaining 5K final
evaluation. No validation or final map outcome has been measured.

The three-file download pilot completed in 33.36 seconds, reading
1,010,867,131 bytes and persisting 53,943 selected vectors; observed peak RSS
was 1.871 GiB. This is a transfer/identity check over three file positions, not
a population-quality benchmark. The full four-reader gather is running, uses
pinned HTTP ranges, never caches full source files and verifies every resumed
shard's output hashes. All 24.26M roles fit in one store; rungs select by IDs.
Source embedding bytes still total 264.22 GiB because scattered candidate IDs
touch nearly all row groups. Watch
`gsv:/data/openalex-denseon/20261012T073823Z/candidate-pool/progress.json` for
current completed counts, transferred bytes, RSS and free space. The importer
enforces both the 150 GiB filesystem floor and an 80 GiB project envelope.

Research review changes the subset policy from an assumed uniform winner to a
measured comparison. The October 5 source-balanced 500K arm lost 0.965 overlap
percentage points, with graph-tail fidelity differences preventing a pure
composition interpretation. The later source-aware 500K arm improved 3D
point estimate by 0.121 percentage points, conditional 95% interval
[-0.227, +0.464]: unresolved. Better nearest-support distances did not establish
better maps. MONET diversity work explicitly removed its mislabeled cluster
coverage measure. These outcomes support common references, independent graph
recall checks, cohort diagnostics and retaining the uniform control; they do
not establish a DenseOn winner.

Prepared an isolated source-space spherical-cluster sampler: first 100K training
candidates, 1,024 coarse cells, 20 Lloyd iterations, then assignments across the
24M candidate pool. These are sampling strata, not semantic labels or a final
browsing hierarchy. The alternative mixes 50% observed population mass and 50%
square-root cluster mass, clips raw per-row weights to [0.5, 4], and uses one
coupled weighted-priority ordering for nested 2M/4M/12M selections. Inclusion
probabilities are not claimed equal to the clipped weights. Density reweighting
cannot recover rare modes missing from the discovery/candidate pools. A matched
validation comparison precedes any quality promotion.

A synthetic GPU implementation check passed 128 assignment witnesses against
CPU float64, unit-centroid checks and decreasing discovery distortion, in
0.882 seconds with 720,371,712 observed whole-device bytes. Both existing GPU
locks were held; only the new OpenAlex coordination file was written. This
qualifies plumbing, not scientific quality. Twenty-four focused CPU tests pass.
No real clustering, graph fitting or DenseOn head training has yet run.


### 14:00 UTC — Full compact-copy audit and supervised continuation

An independent source-to-cohort readback checked **all 125,130,657 rows**, not
just sampled identities: source-row ordering and every coordinate, work-ID and
flag byte match the pinned original arrays. Receipt:
`gsv:/data/openalex-denseon/20261012T073823Z/projection-cohort/independent-copy-audit.json`.

The gather has reached 14,115,960 selected vectors across 253/502 source shards,
with 508.68 GiB free. These are a progress snapshot, not completion counts.
`gsv:/data/openalex-denseon/20261012T073823Z/preparation-supervisor.json` records
a running local supervisor: after the recorded gather PID/start-time exits
successfully, it audits exact text and original-fp16-vector identity families,
then performs source-space cluster discovery only if that audit passes. A
failed dependency stops the sequence. It does not launch map fits or promote a
sampling strategy. Original frozen IDs are preserved if duplicate families need
a revised selection. Twenty-five focused CPU tests pass; imports compile.

The October graph-only native baseline was adapted to DenseOn's 768D input,
keeping its 2048-wide residual MLP, directed k15 positive sampling, uniform
negatives, binary UMAP kernel, tanh-capped repulsion and detached fog weighting.
The first mathematically equivalent reciprocal expression failed bitwise loss
parity. Restoring the historical `pow` operation yields exact CPU loss and both
endpoint-gradient parity in 2D/3D. The corrected v2 synthetic training check
reproduces the next update, model, optimizer, AMP scaler and sampler after save
and reload. Its 64-update mean after warmup is 0.01654 seconds; observed device
peak is 2,324,692,992 bytes. A preliminary 15K/30K/90K dose projects to about
4.1/8.3/24.8 minutes per head, **excluding graph construction and contingent on
real-rung residency/throughput**. These are synthetic estimates, not measured
DenseOn fit times or quality. The original canary and correction remain saved.
No corpus fit or map-quality score is claimed.

### 18:20 UTC — Completed acquisition, qualified successor and first real fit

The gather finished at 14:30 UTC: 24,260,000 original-fp16 vectors across all
502 shards, with titles and cohort metadata. Its final invocation took 3,152.84
seconds and peaked at 39.14 GiB RSS. The identity supervisor correctly stopped:
all full-text hashes were unique, but five exact raw-vector families crossed
evaluation/training roles. No training used that overlapping selection.

The immutable successor in
`gsv:/data/openalex-denseon/20261012T073823Z/qualified-selection/complete.json`
keeps every evaluation ID, excludes all five overlapping pool rows, and retains
the earliest priority from each remaining exact-vector family. It removes 302
additional redundant pool rows, leaving 23,999,693 candidates. Refilling the
nested controls changes 3/10/77 IDs at 2M/4M/12M. The source hashes and vector
store were rechecked before freezing the successor. One duplicate vector remains
inside the reference role; source-neighbor evaluation must credit boundary ties.
The 125,130,657-work projection cohort is unchanged.

The 2M uniform graph is complete at
`gsv:/data/openalex-denseon/20261012T073823Z/training/uniform-2000000/graph/complete.json`.
cuVS CAGRA generates 64 candidates, then original normalized float32 vectors
rerank to 15 directed neighbors. A fixed 512-row exhaustive audit recovers
99.84375% mean strict recall@15, p10 100%, minimum 80%; four exhaustive CPU
float64 witnesses also pass. Every graph row passes valid-ID, no-self and
unique-neighbor checks. Normalization, graph construction and auditing took
72.75 seconds; RMM recorded 13.312 GB peak allocations, with an independent
two-second device monitor observing 10.401 GB. These measures have different
sampling/accounting semantics. Source graph fidelity is not map quality.

Real 2M-control optimization has started. The 2D head ran 64 successful updates,
saved full state, exited, and resumed for another 64. A separate fresh-process
128-update control provides an exact model/optimizer/scaler/sampler/RNG recovery
comparison before the full 15K-update fits proceed. The initial supervisor then
runs 2D, 3D and qualified-pool source-cluster discovery in sequence; it stops on
any failed dependency. Both GPU locks, allocator caps, a separate memory/disk
watchdog and the 150 GiB free-space reserve apply. About 503.6 GiB remains free.
Twenty-six focused CPU checks pass. Full-corpus projection, 4M/12M training,
cluster-aware promotion and map-quality scoring remain pending.

Current state: `gsv:/data/openalex-denseon/20261012T073823Z/initial-training-supervisor.json`;
per-head progress/checkpoints: `gsv:/data/openalex-denseon/20261012T073823Z/training/uniform-2000000/`.

The real-data fresh-process restart comparison passed exactly for model,
optimizer, scaler, pair-sampling generator, CPU/CUDA RNG, update count and AMP
retry count. The supervisor launched the continued 2D fit at 18:20:27 UTC,
with 3D and discovery queued behind it. The first launcher incorrectly resolved
the virtualenv interpreter symlink to the global interpreter and exited before
running any stage; relaunching with the virtualenv path fixed this. The failed
launch remains in the log. Project footprint is approximately 48 GiB, below
the original 80 GiB planning envelope; free space is approximately 504 GiB.

### 2026-10-15 — First map comparison and continued sampling study

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/validation/`,
`gsv:/data/openalex-denseon/20261012T073823Z/sampling-study-progress.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/scaleup-progress.json`.

The initial supervisor completed on October14 at18:30UTC. The uniform2M heads
each reached15,000 successful updates with no AMP overflow retries:2D243.75s,
3D243.84s. Observed whole-device peaks were5.382/5.292GB. Source clustering took
30.04s, assigning23,999,693 qualified candidates to1,024 sampling strata; its
nested2M candidate overlaps uniform by1,925,437 rows. No further GPU stage was
queued overnight: the original supervisor ended after the two fits and discovery.

On October15, exhaustive validation truth was computed over all250K references
for5K queries using float64 dot products of fp32-normalized source vectors.
Complete source-boundary ties at1e-12 share exactly15 units of neighbor mass;
four independent exhaustive CPU witnesses passed. None of these5K source
queries has an expanded rank15 tie. The other5K final queries remain sealed.
Truth construction took2.89s. CPU map scoring uses exact cKDTree distances and
complete fractional map-boundary tie credit at budgets250 and2,000.

Inference precision needed correction before scoring. Original AMP outputs cast
tofloat32 had244,585 unique2D reference coordinates and249,954 in3D. Re-evaluating
the same normalized-fp16 input values with fullfp32 network operations gives
249,999 in both dimensions, exactly accounting for the one repeated reference
vector. RMS coordinate shifts are0.001744/0.001091. Weights and AMP previews are
unchanged; corrected projections are separate immutable artifacts.

| Endpoint | Recall at map budget250 | Recall at map budget2,000 |
| --- | ---: | ---: |
| Supplied2D atlas | 39.932% | 56.671% |
| Uniform2M native2D | 29.037% | 64.235% |
| Uniform2M native3D | 38.780% | 67.665% |

The supplied atlas better preserves tight neighborhoods here; both native heads
recover more source neighbors at the wider budget. At2,000 the2D/3D gains are
7.564/10.995percentage points, family-adjusted95% paired-bootstrap intervals
[6.641,8.511]/[10.070,11.915]. The3D tight-budget difference versus provider is
−1.152points, family-adjusted interval[−2.043,−0.245]. Ten thousand query bootstrap
replicates quantify uncertainty conditional on these weights, not training-seed
variation. Provider fit membership is unknown; this is250K-reference validation,
not full125M retrieval or a final test result. Receipt and preview:
`gsv:/data/openalex-denseon/20261012T073823Z/validation/comparisons/baseline-2m.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/validation/baseline-2m.png`.

Matched500K uniform/cluster pilots are complete. Graph recall is99.857%/99.896%,
with identical model recipe, seeds and3,750-update dose. Cluster minus uniform
is−0.520/−0.613points for2D at250/2,000 and+0.472/+0.631points for3D. This mixed
result does not justify a shared sampler change. A2M confirmation is finishing:
its completed2D arm is lower than uniform by1.099/0.919points. The full decision
waits for both dimensions and uses the rule registered before candidate scores.

The new sampling supervisor selects one nested strategy after confirmation;
the scale-up supervisor automatically continues4M and12M pairs. Each graph is
audited before fitting.4M CAGRA gets27.5GB allocator headroom under the unchanged
30GB whole-device limit.12M uses a separate2M qualification of coarse source
partitions with overlap, local host-memmap nn-descent, exact source-cosine
reranking and identity-deduplicating top15 merge, then an independent12M audit.
This follows the localR0226 graph research rather than uploading a full12M
float32 matrix. The implementation's localAPI was checked against
[the25.02 cuVS source](https://raw.githubusercontent.com/rapidsai/cuvs/branch-25.02/cpp/src/neighbors/nn_descent.cuh).
No12M fit or full-corpus projection is claimed yet. Thirty-one focused checks
pass. Approximately502GiB remains free; the150GiB reserve remains enforced.

### 2026-10-15 15:28 UTC — Uniform retained;4M scale-up starts

The2M confirmation is complete. Cluster minus uniform recall is
−1.099/−0.919percentage points for2D at250/2,000 and−0.507/−0.056points for3D.
The four-contrast family95% intervals are[−1.717,−0.517],
[−1.487,−0.343],[−1.039,+0.027],[−0.521,+0.420]points.2M graph fidelity is
matched at99.844%/99.883%. The largest cohort-macro regression is1.916points.
The registered promotion rule fails, so the shared nested sampler remains
**uniform**. This rejects this reweighting under the current recipe and seed;
it does not establish that every representative-sampling strategy is inferior.
Decision: `gsv:/data/openalex-denseon/20261012T073823Z/selected-training-strategy.json`.

The scale-up supervisor started the4M graph at15:28:30UTC and will proceed
through4M paired30K-update fits, a separate2M spill-graph qualification, then
the12M graph and paired90K-update fits. Any failed prerequisite stops dependent
fits. CPU scoring runs independently of subsequent GPU stages. The larger runs
reuse the exact frozen model/loss/trainer code; only the graph/sampling binding
and row-scaled update count change. Full125M streaming projection remains after
the six-head input manifest is complete.

At15:31:10UTC the4M2D fit launched after graph qualification. The4M graph took
136.57s and recovered99.7396% of exact15-neighbor identities across512 witnesses,
p10 100%, minimum20%. The rare low-recall witness remains a reported tail
limitation even though the preregistered aggregate/p10 gate passes. RMM peak
allocation was26.624GB; the independent device monitor observed20.138GB.
The graph is frozen before optimization; no executing trainer or graph is edited.

### 2026-10-15 22:10 UTC — 4M evaluated; immediate-neighbor gap confirmed

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/validation/comparisons/baseline-4m.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/validation/local-recall-4m/`,
`gsv:/data/openalex-denseon/20261012T073823Z/scaleup-v2-progress.json`.

Both 4M fits finished earlier today: 2D at 15:39:47 UTC and 3D at 15:48:32 UTC.
Each completed 30,000 successful updates. Fit-only times were 486.785/487.393s,
with 6/3 AMP retries; retries replayed the same batch and did not reduce the
successful update count. Observed device peaks were 8.482/8.484GB. The full-fp32
validation projections and CPU scores also completed before the supervisor
stopped on a subsequent graph qualification error.

| Endpoint | Recall within 15 map points | Within 250 | Within 2,000 |
| --- | ---: | ---: | ---: |
| Supplied 2D atlas | 15.116% | 39.932% | 56.671% |
| Uniform 2M, 2D | 3.047% | 29.037% | 64.235% |
| Uniform 2M, 3D | 6.077% | 38.780% | 67.665% |
| Uniform 4M, 2D | 3.721% | 33.024% | 65.659% |
| Uniform 4M, 3D | 7.148% | 41.436% | 67.828% |

Same 5,000 validation queries, 250,000 references and exact source top-15 truth.
Both 4M heads improve the original B250 score over 2M: +3.987/+2.656 points,
family95 intervals [3.256,4.715]/[1.981,3.289]. 4M 3D exceeds the provider at
B250 by 1.504 points [0.476,2.509], while 4M 2D remains 6.908 points lower.
At B2000, the 4M 3D change over 2M is only +0.163 points [-0.441,0.755].
The ladder changes both training support and update count; these differences
cannot be attributed to support size alone. Bootstrap uncertainty is conditional
on fitted weights, not a measurement of seed variation.

In response to the owner's concern about NN quality, a separate diagnostic
contract registered budgets 15,30,50,100,250,500,1000,2000,5000 before calculating
those additional scores. These are post-result diagnostics, not a new prospective
selection criterion. Four fixed queries per endpoint were independently checked
using exhaustive map distances and sorting at every budget. The original B250
and B2000 per-query arrays reproduce exactly. Both 4M maps still lose sharply at
B15: 2D -11.395 points, family95 [-11.977,-10.848]; 3D -7.968 points,
[-8.529,-7.427]. The B15 intervals form their own ten-contrast diagnostic family.
The 5,000 final-test queries remain sealed. PNG and SVG curves are saved in the
diagnostic directory. Broad-region recovery must not be described as immediate
nearest-neighbor preservation.

The pinned provider card documents openTSNE on a reference sample, followed by
placement from ten nearest reference papers. Our mapping uses a shared learned
function; objective/representation differences are plausible explanations, not
established causes. Provider fitting membership is unknown. The high mean graph
recall does not explain the much larger map-level gap, but its rare low-recall
tail remains reported. This is validation over 250K references, not 125M search.

The scale-up supervisor stopped at 15:49:10 UTC: CuPy 14.1.1 does not support
the NumPy `lexsort(axis=1)` call in the new spill graph's candidate merge.
The failed probe, original contract/progress and code snapshot are preserved at
`gsv:/data/openalex-denseon/20261012T073823Z/code-snapshots/scaleup-v1/` and
`gsv:/data/openalex-denseon/20261012T073823Z/training/uniform-2000000/graph-spill-probe/`.
A successor composes stable row sorts to retain identical score/ID ordering.
Three CPU tests pass, including an independent dictionary oracle. A real GPU
check matches NumPy ordering and CPU merges over 512 rows with self/duplicate/
invalid IDs, nonfinite scores and ties. Receipt:
`gsv:/data/openalex-denseon/20261012T073823Z/spill-gpu-compatibility-v2.json`.

The v2 supervisor launched at 22:10:30 UTC, skipping the completed 4M artifacts
and rerunning a separate 2M probe in a new directory. It continues to 12M graph
construction and paired 90K-update fits only after unchanged accuracy/resource
gates pass. All source/model/loss/trainer files used by completed fits remain
unchanged. The new probe selected overlap8 using its measured partition gate;
actual centers and assignments are persisted because GPU atomic centroid sums
need not be bitwise repeatable. About 500GiB remains free, with the 150GiB floor
enforced. Full 125M projections and the Latent Craft package remain pending.

### 2026-10-15 22:42 UTC — Provider implementation traced; local-fidelity experiments queued

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/provider-source/`,
`gsv:/data/openalex-denseon/20261012T073823Z/validation/neighbor-distance-4m/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/local-fidelity-v1/`.

The owner asked how the supplied large t-SNE was made, which prior basemap
findings were missed, and which experiments could improve local fidelity.
Public implementation was located in MaximeRivest/ScholarsReadingList-v2 at
ac1df157e41381aceee7ac5fc25059bd215f807f and srl-search at
fbeec156d6fac6fa7b0c7bc5bea70727d6573d55. Pinned source copies and SHA256 hashes
are retained; no downloaded provider code was executed.

The reference fit uses 291,556 publication records, per-year quotas proportional
to square-root eligible publication volume, openTSNE perplexity30, cosine metric,
PCA initialization, seed0 and a default40 CPU jobs. The pilot evaluates22,500
held-out records separately. The expensive optimization is on the reference
sample. Corpus-scale inference uses nearby references and a fixed placement
rule; it does not jointly optimize125M or204M coordinates. Exact reference IDs
and original fit artifacts are not obtained, so their membership in our test
panel remains unknown.

**Correction to the earlier ten-neighbor statement:** the dataset card and
pilot README describe the old mean-placement rule, k10/tau0.01. The selected
`20261009T190750-tsne-mode` implementation instead uses k30/tau0.05, chooses a
dense group among neighboring reference coordinates, takes three mean-shift
steps, and adds a deterministic W-ID offset scaled by local reference spacing.
The mode-build script sets bandwidth to twice median reference nearest-neighbor
spacing and default jitter to0.25 times local spacing. Fitted reference papers
retain their fitted positions. This finer placement logic was missing from the
earlier explanation; its contribution to our measured gap is not yet isolated.
Primary implementation: [fit](https://github.com/MaximeRivest/ScholarsReadingList-v2/blob/ac1df157e41381aceee7ac5fc25059bd215f807f/citewalk/science/fit.py),
[placement](https://github.com/MaximeRivest/ScholarsReadingList-v2/blob/ac1df157e41381aceee7ac5fc25059bd215f807f/citewalk/science/placement.py),
[mode derivation](https://github.com/MaximeRivest/ScholarsReadingList-v2/blob/ac1df157e41381aceee7ac5fc25059bd215f807f/citewalk/science/derive_mode.py).

Relevant prior findings reviewed against completed results:

- July7 text experiments separated positive memberships from attraction/
  repulsion balance: fuzzy weighting helped local recall under a matched
  repulsion setting, but the benefit shrank with scale and naive weighting
  produced collapse. Later matched Card086 membership and Card089 reciprocity
  continuations did not promote. This is a recipe-dependent lead, not an
  untried guaranteed repair.
- Card011 verified collision-negative mining lost2.638 B250 percentage points
  versus ordinary continuation. Cards082/083 cap/band removals had small effects
  below their practical primary threshold. Repeating these indiscriminately is
  lower priority than isolating placement and dose.
- October5's native3D dose continuation raised B250 from76.615% to77.940% while
  direct overlap fell37.692% to37.137%. Wide-neighborhood recovery is not a
  sufficient local-fidelity objective. The present OpenAlex transfer initially
  inherited only B250/B2000 and changed support and updates together.
- Card087 found substantial encoder-distance deficits at full reference density;
  low exact-ID recall was not explained away by a modest near-tie allowance.
  Our250K-reference scores must not be extrapolated to125M density.

A new CPU diagnostic applies that distance question to the existing OpenAlex
maps. Pooled cosine-distance sums of the direct15 map neighbors, divided by sums
for the true source top15, are provider1.256723,2M2D1.434028,2M3D1.360647,
4M2D1.414032,4M3D1.341609,random1.791474. The fractions within10% of the exact
rank15 source-distance boundary are provider32.547%,4M2D10.080%,4M3D17.625%,
random0.0347%. No zero denominators or map-boundary ties occur. All per-query
IDs and distances are saved. This corroborates a geometric deficit; it is not
a human-relevance judgment, a training intervention, or a full-corpus result.

Two controlled experiments are implemented and prospectively registered:

1. **Placement versus geometry:** identical291,556 qualified uniform training
   anchors, disjoint from all evaluation roles; the same source-neighbor lookup
   serves our4M2D/3D anchor coordinates and a supplied-atlas coordinate control.
   Each chart compares direct projection, k10/tau0.01 weighted placement, and
   k30/tau0.05 mode placement. The mode adaptation omits jitter/clipping and
   supports3D. It is explicitly not an exact provider reproduction or a new
   t-SNE fit. A512-training-query exhaustive source audit gates approximate
   anchor search at99.5% mean recall@30 and p10=100%, with independent CPU
   arithmetic witnesses. CPU scoring uses complete map-boundary tie credit.
2. **Fixed-data dose:** continue each frozen2M15K checkpoint for15K more updates
   at unchanged learning rate, graph, loss, optimizer state and pair sampling.
   Compare2M15K→30K for dose, and2M30K→4M30K for support at equal update count.
   Each dimension first requires a fresh-process64+64 versus uninterrupted128
   update equality check of model, optimizer, scaler, pair RNG and CPU/CUDA RNG.

Primary metric is B15 with B250/B2000 retention and cohort-macro diagnostics;
the full15–2000 curve remains visible. Placement screening requires at least
1pp B15 improvement with positive family95 lower bound, B250/B2000 point losses
no larger than0.5pp, and cohort macro point losses no larger than1pp. Point
guards are not confidence-bounded noninferiority. Test queries remain sealed;
a candidate needs replication before final testing or production replacement.
The provider-chart arm is explicitly an external teacher control. A fresh
matched reference t-SNE fit is a subsequent experiment if the geometry-versus-
placement result warrants it; no distillation or loss sweep is silently launched.

Three independent CPU placement checks pass, covering a scalar oracle,2D/3D,
batch independence, affine invariance and a constant-coordinate control. Both
Python environments load the real entrypoints. Executable copies/hashes are
frozen before the durable worker starts. At22:40:03UTC, worker530570 entered
`waiting_for_12m_gpu_sequence`. It can run after the last12M GPU projection
without waiting for unrelated CPU scoring. Initial execution has a3600-second
wall cap excluding dependency wait, a4GiB incremental storage plan, both GPU
locks, the30GB device ceiling and150GiB disk reserve. No GPU experiment result
is claimed at this entry; the separate distance diagnostic is complete.

The12M graph passed at99.3880% mean recall@15, p10=100%, minimum66.67%, using
spill4 and918.31s; observed device peak4.734GB. Its2D90K-update fit is active.
About499GiB remains free. If offline reference placement wins, its small anchor
index can be used during batch projection while runtime search still uses the
hosted API; it does not require hosting a full125M nearest-neighbor index.

### 2026-10-17 — Completed placement, dose and 12M results reviewed

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/local-fidelity-v1/`,
`gsv:/data/openalex-denseon/20261012T073823Z/validation/local-fidelity-closeout-20261017/`,
`gsv:/data/openalex-denseon/20261012T073823Z/validation/comparisons/selected-six-heads.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/full-projection-inputs.json`.

The scale-up completed October15 at23:22:24UTC with all six original heads.
The local-fidelity study completed at23:34:49UTC, with no errors and750.54s
execution, inside its one-hour cap. The12M90K-update fits took about1462s each.
Both2M continuation fresh-process full-state restart checks passed exactly.
The291,556-anchor search passed at99.8763% mean strict recall@30 over512
independent training witnesses (p10=100%, minimum93.33%), taking16.0s with
1.972GB observed device peak.

All scores below recover source top15 on the same5,000 validation queries
against250,000 references. These are not125M retrieval results. The separate
final5,000 queries remain sealed.

| Map / placement | Within15 | Within250 | Within2,000 |
| --- | ---: | ---: | ---: |
| Supplied2D atlas | 15.116% | 39.932% | 56.671% |
| 4M2D direct | 3.721% | 33.024% | 65.659% |
| 4M2D mode, no jitter | 8.239% | 29.758% | 57.717% |
| 4M3D direct | 7.148% | 41.436% | 67.828% |
| 4M3D mode, no jitter | 11.871% | 39.268% | 61.912% |
| 12M2D direct | 4.803% | 37.063% | 66.519% |
| 12M3D direct | 8.629% | 44.468% | 67.757% |

**Offline mode placement helps immediate neighbors but fails the retention
screen.** Its2D/3D B15 gains are4.5176/4.7227 percentage points, with family95
intervals[4.1619,4.8744]/[4.2900,5.1533]. B250 falls3.2656/2.1680points and
B2000 falls7.9420/5.9160points, exceeding the allowed0.5point loss. The mean
rule also fails. None of the four candidates passes, and no head is replaced.
Mode creates224,460/245,901 unique reference positions in2D/3D (direct249,999).
Complete boundary ties receive fractional credit; omission of jitter is an
explicit experimental choice, not an exact provider reproduction. The same
mode rule on provider-coordinate anchors reaches13.991% B15. This supports
investigating anchor geometry, but unknown external fitting membership still
prevents attributing the remaining gap to t-SNE alone.

**Matching update count removes the observed4M advantage.** Continuing2M
from15K to30K unchanged updates gives3.761%/32.959%/65.447% in2D and
7.091%/41.444%/68.055% in3D at15/250/2,000. The4M-minus2M30K differences are
−0.040/+0.065/+0.212points in2D and+0.057/−0.008/−0.227points in3D. Every
family95 interval includes zero. Extra optimization accounts for nearly all
of the original2M-to-4M improvement on this panel and fitted seed; this does
not establish equivalence or prove that more training data never helps.

The12M heads improve B250 over4M by4.039/3.032points and B2000 by0.860/−0.071.
The3D B2000 change is unresolved. Today's diagnostic adds B15:4M-to12M gains
1.0813/1.4813points, family95[0.8040,1.3580]/[1.1527,1.8053] across four
B15 contrasts. Both still trail provider B15.12M changes support and dose
(90K versus30K), so its gains do not establish a size-only effect.

The new closeout script checks every saved placement/dose recall hash and
mean, verifies all nine placement coordinate hashes, and independently sorts
all250K map distances for four fixed queries plus up to four fractional-credit
queries per map. Both new12M curves pass the same exhaustive witnesses and
exactly reproduce the original250/2,000 per-query arrays. No training or frozen
study scripts were changed. PNG/SVG curves and a diagnostic contract are saved
in the closeout directory above; no new model selection rule is introduced.

The next proposed experiment is a fresh t-SNE fit on the same qualified,
evaluation-disjoint anchors with the same placement/search setup, to separate
anchor layout from placement. It has not been launched. Full125,130,657-row
streaming projection and the titles-only Latent Craft package remain pending;
the six-head input manifest is ready. GPU idle and492.5GiB free at this review.

### 2026-10-17 00:35 UTC — Owner-authorized 24-hour fidelity campaign started

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/`.

The owner explicitly requested the next24hours of experiments to close the
local-fidelity gap, including fresh t-SNE and longer2M training with scores
tracked toward1M updates. The fixed campaign deadline is October18 at00:25:27UTC,
including setup time. No token budget was requested. The active task goal
records the same deadline. Original studies and frozen code remain unchanged.

The primary dose control starts from each existing2M30K checkpoint and keeps
the graph, constant3e-4 learning rate, loss, optimizer/scaler and sampler/RNG
states unchanged. Milestones are50K,75K,100K,150K,200K and every100K through1M
total successful updates.2D and3D alternate at milestones. Each milestone keeps
a full checkpoint, model and full-fp32 evaluation projection. Rolling recovery
checkpoints occur every5K updates. Both dimensions pass new fresh-process64+64
versus128-update equality tests of all saved state. A separate CPU queue scores
the eight15–2000 budgets, cohort macros and exhaustive map-distance witnesses,
then updates live PNG/SVG curves and JSON. Peak selection is development only;
the final5K query set remains sealed.

The original2M fits averaged61.5updates/s; 15K continuations took250.6/251.1s
including projection. The first new segment, concurrent with CPU t-SNE, runs
at57.5updates/s.970K more updates imply about4.7hours per head plus overhead,
roughly9–10hours for both. No prediction of1M-update fidelity is made.

The t-SNE graph uses exactly the earlier291,556 qualified training-only anchors
and stores300 cosine neighbors per anchor. All rows are checked for invalid,
self or duplicate edges; four CPU arithmetic witnesses independently check
exact-source audits. Over512 witnesses, mean strict recall@90 is99.9957%
(p10=100%, minimum98.89%); @300 is99.9193% (p10=99.667%, minimum98%). It took
42.15s with1.972GB observed device peak. The separate CPU environment pins
openTSNE1.0.4 and records all installed versions. Finite output and pickle-resume
50 versus25+25 tests pass exactly for2D FFT and3D Barnes-Hut on a600-row fixture.

The initial CPU queue uses perplexity30, PCA init/seed0,250 early-exaggeration
iterations and500/1000/2000 normal iterations, saving each complete layout for
the same mean10/mode30 held-out placement comparison. It does not fit on any
evaluation reference/query and does not claim reproduction of unknown provider
reference IDs. A fresh3D fit follows2D. Follow-up experiments will be separately
registered against new evidence, rather than modifying an executing release.

Durable supervisor2449591 started00:34:52UTC from the frozen code-v1 snapshot.
At00:35:38, GPU training is active, CPU t-SNE is at600iterations, and the scoring
watcher reports no failures. GPU88% utilization,5.01GiB allocated,489.1GiB disk
free. New storage plan25GiB; whole-device ceiling30GB; disk reserve150GiB;
CPU t-SNE16threads with16GiB host-memory reserve. All workers checkpoint/stop
at the campaign deadline. Full125M projection is outside this research run.

### 2026-10-17 00:40 UTC — First fresh t-SNE layouts close the tight external gap

The new evaluation-disjoint2D p30 fit plus unchanged mode placement reaches
16.3467%/42.1727%/57.4880% at B15/B250/B2000 after250 early plus500 normal
iterations. After1000 normal iterations it reaches16.7000%/41.7476%/57.3400%.
For comparison, the supplied external map is15.116%/39.932%/56.671%; the4M
direct2D model is3.721%/33.024%/65.659%. This is an early development-panel
result, not a final-test or multi-seed claim. The fresh layout closes the tight
provider gap at these points while still sacrificing wide recovery versus our
direct model. It strengthens the case for changing anchor geometry rather than
relying only on placement of the old MLP layout. Exact source/map checks pass.

A separately registered p100 follow-up now waits for both initial p30 CPU fits
to finish, then runs2D/3D with the same anchors, audited300-neighbor graph,
seed0, three saved iteration counts and fixed placement/scoring. Its purpose
is to test broader affinities while preserving local recovery; B15 and the
original wider/cohort guards remain visible. It is explicitly an adaptive
development follow-up, not a new confirmatory test. The GPU1M-update trajectories
continue independently. Plan and worker state are at
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/broad-tsne-contract.json`
and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/broad-tsne-progress.json`.

### 2026-10-17 00:55 UTC — First3D t-SNE result, distance audit and a bounded schedule control

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/distance-initial-2d/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal-contract.json`.

The2D p30 fit completes2,250 total iterations in468.15s. Mode placement scores
16.9084%/41.3213%/57.2627% at15/250/2,000. The first3D p30 checkpoint at750
total iterations scores17.6333%/43.0827%/59.9680%; its mean-placement control
scores13.4907%/38.5147%/59.0040%.3D fitting continues. All scores are development
results on the fixed5K/250K instrument, not independent final-test estimates.

Both2M heads have reached50K updates.2D scores4.1187%/35.2600%/65.9187%,
3D7.8293%/43.3173%/67.9120%. The2D20K-update segment took339.45s fitting,
347.98s including setup/projection. GPU training continues toward1M unchanged.

The new24.52s CPU distance diagnostic covers both50K heads and all three2D
t-SNE mode checkpoints, plus provider and4M controls. It computes expected
source-distance sums under complete fractional map-boundary ties. Fixed full
distance-sort witnesses and up to four tied-query witnesses pass. Provider and
4M no-tie per-query diagnostics reproduce within1e-14. Pooled source-distance
ratios are provider1.256723,4M2D1.414032,4M3D1.341609,2M50K2D1.401209,
2M50K3D1.331993, and t-SNE2D750/1250/2250 at1.245083/1.242055/1.241608.
Fractions within1.1times the true source-k15 boundary are32.547% for provider
and35.440% for the last t-SNE2D layout. Its103 map-boundary-tie queries receive
fractional credit. No undefined ratios or source-optimum violations occur.
This corroborates geometric improvement; it is not semantic relevance.

One bounded learning-rate transfer study is now registered before the100K
parent checkpoints exist. It branches each2M model from the exact100K state,
keeps optimizer moments/scaler/sampler/graph/loss unchanged, and anneals3e-4
to3e-5 over100K successful updates. It compares150K/200K snapshots with the
original constant-rate controls, with a fixed12-contrast family over2dimensions,
2milestones and3budgets. The usual B15/wider/cohort guards apply. Both branch
workers require fresh-process64+64 versus128 full-state equality before their
main runs. These new GPU gates are pending, not claimed passed. CPU parsing
and schedule endpoint checks pass. The dedicated worker waits until both1M
trajectories have completed and exited, then admits independent CPU scoring.
Runtime plan2hours; the campaign deadline remains unchanged.

September11 Card008's gentler finishing gave only about0.25B250 points and
failed promotion on a different arrival/stability task. That negative result
limits this to one DenseOn/local-recall transfer test. No old campaign is
reopened and no broad finishing grid is queued. The new worker is2467498,
waiting on live primary supervisor2449591. No primary or scoring failures;
about489GiB free at this checkpoint.

### 2026-10-17 01:00 UTC — Density stress panel prepared; trajectories remain live

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-2m-v1/`.

A prospective density stress panel now extends the existing250K references
to2M by adding1.75M qualified candidates immediately after the12M training
prefix. It keeps the original5K development queries. All new references are
outside every original nested training support and t-SNE anchor set. No final
query becomes a reference. Preparation verifies the actual12M graph identities
against the qualified prefix. An independent audit matches all2M reference
source IDs and5K query source IDs to the frozen original-truth and qualified
source-ID arrays, with no source-ID overlap. The known duplicate vector family
inside the original reference prefix is retained and requires tie-aware truth.

The registered instrument calls for newly computed exhaustive source top15,
map budgets15/250/2000/16000, and fixed original4M/12M, long2M1M, provider and
p30/p100 t-SNE mode layouts at750/1250/2250 iterations. It tests eightfold
reference density; it is neither an independent fresh-query test nor full125M
recall. GPU admission follows both1M runs and the schedule-control queue.
At this entry only panel preparation and identity auditing are complete;
truth, map construction and scoring implementation/execution remain pending.
The additional storage plan is3GiB within the campaign's disk reserve.

2M2D at75K now reaches4.596%/36.712%/66.517% at15/250/2,000. The3D t-SNE
1250 checkpoint is17.487%/42.648%/59.857%, slightly below its750 checkpoint
despite lower fitting KL; no latest-checkpoint winner is inferred. Primary
training, t-SNE, scoring and both follow-up queue processes are verified live
from their process command lines. No failures;487.5GiB free.

### 2026-10-17 01:24 UTC — Both100K milestones scored; density and multiscale follow-ups queued

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/`.

Both continued2M heads have passed100K updates. At15/250/2,000 candidates,
2D scores5.036%/37.732%/66.540%,3D8.552%/44.452%/67.736%. The2D150K segment
is live. Fitting remains roughly58successfulupdates/s.1M updates per head
means16.384billion pair draws, including1.638billion positive draws from30M
directed training edges:54.6draws/edge in expectation. This changes exposure,
not the number of distinct training rows. The9–10hour continuation estimate
for both heads remains consistent with measured throughput.

The p30 3D fit finishes2,250iterations in1,503.13s, with mode-placement recall
17.358%/42.451%/59.617%, below its750checkpoint at all three budgets. The p100
2D final snapshot is16.545%/42.439%/59.072%; its750snapshot is
15.622%/42.956%/59.292%. Tight and wider quality do not improve together as
fitting continues. All results remain seed0 development estimates; p1003D
is still fitting and the final query split remains sealed.

The density-panel implementation is frozen in
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-code-v1/`.
Its supervisor2507091 waits behind both1M trajectories and the annealing GPU
queue. Fresh processes run exhaustive FP64 source truth, qualified anchor
search only for the1.75M new references, and all six native projections.
CPU t-SNE placement/scoring proceeds independently. Old reference/query
coordinates and lookups are copied unchanged. Every endpoint must reproduce
all original250K per-query scores exactly, then pass independent full2M
distance-sort witnesses. Simultaneous source/map boundary ties and completely
coincident points pass analytic CPU oracles. Main/cuVS imports and frozen panel
identity pass; actual GPU qualification remains pending. No dense full-corpus
vectors are retained; additional storage plan3GiB.

One bounded multiscale affinity experiment is now registered before execution:
P=.5P30(k90)+.5P100(k300), using the two existing normalized joint affinity
constructions on the same291,556anchors. PCAseed0, backends, optimization,
milestones and placement stay fixed. The basis is the averaged-affinity method
in https://opentsne.readthedocs.io/en/stable/api/affinity.html; unlike a single
shared truncation, this control retains each original scale's k. Supervisor
2513102 waits behind p100 CPU fits. Existing independent scorer discovers
its snapshots without changing the frozen original code. Both2D/3D pass exact
coordinate/momentum/gain equality after pickle resume at matched50-step
boundaries. The initial50single-call versus25+25 test differed by2.33e-21 in
2D; this is preserved separately. Different chunk counts perform different
round trips through in-place exaggeration scaling, so general bitwise chunk
invariance is not claimed. The5GiB follow-up plan raises planned campaign
storage to30GiB; the150GiB hard free-space floor is unchanged.

An independent CPU overview watcher2515473 refreshes seed0 tight-versus-wide
PNG/SVG trajectories every minute. Its figures were rendered and inspected.
All primary/follow-up supervisors are verified by live command line; no primary
or scoring failures. About481GiB free. No full125M projection is admitted into
this campaign.

### 2026-10-17 01:37 UTC — Fixed-anchor placement refinement qualified and queued

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-tsne-contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-code-v2/`.

Source inspection identified a factual error in the old openTSNE research note:
new-point placement does not require a learned parametric mapping. The library
can optimize each point independently against fixed anchor coordinates. The
note and the earlier blanket no-transform statement in the original t-SNE
summary are corrected with dated explanations and official API links. This
creates a placement control distinct from both nearest-anchor mode and a
neural head; it does not retrain on evaluation labels or move the anchor map.

The registered candidate uses the earliest saved p100750 layout in each
dimension, initializes from its existing mode placement, and builds conditional
perplexity5 Gaussian affinities from the shared30-neighbor lookup. Learning
rate0.1, exaggeration1.5, momentum0.8, gradient-norm cap0.25, no early
exaggeration and no step-norm cap.2D uses the standard FFT interpolation-disc
restriction;3D uses Barnes-Hut theta0.5. Both anchors and initial points are
translated together for the interpolation grid; exports restore the origin.
This parent choice is adaptive development work, not independent confirmation.

The first real256-reference pilots in both dimensions passed split-batch and
reversed-order comparisons, then failed at checkpoint reload: the library's
PartialTSNEEmbedding lacks the custom pickle state handling of TSNEEmbedding.
The complete failed worker and failure receipt are preserved in
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-attempt-v1/`.
The successor saves explicit coordinates, affinity matrix, optimizer, gradient
parameters and reference-grid state. Both repeated pilots pass exact resumed
coordinate/momentum/gain equality and preserve every anchor coordinate. Batch
comparisons have zero observed difference.2D pilot walltime0.534s;3D115.848s
for the multiple50-step checks. These small-batch timings are not full-corpus
projection estimates. No quality score or final query is used in the gates.

Supervisor2533129 waits after the multiscale CPU queue, then refines all255K
visible points and scores50/250-step snapshots. The fixed12-contrast paired
family compares each candidate with its own mode initialization at15/250/2000.
The placement screen requires1pp B15 gain, positive family95 lower bound and
wider/cohort retention. Separate descriptive retention against2M100K controls
keeps the broader neural-map gap visible. Primary1M training is unchanged.
Additional storage plan3GiB, campaign totalplan33GiB, hard150GiB free floor.

The2D150K direct checkpoint is now5.379%/39.065%/67.012%;3D150K is running.
p1003D750 mode scores17.663%/44.228%/61.201%, versus17.575%/43.736%/60.948%
at1250. No primary/scoring failures. Full125M projection remains outside this
24-hour campaign, and final queries remain sealed.

### 2026-10-17 01:45 UTC — Perplexity tradeoff and cohort concentration measured

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/cohort-initial-v1/`.

The post-hoc diagnostic fixes750 total t-SNE iterations and100K native context,
with provider as a descriptive external comparison. Saved per-query hashes and
all field/decade/type macro means reproduce. A fixed six-contrast family compares
p100 minus p30 across2D/3D and15/250/2,000, using10K paired query bootstraps.
2D differences are−0.725/+0.783/+1.804pp; family95 intervals are
[−1.047,−0.406]/[+0.285,+1.300]/[+1.233,+2.411].3D differences are
+0.029/+1.146/+1.233pp; intervals[−0.237,+0.300]/[+0.701,+1.583]/[+0.726,+1.741].
Thus higher perplexity has a resolved local/wider tradeoff in2D;3D gains wider
recovery while its tight change remains unresolved. These are conditional
development intervals, not training-seed uncertainty or a new test.

Among25 fields with at least20 queries (4,985total), p100750 B15 exceeds the
provider point estimate in19 fields in2D and21 in3D. These counts are descriptive.
The2D decade-macro B15 difference is effectively zero (+0.000147pp), whereas
the3D difference is+2.355pp. Energy has−8.506/−5.287pp2D/3D tight differences
on only29 queries; Earth/Planetary Sciences has−2.265/−0.777pp on103queries.
No new sampler is selected from these noisy subgroup differences. All cohort
counts and metrics, including excluded smaller groups, remain in the JSON.
The field-difference figure is rendered and inspected.

p1003D finishes2,250iterations in1,642.30s. The multiscale2D fit then starts
under live child2542882, while3D native training continues toward150K. The
completed original p1003D worker is not restarted. No primary/scoring failures.

### 2026-10-17 01:55 UTC — Multiscale2D completes; fixed-dose seed replication queued

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-replication-contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/replication-code-v1/`.

Multiscale2D at750/1250/2250 reaches B15 of16.099%/16.648%/16.915% and B2000
58.345%/58.093%/57.956%. At2250, p30 has16.908%/57.263%, so the mixture's
tight point estimate is almost unchanged and wider recovery improves0.693pp.
The remaining gap to native2D's67.012%B2000 is large. Multiscale3D runs next;
no mixture is promoted from this single-seed diagnostic. p1003D's final2250
snapshot is17.536%/43.432%/60.883% at15/250/2000. Native3D at150K is now
8.937%/44.981%/67.728%; primary training continues unchanged.

Eight additional CPU fits are registered for seeds1/2, p30/p100, both dimensions,
all at750 totaliterations. They reuse the exact291,556anchor graph and existing
mean/mode placement. Seed0's saved750snapshots provide the third initialization.
The queue starts after partial placement exits and does not delay GPU training.
The analysis reports every seed's metrics and range; its family6 query-bootstrap
intervals condition on those three fitted maps and do not estimate seed/support
uncertainty. No larger/perhaps better seed0 checkpoint is substituted.

The replication worker retains the exact normalized joint affinity P but omits
redundant neighbor-index/distance objects from checkpoint state. Synthetic512
point comparisons in2D/3D at both perplexities reproduce coordinates, optimizer
momentum/gains and P bits exactly after two50-step chunks, including pickle
resume. This reduces retained bytes without changing optimization. The worker
hash isafef6fb2af569bb8a4f41253fc96f6584603a2fabf28df469eb76d8ca7a1d6ce.
Supervisor2557714 is queued; its10GiB allocation raises the campaign storage
plan to43GiB. Hard150GiB free-disk and16GiB host-available floors are unchanged.

### 2026-10-17 02:21 UTC — Both200K checkpoints scored; nested2M-anchor t-SNE queued

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-code-v1/`.

The unchanged2M trajectories both reach200K successful updates. B15/B250/B2000
are5.496%/39.767%/67.075% in2D and9.477%/45.725%/67.740% in3D. Recent50K
segments take867.49/870.20seconds. The next2D300K segment is active, with no
primary or main-scoring failures. Whole-device use is5,129MiB;477.6GiB is free.
Multiscale3D2250 finishes in1,604.20seconds at17.387%/42.685%/59.980%, placing
its wider recovery between matched p30 and p100. No mixture is promoted.

A support-size follow-up fixes p100/seed0 and uses the exact2M native training
rows, including the original291,556-anchor prefix. All canonical source IDs
match the qualified pool; reference, query and final roles remain excluded.
New300-neighbor affinities and30-neighbor placement search must pass512-witness
recall gates and four independent FP64 CPU witnesses before fitting. The
750/1250/2250 checkpoints in2D/3D will be scored against both250K and2M references.
These reuse development queries; larger support also changes physical source
neighborhood scale, so this is not a pure compute-matched algorithm comparison.

Synthetic512-point p100 controls reproduce P arrays, coordinates, momentum and
gains exactly with compact affinity state, pickle resume, and5-versus25-step
monitoring in both backends. Original-panel extraction has an independent
query-offset oracle; original reference/query identities reproduce exactly.
The initial controller import found that the main venv lacks psutil; the
unlaunched code now uses /proc/meminfo and imports successfully. Full-scale
accuracy, resource and fitting gates remain pending. No GPU stage was run for
this follow-up during admission.

Supervisor2591325 is live and waiting after the density GPU queue. CPU fitting
then waits for seed replication's fit queue and uses one nonrenewable6-hour
window for both dimensions, inside the original24-hour deadline. Scoring runs
independently. Separate large-study namespaces prevent the prior291K scorer
from applying an incorrect lookup. Frozen manifest SHA256:
233714d4000b954605eb64434a37f0bbac763a72e39880e98984ec5e106687dd.

Before launch, the45GiB estimate was corrected in resource-admission-v2.json:
a symmetric2M×300 affinity can retain1.2billion entries, and both checkpoints
plus one atomic replacement must coexist. The65GiB reservation raises the
campaign plan from43 to108GiB; the150GiB free-disk,16GiB host-available and30GB
whole-device limits remain. Prior files and the first estimate are preserved.

Partial placement2D completes250 steps in10.84seconds with15.025%/43.395%/
59.548%, compared with its mode initialization15.622%/42.956%/59.292%. Tight
recall declines while wider recovery increases slightly.3D refinement and the
registered12-contrast analysis are running/pending. Final queries stay sealed.

### 2026-10-17 02:25 UTC — Fixed-anchor refinement fails the tight-recall screen

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-tsne/comparison.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-tsne/curves.png`.

Both250-step placement optimizations complete:10.84s2D and155.21s3D including
checkpoint scoring.3D250 scores17.264%/43.955%/61.244% at B15/B250/B2000,
versus its mode initialization17.663%/44.228%/61.201%. All four candidate
B15 differences are negative with family95 upper bounds below zero.2D50/250
lose0.479/0.596pp;3D50/250 lose0.361/0.399pp. The fixed250-step tight intervals
are[−0.908,−0.286]pp2D and[−0.695,−0.114]pp3D.

2D250 gains0.256pp B2000 ([+0.167,+0.355]pp);3D250's+0.043pp is unresolved
([−0.151,+0.242]pp). Every arm retains its own initialization under the wider/
cohort loss limits but fails the required1pp tight gain. Every arm also fails
broader/cohort retention against the fixed native2M100K context. These are
10K paired-query bootstrap intervals with a12-contrast family, conditional
on fixed seed0/anchors and reused development queries. No arm is promoted.

Both dimensions reach249,999 unique reference positions, versus246,997/247,992
in the2D/3D mode initializations. Only the known duplicate vector remains;
all measured map-boundary ties disappear in the refined outputs. Removing
coincidences did not rescue tight geometry. Curves reproduce saved per-query
means and were rendered/visually inspected. The seed-replication queue starts
p30/2D/seed1 under child2596761 after the placement controller exits its work.

The timestamped runtime forecast extrapolates recent50K training segments to
roughly10:02UTC for both1M fits, excluding future admission/checkpoint/failure
costs. About7.66 serial fitting hours remained at02:23. The overall24-hour
campaign and the new2M-anchor dependency queue remain active.

### 2026-10-17 02:44 UTC — Controlled normalization transfer queued with continuity guard

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-code-v1/`.

The completed placement refinement did not improve tight recall. A review of
the local archive rejects presenting positive reweighting or grouped InfoNCE
as untouched easy wins. Card024's learned contrastive normalizer improved B250
on300K DINO2D but failed continuity; Card034 grouped InfoNCE lost3.65–4.07pp
B250. The [primary contrastive study](https://arxiv.org/html/2206.01816v2) supports
an objective-family connection, not a guarantee for our capped/fog-weighted
neural pipeline. A bounded DenseOn transfer is now registered rather than
silently changing the active1M runs.

Six new branches use the exact200K parent checkpoints,2M support, original
model moments/scaler/RNG, batch16384 with1638 positives and14746 noise slots,
and100K further successful updates. Both dimensions compare plain BCE(qhat),
fixed BCE-logit(log(qhat)-beta), and the same learned-beta objective. All new
arms remove fog/tanh capping and use exact uniform ordered nonself noise via
an N-1-tail bijection; genuine graph neighbors may also occur as noise. Fixed
and learned beta both start0, so initial losses/model gradients match exactly.
The learned scalar uses AdamW LR0.001, zero decay and no clipping; the model
keeps LR3e-4 and norm clipping1. Its relation is beta=logZ+log(m)-log(N*(N-1)),
with actual fixed m=9.002442002442002. No scalar clamp or dose retuning is allowed.

Only learned_logit at300K is a candidate. It must gain at least1pp B15 with a
positive family95 lower bound against plain BCE, fixed-logit and the existing
constant300K practical control. B250/B2000 losses must stay<=0.005, all8-budget
field/decade/type macro losses<=0.01, and continuity loss<=0.005 against every
control. The family24 covers2dimensions×3controls×four metrics, using10K paired
query bootstraps.250K snapshots are descriptive. No final queries or production
promotion are authorized by a successful development screen.

New CPU qualification passes independent loss arithmetic from zero to far
separations, endpoint and beta finite differences, exact fixed/learned initial
model-coordinate gradients, positive/noise identity, bijective nonself sampling
and RNG replay. Continuity uses source-k mass and expected integer-rank penalties
across complete map ties, normalized by k*(2*N-3*k+1)/2 for N references with no
query-self candidate. Analytic perfect/worst/all-coincident/simultaneously tied
source-and-map examples and random full-distance oracles pass. Both real200K
maps pass four independent all-reference witnesses: continuity0.944717/0.955396,
CPU0.607/1.923s2D/3D. These are pre-fit metric checks, not objective outcomes.

Supervisor2622753 is verified live, waiting after the large-anchor GPU preparation
queue. Frozen manifest SHA256 bf7205f59ee45a97112e6efa06384a22aa3b0f9ae40a04f49f727b48bd8f1868.
Before production, each arm must pass fresh-process64+64 versus128 full-state
replay (including beta optimizer), frozen-scalar/activity checks, and matching
sampler advancement. A forecast from all six measured canaries must admit the
entire600K-update program under one4-hour elapsed window, including setup and
failed attempts. CPU scoring runs independently. The8GiB allocation raises the
campaign plan to116GiB;472.9GiB is free, with150GiB disk/16GiB host/30GB device
limits unchanged. No new GPU experiment has run at this admission point.

All four seed1 t-SNE fits complete at750iterations. B15/B250/B2000 are
16.437%/42.306%/57.965% (p30/2D),15.584%/42.511%/58.819% (p100/2D),
17.603%/42.996%/59.768% (p30/3D), and17.654%/44.150%/61.329% (p100/3D).
The perplexity tradeoff has the same direction as seed0; seed2 is now running,
and the fixed three-seed comparison remains pending. Native2D has passed286K
updates with no primary/scoring failures. The original campaign deadline stays
October18,00:25:27UTC.


### 2026-10-17 03:01 UTC — Prioritize explanatory comparisons before further constant-dose training

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/priority-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/priority-code-v1/`.

The owner questioned whether the experimental plan was too narrow and whether
1M updates justified the effort. The queue had multiple scientific directions,
but unnecessarily made both1M trajectories a prerequisite for the GPU follow-ups.
At this review,2D300K was complete;3D was between200K and300K. In2D,
B15 rises from5.036% at100K to5.496% at200K and6.0253% at300K;
B250 reaches40.6453% andB2000 reaches67.2053% at300K. This is continued
improvement, not evidence of a plateau. It also does not justify extrapolating
to provider-level15.116% tight recall. The latest2D100K segment took1740.28s;
700K more updates in each dimension would cost6.77 GPU fit hours before
startup/projection overhead.

Registered an explicit scheduling amendment, preserving the original contracts
and all scientific workers. Finish both300K milestones, verify their checkpoint,
model and projection hashes, ask the original supervisor to checkpoint/exit,
and require actual supervisor and observed child exit before reusing the GPU.
A possible next-segment race is preserved in the rolling checkpoint; no
completed result is overwritten and no interruption is a scientific failure.
The four superseded waiting supervisors had no children and were stopped only
after checking their PID generation and exact command. Their prior status files
were copied into the amendment directory. Successor supervisor PID2644812
was launched at03:00:48 UTC and is waiting for the matched300K handoff.

The new order is unchanged annealing canaries/fits; registered density source
truth and anchor lookup;2M-anchor graph preparation; then large t-SNE CPU fits
and normalization GPU experiments concurrently. The early density scorer may
score available t-SNE endpoints. The original native1M projection stage is
explicitly deferred; it is not required by the independent t-SNE fit or source
truth. Further constant-dose training awaits a recorded evidence-based review.
One million remains a possible upper endpoint, not a mandatory milestone or
an asserted useless experiment.

Syntax and real live/stale PID-generation checks passed. Admission correctly
refuses to proceed before the handoff receipt. Hashes of13 training, graph,
objective, continuity and scoring workers exactly match their qualified original
bundles. Restart/resource gates and the six-arm normalization contrasts remain
unchanged. The large t-SNE6h CPU and normalization4h GPU windows are not reset.
This is development-driven allocation after inspecting existing curves;
no fresh statistical confirmation or final-query access is claimed. The actual
300K handoff and subsequent device checks are still pending at this entry.


### 2026-10-17 03:12 UTC — Three-seed results, cohort monitoring and fixed300K density controls

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-replication/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-cohorts-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-300k-v1/`.

All eight additional t-SNE fits and the registered comparison completed at03:04.
At750 iterations, mean15/250/2,000 recall across PCA seeds0/1/2 is:

| Fit | Within15 | Within250 | Within2,000 |
| --- | ---: | ---: | ---: |
|2D p30|16.408%|42.282%|57.864%|
|2D p100|15.608%|42.718%|59.066%|
|3D p30|17.620%|43.043%|59.891%|
|3D p100|17.657%|44.248%|61.303%|

For p100 minus p30,2D tight difference is−0.7996 percentage points
(conditional family95 interval−1.0371 to−0.5631); wide difference is+1.2018
(+0.7434 to+1.6470).3D tight difference is+0.0376 (−0.1912 to+0.2612),
while wide difference is+1.4120 (+1.0173 to+1.7945). All seeds have the same
point-difference directions. These family6 paired-query intervals condition on
the three fitted seeds, shared anchors and reused5K queries; they do not estimate
new-seed or new-support uncertainty. The separate audit verifies all12score
and per-query hashes, reproduces the saved5000x3x2x3 contrast tensor exactly,
and checks all seed means and contrasts. Seed-sensitivity figures were inspected.

A read-only cohort/continuity watcher (PID2650042) now follows all constant-dose
milestones. Its initial13checkpoint analysis passes: both30K5000x8recall arrays
reproduce exactly; all original cohort macros match; weighted cohort means
recover global means; four exhaustive continuity witnesses pass per snapshot;
and both200K continuity arrays exactly reproduce the prior diagnostic.
Continuity is0.944742 at2D300K versus0.943678 at30K, and0.955396 at3D200K
versus0.956490 at30K. Tight recall is positive relative to30K in23/25eligible
2D fields and25/25eligible3D fields. Wider recovery has losses in some cohorts;
these are descriptive points with counts, not significance or new sampler claims.
The macro curves and field plots were inspected.

Corrected a monitoring-only metadata error with a new frozen overview worker:
the JSON contained all available t-SNE seeds, while the old scope claimed every
trajectory was seed0. Plots already filtered t-SNEseed0. The new scope explicitly
distinguishes all-seed JSON, seed0 t-SNE figures, and one native trajectory per
dimension. The old watcher exited, its last outputs were archived, and PID2651228
runs the successor. Shared t-SNE records are unchanged. Scientific scores and
fits were not edited.

The new density supplement fixes both native controls at300K, plus the supplied
atlas, on exactly the existing2M-reference panel. Its separate namespace retains
the original1M endpoints. Projection reuses the FP32/quantized-input procedure,
copies all old reference/query coordinates, checks four newly projected rows
across batch shapes, and the scorer requires exact original-prefix per-query
recall plus exhaustive dense witnesses. The2D300K loader and import/syntax checks
pass; actual GPU and scoring qualifications remain pending. A600s projection
cap and0.5GiB extra allowance bring the total planning allowance to116.5GiB.

A recorded successor to the still-waiting priority controller adds this projection
before large-anchor graph preparation and starts a separate CPU scorer. Original
annealing, large-fit and normalization controllers continue from their unchanged
frozen bundle/manifest. Former priority PID2644812 had no children, exited after
identity-checked SIGTERM, and PID2657183 now waits for the matched300K handoff.
No training loss, source selection, final-test role, or existing result changed.


### 2026-10-17 03:21 UTC — Matched300K scored; process-exit observation recovered; annealing checks active

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/priority-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/priority-code-v3/`.

Both fixed300K models are complete and scored.2D15/250/2,000 recall is
6.0253%/40.6453%/67.2053%;3D is9.7240%/46.0133%/67.9693%. Last100K fit
segments took1740.28s/1686.57s. Continuity is0.944742/0.955068, corresponding
to+0.001064/−0.001422 relative to30K. All saved per-query hashes, recall means,
map witnesses and continuity witnesses pass the matched300K audit. The watcher
has picked up the new3D checkpoint automatically.

The priority observer failed at03:17:11 when the completed3D child had not yet
been reaped and therefore had an empty command line. It raised an unexpected
child-identity error before signaling the original supervisor. The failed frozen
v2controller, stack trace and status were preserved. Both300K receipts and
checkpoint/model/projection hashes were verified, then the actual original
supervisor received SIGTERM and all its children exited. The next2D400K segment
had briefly started; its accepted1,620extra updates remain in the atomic rolling
checkpoint (301,620total).3D rolling state is300,000. The fixed300K checkpoint
files and reported comparison models are unchanged; no400K result is claimed.

A new observer reproduces the original unreaped-child failure, ignores verified
zombie/reaped exits, rechecks live PID generations and commands, rejects an
unrelated live process, and refuses to treat persistently ambiguous observations
as terminal. Twelve real short-lived process transitions (301observations) pass.
Scientific workers are unchanged. Supplemental density workers are explicitly
pinned to theirv2bundle; annealing/large/normalization controllers retain their
v1manifest bindings. The recovered controller (PID2670295) verifies the original
primary's terminal child return codes and saved300K hashes before admission.
The handoff receipt was published at03:19:48, and the restart checks are active
under annealing supervisorPID2670299. At03:20:48 the2Dfull128-update witness
was confirmed live asPID2671611 after both split-process stages had exited.

The handoff audit records rolling checkpoint hashes and validates every downstream
manifest binding. This was an orchestration-observation failure, not a failed fit,
changed objective or reason to discard previous measurements. Final queries
remain sealed and the24h campaign continues under the revised priorities.


### 2026-10-17 03:33 UTC — Literature update and primary-source qualifications

**Machine:** GSV. **Assets:** `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-openalex-local-fidelity.md`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0272-fit-sne.md`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0273-parametric-tsne.md`.

The user requested ongoing literature-library updates during this campaign.
A duplicate/number check found no standalone FIt-SNE or original parametric
t-SNE notes. Added0272/0273 from primary papers and updated the index to274
summary files. The new review maps literature to the admitted experiments and
preserves counterevidence from Card024/Card034 and the Card094 support factorial.
It distinguishes joint coordinate fitting, fixed-anchor placement, neural KL
training, fixed-teacher regression and alternating coordinate/head optimization.

Rechecked the contrastive paper's binary symmetric k15 graph, LR-annealing
argument, larger-noise experiments and parametric sampling. These do not establish
that missing fuzzy weights cause our OpenAlex gap. The fixed/learned-logit
comparison isolates scalar learning; comparison against the original practical
recipe also removes the cap and geometry-dependent extra weight and changes
self-pair handling. No paper is presented as having validated those adaptations.

Existing0199/0209/0221 notes now record these limits;0033's journal date is
corrected to2024 from the primary journal record, and0002's blanket >500K
runtime warning points to modern FFT acceleration. The guide links the current
OpenAlex review while preserving earlier program history. All33 relative links
in the new/updated notes resolve; summary count and new identifiers pass checks;
changed literature/guide files pass whitespace validation.

Both2D/3D annealing full-state restart checks passed. PID2674341 was verified
as the intended2D150K worker, at136,210total updates at03:32:58 and61.86updates/s.
The revised controller has no recorded stage failures. Free disk at03:29 was
468.31GiB. No new quality result, final-test use, frozen-worker edit or GPU
queue change was introduced by this literature work.


### 2026-10-17 03:42 UTC — First annealing checkpoint and training-affinity diagnostics

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-2d-150k.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-numerics-v1/`.

The2D150K cosine branch completes50K additional updates in808.63fit seconds
(815.95segment seconds), with49cumulative AMP retries and5.378GB peak device
allocation. Both full-state restart checks passed. Recall at15/250/2,000 is
5.7280%/40.0507%/67.2040%, compared with5.3787%/39.0653%/67.0120% at the
same constant-LR dose. Paired differences are+0.3493/+0.9853/+0.1920percentage
points. Family12-adjusted tight interval is[+0.0467,+0.6629]points; the minimum
cohort-macro difference is−0.000628. Retention checks pass but the required
one-point tight improvement fails. Artifact hashes, per-query means/deltas and
all exhaustive map witnesses pass a separate interim audit.3D150K worker
PID2693016 was confirmed live; both200K branches remain queued.

A separately frozen CPU diagnostic verifies graph/anchor/qualified-training
identities, computes all291,556conditional affinity rows at p30/p100, and replays
joint marginals, symmetric15 support mass and12individual probabilities against
each completed saved fit. Independent entropy and reverse-edge support oracles
pass. Conditional mass in the closest15 is70.6334%/46.9352%; the closest1 gets
21.4622%/11.9621% versus6.6667% in a uniform15 illustration. Joint mass outside
the same anchor graph's symmetric15 support is26.1135%/49.2980%. The average
rank needed for90%conditional mass is45.58/163.56. The native2M graph uses a
different population, so these results do not isolate its source of error.

The installed openTSNE1.0.4 solver squares the supplied cosine distances. Its
machine-epsilon term in the unnormalized entropy computation produces44p30
rows with >1%relative perplexity error, max45.736rather than30. No p100 row
crosses1%; its maximum is100.0429. A separate numerical follow-up reconstructs
the raw entropy calculation and tests exponent centering, which preserves the
normalized Gaussian at fixed precision in exact arithmetic. All93p30 and20p100
independent scalar witnesses pass. Centered target errors stay below1e-8relative.
Mean conditional total variation is4.525568e-6/6.400251e-10; this bounds the
symmetrized joint perturbation but not coordinate or retrieval changes.

Both CPU processes had exited with verified complete receipts. Costs were8.405and
6.961seconds; stored artifacts total84.75MiB before small audit receipts. Their
0.25GiB cap raises the registered planning total to116.75GiB. Free disk was
468.06GiB at numerical admission, and the150GiB/16GiB disk/host floors passed.
Frozen code manifests are6b6c5da54540f983e68d4509cddcfb04633da422f452128abd1f50bd47cf5e0a
and22fc435df262b9d766130996b7c53af3bef1b28b4f4f5ddeac97029657a8a1bb.
Both saved-output audits pass; the support figure was visually inspected.

No completed fit, queued scientific worker, or final-test role changed. The
literature review and openTSNE note record this as an implementation observation,
not a result of the paper or an explanation established for the OpenAlex gap.
Weighting and support should be separated in a later test if objective/coverage
results justify one; no automatic positive-weight sweep has been launched.


### 2026-10-17 04:01 UTC — Training-query diagnostic and second annealing checkpoint

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/training-generalization-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/training-generalization-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-3d-150k.json`.

A four-thread CPU pilot measured about15K rows/s for both fixed300K heads,
forecasting132.1/130.5seconds for each2M projection. Eight saved GPU-coordinate
witnesses pass1e-5absolute/relative tolerance. A separately frozen diagnostic
then registered512 uniform training probes and512 uniform development probes
before scoring. Common references are the original2M training set excluding
all512training queries (1,999,488rows); final queries remain excluded.

Exact FP64 source truth over FP32-normalized original half vectors takes40.23s.
Four independent source witnesses pass, as do eight exhaustive map witnesses
per dimension and fractional-tie toy controls. CPU projection takes141.75/140.12s.
Training/unseen B15 recall is1.6276%/1.2891% in2D and3.8542%/3.6849% in3D.
B2000 is53.1901%/53.5156% and60.6120%/60.1823%. All eight adjusted intervals
for unseen-minus-training include zero; tight intervals are[-1.0515,+0.3385]
and[-1.3542,+1.0417]percentage points. This is not equivalence evidence.
The panel differs from both the main250K and queued all-unseen2M references.

The original source graph recovers99.8698% of exact neighbors for these512
training probes (p10=1, minimum=.933333). Removing query rows excludes3of7,680
original positive edges. A separate audit binds the graph, identities and truth
and saves all512query scores. The tight deficit is present on training points
with a high-recall graph; generalization alone does not explain it. Objective,
finite optimization and network restrictions remain unresolved.

The worker exited at03:56:00 after344.17seconds, without a CUDA context, with
15.968GiB peak RSS and53.985MiB retained including audits. Frozen manifest is
151be5746f86e05348ebacd25a9eab5ea04530a2226590d7f3c944c385a03846.
Artifact/identity/seed/mean/contrast checks and independent family8 bootstrap
replay pass; the figure was inspected. The additional0.5GiB cap raises planned
campaign storage to117.25GiB. GPU queue and scientific workers are unchanged.

3D150K cosine annealing completes in810.49fit seconds. Recall15/250/2000 is
9.3747%/45.8267%/67.6320%, versus8.9373%/44.9813%/67.7280% at constant LR.
Differences are+0.4373/+0.8453/−0.0960points; the tight family12 interval is
[+0.0935,+0.7813]points. Broader/cohort point guards pass, but the one-point
practical tight-gain threshold fails. Both150K audits pass. At04:01 the2D200K
workerPID2712140 is live;3D200K remains queued.

The literature review and auxiliary-coordinate note now retain the corrected
September8 negative (alternating deployed head0.4391B2000 versus direct0.8596).
That prior experiment did not independently score the free-coordinate layout.
No repeat distillation or new auxiliary-coordinate fit is admitted by this update.


### 2026-10-17 04:08 UTC — 2D annealing endpoint and a shared-lookup control

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/interim-audit-2d-200k.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-anchor-placement-2m-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-anchor-placement-code-v1/`.

2D cosine annealing reaches200K. Recall15/250/2000 is6.3960%/41.5733%/67.3573%,
versus5.4960%/39.7667%/67.0747% at the same constant-rate dose. Differences are
+0.9000/+1.8067/+0.2827percentage points; family12 intervals are
[+0.5700,+1.2300], [+1.2800,+2.3618], and[−0.1933,+0.7636]points. The minimum
cohort-macro difference is+0.003079. Retention guards pass; the registered
one-point tight-gain threshold narrowly fails. No threshold is changed after
seeing this result. The last50K updates take824.08fit seconds,833.62segment
seconds, with67cumulative AMP retries and5.378GB peak device allocation.
Checkpoint/model/projection hashes, per-query means/deltas and exhaustive map
witnesses pass.3D200K is active asPID2731826.

Registered a separate CPU control using the fixed300K native2D/3D coordinates
of all2M anchors, with the exact same qualified source lookup and mode rule as
the forthcoming2M-anchor t-SNE fits. This separates changes from a larger offline
lookup from changes to the anchor layout. It uses the original250K and nested2M
reference panels, retaining all5Kdevelopmentqueries, and compares against the
fixed300K direct maps. Fourteen paired contrasts cover15/250/2000 on the small
panel and15/250/2000/16000 on the dense panel, with10K shared query resamples and
family14 correction. It is descriptive evidence, not a new promotion rule.

Input identities, parent models, CPU coordinate audits, metadata and source truth
are bound before scoring. Preflight computes full2M spacing, checks independent
scalar placement witnesses and exact chunk/order invariance, and passes source/
map fractional-tie controls. Bandwidths are0.00687813862/0.02462547620. A2048-row
pilot forecasts45.38/45.90seconds of placement; the complete forecast with1.5×
headroom and300seconds overhead is436.91seconds. No quality score is computed
in preflight. Native anchor coordinates use the prior CPUFP32 projection with
GPU witnesses within1e-5; no claim of bitwise GPU inference is made.

Frozen manifest9961a26f84b095f57c593ffceac533fb4cb460a9a8ff8b447832748f841387f5
contains13files. Contracte22e400ec4ece1cc2c52eee076e69b8dec33c78c49143df990317977df6cd8ff
precedes the preflight and future full-panel scoring. PID2734686 was launched at
04:07:09 and waits for the qualified shared2M lookup, dense source truth and
both direct300K dense score receipts. It uses four CPU threads, no CUDA context,
a1,800-second active cap,8GiB RSS cap and0.5GiB storage cap. Admission had
467.60GiB free disk and112.22GiB available host memory; total planned campaign
storage is117.75GiB. Existing GPU/scientific workers and final-test roles remain
unchanged. An auxiliary-coordinate or distillation repeat is not admitted.


### 2026-10-17 04:17 UTC — Continuity supplement and NeuralTSNE source review

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal-continuity-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal-continuity-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/literature-source/neuraltsne-9dd785b/`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0274-neuraltsne.md`.

Registered supplementary continuity for allfour150K/200K cosine checkpoints,
after inspecting recall through2D200K/3D150K and before computing new continuity.
The same complete-tie rank metric and disjoint-query normalizer used for constant
training are reused unchanged. Controls are the existing audited same-dose
continuity arrays; each new map requires four independent full-reference rank
witnesses. Field/decade/type macros remain descriptive. The supplementary family
contains four paired contrasts,10K query resamples,seed2026101721,even at interim.
It does not modify the original annealing promotion criteria.

Frozen manifestb5e32f8fece2ac6a6fadd5236ea49aaafabaf3f655b376027c47b29300e8d757
contains11files; contract8a694391378d0e11d5f6f1229fc3c97622a91f93dbedfc7357c569411658dffc
precedes the new measurements. PID2740077 computes three available checkpoints
in2.815active seconds and waits for3D200K. Interim2D200K continuity is0.9463532
versus0.9447171, delta+0.0016361, family4 interval[+0.0002840,+0.0030473].
2D/3D150K differences are+0.0006302/+0.0002831 with intervals containing zero.
The active cap is600seconds,4CPU threads,4GiB RSS and0.05GiB new storage; total
planned storage is117.80GiB. Final queries and GPU queue remain unchanged.

A primary-source search found a missing standalone NeuralTSNE note. Added0274
and updated the index to275 summaries. The2025 paper provides a modern neural
KL implementation and molecular examples; it does not establish OpenAlex-scale
neighbor fidelity. A source-only review pins commit9dd785b583935ea0abf5226a0e297619fd7ee552
(July6,2026), retaining four implementation files and their MIT license with
hashes. No external package was imported, installed or executed.

The supplied loader fixes batch membership; the module's shuffle permutes samples
and probabilities within that batch. Its cached probability tensor has N×batch
entries on the selected device; exaggeration can clone it. At batch1000float32,
the cache alone is7.45GiB for2M or44.70GiB for12M training rows. A uniformly
partitioned2M set places a particular source neighbor in the same1000-row batch
with probability999/1,999,999≈0.05%. These are source-derived calculations,
not package benchmarks. The inspected kernel fixes one Student degree of freedom,
and source affinities use squared Euclidean distances. This is an implementation
reference for a possible graph-aware adaptation, not an admitted new GPU run.

Existing DREAMS and compressibility notes were found by duplicate checking and
updated with verified TMLR2026 and ALT2026 publication metadata. Direct OpenReview
access returned a browser challenge; DREAMS journal status was corroborated by
the authors' arXiv journal-reference record. The information-theoretic limitations
remain qualified; no empirical OpenAlex ceiling is claimed. All286 local links
checked across the index and touched notes resolve,0274 is unique,0170 remains
unassigned, and changed literature files pass whitespace checks.


### 2026-10-17 04:22 UTC — Annealing complete and density preparation released

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal/schedule-comparison.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/anneal-continuity-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-2m-v1/source-truth/result-audit.json`.

Both100K→200K cosine continuations and allfour150K/200K checkpoints complete.
The final3D200K recall15/250/2000 is10.2240%/46.4973%/68.0867%, versus
9.4773%/45.7253%/67.7400% for the same-dose constant control. Differences are
+0.7467/+0.7720/+0.3467percentage points, with family12 intervals
[+0.3878,+1.1082], [+0.2800,+1.2627], and[−0.0669,+0.7645]points. The minimum
cohort-macro difference is−0.003540. Last-segment fitting takes809.98seconds
(817.33total),68cumulative AMP retries and5.380GB peak device allocation.

2D/3D200K tight gains are+0.9000/+0.7467points. Allfour checkpoints pass the
registered broader/cohort point-retention checks; none reaches the one-point
practical tight-gain threshold. Neither threshold nor scope changes. The200K
cosine endpoints also exceed the300K constant point estimates at15/250/2000;
that cross-dose observation is descriptive, not a newly registered contrast.
Combined annealing fitting cost is3,253.17seconds (54.22minutes), excluding
restart gates and other setup. All checkpoints/model/coordinate/per-query hashes,
means/differences and exhaustive map witnesses pass; an independent family12
bootstrap replay matches the final comparison.

Supplementary3D200K continuity is0.9559392 versus0.9553962, delta+0.0005429
with family4 interval[−0.0005008,+0.0015310]. Only the2D200K continuity
improvement has an adjusted interval wholly above zero. Allfour supplementary
receipts, parent bindings, rank witnesses and an independent family4 bootstrap
replay pass. The CPU supplement uses4.683active seconds. The combined schedule
figure displays all four checkpoints and their distinct interval families and
was visually inspected; it adds no continuity gate to the original experiment.

Annealing supervisorPID2670299 exits successfully at04:19:05. The priority
controller verifies actual process exit and launches density truthPID2750799;
that process exits successfully, followed by291,556-anchor lookupPID2751640.
The exact2M-reference source truth takes11.736scan/validation seconds and
34.358seconds including recorded preparation, with17.353GB peak device use.
Four independent CPU witnesses pass on both the full panel and old250K prefix.
All5K source-mass, boundary-monotonicity and retained-prefix memberships pass
an independent output audit. Mean top15mass remaining in the old250K prefix is
12.5347%;681queries have none. Mean boundary cosine rises0.45330→0.52261,
median increase0.06491. This is a changed neighbor population, not a map score.

The291K lookup also exits successfully; its final progress reports all1.75M
added references searched in77.89seconds. At04:21:36 fixed300K dense projection
PID2753804 is active. The original1M-specific projection remains deferred.
The2M-anchor preparation and normalization remain downstream in the existing
queue. Native-anchor placement waits for those shared lookup/control receipts.
Final5K queries remain sealed; no full125M projection is performed.


### 2026-10-17 04:36 UTC — Dense scores audited; larger lookup and native placement complete

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-result-audit-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/preparation-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-anchor-placement-2m-v1/result-audit.json`.

The fixed300K dense controls and all12 original291,556-anchor t-SNE snapshots
are scored. A separate17.37-second audit verifies all15 map/score/recall hashes,
metadata/source joins, means and cohort macros, original reference/query coordinate
identity, and independently replays the recorded exhaustive distance witnesses,
including fractional-credit cases. The original250K per-query recall replay is
exact for all maps. The original19-endpoint density plan remains incomplete:
its4M/12M and1M native projections are deferred, and the supplied control lives
in the separate fixed300K supplement. No original completion receipt is changed.

| Dense-panel map | Recall15 | Recall250 | Recall2000 | Recall16000 |
| --- | ---: | ---: | ---: | ---: |
| Supplied2D atlas | 10.3067% | 35.0640% | 51.0720% | 64.4653% |
| Native2D,2M training,300K updates | 1.5173% | 17.1533% | 51.5467% | 74.8840% |
| Native3D,2M training,300K updates | 3.3440% | 26.3293% | 57.6600% | 75.8827% |
| t-SNE p30,2D,750 iterations | 11.7434% | 37.2293% | 53.5480% | 65.9827% |
| t-SNE p100,2D,750 iterations | 11.3325% | 35.7673% | 53.5022% | 66.7640% |
| t-SNE p30,3D,750 iterations | 13.1219% | 39.0230% | 54.4573% | 68.0600% |
| t-SNE p100,3D,750 iterations | 12.7857% | 38.9320% | 55.1347% | 68.9320% |

The table and inspected PNG/SVG show the earliest common t-SNE snapshot, not
post-hoc best checkpoints. Every score uses the same5K development queries;
source top15 is recomputed over2M references. Fixed250-point recovery now favors
the provider over both direct native maps, whereas the original250K panel had
40.65%/46.01% native versus39.93% provider. At the same0.8% reference fraction
(2K old,16K new), direct native recovery remains higher than the provider and
these t-SNE placements. These observations support explicit density reporting;
they are not a new independent test or a full125M estimate. Provider fit
membership remains unknown. No inferential family is added to this descriptive
stress test.

The fixed300K added-reference projection costs9.05seconds after GPU admission,
27.19total, with1.354GB peak device allocation. The291K-anchor density lookup
costs95.38total seconds (78.06search stage),1.972GB peak, and512-query strict
recall30 mean0.999219/p10=1/min0.9333. Its old prefix/query lookup is byte-exact;
a separate hash/prefix audit passes.

The2M-anchor graph and evaluation lookup finish in472.24seconds,441.27after
GPU admission, with13.870GB peak device use. Graph recall@90/@300 means are
0.999631/0.997689, p10=1/0.993333, minima0.944444/0.92. Placement recall30
mean0.997982,p10=1,min0.733333. Both registered512-query gates and four CPU
FP64 witnesses per search pass. A separate audit checks every artifact hash,
all graph row ranges/sorted distances/no-self edges, all placement row ranges
and sorted similarities, and native2M anchor identity/evaluation disjointness.
The CPU2D fit starts after actual GPU-child exit; normalization restart checks
then acquire the GPU. No large-fit quality result exists at this update.

The fixed-native-geometry2M-anchor mode control completes in106.71active CPU
seconds, using839.65MB peak RSS and41.65MB stored before summary. Placement
itself takes47.54/46.63seconds for2D/3D. On the original250K panel, tight recall
rises6.0253%→7.1180% and9.7240%→12.5707%, but B2000 falls5.4693/4.6347points.
On the dense panel, tight recall rises1.5173%→7.3859% and3.3440%→9.9053%;
family14 intervals for the gains are[5.4798,6.2775] and[6.1120,7.0280]points.
Dense B16000 falls5.0053/3.6547points. All14 intervals preserve the corresponding
sign. This control isolates offline lookup/placement on fixed native geometry;
it does not establish a better training objective or satisfy broad retention.
Independent scalar witnesses on the new lookup, all four panel scores and
exhaustive map witnesses, means/macros, parent bindings and a family14 bootstrap
replay pass. Final5K remains sealed and no full125M projection is performed.

### 2026-10-17 04:36 UTC — Partial native-mode movement registered

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-code-v1/`.

The full-placement outcome motivates one inexpensive follow-up: fixed alpha
0.25/0.5/0.75 movement from direct native300K coordinates toward their2M-anchor
mode placements, identically for every reference and query. Arithmetic is FP64,
serialized FP32; no alignment or jitter. Both endpoints are already inspected;
all intermediate-alpha scores are unmeasured at registration. This is an adaptive
development experiment, not independent confirmation. Prior September DINO/Jina
coordinate blends failed quality/movement guards, while a targeted1% two-head
blend repaired a different activation-collapse population; neither implies this
intervention will pass.

The six candidates retain the original8 and dense4 recall budgets and original
source-k15 continuity. The registered48-contrast family contains three original
recall budgets, four dense budgets and one continuity metric per candidate;
10K shared paired-query resamples,seed2026101722. A descriptive screen requires
at least1point tight gain on both panels with adjusted lower bounds above zero,
no more than0.5point broader loss at the declared budgets, no more than1point
loss for any field/decade/type macro across all budgets, and continuity loss
at most0.005. There is no deployment promotion and no retroactive change to
previous gates.

Contract878ffc8015a05264c20593fc81054b950ecaea279efa837f5fbd97946539f85e
binds42inputs. Frozen13-file manifest9948249a8b3d108763953cbf1f5e346b8b44d8117468e32e3a8f84c325d2c9f0
is launched as PID2773855, CPU-only with four threads,4GiB RSS,600seconds,
0.25GiB additional storage,16GiB available-host and150GiB free-disk floors.
Total campaign planned storage is118.05GiB. The existing GPU queue is unchanged.


### 2026-10-17 04:44 UTC — Partial placement fails retention; longer normalization timing admitted

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-mode-blend-v1/figure-v2/placement-strength.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-runtime-recovery-v1/`.

Allsix fixed partial-movement settings complete in43.996CPU seconds,370.35MB
peak RSS and125.41MB stored before summary. Every setting improves tight recall
on both reference panels, with positive family48 lower bounds, but allsix fail
the broader and cohort retention screens. Only3D alpha0.5/0.75 meet the one-point
tight-gain threshold on both panels. At alpha0.25, original B2000 loses4.1427
points in2D and2.1547in3D; dense B16000 loses4.3760/1.9067points. Adjusted
intervals for all these broader differences are wholly negative. Smaller movement
has not removed the practical retrieval loss in the tested grid; no additional
alpha search is admitted from this result.

Quarter-strength continuity rises0.0017615in2D and0.0026874in3D, with adjusted
intervals[0.0011595,0.0023995] and[0.0021113,0.0032725]. Thus continuity can
improve while candidate-budget recovery falls. The alpha0.75 2D branch also
fails the continuity guard. All42 bound inputs, frozen code, full-coordinate
arithmetic using an independent weighted-sum formulation,12panel score hashes,
means/macros, complete-distance/rank witnesses, all48 paired differences and an
independent bootstrap replay pass. The separate audit takes4.94seconds. The
first figure's lower labels overlap its legend; it is retained with a correction
receipt. Figure-v2 changes layout only and was visually inspected.

Normalization's six64+64-versus128 full-state restart checks all pass, with
matched sampler advancement across arms and active learned-beta optimizer state.
The128-step measured rates are48.737,47.956,48.530,50.288,51.173,49.130updates/s.
The original forecast is14,602.14seconds versus13,780.55remaining, so production
is correctly withheld at04:40:10. The original controller exits; its failed
admission and terminal receipts remain unchanged. This is a resource-admission
failure, not a failed scientific arm or evidence about normalization quality.

A separate prospective timing recovery is registered before longer timing
measurements. It allows exactly one fresh2,048-update, no-projection probe per
arm from the same200K state, with a shared600-second probe cap. Production still
requires the full six100K doses and the same sum100K/rate×1.15+600forecast to fit
the ORIGINAL deadline,08:29:51.391646UTC. The window is never reset or extended;
all original setup, idle orchestration and new probes consume it. The scientific
worker/objectives/scoring functions remain the original frozen implementation.
Probe states are retained but are not used to initialize production. No quality
score or validation projection is used for runtime admission. Failure of this
single follow-up stops production without dose truncation or further probe retries.

Recovery contractf10f12c8c944c6c03f6971973f10c595d00c26192eae313538abbc884c157b12
and two-file controller/scorer manifestda4ccce1e0ed88e4de6285f87ccd581ab4937cbe666fcf3bb2a845de075b461c
bind the original records and frozen manifest. PID2784176 launches the first
probe as PID2784195. The new scorer observes the recovery terminal marker while
calling unchanged original scoring functions; the original terminal failure is
preserved. Added retained probe storage is capped at1.5GiB counting unique inodes,
bringing total planned storage to119.55GiB. Shared GPU locks/watchdog,30GB device,
16GiB available-host and150GiB free-disk floors remain in force. At04:43:57,
442.50GiB is free; the large CPU2D t-SNE fit is optimizing around685iterations.
Final queries remain sealed; no large-fit score or normalization quality result
is claimed at this update.


### 2026-10-17 04:50 UTC — First2M-anchor t-SNE checkpoint improves every measured budget

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-2d-s0/i00750/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-2d-s0-i00750.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-2d-s0-i00750-v2/support-comparison.png`.

The first2D p100/seed0 large-support snapshot completes750total iterations at
04:45:09,919.31seconds after fit-process start. Its2M-anchor mode placement
costs48.08seconds; dense scoring adds5.34seconds. The mode bandwidth is0.06848185.
Only this one large snapshot is scored at this update; later2D and all3D
checkpoints remain pending.

| Reference panel | Budget | 291K-anchor t-SNE | 2M-anchor t-SNE | Large-minus-small |
| --- | ---: | ---: | ---: | ---: |
| Original250K | 15 | 15.6218% | 17.5693% | +1.9476points |
| Original250K | 250 | 42.9560% | 44.7160% | +1.7600points |
| Original250K | 2000 | 59.2920% | 59.7240% | +0.4320points |
| Dense2M | 15 | 11.3325% | 13.0560% | +1.7235points |
| Dense2M | 250 | 35.7673% | 41.9640% | +6.1967points |
| Dense2M | 2000 | 53.5022% | 57.7227% | +4.2204points |
| Dense2M | 16000 | 66.7640% | 69.2427% | +2.4787points |

All eight original-panel and four dense-panel point differences favor larger
support at the matched750iterations. This is one fitted seed with the same
perplexity; changing support also changes physical neighborhood scale, PCA
initialization and compute. No new inferential family or promotion claim is
added. Native direct2D still gives67.2053% original B2000 and74.8840%dense
B16000, leaving7.4813/5.6413point wider gaps. Supplied-map tight recall is
15.1160%/10.3067% on the two panels. The fixed-native-mode control shares the
large source lookup, so the new anchor layout contributes beyond that control's
7.1180%/7.3859% tight recovery; this is not a neural-capacity isolation test.

A separate1.86-second audit checks fit/graph/window/placement/score and per-query
hashes, all metadata/source identities, exact original-prefix and correct2M-tail
query extraction, all means/cohort macros and matched-control differences. It
reconstructs median nearest-anchor spacing from all2M anchors, checks six
independent scalar mode placements, and replays complete-distance witnesses on
both panels, including the original-panel fractional case. Reference maps have
248,897/1,945,256unique positions; coincident positions receive complete-tie
credit and no jitter. The figure shows the supplied atlas, native direct and
mode maps, and both t-SNE supports. A successor adds all eight already-measured
provider budgets to the original-panel curve; earlier figure and scores are
retained. The successor was visually inspected.

At04:50:19,2D optimization is around1,010iterations; no fit failure is present.
Five timing-recovery probes have completed at57.11–58.15updates/s, with the last
3D learned-logit probe active. Normalization production still awaits the complete
six-probe forecast. Disk free441.52GiB; final queries remain sealed.


### 2026-10-17 04:53 UTC — Normalization production admitted inside the original window

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-runtime-recovery-v1/runtime-admission.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-runtime-recovery-v1/admission-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/fits/plain_bce-2d/`.

Allsix2,048-update timing-only probes finish. In arm order plain/fixed/learned,
2D rates are57.3647/57.1065/57.4610updates/s and3D57.6930/58.1549/57.5516.
The unchanged full-family forecast is12,588.85seconds, including15% margin and
600seconds overhead, against13,165.63remaining. The original four-hour deadline
stays08:29:51.391646UTC, leaving576.78seconds beyond the declared allowances.
The initial128-step admission failure remains intact. This is a measured runtime
recovery, with no quality-based selection or shortened production doses.

The independent0.94-second audit checks every probe receipt/checkpoint/model
hash, the frozen200K parents, unchanged worker/objective/window, all2,048successes,
absence of validation projections, matched sampler states across arms, active
learned-beta optimizer state, and exact forecast arithmetic. Unique retained
probe storage is1,209,490,399bytes, below1.5GiB. No timing-probe state initializes
production. Allsix registered100K continuations,250K/300K snapshots and the
original24-contrast final comparison remain unchanged.

Recovery controllerPID2784176 starts the independent scorerPID2792676 and
plain-BCE2D productionPID2792677 after the last probe actually exits. At04:52:39
that branch is at206,106successful updates,6,106since its200K parent, with
58.115updates/s. First validation is due at250K; no normalization quality result
exists yet. The old priority controller's GPU-terminal status describes its
original child only; the current normalization execution is the separately
recorded timing-recovery controller. Large t-SNE continues independently on CPU.


### 2026-10-17 05:04 UTC — Second large t-SNE snapshot audited; actual native-edge diagnostic starts

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-2d-s0-i01250.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-2d-s0-i01250-v2/support-comparison.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-native2m-v1/contract.json`.

The 2M-anchor 2D p100/seed0 fit reaches 1,250 iterations after 1,497.76 seconds
in its fit process. Original-panel recall at budgets 15/250/2000 is
18.4127% / 44.5027% / 59.7453%; dense-panel recall at 15/250/2000/16000 is
14.1467% / 43.1644% / 57.7467% / 69.3520%. Relative to its 750 snapshot,
tight recall improves by 0.8433/1.0907 percentage points on the two panels;
original B250 decreases by 0.2133 points while both widest budgets are nearly
flat. At matched 1,250 iterations, all eight original and four dense point
estimates exceed the 291K-support control. Dense differences are
+2.5073 / +6.6571 / +4.1723 / +2.4867 points. These are descriptive comparisons
on one development panel and fitted seed, without an added inference family.
Native direct 2D retains a 7.4600-point original B2000 and 5.5320-point dense
B16000 advantage. Larger support improves the tradeoff but does not meet the
native broad-recovery target.

The independent 1.76-second audit passes hashes, row identities, query offsets,
means/cohorts, full-anchor spacing, six scalar placements, and full-distance
map witnesses including fractional ties. The figure was generated from audited
scores and visually inspected. Later 2D and all large 3D checkpoints remain
pending; the 2D fit is around 1,700 iterations at 05:04. Normalization's first
plain-BCE 2D branch is approaching 250K at about 58.26 successful updates/s.

A separate training-only diagnostic now compares p100 conditional probabilities
on the same 2M-anchor k300 graph against the actual native directed k15 graph
and its symmetric support. It measures support coverage, conditional weight
concentration, entropy/ESS and normalized joint-row exposure. This removes the
old 291K diagnostic's support mismatch without changing any fit. Joint support
mass is reconstructed algebraically from the bound graph; the live 11.2GB
rolling t-SNE state is not read. There are no evaluation coordinates, quality
scores or final queries in this diagnostic.

Contract 961bee8069ad2713c565497300bbfb1171d58e838e8d9d3f32715ce9f72e686e,
manifest e8bf24ea7f5beaf8a5fcbc78ff0692b3167bbce78ed0ae5bade36582344dc7cf,
and launch PID2810733 bind the 12 inputs, installed probability implementation,
and frozen helper code. CPU-only limits are four threads, 900 elapsed seconds,
8GiB RSS and 0.5GiB retained storage, with 16GiB available-host and 150GiB
disk floors. Total planned retained storage becomes 120.05GiB; current free
disk is about 441GiB. This is a target-distribution diagnostic, not a weighting
ablation or proof that reweighting improves map quality. Final queries remain
sealed and the normalization deadline remains unchanged.


### 2026-10-17 05:11 UTC — Matched affinity audit and first normalization control

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-native2m-v1/summary.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-native2m-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-native2m-v1/figure-v2/attraction-support.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/plain_bce-2d-u0250000.json`.

The same-2M training-only affinity diagnostic finishes in 77.52 seconds, using
about 5.44GiB RSS and 288,005,533 bytes before its summary. Mean conditional
probability on the first 1/15/30/150 stored neighbors is
11.9057% / 46.7758% / 59.1406% / 88.4072%. On the actual native directed15
edges it is 46.7571%; the symmetric native support contains 50.3189% of joint
t-SNE probability, leaving 49.6811% outside it. Mean effective sample size is
35.1537 and the mean rank needed for 90% mass is162.6054. Native and t-SNE
normalized joint-row exposures correlate at0.965592, but their maxima differ:
30.9667 versus13.8727. These measurements describe a substantial attraction
weight/support difference on identical training rows; they do not isolate its
causal contribution to map quality.

The stored300 graph covers 99.99729% of native directed edges: 813 of30M edges
are absent, across558 rows, including12 rows missing all15. Five of2M rows have
realized perplexity more than1% away from100; the maximum is147.852742.
The raw scalar solver reproduces those observations. Neither approximate graph
coverage nor the entropy solver is claimed perfect for every row, and none of
these diagnostics changes the running t-SNE affinities. The earlier small-graph
numerical TV bound is not transferred to this different graph.

An independent10.54-second audit verifies all input/output/code hashes and
column summaries; checks raw probability, rank and actual directed/reverse
support on164 fixed, random and extreme rows; recomputes native exposures for
all2M rows; and scans every stored edge for five incoming-exposure witnesses,
including the largest t-SNE exposure. No live joint-P state is read. The figure
was inspected; a retained successor corrects its caption to distinguish directed
edge coverage from symmetric support mass. No scientific values changed.

The first normalization control, plain-BCE2D at250K, completes50K successful
updates in860.29 fit seconds. Recall at15/250/2000 is
5.2853% / 38.9013% / 67.1560%, continuity0.945512537. Versus its200K practical
parent these are -0.2107 / -0.8653 / +0.0813 percentage points and
+0.000795414 continuity. This comparison includes the combined objective/noise
change and additional optimization; it does not isolate normalization learning.
The independent0.45-second audit verifies frozen recipe, parent/state/model and
successful-update counts, row identities, per-query metrics/cohorts and explicit
recall/rank witnesses. Fixed-logit2D is the next active GPU branch. Final learned
normalization selection remains the registered300K family; no early arm is
promoted or stopped based on this interim score.

The existing openTSNE library entry was updated with these implementation
observations. A primary-source check also found that its old universal10–50x/
5–10x speed claims were unsupported: the official historical benchmark uses
openTSNE0.6.0, scikit-learn0.24.2, MulticoreTSNE0.1 and FIt-SNE1.2.1 on PCA50
mouse-brain samples, and describes openTSNE as slightly slower than FIt-SNE.
The note now records the benchmark's scope instead of a universal ranking, with
links to the journal and official benchmark. Library count stays275; no duplicate
paper entry was created. Disk free is about440.70GiB; the large2D fit is around
1,950iterations. Final queries remain sealed and existing compute deadlines hold.


### 2026-10-17 05:28 UTC — Large2D t-SNE completes; sampler preparation and fitted-affinity audit

**Machine:** GSV. **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-2d-s0-i02250.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-2d-s0-i02250-v2/support-comparison.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-2d-u0250000.json`.

The2M-anchor p100/seed0 2D fit finishes all2,250 iterations in2,808.60 seconds
(46.81 minutes). Final mode placement takes44.00 seconds. Original-panel recall
at15/250/2000 is18.9080% /44.1640% /59.7667%; dense-panel recall at
15/250/2000/16000 is14.9120% /43.6647% /57.6653% /69.3333%.
All eight original and four dense point estimates exceed the matched291K
support control. Dense differences are+2.9787 /+6.8467 /+4.4013 /+2.5360
percentage points. Relative to1,250 iterations, tight recall rises another
0.4953/0.7654 points while original B250 falls0.3387 points and dense B16000
falls0.0187 points. Native direct2D still leads the widest budgets by
7.4387/5.5507 points. This is one fitted seed on reused development queries,
not a full-corpus result or a new promotion claim.

The1.72-second snapshot audit passes all bindings/roles, scalar placements,
cohorts and exhaustive tie witnesses. The figure was visually inspected.
Reference maps have249,368/1,966,902 unique coordinates; fractional ties are
credited. Controller2754408 observes2D exit0 and starts3D worker2827220 under
the unchanged shared deadline10:29:44UTC. At05:25 the3D worker is around40–45
iterations, after affinity construction and initialization. Early optimization
is much slower than2D; later-phase throughput must be measured before claiming
that all three3D milestones fit the existing window.

Fixed-logit2D at250K is also audited. Its15/250/2000 recall is
4.4693% /34.3893% /66.0333%, continuity0.947732896, after860.78 fit seconds.
Compared with matched plain BCE it loses0.8160 /4.5120 /1.1227 recall points
and gains0.002220358 continuity. The fixed-logit versus plain comparison changes
the classifier, not a learned scalar. Learned-logit2D is now active asPID2831981;
at05:26 it has217,417 total updates, about55.26 updates/s, beta−4.85393. No
quality result is inferred from beta or training loss. The original300K selection
family and08:29:51GPU deadline remain unchanged.

A reusable p100 CDF is prepared for a possible four-cell comparison: first15
versus300 neighbors, crossed with equal versus Gaussian-relative weights. All
four cells use the same stored300 topology; restricted15 weights keep the p100
bandwidth and renormalize within the prefix. This would separate breadth from
relative weighting. It is preparation only; no GPU fit is registered or queued.
The historical native15 graph is not silently substituted: its full-population
edge overlap with the new first15 is99.89365%, with27,495 rows differing.

The first CDF preparation fails its monotonicity check after8,192 written rows:
forcing only the final cumulative entry to1 creates two negative steps in the
next block, as small as−1.33e-15. Its immutable worker, failed table and diagnostic
remain. The table has4,800,000,128 logical bytes but only19,668,992 allocated
bytes. Successorv2 clips cumulative sums above1 before setting terminal1,
retains the original launch+900-second deadline05:31:47.898UTC, and keeps the
all-row probability-TV gate at1e-12. It completes in39.35 seconds with7.11GiB
RSS and4.800GB retained. Maximum/mean probability TV from CDF arithmetic is
6.9388e-15 /4.3598e-15; every row matches the audited prefix probabilities.
The Gaussian solver and its five known entropy outliers are unchanged.

CPU sampler qualification takes3.00 seconds. Each of the four laws draws209,664
positive pairs at the native full batch size; source uniformity, analytical rank
frequencies, nonself noise, exact64+64 sampling replay, plateau/boundary cases
and43 real-row scalar witnesses pass. Source and negative draws are byte-identical
across all four arms. The optional practical self-allowed noise law is checked
separately. CUDA sampling, real training restarts, residency and runtime still
require qualification before a GPU fit. Total planned retained storage is
130.15GiB, conservatively retaining both CDF attempts plus the small CPU audits;
actual disk free is about436GiB.

Now that2D has terminated, a separate22.60-second audit loads its stable saved
joint-affinity matrix. It has924,809,226 nonzeros, total mass effectively1 and
zero diagonal. Every one of2M joint-row exposures matches the reconstruction
within2.04e-14; native symmetric support contains0.5031888630908379 of fitted
mass. Twenty-seven forward/reverse pair witnesses match the CDF. This confirms
the earlier49.6811% outside-support finding against the fitted matrix itself.
The live3D state is never read. The audit peaks around11.35GiB at its recorded
final stage and stays within its32GiB cap; it is not a full elementwise matrix
comparison or a quality ablation.

Prior local evidence was revisited before choosing a GPU follow-up. Card086
weighted existing directed memberships without establishing its primary gain;
Card088 broadened support with no primary AUC gain but secondary radius/B2000
gains; Card094 found an interaction with negative policy. Card079 concerns
negative base weight, not positive affinity weights; Card081 degree-based noise
also failed its primary improvement tests. Earlier July fuzzy experiments include
both collapse and later gains after repulsion rebalance, on older instruments.
These outcomes justify controlled comparisons and retention guards, not assuming
that Gaussian weighting must help. Final queries remain sealed.

**05:30 UTC resource wording correction:** the11.35GiB figure above is the
recorded final-stage RSS of the fitted-affinity audit, not a measured transient
peak. Its recorded resource checks passed; no continuous peak sampler was run.
The2D t-SNE controller observed2,819.24 seconds of stage occupancy, including
startup, final checksum and completion observation;2,808.60 seconds is the
worker's reported time to its final iteration snapshot. Neither correction
changes a score or an admission rule.

**05:31 UTC disk update:** retaining the first large3D rolling checkpoint
brings free disk to425.51GiB, still above the150GiB floor. The earlier
436GiB observation preceded that checkpoint. Whole-device use was5129MiB;
large3D and learned-logit2D processes were both verified live.

### 2026-10-17 05:52 UTC — learned normalization interim and dense follow-up queued

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/learned_logit-2d-u0250000.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/interim2d250k-v2/normalization-interim.png`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/execution.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/cpu-qualification.json`.

All three matched2D objective arms have reached250K. Development recall at
B15/B250/B2000 and source-k continuity are:

| Arm | B15 | B250 | B2000 | Continuity |
| --- | ---: | ---: | ---: | ---: |
| Plain BCE | 0.0528533333 | 0.3890133333 | 0.6715600000 | 0.9455125373 |
| Fixed logit | 0.0446933333 | 0.3438933333 | 0.6603333333 | 0.9477328956 |
| Learned logit | 0.0579600000 | 0.3976266667 | 0.6731466667 | 0.9467592735 |

Learned-minus-plain tight recall is+0.5107 percentage points; B250/B2000
change+0.8613/+0.1587 points. Learned-minus-fixed tight recall is+1.3267
points, while continuity is0.0009736 lower. Learned beta is-5.5672498 after
905.40 seconds of fitting the additional50K updates. Independent auditing
checks checkpoint/model dose, source identities, all cohort means, complete
distance witnesses and continuity. These are descriptive interim measurements;
the original300K comparison and practical-gain criterion remain the selection
point. There is no matched original-recipe250K checkpoint.

The dense-reference supplement was registered at05:36:07, before any300K
normalization endpoint or dense normalization score. It covers all six final
heads and the two original300K practical controls on the existing2M-reference,
5K-development-query panel. Projection copies old reference/query coordinates
exactly and infers only the added1.75M references. The original24-contrast
normalization result remains authoritative; a supplementary54-contrast paired
family spans both panels' recall and continuity, with50K shared query bootstraps.
An original failure cannot be relabeled as a success by this supplement.

Five frozen workers are bound by manifest SHA256
`819df263a2659aabc5072f514c6e68d4ba72b0a2e3499ad7fff3ae62c56d66c2`. CPU fixtures verify shared resamples against
explicit query means, paired anticorrelation, constant contrasts, equal cohort
weighting/minimum20 membership and every rejection guard. An import-only
preflight failure was corrected by adding the repository module path before
freezing or launching scientific workers. Controller PID2866800 is
waiting for all original GPU stages to exit successfully and the original
comparison to finish. Projection/scoring caps are600/900seconds, additional
retained-storage plan1GiB; total campaign plan131.15GiB. GPU lease/process
checks,30GB device cap,16GiB host floor and150GiB disk floor remain active.

At05:52 UTC, disk free is425.27GiB and whole-device usage is5129MiB.
The3D Barnes–Hut fit remains inside its original shared window ending10:29:44;
its early-exaggeration chunks take roughly447–483seconds per50 iterations.
That phase alone does not establish normal-phase throughput or guarantee the
2,250-iteration endpoint. Normalization's08:29:51 GPU deadline is unchanged.
No new paper was added for these local results; the275-entry library and its
existing contrastive-NE/NCVis/openTSNE notes remain the literature references.
Final queries are sealed and no full125M projection has started.

**05:52 UTC first3D interim audit:** plain BCE at250K is independently
verified: B15/B250/B2000=0.0963733333/0.4623333333/0.6887866667,
continuity0.9541117056, additional50K fit900.89seconds. The fixed-logit3D
arm is running. This is an interim control, with no matched learned3D
result yet. Audit: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/plain_bce-3d-u0250000.json`.

### 2026-10-17 06:10 UTC — attraction GPU qualification queued; fixed3D interim

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/execution.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/cpu-preflight.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/binding-audit.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-3d-u0250000.json`.

The next prepared step is implementation qualification, not a selected
quality intervention. Controller PID2886723 waits for the normalization
GPU queue to succeed and the dense-reference controller to terminate. One
900-second window then covers the actual2M training vectors, common300-neighbor
graph and audited FP64 p100 CDF. The four positive laws are uniform/weighted
first15 and uniform/weighted300. All use uniform source rows and common source/
noise draws within each objective. Width15 weights renormalize the first15
entries of the p100 distribution. The first15 new-graph control remains distinct
from historical native15, whose directed-edge overlap is99.89365%.

All16 dimension/objective/width/weight combinations will compare128 successful
updates with64 + saved checkpoint + restored64, including all model, optimizer,
AMP, normalizer and RNG state. Two unchanged objective paths are qualified:
the native capped/fog loss with self-allowed uniform noise, and learned-logit
with ordered nonself noise. Four weighted300 cases receive2048 additional
timing-only updates; the other variants do not receive separate long timing
probes. Total planned optimization work is12,288 updates. These probes cannot
initialize a production fit and produce no evaluation coordinates.

CPU snapshot-isolation, serialization, dtype/shape-sensitive hashing and syntax
checks pass. The exact CPU-qualified sampler source is preserved. A separate
binding audit confirms training-row order, source identity, CDF/diagnostic
identity and both immutable200K parent checksums. CUDA correctness, actual
restarts, residency and throughput remain pending. Frozen manifest SHA256 is
`91460bd5315794c4564fd278edc1d23d1dfc270d427ae3d76746da9464413da5`. Retain16mid64 and four timing checkpoints,
all failures and receipts; additional plan4GiB, total campaign plan135.15GiB.
The30GB whole-device cap,16GiB host floor and150GiB free-disk floor are unchanged.
Observed free disk is424.94GiB; device use5129MiB.

Fixed-logit3D250K is independently audited. Recall B15/B250/B2000 is
0.0756000000/0.4081600000/0.6778133333, continuity0.9536243624, fitting the
additional50K in902.62seconds. Relative to plain-BCE3D250K, differences are
-2.0773/-5.4173/-1.0973 percentage points and-0.0004873 continuity. Learned3D
is running; all250K measurements are descriptive, with original300K gates intact.

The3D Barnes–Hut fit has entered normal optimization. Its first normal50-step
chunk took466.14seconds, after roughly447–483seconds per early chunk. At this
pace the2,250 endpoint may exceed the original shared window ending10:29:44;
no window is changed. Subsequent phase timing and the registered750/1250 scores
will inform any separately bounded continuation decision.

The existing heavy-tail literature entry0200 was checked against primary text
and corrected; no new paper or duplicate entry was added. Kernel shape remains
an independent hypothesis. Our frozen native kernel already has asymptotic
decay r^-1.581 versus r^-2 in the current t-SNE baseline, a direct algebraic
calculation. This neither explains the gap nor rules out kernel effects; it
does not establish that moving toward heavier tails helps retrieval. The queued
qualification changes only sampling, keeping each objective's kernel fixed.
Final queries remain sealed; no full125M projection has started.

### 2026-10-17 06:34 UTC — capped placement passes two3D development screens

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-local-cap-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/learned_logit-3d-u0250000.json`.

The separately registered local movement cap is complete and independently
audited. In each direct300K map, r is the FP64 Euclidean distance to the15th
nearest of the fixed2M training anchors. Movement toward the existing mode
placement is limited to c*r for c=0.5,1,2, using FP64 arithmetic then float32
coordinates. Zero displacement or radius is handled explicitly; float32
rounding excess is recorded with a scale-aware bound. Evaluation references
do not define the radius, and the same placed queries serve both panels.

Registration preceded all new candidate scores. Contract SHA256
`b7bc18b307657f42d0a0c12435dfc71ffbb3cbbf3c0d1c757aae865601d5bde2` and
frozen manifest `28a10e2a92fc30286a2848f05a92c4fc92b541615aaba6b3047ab17860b16804`
bind all six candidates. The54-contrast paired family covers original
B15/B250/B2000/continuity and dense B15/B250/B2000/B16000/continuity for each.
It uses50K shared query resamples. The point guards require a one-percentage-
point tight gain on both panels with positive family-adjusted lower bounds,
no broader loss above0.5points, no cohort-macro loss above1point, and no
continuity loss above0.005 on either panel.

| Candidate | Original tight gain (pp) | Dense tight gain (pp) | Full development screen |
| --- | ---: | ---: | --- |
| 2D cap0.5 | +0.1960 | +0.1600 | fails practical tight threshold |
| 2D cap1 | +0.3667 | +0.3313 | fails practical tight threshold |
| 2D cap2 | +0.4213 | +0.5947 | fails practical tight threshold |
| 3D cap0.5 | +0.8840 | +0.7253 | fails practical tight threshold |
| 3D cap1 | +1.3373 | +1.4631 | passes |
| 3D cap2 | +1.7400 | +2.7880 | passes |

All six candidates have positive family-adjusted tight lower bounds on both
panels and pass all broader/cohort/continuity retention checks. For3D cap2,
original tight recall rises9.7240% to11.4640%, dense tight rises3.3440% to6.1320%.
The two gain intervals are[+1.2897,+2.1785] and[+2.3789,+3.1998]points.
Original B250/B2000 changes are−0.0267/−0.0987points; dense
B250/B2000/B16000 changes are+3.5800/+0.5480/+0.1187points. Continuity rises
0.0001876/0.0003439. The worst cohort-macro change is−0.3549points. Median
movement is62.08% of the full mode displacement;28.13% of points move fully.

The worker runs133.7283seconds, peaks at403,972,096bytes process RSS and retains
180,712,980bytes before summaries. Audit adds30.2237seconds. It recomputes all
coordinate arithmetic,1024 random plus six fixed radius queries per dimension,
six exhaustive2M-anchor distance witnesses per dimension, all cohort means,
full-reference score witnesses and the50K bootstrap using explicit query means
instead of the worker's frequency-matrix calculation. Original control recalls
on both panels and original continuity reproduce byte-for-byte. This is not
an all-row independent radius recomputation. Both worker/timeout PIDs exited;
no CUDA context was used. The first figure's overlapping y labels are retained
with a review receipt; the reviewed successor is`figures-v2/local-cap-recall.png`.

This is a useful adaptive development result, not a closed gap or independent
confirmation. The cap study reuses earlier source lookup and mode coordinates;
its2.23minutes is additional cost, not the end-to-end cost at125M. No finer cap
sweep or automatic promotion is authorized by this contract. The0.35GiB
additional allocation raises the campaign plan to135.5GiB. At06:33 UTC,
424.58GiB is free and whole-device use is5129MiB;150GiB/30GB floors/cap hold.

Learned-logit3D250K is now audited, completing all six interim endpoints.
B15/B250/B2000=0.0987333333/0.4637333333/0.6896266667,
continuity0.9544527290, beta−5.9754553, additional50K fit912.6138seconds.
Relative to matched plain BCE, gains are0.2360/0.1400/0.0840percentage points
and0.0003410 continuity. These are descriptive, with no original-recipe250K
control. Final300K plain-BCE2D is active under the unchanged08:29:51 deadline;
its GPU child is2914323. The3D t-SNE fit and queued density/attraction controllers
remain live. Further constant training to1M is still conditional. Final queries
are sealed; no full125M projection has begun. The275-entry literature library
is unchanged in count, with local results separated from published claims.

### 2026-10-17 06:48 UTC — native-initialized t-SNE queued; first300K objective control

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/plain_bce-2d-u0300000.json`.

The first final normalization control is audited. Plain-BCE2D300K has
B15/B250/B2000=0.0530533333/0.3882400000/0.6705333333 and
continuity0.9455705109. Its last50K updates take906.0171seconds; versus250K,
tight recall gains0.0200percentage points while B250/B2000 lose0.0773/0.1027.
All checkpoint/optimizer dose, input identities, hashes, cohort means and
full-distance witnesses pass. Other final controls are still pending, so this
is not the learned-normalization final-family decision. The audit worker's
stock wording calls snapshots interim; this300K artifact is a final endpoint
within the still-incomplete comparison, not an extra selected checkpoint.

A new2D initialization study is registered before any new fit/quality score.
The exact2M native300K training coordinates are centered inFP64 then castFP32,
rescaled using openTSNE's first-coordinate standard deviation1e-4 convention,
and jittered at1% withRandomState0. It reuses only the immutable completed2D
p100 joint affinity matrix; the live3D pickle is never read. Optimized PCA
coordinates/momentum are discarded. The fresh optimizer has identical FFT,
interpolation, step cap, learning-rate, momentum, degrees-of-freedom and thread
settings. The250early12×/2000normal schedule,50-step checkpoints and
750/1250/2250 snapshots match the existing PCA control. The same2M lookup,
mode30 temperature0.05 placement and two reference panels are retained.

The54-contrast family covers nine recall/continuity metrics, three milestones
and two controls: direct300K and same-iteration PCA. It uses50K shared paired
query bootstraps, and keeps the family size54 even if a milestone is incomplete.
A passing candidate must gain at least1point tight recall on both panels versus
direct with positive adjusted lower bounds, retain all broader budgets within
0.5points, all12-budget field/decade/type macros within1point, and both
continuities within0.005. It must also retain both PCA tight scores within
0.5points and improve original B2000/dense B16000 by at least1point with
positive adjusted lower bounds. This is one fit on reused development queries;
no confirmation or automatic deployment claim follows.

Contract SHA256 is
`c5058b8026d3e219b5c0b5015b538381f72146719118ff129059368db4296f2b`;
frozen five-file manifest is
`b02219877589c5ee3e9415472c90f38d5f2a3d420d9b134c5aeba4ac1ef55cb5`.
Preparation takes13.777seconds. The independent13.143-second binding audit
loads the full2M saved state and verifies exact starting coordinates, unchanged
gradient settings and fresh optimizer. Separate512-row training-only FFT
fixtures at the actual16 threads pass exact50+pickle+50 coordinate/gain/update
replay for early and normal phases. This does not claim a full-scale optimization
restart test. Peak audit RSS is11,490,189,312bytes; no GPU context is used.

Controller2943921 is confirmed live, waiting on current CPU controller2754408,
scorer2765896 and fitter2827220. It requires their actual exit and the prior
terminal receipt. The future single program window is at most7200seconds;
fitting is capped at5400 and scoring at900, with60seconds checkpoint-only
termination grace. Admission uses the completed PCA runtime plus35% and600s
headroom. Initial preparation has its own600-second cap. No original deadline
is extended. Additional retained-storage allowance25GiB covers atomic large
checkpoint overlap; campaign plan160.5GiB. At06:47, free disk is424.38GiB and
whole-device memory5129MiB. Host16GiB/disk150GiB floors remain active.

The initialization source was checked against the primary paper and versioned
openTSNE implementation. Existing entry0003 now removes universal global-quality
and unconditional determinism claims;0267 links this distinct transfer direction
and retains Card065's negative neural PCA-initialization evidence. No new entry
or duplicate was added; the library remains275 summaries. The current baseline
already uses PCA, so this is not a newly discovered random-initialization flaw.
A failed documentation patch validation changed no file; the corrected write
then succeeded. Scientific workers and completed artifacts were not edited.

Current GPU child2934278 fits fixed-logit2D300K. The original08:29:51 deadline
and queued dense evaluation/attraction qualification remain unchanged.3D t-SNE
continues in its original shared CPU window. Further constant training to1M
remains conditional; final queries stay sealed and125M projection has not begun.

### 2026-10-17 06:57 UTC — deferred density execution and second300K objective control

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/density-2m-v1/maps/provider/import-score-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/fixed_logit-2d-u0300000.json`.

Fixed-logit2D300K is independently audited. B15/B250/B2000 is
0.0429066667/0.3364533333/0.6569333333, continuity0.9468074801.
Its last50K updates take901.5779seconds and change tight recall by−0.1787pp
from250K. Against matched plain BCE, differences are−1.0147/−5.1787/−1.3600pp
and+0.00123697continuity. Learned2D300K is now fitting; original final-family
criteria and08:29:51 deadline remain unchanged. The static snapshot auditor's
wording says interim, but this is a final endpoint of the still-incomplete family.

The original19-endpoint density plan includes four original4M/12M heads and
two1M constant-dose endpoints. Its combined native projection stage could not
run while the1M endpoints were deferred. A separate execution now fills only
the four already registered4M/12M slots, keeping both1M slots conditional.
It preserves original30K/90K doses, so this is a descriptive comparison rather
than a matched-dose support-size test. No new training or final queries are used.

The provider already had verified coordinates in the fixed300K supplement.
Those coordinates and their completion receipt were copied byte-for-byte into
the original panel's empty provider slot, retaining unknown provider fitting
membership. The live original scorer2754407 scored it, reproducing all5K×4
per-query values, all means and cohort macros exactly. The import and comparison
receipts preserve provenance; neither original output was changed.

The deferred four-head projection copies the old250K reference prefix and5K
query tail exactly, and infers only the added1.75M rows. Inputs retain the
FP32-normalize→FP16→FP32 convention, fullFP32 inference and TF32off. Eight
rebatched GPU witnesses per head cover old, added and query rows at1e-5abs/rel.
The original frozen scorer then checks exact old-panel recovery and scores the
dense truth; a frozen independent auditor repeats coordinate bindings, all
cohort means and full-reference distance witnesses. No promotion gate is added.

Preflight verifies all four model/runtime checksums, original coordinate/score
bindings and disjointness from both evaluation roles in29.4058seconds.
Contract SHA256
`723d87b228eb5c8653dd1a97287df49ac77f185b375f94610227df22de4b3ef8`;
five-file frozen manifest
`024a7477d2e8b0490534319828067c78924965a8213d00836a49c71e6eb64067`.
Controller2957587 is launched after preflight and waits for the existing
attraction-qualification controller/worker to exit. The GPU leases and actual
GPU-process admission remain mandatory. Projection cap600seconds, total program
1200seconds, audit cap300seconds. Failure/partial outputs remain preserved.
Projected coordinates total80.2MB and use the existing3GiB density reservation;
no additional allocation raises the160.5GiB campaign plan.

At06:56 UTC free disk is424.17GiB, whole-device use5129MiB. Learned-normalization
GPU child2954569 and3D t-SNE remain live; the native-initialized2D t-SNE controller
2943921 waits behind the current CPU queue. Final tests are sealed; no full125M
projection has started. The latest primary-source corrections are in existing
initialization entries0003/0267; library count remains275.

## 2026-10-17 07:17 UTC — final 2D normalization endpoints and t-SNE interruption accounting

**Machine:** GSV.
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/learned_logit-2d-u0300000.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/final2d300k-v1/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-interruption-accounting-v1/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/`.

Learned-logit2D completes300K successful updates and passes the independent
snapshot audit. B15/B250/B2000 recall is5.905333%/40.277333%/67.662667%;
continuity0.946341711351, beta−5.93036031723. The last50K fit takes904.5531s
and raises tight recall0.109333pp from250K. Learned-minus-plain differences
are+0.6000/+1.453333/+0.609333pp and+0.00077120045continuity;
learned-minus-fixed are+1.614667/+6.6320/+1.969333pp and−0.00046576872.
Against original300K, differences are−0.1200/−0.3680/+0.457333pp and
+0.00159947041continuity. The point estimates miss the one-point primary gain
against plain and original; no joint-family confidence result is claimed.
Final3D endpoints and dense supplement remain pending. The static auditor's
interim wording does not change this checkpoint's final300K dose.

All three final2D audits and the original matched300K audit bind the new PNG/SVG
figure. Its input hashes and means are checked before rendering; visual review
finds no clipping or overlapping labels. The figure contains point estimates,
not confidence intervals. No scientific output is overwritten.

The learned fit receipt SHA256 is
`86496dbab84beca6c9ba7c936b09b0f1f4062c20e7627db5e01a734f3afda71b`;
score SHA256
`cd4b8782f04be2cc4dd2e483ad4506c45ce8b19dc78a51294f476ddfaa38efbb`.
At07:15 the normalization controller2784176 is training plain-BCE3D with
child2974695; scorer2792676 is live. The original08:29:51 GPU deadline remains.

A separate training-only diagnostic verifies that openTSNE1.0.4 callbacks
run before the coordinate update. Stopping at callback20 gives exactly19
completed updates, including coordinates, gains, optimizer update and jointP.
Pickling and adding31updates exactly matches an explicit19+31 reference.
All four FFT2D/BH3D × early12/normal1 cases pass in4.6451536s with actual16
threads, using512 training rows. Ordinary fully completed50-step milestones
are unaffected. The live original3D worker remains untouched; any future
continuation from an interrupted checkpoint must audit its actual count after
process exit. This API-accounting correction is not a paper quality finding.

Queued native-initialized controller2943921 was terminated and verified exited
before fit, child or time-window creation. Its original code and progress are
preserved in the supersession receipt. Successor2966794 reads a separately
frozen v2 execution; the only worker change records callback iteration−1 as
completed and distinguishes the next update in progress. Scientific settings,
input arrays, checkpoint milestones and budgets are unchanged. V2 manifest
SHA256 `5c40a665f8aa65dabd5d1273b59d31320c75988edd9a91413c05c22334b14280`;
execution SHA256
`eb8ed420487f9ff38b39b7731c89b8585e05ba5549d1e53c3c5714d28825e8a1`.

A result-audit watcher2974317 is also frozen and queued. It waits for the
successor controller and actual children to exit, binds the final artifacts,
checks scalar placement and both panels' means/cohorts/continuity witnesses,
and recomputes50K paired bootstraps with explicit query indexing instead of
the production frequency-matrix method. All54 contrasts stay in the family
even if later milestones are missing. Its300-second audit cap fits inside the
original7200-second program window; no fit extension or added storage budget.
Preflight on existing audited fixtures passes in0.0302s, including53 bootstrap
draws, six screen guards and six scalar placement rows. Audit manifest SHA256
`2db810bf8195e7f8cea30852358f11d5a0722e1047253d28c8c981e9a671a24f`.
The auditor does not independently refit the two-million-point layout.

At07:15 disk free is423.98GiB; whole-device use5129MiB. The campaign storage
plan remains160.5GiB. The live3D t-SNE worker has completed700 iterations;
its first750 snapshot is not yet scored. Dense normalization, attraction CUDA
qualification and deferred4M/12M projection queues remain in order. Final5K
queries remain sealed; no full125M projection. Literature entries0033 and0221,
the index and campaign review now connect these results to their sources and
limitations; no duplicate paper entry was added (275 summaries).

## 2026-10-17 07:22 UTC — first2M-anchor3D t-SNE result audited

**Machine:** GSV.
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-3d-s0/i00750/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-3d-s0-i00750.json`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-3d-s0-i00750-v2/`.

The first completed3D milestone is750 iterations (250early +500normal), p100,
seed0, Barnes–Hut16threads. Original250K-reference recall at budgets
15/30/50/100/250/500/1000/2000 is
20.3120/27.641333/32.5280/38.773333/46.190667/51.765333/57.173333/62.418667%.
Dense2M-reference recall at15/250/2000/16000 is
16.604667/45.9160/59.825333/71.990667%.

All eight original and four dense point estimates exceed the matching291K
support control at the same dimension, perplexity, seed and iteration count.
Original B15/B250/B2000 gains are+2.649333/+1.962333/+1.217333pp;
dense gains are+3.818963/+6.9840/+4.690667/+3.058667pp. Direct3D300K remains
better at the widest budgets:67.969333% original B2000 and75.882667% dense
B16000, giving t-SNE deficits5.550667/3.8920pp. No family confidence result,
default change or full-corpus claim follows from this single-seed development
comparison. Fixed perplexity means support size also changes neighborhood scale.

Snapshot elapsed7,350.6093s includes fit-process startup, optimization and
checkpoint costs. Placement takes54.2617s. Dense scoring takes6.6172s;
the independent audit takes1.6540s and verifies all-anchor median spacing,
six scalar placement rows, exact original query-tail offsets, all means and
cohort macros, and exhaustive reference-distance witnesses. One dense witness
has fractional tie credit and passes. Original/dense unique reference positions
are249,784/1,986,922. The reviewed PNG/SVG has readable labels and legends;
the supplied comparator is explicitly labeled2D. No live rolling pickle is read.

Fit receipt SHA256
`0e85e1e9dd934a87161464fa9d89c272f1e6253e076e85a8538d4060107a42bb`;
anchor coordinates
`fc82944aeaea45d884759bc9aac89ff0e7503ef7c7a158e1182ef59162593e0e`;
placed coordinates
`9b856cb70ab22819fd24f2e29bd2f215563a59c7f19ca0ea387c9703fad55d3a`;
original score
`2de617bcc313b6c822378f6109cf4434986c763747760a3997f2d32dbb92a8d9`;
dense score
`62288017192c405ef669235e23c36809092a423a9e4156bd7d70d7598fcb8163`.

Worker2827220 continues toward1,250 under the unchanged shared CPU deadline
2026-10-17T10:29:44.589732Z. Native-initialized2D waits for the original queue's
actual exit. No final queries or125M projection are used. The library review
now records the3D quality/cost evidence alongside the existing implementation
and FIt-SNE references, without attributing these local results to the papers.

## 2026-10-17 07:47 UTC — final3D controls and prospective attraction runtime qualified on CPU

**Machine:** GSV.
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/audits/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-runtime-v1/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-comparison-runtime-v1/`,
`gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-comparison-audit-code-v1/`.

Plain-BCE3D300K passes the independent state/identity/metric audit. B15/B250/B2000
is10.0240%/46.681333%/69.0520%, continuity0.953943411287. Last50K fit898.6698s.
Against original3D300K, recall differences are+0.3000/+0.6680/+1.082667pp and
continuity−0.001124246294. Against its250K snapshot, tight recall rises0.386667pp.
Fit receipt SHA256
`8e5558da36a02e90571b683f9af568cf92d9dc85118ff68a5d727d570bcca515`;
score SHA256
`fcbf4ef7fffdbc562b616200382e2a1bf3729dd217d8a564af7b15c19d8d807c`.

Fixed-logit3D300K is audited at7.502667%/40.3720%/67.6840%, continuity
0.953394824451. Last50K fit895.0805s; tight recall falls0.057333pp from250K.
Fit receipt SHA256
`9699aefb229906ec4456036cdf6d20f41d106e3ddb73a16af3e98657abbe9745`;
score SHA256
`7e43ad44f5dd1fcf0813b2c9cfc1242246c5e7d5af9108c9c753ba87d12f70e6`.
Five of six final endpoints are now audited. Learned3D worker3014846 remains
live; the original08:29:51 GPU deadline is unchanged. These practical-control
contrasts combine objective and noise changes; no isolated normalization claim.

A separately frozen original-family auditor waits for all six final audits
and the completed comparison. It recomputes per-query/cohort means and all24
paired intervals using frequency counts instead of the production explicit
query indexing, then checks every gate. Manifest SHA256
`bb5efd2ab026c1ede7c22d5fe0412404be1d5569e037733e3d450584fa7d3c2d`.
It has not executed and has no automatic watcher; invoke only after readiness.

The prospective attraction study now has a frozen production-step wrapper and
inference path, plus separately frozen scoring/comparison components. It reuses
the existing qualified-step interface, immutable200K parents, common300 graph,
FP64 conditional CDF and common source/noise draws. The proposed four positive
laws are first15/300 × uniform/weighted in each dimension, with250K/300K
snapshots. The explicit common-graph uniform15 control and original practical
300K control are both retained. No new loss or negative sampler is introduced
inside the factorial; objective choice remains pending.

CPU runtime qualification passes in23.4334s, peakRSS1,284,308,992bytes. It checks
all row-role disjointness, exact old-prefix/query reassembly, eight inference
witnesses per dimension and six existing GPU-coordinate witnesses per dimension.
Max CPU/GPU differences1.90735e-6/2.86102e-6; rebatched CPU differences
9.53674e-7/1.90735e-6. Model state and training mode are preserved. No CUDA
context is initialized, and no production gradient step is executed.
Runtime contract SHA256
`9ef770e43f5e4aea9966d3fcd8cad523129beb52048ba3f18480a80b422081a2`;
four-file manifest
`d45f5458b3bb552834d57a39ada5e92e5b321ecebd93649a1c93722203e14c88`.

The prospective comparison is twelve candidate/control contrasts plus two
width-by-weight interactions across nine metrics:126 scalar contrasts,100K
paired query bootstraps. Existing audited cap outputs serve only as calculation
fixtures. Independent coefficient-matrix contrast error≤2.22e-16;53-draw
explicit bootstrap discrepancy≤1.98e-16. Twelve boundary-failure cases and
zero/no-gain cases pass in0.0537s. Fixture values are not attraction outcomes.
Comparison qualification contract SHA256
`4d2ecd799f655ef6793b2c94b4d2523743b5774b450394d72766bd23e44ff35f`;
four-file manifest
`bae505a04a28a518afaa0fc13232920019d36bfb0859dc1ae7fd066eb0249261`.

The supervisor source is prepared but not yet frozen; no production contract,
objective, runtime window, allocation or launch exists. It is designed to wait
for actual prior-queue exit, require the full CUDA qualification, use a measured
full-dose forecast and preserve interrupted checkpoints without automatic
restarts. Production preparation and independent result-audit integration remain
to do after the normalization evidence. The CUDA qualification itself remains
queued behind normalization and its density supplement. Existing native-init
t-SNE and deferred4M/12M projection queues remain live.

At07:47 free disk423.55GiB and whole-device use5129MiB. Campaign storage plan
remains160.5GiB; no production attraction allocation is added by these CPU
qualifications. Final5K queries are sealed; no125M projection. The literature
review links the measurements to existing contrastive/UMAP entries; no new
paper or duplicate entry was added (275 summaries).

## 2026-10-17 08:13 UTC — normalization final families audited; two implementation failures retained

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v2/`.

All six final300K normalization endpoints and both comparison families are independently audited. Learned3D finishes at10.1773% tight recall,46.5973% at250 candidates and68.9613% at2000, with continuity0.9538487294 and beta−6.38415. Its last50K updates take902.06seconds. Relative to original3D300K, tight recall gains0.4533percentage points on the original panel, below the one-point requirement; the original-family interval is[+0.0771,+0.8493]points. The learned-versus-plain3D tight difference remains unresolved.

On the2M-reference panel, learned2D/3D tight recall is1.5307%/3.4667%, versus original1.5173%/3.3440%. Gains are+0.0133/+0.1227points, with54-family intervals[−0.1960,+0.2187]/[−0.1929,+0.4347]. Neither dimension passes either full screen. Wider-budget,cohort and continuity point guards pass, but this does not supply the missing practical tight gain. The separate original24-family replay differs by at most9.72e-16; the50K-draw dense54-family replay differs by1.64e-15 and takes34.34seconds. The next positive-affinity comparison retains the original objective; no production attraction fit has started.

The first CUDA qualification fails before production training: loading an optimizer from a reused CPU checkpoint aliases its step tensors. The saved split64 checkpoint reports200064successful updates but optimizer step200192; the immutable disk parent still reports200000. A versioned successor deep-clones incoming checkpoint state and explicitly verifies both caller-parent and caller-resume hashes after training. It reruns all16 exact128-versus64+64 cases and four2048-update timings within the original07:59:10–08:14:10window. The failed attempt and151MB checkpoint remain. CPU production-wrapper qualifications are also reissued against the successor binding; prior receipts remain historical evidence.

The deferred4M/12M density projection separately fails on a missing repository import path before any endpoint output is created. Its successor corrects the path and waits for actual CUDA-qualification exit. It retains the original07:59:57–08:19:57overall deadline, with an explicit repartition of remaining phase budgets; this is not a fresh20-minute window. Neither repair changes map-quality criteria. The2M-anchor3D t-SNE has1050completed iterations at08:09and continues under its existing10:29CPU deadline.

The [NCVis note](../../research/markdowns/0221-ncvis.md) now includes the final local result and its limitations; the library remains275entries. Final5Kqueries remain sealed and no125Mprojection has run.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/comparison-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-density-v1/result-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v1/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v2/contract.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v2/contract.json`.


## 2026-10-17 08:21 UTC: attraction factorial admitted; older dense maps complete

The corrected CUDA qualification passes all16 exact128-versus64+64 restart cases, all caller-input immutability checks and all four2048-update timing probes. It finishes at08:13:49, within the original08:14:10deadline, taking294.96seconds and12.46GB peak device memory. A separate CPU audit verifies all16midpoint optimizer counters, including the fresh64-step scalar optimizer for learned-logit cases, and both unchanged200K parent files. Failed and successful qualification attempts together retain2.957GiB inside the existing4GiB allocation. Native weighted300 rates are53.7384/53.6281updates per second for2D/3D.

The eight-fit attraction comparison is now registered and running. It crosses common-graph15/300 support with uniform/p100-conditional weights in both dimensions, retaining the original native objective because learned normalization fails both audited screens. Every fit starts from its unchanged200K parent and adds100K successful updates, with250K/300K evaluation milestones. The new common-uniform15 control and historical original300K control are both required; they are not numerically interchangeable. The final126-contrast family uses100K paired bootstrap draws, with both-panel tight gains of at least one percentage point and broad/cohort/continuity retention. This is adaptive development with one inherited trajectory per dimension.

Measured-rate fitting forecast is4.140hours;20%headroom plus600seconds of setup/checkpoint allowance gives5.134hours, within the5.5-hour fit cap. The single window starts08:15:23, ends fitting at13:45:23and ends the program at14:45:23UTC. It includes input verification and will not reset. The first2Duniform15fit reports216,400total updates at55.31updates/second as of2026-10-17T08:21:27.361979+00:00. No attraction-quality checkpoint exists yet. The100K-per-fit choice distributes800Knew updates across causal contrasts; it does not replace the separately conditional constant trajectory toward1M.

An independent audit is frozen and watching for actual controller/worker/scorer exit. It will inspect all16checkpoint/model pairs and optimizer counters, independently infer eight rows per checkpoint on CPU, check both panels' metric/cohort witnesses, and replay all100K bootstrap draws by explicit query indexing plus an independent coefficient matrix. Its600-second cap stays inside the existing6.5-hour program window and adds no fit budget. Arithmetic preflight passes53fixture draws and12screen boundaries in0.056seconds; these fixture values are not attraction results.

The repaired4M/12M dense projections and independent audit are complete, inside the original08:19:57program deadline. Projection takes37.58seconds; audit1.88seconds. At budgets15/250/2000/16000,the descriptive recalls are:

| Original fit | Dense recall (%) |
| --- | --- |
| 4M2D,30Kupdates | 0.9053 /11.3747 /42.8400 /73.2947 |
| 4M3D,30Kupdates | 2.3213 /20.6573 /53.2013 /75.8253 |
| 12M2D,90Kupdates | 1.1480 /14.2747 /47.9000 /74.3480 |
| 12M3D,90Kupdates | 3.0133 /24.3960 /56.7493 /76.2520 |

These are different training sizes and doses, so this is not a controlled sample-size effect. The original density scorer now has all17currently available endpoints; its two1Mslots remain conditional. The first import failure remains recorded, and original250Kreference/query coordinates are byte-exact.

The final normalization figure shows all four recipes, both dimensions/reference panels and the54-family tight-recall intervals. Numerical and visual checks pass. The PNG is stored at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/figures/final-both-panels-v1/normalization-final-panels.png`; the adjacentSVG is available for export.

Storage plan is168.5GiB after the new8GiB reservation; free disk420.19GiB and whole-device memory11881MiB at08:21. The library remains275entries, with the updated [NCVis note](../../research/markdowns/0221-ncvis.md). Final5Kqueries remain sealed; no125Mprojection.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/contract.json` (SHA256`a648523804949fc44eeadb668a4a34a1c07f226c606cfb5b21355a5d6751d701`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/admission.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/audit-execution.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-sampler-gpu-v2/optimizer-dose-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/deferred-native-density-v2/result-audit.json`.


**Reference-path correction for the08:13/08:21process entries:** the NCVis note is [research/markdowns/0221-ncvis.md](../../research/markdowns/0221-ncvis.md).

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0221-ncvis.md`.

Verification:25new or successor Python sources parse; current October17topic section has no trailing whitespace, and literature-note/review relative links resolve. Older Septembertopic-log whitespace warnings are unrelated and retained. Production trainer/scorer, final-audit watcher and original3Dt-SNE worker are live at08:22; native-init waits for actual originalCPUqueue exit.

## 2026-10-17 08:24 UTC: optimizer-counter scope check

All12saved normalization checkpoints at250K/300K pass an additional optimizer-dose audit after the separate attraction qualification exposed caller-state aliasing. Model optimizer counters match each declared total; learned-scalar counters match50K/100Kupdates from their fresh initialization. Existing production workers load each checkpoint afresh in a new process, so they do not reuse the mutated caller object from the failed qualification. The audit takes1.28seconds and changes no scientific output. Artifact: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1/optimizer-dose-audit-v1.json`.


## 2026-10-17 08:41 UTC: measured marginal dose returns and the first attraction checkpoint

A new post-observation analysis compares100K→200K,200K→300K,and the difference between those gains in both dimensions, using the same5Kqueries and250Kreferences. Its54-scalar family covers all eight recall budgets plus continuity, with50Kpaired bootstrap draws. A separate coefficient contraction and explicit-query replay reproduce all draws within2.50e-16; all cohort macros are rebuilt. The21.56-second CPU analysis preserves the old trajectories and introduces no checkpoint-selection rule. The renderedPNG/SVG pass visual review.

| Original trajectory | Tight gain,100K→200K | Tight gain,200K→300K | Adjusted interval for latest gain |
| --- | --- | --- | --- |
| 2D | +0.4600pp | +0.5293pp | [+0.1589,+0.8933]pp |
| 3D | +0.9253pp | +0.2467pp | [−0.1865,+0.6798]pp |

The2Dlate gain remains positive; the3Dlate gain is unresolved under this family adjustment. The intervals for the change in tight gain include zero in both dimensions, so this does not establish a plateau or a reliable rate of future quality improvement. Gains at250candidates are smaller in the later segment in both dimensions; widest-budget point recall is still slightly higher. Latest continuity changes are+0.0000251/−0.0003286in2D/3D,and the worst original-recall cohort-macro change is+0.0001596/−0.0041783. These point changes satisfy the earlier retention tolerances but do not measure training-seed uncertainty.

The latest matched100Ksegments imply0.952hours of fitting for another100Kperhead,1.904hours for200Kperhead,and6.663hours for700Kperhead to reach1M. Adding20%plus600seconds gives1.309,2.451,and8.163hours respectively. These are compute forecasts, not quality extrapolations or new runtime admissions. Full1Mremains conditional; a bounded continuation is still informative after the active support/weight comparison and objective review. Any continuation must start from the immutable300Ksnapshots, including the2Dsnapshot rather than its later301620rolling file.

A separate analytic calculation connects this budget to the actual uniform sampler:300Kupdates draw491.4Mpositive pairs over30Mdirected edge slots, or16.38draws peredge on average. Under the statedIIDlaw, only2.31edge slots remain unseen in expectation. At1M,the mean is54.6draws peredge. Thus extra optimization is mostly repeated positive-edge exposure and additional noise sampling; it is not principally first-time coverage of that graph. This is calculated expectation, not measured trace coverage. Uniform noise also sparsely encounters any particular15-neighbor set; that arithmetic alone cannot predict the benefit of changing negative policy. The [earlier support/negative-policy factorial](2026-09-14_card094-negative-support.md) remains counterevidence against assuming a ranked-negative change will help. The calculation passes an independent70-digit Decimal check against the pinned sampler source.

The first attraction milestone—common-graphuniform15,2D,250Ktotal updates—is now scored and independently audited. Tight recall is5.8227%on the original panel and1.4627%on the dense panel. OriginalB250/B2000are40.5320%/67.0773%;denseB250/B2000/B16000are16.9800%/51.3880%/74.6573%. Continuity is0.9444220734/0.9572306695. The50Kfit segment takes905.23seconds and both-panel projection10.24seconds. The30.29-second audit checks the exact250Koptimizer counter, checkpoint/export equality,eightCPUinference witnesses(maxerror3.81e-6),both panels' exhaustive metric witnesses and all cohort means. This is an interim control, not a winning candidate or final-family contrast. Training continues to300Kand the other seven cells.

At08:41,storage plan168.55GiB includes the0.05GiB marginal-analysis reservation; free disk419.92GiB. Original3Dt-SNE remains live near its1250milestone; native-init still waits for actualCPUqueue exit. Final queries remain sealed. No new paper was discovered in this turn; existing library275entries and the review remain current.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/marginal-dose.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-marginal-v1/sampling-exposure-calculation-audit.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-uniform-u0250000.json`.


## 2026-10-17 08:48 UTC: larger3D t-SNE reaches1250iterations

The2M-anchor3D,p100,seed0,Barnes–Hut1250snapshot is scored and independently audited. Original-panel recall at15/250/2000candidates is20.4013%/45.9000%/62.3307%. Dense-panel recall at15/250/2000/16000is17.1000%/45.7667%/59.6000%/71.9853%. All12point estimates exceed the matched291K-anchor1250fit. This extends the support-size comparison; it is one seed on reused development queries, not a population-of-seeds claim.

Relative to its750snapshot, tight recall changes+0.0893percentage points on the original panel and+0.4953on the dense panel. Widest-budget recall changes−0.0880/−0.0053points. These descriptive point changes do not establish improvement or equivalence. The widest-budget gaps to native3D300Kremain5.6387/3.8973points. More t-SNEiterations have not yet resolved the broader-recovery tradeoff.

The fit-process clock is12246.60seconds(204.11minutes), including setup/checkpointing, versus7350.61seconds at750. Placement takes53.56seconds; dense scoring7.79seconds; independent audit1.99seconds. Audit replays full2Mmedian spacing,sixscalar mode-placement witnesses,all means/cohort macros and exhaustive-distance metric witnesses. Original/dense references have249759/1985848unique positions; complete map-tie handling is retained. PNG/SVGare rendered and visually checked. The live optimizer continues under its unchanged10:29:44CPUdeadline; its rollingpickle is not read.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/audits/p100-3d-s0-i01250.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-3d-s0/i01250/anchors.f32.npy` (SHA256`98c16148b4fdabeda0c940f141dd8e6d21cc37db9c74b0a279b201a93adb7b79`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/fits/p100-3d-s0/i01250/placed/evaluation-density.f32.npy` (SHA256`ecd9be3587ec3986c0cab29b74ee745555f3c52ba9430a9101b5f6898b63ea93`), and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-2m-v1/figures/p100-3d-s0-i01250-v2/support-comparison.png`.


## 2026-10-17 08:52 UTC: first complete attraction control audited

The common-graphuniform15,2Dcontrol completes300Kupdates and passes its independent snapshot audit. OriginalB15/B250/B2000are5.9453%/40.8027%/67.1133%; denseB15/B250/B2000/B16000are1.4013%/17.2880%/51.8320%/74.6547%. Continuity is0.9445731926/0.9576834106. All optimizer counters equal300000, exported model weights match the checkpoint, and both-panel metric/cohort andCPUinference witnesses pass. Audit takes28.26seconds.

The historical original300K2Dcontrol has6.0253%/1.5173%tight recall, so the new control differs by−0.0800/−0.1160percentage points. This is a descriptive comparison: the first15neighbors of the common300graph and its random-draw cadence differ from the historical sampler. It confirms why both controls remain in the final126-family evaluation, without making a significance or equivalence claim. The100Kcontinuation occupies1884.84seconds including verification,loading,checkpointing and projection; the final50Kfit segment is907.94seconds.

The controller has advanced to3Duniform15(workerPID3099398); the scorer and full-family audit watcher remain live. Two of16milestones are scored and independently snapshot-audited; seven of eight fits remain. No weighting/support effect can yet be selected. Final queries stay sealed.

Artifacts: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-uniform-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/fits/2d-k15-uniform/complete.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/controller-progress.json`.


## 2026-10-17 09:14 UTC: bounded combination study and LAMP literature review

The 3D common-graph uniform15 control reaches 250K updates and passes its independent checkpoint/inference/metric audit. Original B15/B250/B2000 are 9.4440%/45.7147%/67.6680%; dense B15/B250/B2000/B16000 are 3.2373%/25.8267%/57.3773%/75.6480%. Continuity is 0.9557074722/0.9676706931. The audit takes 29.47 seconds. This is the third of16 milestones, with no final support/weight comparison yet; the original eight-fit GPU queue continues.

A separate CPU study registers the learned-logit300K models with the previously tested 2× local movement cap, in both dimensions. It projects their same2M training anchors, reuses the existing source-neighbor lookup and mode rule, and measures both reference panels. Controls are learned direct, original direct, and original plus the same cap. Three comparisons and a factorial interaction per dimension give72 scalar contrasts over nine metrics, with100K shared paired-query resamples. Both direct-control comparisons retain the existing one-percentage-point tight-gain screen and broad/cohort/continuity guards. A separate complementarity screen requires at least0.5 points of widest-budget gain over original-cap2 on both panels, positive family-adjusted lower bounds, and retained tight/broad/cohort/continuity scores. The combined candidate must pass all three comparisons; no automatic promotion follows.

The factor represents the whole learned-logit training branch, including its noise law and removal of native fog/tanh caps. An interaction here does not isolate the learned scalar. This is an adaptive development follow-up, registered after observing the previous two studies; final queries remain sealed. Unbounded learned-mode maps are intermediates and are not scored as additional candidates.

Preparation initially failed to import the repository package before creating any study or frozen code. Adding the repository root to the new source fixed script entry; the single frozen scientific run starts09:10:29 with an unchanged30-minute window. Its numerical and resource preflight passes: projected CPU costs155.47/146.06 seconds for the two anchor sets, forecast1052.29 seconds including headroom and scoring/audit allowance. Eight CPU/GPU witnesses per model pass the existing1e-5 absolute/relative tolerance. Storage plan increases from168.55 to169.55GiB; actual free disk was419.49GiB at09:09. No GPU allocation is added.

The library adds [0275, LAMP](../../research/markdowns/0275-lamp-local-affine-projection.md), bringing the count to276. The paper's control-based affine mapping is relevant to an alternative placement method, but its author Python implementation at commit79dc3e1 uses dense point-by-control distances, inverse rather than inverse-squared distance weights, and fixed2D operations despite a dimension argument. Source inspection is recorded in a [pinned audit](../../research/reviews/2026-10-17-lamp-source-audit.json); it is not installed or executed. No LAMP experiment is registered. The dense-matrix memory estimate in the note is an explicit calculation, not a measured allocation. The library distinguishes LAMP from our local-cap rule.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/contract.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/preflight.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-uniform-u0250000.json`, `gsv:/home/enjalot/code/latent-labs/research/markdowns/0275-lamp-local-affine-projection.md`.


## 2026-10-17 09:21 UTC: both attraction controls complete and audited

The common-graph uniform15 3D control completes300K updates and passes its independent audit in31.96 seconds. Original B15/B250/B2000 are9.8000%/46.0653%/67.8293%; dense B15/B250/B2000/B16000 are3.2373%/26.3573%/57.8493%/75.8080%. Continuity is0.9553498834/0.9670383716. The last50K fit segment takes917.91 seconds; cumulative100K fitting1823.14 seconds, with12.54 seconds for the last both-panel projection.

Against the historical original300K 3D model, tight point estimates differ+0.0760 percentage points on the original panel and−0.1067 on the dense panel. This is descriptive, with no significance or equivalence claim. Both controls remain required in the eventual126-contrast family. Four of16 milestones are now independently audited, and both common-uniform15 fits are complete. The GPU queue has advanced to2D weighted15, around52 successful updates per second initially. The remaining six fits and final-family audit are pending. The separate CPU combination is calculating its comparisons; no combined result is declared yet.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-uniform-u0300000.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/fits/3d-k15-uniform/u0300000/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/controller-progress.json`.


## 2026-10-17 09:24 UTC: learned-logit plus bounded placement passes in3D

The fixed cap2 combination completes and passes its independent audit. The3D candidate passes all three registered comparisons; the2D candidate fails. This is a development result from the existing5K queries and one pair of fitted trajectories, not held-out confirmation.

| Model and placement | Original B15 | Original B2000 | Dense B15 | Dense B16000 |
| --- | --- | --- | --- | --- |
| 2D original-direct | 6.0253% | 67.2053% | 1.5173% | 74.8840% |
| 2D original-cap2 | 6.4467% | 67.2293% | 2.1120% | 74.9707% |
| 2D learned-direct | 5.9053% | 67.6627% | 1.5307% | 75.6360% |
| 2D learned-cap2 | 6.5920% | 67.7307% | 2.2147% | 75.7120% |
| 3D original-direct | 9.7240% | 67.9693% | 3.3440% | 75.8827% |
| 3D original-cap2 | 11.4640% | 67.8707% | 6.1320% | 76.0013% |
| 3D learned-direct | 10.1773% | 68.9613% | 3.4667% | 76.8627% |
| 3D learned-cap2 | 12.0227% | 68.8973% | 6.6240% | 77.0187% |

For3D, the combined model improves tight recall over original direct by2.2987 percentage points on the original panel and3.2800 on the dense panel. The72-family adjusted intervals are[1.7846,2.8164] and[2.8200,3.7573] points. Against learned direct, tight gains are1.8453/3.1573 points and both family lower bounds are positive. All wider-budget, cohort-macro and continuity point guards pass against both direct controls.

Against original-cap2, widest-budget recovery improves1.0267/1.0173 points, with adjusted intervals[0.4907,1.5550]/[0.4326,1.6107]. This clears the new0.5-point practical complementarity threshold and positive-lower-bound requirement. Tight recall also rises0.5587/0.4920 points, while retention guards pass. The tight interaction intervals include zero on both panels: the result supports combining these two existing benefits, without establishing an additional interaction benefit. The training factor includes the entire learned-logit branch; it does not isolate the scalar or reverse the failed standalone-normalization comparison.

For2D, tight gains over original direct are0.5667/0.6973 points, below the one-point threshold. Against original-cap2, the original widest-budget gain interval includes zero. All point retention guards pass, but no2D candidate is accepted by this screen. No further cap grid is admitted by this contract.

The3D combination still trails the same-anchor3D t-SNE1250 snapshot in tight recall:12.0227%/6.6240% versus20.4013%/17.1000%. It retains higher widest-budget recovery:68.8973%/77.0187% versus62.3307%/71.9853%. This narrows the local gap while preserving broad recovery; it does not eliminate the tradeoff or establish full125M behavior.

Total CPU time is669.19 seconds(11.15 minutes), including61.09 seconds of audit. Peak RSS is1.326GiB, and retained study data before the figure is205.13MiB. The cost excludes prior model fitting and source-neighbor lookup construction. The audit replays all capped coordinates, full-anchor bandwidths, scalar mode and exhaustive radius witnesses, model inference, both-panel metric/cohort witnesses, all72 contrasts,100K explicit-query bootstrap draws and decisions. Maximum bootstrap discrepancy is3.12e-16. The worker exits, and the PNG/SVG pass visual review. Frozen scientific outputs are preserved.

The existing [NCVis note](../../research/markdowns/0221-ncvis.md) is updated with this local follow-up and its limitations. The new [LAMP note](../../research/markdowns/0275-lamp-local-affine-projection.md) remains a source-reviewed future alternative, with no implementation run. Library count276. The GPU attraction family continues; the final5K queries remain sealed and no125M projection has started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/summary.json` (SHA256`8a4e2d44e09a47cbf16dd2afd7515bbef5760daab1277c7c496323a8e08185b4`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/result-audit.json` (SHA256`422d0e081e0f25e5bdccee326f2080ddd01d360bdde02e91f2485b63937cfb2b`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-local-cap-v1/figures-v1/combination-recall.png`.


## 2026-10-17 09:41 UTC: next dose segment prepared; first weighted checkpoint audited

A complete runtime package is prepared for an unchanged-objective300K→400K continuation in both dimensions, with both reference panels, independent state/metric/bootstrap checks and updated dose curves. It delegates training to the exact frozen worker used before the pause; no sampling, loss, optimizer, scaler or RNG logic changes. New branch directories will start from byte-identical immutable300K checkpoints, including the2D snapshot rather than its301620 rolling race. The existing writer's atomic replacement is tested on this filesystem to preserve the source inode after a hardlink is seeded.

The CPU preparation passes in24.84 seconds. Both checkpoint/export pairs agree, all optimizer counters equal300K, states are finite, serialized RNG states are present, and eight CPU/GPU inference witnesses per dimension pass. Maximum absolute differences are2.86e-6/9.54e-7. This is a state and execution-preparation check, not a newly run GPU restart or400K quality result. A real invocation of the frozen controller without its required review decision refuses admission before creating any branch, window or terminal result; the current GPU compute PID3149055 remains unchanged.

The prospective comparison is400K minus its matching300K baseline in each dimension:18 scalar contrasts covering original B15/B250/B2000/continuity and dense B15/B250/B2000/B16000/continuity, with50K paired resamples. It reports the existing one-point tight-gain screen and broader/cohort/continuity guards, without using that screen as an automatic further-dose decision. All100K–400K original-panel points and available dense300K/400K points will appear in the curves; no quality extrapolation is plotted.

The measured previous100K segments predict3426.85 seconds of fitting for both heads.20% headroom plus600 seconds gives4712.22 seconds(78.54 minutes). The prepared limits are90 minutes for GPU work and two hours including scoring/audit/rendering, with the original campaign deadline still binding. No GPU admission, new window or continuation branch exists yet. A recorded review of the final attraction comparison—or its documented terminal failure—and actual exit of that queue, scorer and audit watcher are required before launch.1M remains conditional; this package authorizes no automatic extension beyond400K. The3GiB storage reservation increases the conservative plan to172.55GiB; free disk is about418.87GiB.

The first weighted15 checkpoint,2D at250K, is independently audited in28.80 seconds. Original B15/B250/B2000 are5.9373%/40.4333%/66.8160%; dense B15/B250/B2000/B16000 are1.4440%/16.9867%/51.6000%/74.5920%. Continuity is0.9437888324/0.9573581796. Against common-uniform15 at the same dose, tight point changes are+0.1147/−0.0187 percentage points. These are interim descriptive differences, not the registered final126-contrast comparison or a selected weighting result. Five of16 milestones are audited; the weighted2D fit continues to300K and the remaining cells remain queued.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/contract.json` (SHA256`8eab03ccff63155acb8c33823bfe19eb2ff5e729be9f7b3ad8eb4e0863932bd1`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/preparation.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/admission-refusal-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-weighted-u0250000.json`. No new literature entry is needed for this execution preparation; the library remains276 summaries. Final queries remain sealed.



## 2026-10-17 10:00 UTC: weighted2D endpoint audited; one2D movement-dose follow-up

The weighted15 2D branch reaches300K and passes its28.67-second independent checkpoint/state/metric audit. Original B15/B250/B2000 are5.9693%/41.0187%/66.6880%; dense B15/B250/B2000/B16000 are1.4747%/17.2680%/51.8493%/74.3107%. Relative to the matching common-uniform15 control, tight changes are+0.0240/+0.0733 percentage points, and widest-budget changes are−0.4253/−0.3440 points. These descriptive changes do not establish a winning weighting rule; the registered126-contrast family is still pending. Six of16 milestones are independently audited. The3D weighted fit is active, with300-neighbor branches still queued.

A separate prospective2D movement-dose study is now registered and running on CPU. It tests exactly one new multiplier,4× the distance to the15th fixed training-anchor coordinate, in both the original and whole learned-logit branches. Direct and2× maps remain fixed controls. Both primary tight gains must reach one percentage point with positive family-adjusted lower bounds; incremental gains over each branch's2× control must have positive lower bounds. Broader recall, continuity and all12-budget cohort-macro guards remain in force. Seven nine-metric contrasts, including a descriptive incremental interaction, share100K paired resamples. This adaptive follow-up does not change the earlier combination's separate complementarity screen or authorize a further cap grid. No new source search or neural training is needed.

The frozen plan allows600CPU seconds including audit, four threads,4GiB RSS and0.25GiB additional storage. The conservative campaign plan is172.80GiB, with about418.6GiB free. Training-anchor, evaluation-role, prior geometry, truth and control-score hashes are bound before generating new maps; scalar cap cases, contrast coefficients, bootstrap equivalence and screen boundaries pass preparation. The current3D t-SNE fit remains under its original10:29:44UTC deadline. Native400K continuation remains prepared but unadmitted pending the attraction-family review. No new paper was discovered in this step; the library remains276 entries, final queries remain sealed, and no125M projection has started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/contract.json` (SHA256`eb018b5232bebafdc2b9df488d73f90c7980860fb0d2439e0756acce369af934`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/execution.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k15-weighted-u0300000.json` (SHA256`e3ee2e25727870310dbfb440108c49a22c0aa77e960746d78984ec7b133351b3`).


## 2026-10-17 10:02 UTC: larger 2D cap fails the cross-panel screen

The single 2D cap4 follow-up is complete and independently audited. Neither the original nor learned-logit branch passes its registered screen. The larger allowance raises dense-panel tight recall but does not deliver the required one-point gain on the original panel.

| 2D model and allowance | Original B15 | Original B2000 | Dense B15 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: |
| Original direct | 6.0253% | 67.2053% | 1.5173% | 74.8840% |
| Original cap2 | 6.4467% | 67.2293% | 2.1120% | 74.9707% |
| Original cap4 | 6.4980% | 67.1600% | 2.9436% | 74.9373% |
| Learned direct | 5.9053% | 67.6627% | 1.5307% | 75.6360% |
| Learned cap2 | 6.5920% | 67.7307% | 2.2147% | 75.7120% |
| Learned cap4 | 6.4373% | 67.6387% | 2.9253% | 75.6187% |

Original cap4 versus direct gains 0.4727 / 1.4262 percentage points in tight recall on original / dense panels. The 63-family intervals are [0.1071, 0.8444] / [1.1356, 1.7221] points. All point retention guards pass, but the original-panel practical threshold fails. Compared with cap2, original-panel tight gain is only 0.0513 points, with interval [−0.2191, 0.3155], so the incremental screen also fails. Its original B250 and dense B2000 point losses versus cap2 remain just inside the half-point retention limit; their intervals are negative. Passing the point guard does not establish no loss.

Learned cap4 versus its own direct model gains 0.5320 / 1.3947 points in tight recall and passes point retention, again missing the original-panel practical threshold. Compared with its cap2 control, original tight recall falls 0.1547 points and original B250 falls 0.5587 points, exceeding the allowed half-point loss. Original B250 also falls 0.5647 points versus original direct. The incremental interaction intervals include zero on both tight metrics. The whole training branch remains the factor; this does not isolate normalization.

The result supports keeping the earlier 3D cap2 combination as the stronger development candidate and does not justify a further 2D cap sweep. No earlier contract or result is rewritten, no candidate is automatically promoted, and final queries remain sealed. The original 250K and dense 2M panels are both needed: selecting only the dense tight metric would conceal the failed cross-panel screen.

The CPU run takes 76.90 seconds, including 49.15 seconds of independent audit. Peak RSS is 617.24 MiB; retained study data before figures is 82.19 MiB. This excludes earlier model fitting, anchor inference and source lookup. All new coordinates are reproduced exactly, six exhaustive radius witnesses per branch pass, all six cells' metric/cohort witnesses pass, and all 63 contrasts, 100K paired resamples and decisions replay. Maximum bootstrap discrepancy is 2.08e-16. The process has exited, and the PNG/SVG pass visual review. Conservative storage plan stays 172.80 GiB, with about 418.6 GiB free.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/summary.json` (SHA256 `619c4621486c71b7fcef5876a0c3b5c886eb69d9fba55b3b07bd569ca2447866`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/result-audit.json` (SHA256 `3e9fea2c649db36080b22da94c134ec480ec946e57def8af5c3f4175336220be`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/2d-cap4-v1/figures-v1/movement-dose.png`.


## 2026-10-17 10:13 UTC: seventh attraction checkpoint audited; terminal t-SNE accounting qualified

The 3D weighted15 branch's 250K checkpoint passes its 29.65-second independent audit. Original B15/B250/B2000 are 9.3280% / 45.6560% / 67.4200%; dense B15/B250/B2000/B16000 are 3.0533% / 25.4560% / 57.2747% / 75.5867%. Continuity is 0.9548678258 / 0.9675200296. Against the common-uniform15 control at the same dose, tight point changes are −0.1160 / −0.1840 percentage points. These are interim descriptive results; the final 126-contrast comparison remains pending. Seven of 16 milestones are now independently audited, and the fit continues toward 300K.

The current 3D t-SNE fit is unlikely to finish 2,250 iterations within its unchanged 10:29:44 UTC deadline. A small training-only diagnostic now qualifies a way to distinguish its legacy worker's saved iteration count from actual completed updates. Installed openTSNE prints each 50-step completion after applying the 50th update, whereas its interruption callback runs before the numbered update. Ordered call-start/completion lines therefore distinguish a saved completed block from an interruption at exactly step 50, where the old worker's reported count is one too high.

Four 512-anchor Barnes–Hut cases cover ordinary 50 updates and interruption at callbacks 5, 20 and 50. Coordinates, optimizer gains/update and affinity arrays match explicit runs of 50, 4, 19 and 49 updates respectively; after serialization, each continues exactly to 100. Combined-block, older atomic-checkpoint and malformed-log checks also pass. The diagnostic uses four CPU threads and takes 6.91 seconds; it reads no live checkpoint and computes no quality scores. The 0.05 GiB reservation brings the storage plan to 172.85 GiB.

This qualifies the decoder, not the current production checkpoint. Any later continuation must first wait for actual process exit, hash and inspect the stable checkpoint, validate the complete single-attempt log and original fit binding, and record a separate bounded continuation decision. No continuation is registered or launched by this diagnostic. The queued native-initialized experiment keeps its place after the existing CPU queue. The GPU family, original t-SNE deadline and native400K preparation are unchanged. Final queries stay sealed; literature count remains 276, with this implementation detail appended to the existing openTSNE note.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-terminal-accounting-v1/complete.json` (SHA256 `1f58c5999ef316e60a64351a06d5ce5899bb4facbfd72ae90e8f681b9b076b8a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-terminal-accounting-code-v1/manifest.json` (SHA256 `9744350e6cc404247fad2d2d217ab8b8a4860b3fa58ad57077b61f0af3b5b19a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-weighted-u0250000.json` (SHA256 `64849fd0205fa8ca8593d9e003e6d3e7926c51783a79f66ca808e7ea640df4dd`).


## 2026-10-17 10:27 UTC: weighted15 endpoints complete; bounded 3D t-SNE completion prepared

Both weighted15 branches now have independently audited 300K endpoints. The 3D endpoint gives original B15/B250/B2000 of 9.5800% / 45.6640% / 67.2907%, and dense B15/B250/B2000/B16000 of 3.0733% / 25.7787% / 57.4680% / 75.5080%. Continuity is 0.9546544729 / 0.9669160057. Relative to common-uniform15 at 300K, tight point changes are −0.2200 / −0.1640 percentage points; original widest recovery falls 0.5387 points. Its checkpoint, inference and metric audit takes 29.33 seconds. Eight of 16 milestones are audited. The 2D uniform300-neighbor branch is now running; the complete 126-contrast support/weight comparison remains pending.

A complete successor runtime is prepared to finish the original 3D p100/PCA t-SNE trajectory at 2,250 actual updates if the current shared six-hour window ends first. The original run, deadline and result remain separate. The new runtime preserves the existing coordinates, joint affinity matrix, optimizer gains and momentum. Before any continuation fitting, it requires a recorded review of the original terminal result and stable checkpoint/log hashes, actual exit of all baseline processes, and then actual exit of the queued native-initialized experiment and its audit watcher. That queued experiment keeps priority.

The package qualifies the parent count using the tested ordered-log decoder, checks bindings and affinity witnesses, and runs a full 2M-state exact restart canary: two updates versus one update, serialization, and one more update. Canary updates are discarded. Only after that passes can a fresh load of the unchanged parent continue. The runtime allows 300 seconds for qualification within a two-hour fit window, then an independent final-checkpoint audit, both-panel scoring and a separate metric/bootstrap audit. The total window is 2.5 hours, still bounded by the original campaign deadline; no retry renews it. Admission also requires a forecast based on the slowest of the most recent five complete 50-step blocks, with 35% headroom and 180 seconds.

The registered endpoint comparison is against the existing 1,250-step map, native300K inference, and learned-logit plus cap2. All 12 recall budgets, cohort macros and continuity are measured. Three nine-metric contrasts share 50K paired resamples in a family of 27. The earlier-dose comparison is descriptive; the native-reference screens report the existing one-point tight-gain and broader/cohort/continuity criteria. No automatic promotion or further extension is included. Original and dense recall curves will be exported as PNG/SVG after audit.

Both interpreter import checks, syntax validation, hand-calculated contrast coefficients and explicit-versus-frequency resampling checks pass. A real invocation without the required terminal review refuses before writing any execution window, fit directory or terminal result. No live checkpoint has been opened, no production restart canary has run yet, and no new fit is admitted. The 25 GiB reservation covers new checkpoint writes and increases the conservative storage plan to 197.85 GiB; free disk is about 418.4 GiB. Native400K continuation remains separately prepared and awaits the final GPU attraction-family review. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/contract.json` (SHA256 `42f67bbf31564ad335bb355ae8f88e020399d15210631be2bb5437db651bd6fe`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-code-v1/manifest.json` (SHA256 `6ce0d0c392316af8baf06c4647ca9395485e56b7407c2ca030f37aad2a3ba80b`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/preparation-checks.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k15-weighted-u0300000.json` (SHA256 `ad14c13b0063e39fe86d11823c636d76b2b16884615464bd5d40a71b63b41e8f`).


## 2026-10-17 10:36 UTC: original t-SNE window ends; initialization starts and 3D completion queues

The original shared t-SNE window has ended. Its 3D worker checkpoints cleanly and exits with code0; the fit remains incomplete because the 2,250-step snapshot was not reached. The scorer and controller also exit, preserving five audited/scored snapshots out of the six planned. The original summary is left incomplete. The checkpoint save finishes 19.63 seconds after the fit deadline, within the controller's existing 45-second termination grace; this is recorded explicitly rather than extending or resetting the six-hour window.

A separate inspection runs only after all original processes exit. The stable pickle reports1,895 iterations, while the ordered log shows37 completed50-step blocks and an interrupted callback45 in the next block. The actual state therefore contains1,894 completed updates. Binding, NumPy/openTSNE versions, finite coordinates/optimizer arrays, the joint-matrix shape and mass, and unchanged file hashes/inode/mtime all pass. The inspection takes17.62 seconds and peaks at10.61GiB RSS. It reads the terminal checkpoint; it does not run optimization or compute quality scores.

There are356 actual updates left to reach2,250. Their forecast is4,935.69 seconds(82.26 minutes), including35% headroom and180 seconds, which fits the separately prepared two-hour fit window. A recorded review admits that bounded completion subject to the full-state restart canary and queue/resource checks. Controller3250707 is confirmed live and waiting for actual native-init controller, fit/scorer and audit-watcher exit. No new fit window exists yet, and the full2M restart canary has not run. The original checkpoint remains unchanged.

The native-initialized2D t-SNE fit starts at10:30:09UTC after the original queue exits. Its fit deadline is12:00:09 and whole-program deadline12:30:09. Worker3246722 is confirmed optimizing. GPU worker3236546 continues the2D uniform300-neighbor branch. Thus the initialization test retains its place and the3D completion follows it; GPU attraction and the pending native400K review stay independent. The conservative storage plan remains197.85GiB. Free disk is about408GiB after the new initialization checkpoint is written, within its existing reservation. Final queries remain sealed and no125M projection is started.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/terminal-parent-review.json` (SHA256 `bc27233d688502a7aa9e0227021f89e9dadfd7504c1b93ecb7f8966e5cf89930`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/decision.json` (SHA256 `8445e811528616f5066db8757f89209b4580a25a14ca453fdc71b28cca73a672`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/window.json`.


## 2026-10-17 10:40 UTC: first uniform300 checkpoint loses local and broader recovery

The first broad-support checkpoint, 2D uniform300 at 250K total updates, passes its independent 31.33-second state/inference/metric audit. Original B15/B250/B2000 are 4.4827% / 36.3827% / 66.5920%; dense B15/B250/B2000/B16000 are 0.9480% / 12.9987% / 45.4400% / 73.2013%. Continuity is 0.9461418183 / 0.9563085644.

Against the common-uniform15 control at the same dose, tight point changes are −1.3400 / −0.5147 percentage points on original / dense panels. Original B250 falls 4.1493 points, and dense B250/B2000/B16000 fall 3.9813 / 5.9480 / 1.4560 points. This interim result supplies no evidence that simply widening uniform attraction fixes the gap. It is only 50K updates after the inherited200K parent; the registered300K endpoint and weighted300 branches are still pending. No early stopping or final-family conclusion is introduced. Nine of16 milestones are audited.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-uniform-u0250000.json`. The native-initialized2D t-SNE fit remains active, with the reviewed3D completion queued behind it. Final queries remain sealed; storage plan197.85GiB and literature count276 are unchanged.

## 2026-10-17 10:52 UTC: LargeVis source review separates attraction, noise and dose

The existing LargeVis entry0032 is corrected against the primary paper and author code at commit `feb8121e8eb9652477f7f564903d189ee663796f`. The paper reports fitted2D layouts and label-neighbor classification, not held-out OpenAlex neighbor recovery or a learned transform. The previous note's incomplete authorship and unsupported benchmark/scalability claims are removed. The source audit records file hashes, weighted-degree noise, the stabilized/clipped coordinate updates and the code's20-billion-positive-edge default at2M vertices. Those are individual coordinate-edge samples, not neural minibatch updates.

The sampling review rules out a spurious missing-symmetrization proposal. For row-normalized conditionals C and symmetric attraction loss L, `sum(C/N * L) = sum((C+C.T)/(2N) * L)`. Our weighted300 arm therefore already has the corresponding expected symmetric attraction, up to its independently bounded CDF rounding. An exact rational asymmetric-conditional witness passes. Ordered source marginals and coupled negatives can differ; complete losses, neural versus free-coordinate optimization and trajectories are not equivalent. No new GPU arm is introduced by this observation.

A separate analytic calculation qualifies the dose comparison:100K added updates supply163.8M positive draws. Under independent uniform sampling, expected directed-edge coverage is99.5746% for2M×15 versus23.8907% for2M×300. At50K it is93.4781% versus12.7594%. These expectations concern only the new segment, not inherited exposure or actual draw traces. Coverage is neither a convergence requirement nor a prediction that more updates will improve quality. The fixed-pair-budget factorial remains useful, and its weighted300 endpoints remain pending. No1M extension follows from the paper's sample count.

The [LargeVis note](../../research/markdowns/0032-largevis.md) and [source audit](../../research/reviews/2026-10-17-largevis-source-audit.json) preserve these distinctions. Literature count276 is unchanged. At10:52, the2D uniform300 fit is finishing its300K endpoint; native-initialized t-SNE has passed1,250 iterations, with3D completion still waiting for its actual exit and audit. Roughly407.5GiB remains free. The final5K queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0032-largevis.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-largevis-source-audit.json` (SHA256 `6ba7af8e85ec83b06045cff879c4fa7047a1bf63e08eb32c9812bb5c998638da`).


## 2026-10-17 10:54 UTC: uniform300 2D endpoint remains below its matched control

The 2D uniform300 branch finishes at300K total updates and passes its independent state, inference and metric audit in27.81 seconds. Its100K added fit takes1,752.87 seconds(29.21 minutes), with163.8M successful positive draws. Original B15/B250/B2000 are4.4347% /36.4560% /66.9800%; dense B15/B250/B2000/B16000 are0.9453% /13.0200% /45.6307% /73.5413%. Continuity is0.9470295547 /0.9573167257.

Against common-uniform15 at the same300K endpoint, tight point changes are−1.5107 /−0.4560 percentage points on the original/dense panels. Original B250 falls4.3467 points; dense B250/B2000/B16000 fall4.2680 /6.2013 /1.1133 points. The extra50K segment from250K increases widest-budget recall by0.3880 /0.3400 points but does not recover tight recall. These are descriptive checkpoint comparisons; the registered126-contrast family and weighted300 endpoints are still pending. No final-family inference, early stopping or automatic dose extension is introduced.

Ten of16 milestones are now independently audited. The controller observes actual exit of the completed2D worker and starts3D uniform300, worker3274477. The native-initialized2D t-SNE fit remains active beyond1,300 iterations; reviewed3D completion is still queued behind its fit, scoring and audit. Native400K remains prepared and unadmitted pending the attraction-family review. Final queries remain sealed.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-uniform-u0300000.json` (SHA256 `f12afa25f9c0c0b48f948e41d2167677d6ced3ebc7b8ac358808316707eda6c6`).


## 2026-10-17 11:01 UTC: final attraction figures prepared behind the complete-family audit

A separate frozen renderer is ready for the attraction study's final300K endpoints. It will plot all12 recall budgets on both panels in2D/3D, with the historical recipe and common-uniform15 controls alongside the three candidate laws. A second figure will show tight-recall differences against both controls using the existing100K paired-query resamples and126-contrast family intervals. All126 contrasts will also export to CSV, with the plotted means and gate outcomes in JSON. No new scores, resamples, contrasts or selection rules are introduced.

The renderer requires the complete terminal result, passing independent result audit, passing audit-watcher terminal receipt and actual exit of captured controller/scorer/audit processes. It binds the comparison, audit, score receipts and per-query arrays by hash, recomputes only displayed means, and checks those means against the audited contrasts. It has a120-second CPU allowance inside the existing study deadline, a2GiB RSS cap, the150GiB disk floor and16GiB available-host floor. Its25MiB output allowance is covered by the existing8GiB study reservation; the overall197.85GiB storage plan is unchanged. Existing figures cannot be overwritten.

Syntax/import checks, repository-to-frozen byte identity and all four historical-control panel loads pass. An actual invocation refuses because the complete family is absent, before creating an output directory. Preparation takes0.59seconds. The final render and manual PNG inspection remain pending; no render watcher or new fit is launched. GPU3D uniform300 and native-initialized2D t-SNE remain live. At11:00UTC they are near226K updates and1,650 completed iterations respectively; free disk is407.29GiB. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-final-figure-code-v1/manifest.json` (SHA256 `4541c2a5c1e461424f8a0e9f4dba90636dc40e17c691d82d13403093b078f2cc`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/final-figure-execution.json` (SHA256 `571c4fc2d4e045f5db043b73d232838bdae228f29071747ae55c50084aedd298`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/final-figure-preparation.json` (SHA256 `bf5e5689e2748acd439cf872d1a8469b58182c8b82069e8a1320038e7a3b8ddc`).


## 2026-10-17 11:10 UTC: 3D uniform300 trades tight recovery for widest-budget recovery

The3D uniform300 checkpoint at250K total updates passes its independent state/inference/metric audit in27.29seconds. Original B15/B250/B2000 are8.1040% /44.0987% /69.4813%; dense B15/B250/B2000/B16000 are2.4480% /22.1760% /54.1720% /75.8653%. Continuity is0.9592903411 /0.9677983322.

Against the common-uniform15 checkpoint at the same250K dose, tight point changes are−1.3400 /−0.7893 percentage points. Original B250 falls1.6160 points and dense B250/B2000 fall3.6507 /3.2053 points. The widest original/dense budgets rise1.8133 /0.2173 points. Thus uniform broad support does not give an across-budget improvement at this interim checkpoint. These are descriptive changes after50K adaptation; the300K endpoint, weighted300 arms and final126-contrast comparison remain pending. No early stop or final-family conclusion is introduced.

Eleven of16 milestones are independently audited. GPU worker3274477 continues the3D uniform300 fit toward300K. Native-initialized2D t-SNE remains live beyond2,000 iterations, with the reviewed3D continuation still queued. The prepared final-family figure renderer and native400K continuation remain unlaunched. Final queries remain sealed.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k300-uniform-u0250000.json` (SHA256 `2710d9e444e04b05c56d5b12ff595365ce5e64bb0653277c042a6bc4da212232`).


## 2026-10-17 11:16 UTC: saved12M parents support a possible matched-update comparison

A CPU-only inspection confirms that both original12M models retain valid90K model, optimizer, scaler and RNG states. Their model exports agree exactly with checkpoints, all optimizer counters are90K, model-state hashes match the original receipts, and tensors are finite. The original native recipe and source-code hashes match the2M recipe. The12M training IDs contain the2M/4M prefixes exactly and are disjoint from both fixed reference panels and the5K development queries. Final-test IDs are excluded. Existing qualified-selection receipts supply the vector-family exclusion evidence; this inspection rechecks IDs, not vector families, and does not rehash the full source-vector store or read evaluation coordinates.

Continuing both12M heads from90K to300K would add210K updates per head. Extrapolating the October15 measured rates gives6824.05seconds(1.896hours) for both fits, or8788.86seconds(2.441hours) with20% headroom and600seconds. The historical whole-device peak is21.254GB, below30GB. These are a historical-rate forecast and historical memory observation, not a fresh GPU qualification or quality prediction.

This could compare larger training support with the existing2M300K models at the same successful-update budget. It would still compare existing pipelines: the12M spill graph has99.388% audited strict recall, versus about99.844% for the2M graph, and graph construction and per-point exposure differ. It is not an isolated causal estimate of sample count. Earlier2M/4M30K comparisons were close and do not establish that more support will help.

The inspection passes in1.38seconds with1224.8MiB peak RSS. No GPU is used, no quality scores are computed, no new storage is reserved and no training runtime or fit is admitted. Fresh GPU restart qualification, a concrete comparison contract and a recorded post-attraction-family resource/priority review would still be required before launch. The2M400K package remains the already-prepared dose continuation;1M remains conditional.

Meanwhile, native-initialized2D t-SNE completes2,250 iterations at11:13:41UTC after2,611.77seconds(43.53minutes). Its fit worker exits and scorer3301687 is confirmed live. The3D t-SNE completion keeps waiting for scoring and audit exit. GPU3D uniform300 continues toward300K. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/size-dose-feasibility-v1/complete.json` (SHA256 `807dcb9134119d3b8457c43c92b4eacbc8edf65d20a1b69fd5357c755eb27deb`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/size-dose-feasibility-code-v1/manifest.json` (SHA256 `1ced0b0a6be316e582dd5c90c155847a45fb76abb6fe3673470f1a08ca31b446`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/fit/progress.json`.


## 2026-10-17 11:23 UTC: neural initialization fails the recovery screen;3D restart passes

Native-initialized2D t-SNE completes all three registered snapshots. Fitting takes2,611.77seconds(43.53minutes), scoring167.85seconds and independent audit24.26seconds. The audit checks the full training-anchor median spacing, scalar placement witnesses, both panels' recall/continuity witnesses and cohort means, and explicitly replays the50K paired-query bootstrap with the54-contrast correction. Maximum bootstrap floating-order difference is4.33e−15. All three candidates fail the registered screen.

| Iterations | Original B15 | Original B250 | Original B2000 | Dense B15 | Dense B250 | Dense B2000 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|750|17.4027%|44.7333%|59.8480%|13.0727%|42.0093%|57.8493%|69.4400%|
|1,250|18.3496%|44.4040%|59.7933%|14.0587%|43.2301%|57.8333%|69.4467%|
|2,250|18.8611%|44.0840%|59.7240%|14.9613%|43.6640%|57.6453%|69.5013%|

At2,250, tight gains over direct native300K are+12.8358 /+13.4440 percentage points, but widest-budget changes are−7.4813 /−5.3827 points. The worst cohort-macro change is−8.4588 points. Both continuity point-retention guards pass, which does not erase the recall/cohort failures. Original/dense continuity is0.9405137957 /0.9552708914.

Against PCA at the same2,250 iterations, original/dense tight changes are−0.0469 /+0.0493 points, with family95 intervals[−0.3577,+0.2638] /[−0.2999,+0.3990]. Widest changes are−0.0427 /+0.1680 points, intervals[−0.6358,+0.5587] /[−0.4289,+0.7659]. These unresolved differences are not equivalence. The test uses neural coordinates rescaled to first-axis standard deviation1e−4 with matched jitter,250 early-exaggeration and2,000 normal updates. It does not test normal-phase-only refinement from an established coordinate scale, other schedules, or training-seed variation. No further initialization fit is registered.

The six-panel PNG/SVG and all54 contrasts asCSV are exported. Manual PNG inspection passes: labels and captions are legible, all budgets are visible and the near-overlap of PCA/native curves is accurately represented. The existing initialization library notes0003/0267 now include this result; library count276 is unchanged. Final test queries remain sealed.

After verified native-init controller/scorer/audit exit, the3D continuation opens its window at11:17:10UTC: fit deadline13:17:10, whole-program deadline13:47:10. The full2M two-update versus one-update/pickle/one-update restart canary passes exactly, with unchanged parent state and affinity fingerprints. Qualification takes101.44seconds and peaks at21.25GiB RSS; its updates are discarded. Worker3309162 is confirmed live continuing from1,894 actual updates toward2,250. The original six-hour t-SNE result remains incomplete and unchanged.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/summary.json` (SHA256 `c7372cf14078c9ef84f0a098f9def3b979478d938a1b0abcf7677dbc06c06290`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/result-audit.json` (SHA256 `57133b7256dbbd085c3c97f56cb3e8cde9db6d0c1dc1fd445544609421cfbb02`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/figures-v1/native-initialization-recall.png`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-init-tsne-2m-v1/figures-v1/visual-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/parent-qualification.json` (SHA256 `6f8ecb2f398858f5f17500261283d90c69b14aa29da8f2548ccf4a424be10efa`).


## 2026-10-17 11:26 UTC: both uniform300 endpoints audited; weighted300 begins

The3D uniform300 endpoint at300K passes its independent state/inference/metric audit in29.61seconds. Original B15/B250/B2000 are8.1467% /44.1547% /69.5013%; dense B15/B250/B2000/B16000 are2.5627% /22.4173% /54.2120% /76.0027%. Continuity is0.9595479521 /0.9682325885.

Against the matched uniform15 endpoint, tight point changes are−1.6533 /−0.6747 percentage points. Original B250 falls1.9107 points; dense B250/B2000 fall3.9400 /3.6373 points. The widest original/dense budgets rise1.6720 /0.1947 points. The extra50K segment raises tight recall only0.0427 /0.1147 points and widest recall0.0200 /0.1373 points. These descriptive results show a retained tradeoff at the endpoint; final126-contrast inference and the weighted300 cells are still pending.

Six of eight fits and12 of16 milestones are complete and independently audited. Controller3058930 observes the3D worker's exit and starts2D weighted300, worker3313701;3D weighted300 follows. The3D t-SNE continuation, worker3309162, remains live. The400K native package is still prepared but unadmitted, and12M matched-dose work remains a feasibility result only. Storage plan197.85GiB is unchanged; roughly406.9GiB is free. No final-test queries or125M projection are used.

**Machine:** GSV
**Asset:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/3d-k300-uniform-u0300000.json` (SHA256 `1469f388e72268c4b675404af31f9136b70fee66d505ca32eea77e4073e2853d`).



## 2026-10-17 11:56 UTC: weighted300 2D endpoint audited; matched-size runtime prepared

The weighted300 2D branch completes 300K total updates. Its 250K and 300K snapshots pass independent checkpoint, optimizer, inference and both-panel metric audits in 28.87 and 29.15 seconds. These are development-panel point estimates; the registered 126-contrast final family still awaits the 3D weighted300 branch.

| Total updates | Original B15 | Original B250 | Original B2000 | Dense B15 | Dense B250 | Dense B2000 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250K | 5.6227% | 39.4840% | 67.2933% | 1.3947% | 15.8547% | 50.1507% | 74.7347% |
| 300K | 5.3027% | 39.4480% | 67.0720% | 1.2013% | 15.5413% | 49.9667% | 74.3773% |

At 300K, original/dense continuity is 0.9451955674 / 0.9574552843. Relative to uniform300, weighting raises tight recall by 0.8680 / 0.2560 percentage points. Relative to the common uniform15 control, tight recall falls 0.6427 / 0.2000 points, original B250 falls 1.3547 points and dense B250/B2000 fall 1.7467 / 1.8653 points. The last 50K updates lower tight recall 0.3200 / 0.1933 points. More updates did not improve this branch monotonically. This is not a final-family inference, a LargeVis implementation test or a general claim against affinity weighting.

Seven of eight fits and 14 of 16 milestones are complete and independently audited. Controller3058930 observes worker3313701 exit and starts the final 3D weighted300 worker3353843. The CPU 3D t-SNE continuation is still live, with 2,094 updates checkpointed and at least 2,113 actual updates at its latest observed callback. Its qualified continuation window is unchanged.

The prospective matched-size package is now frozen and CPU-prepared. It continues the existing 12M90K parents to 100K, 200K and 300K in both dimensions, visiting both dimensions at each dose. The unchanged native sampler, loss, architecture, optimizer, AMP and private/global RNG states are retained. A new wrapper deep-copies loaded CPU optimizer state; it must pass full-resident 12M GPU checks of 128 continuous versus 64+serialized64 updates, plus fresh timing, before any production fit. Canary updates are discarded. Interrupted segments are preserved and cannot restart automatically.

The study compares 12M and existing 2M models at all three update counts on both development panels, adding dense references for the immutable 2M100K/200K controls. The 90 registered contrasts comprise 54 matched-size metrics, 18 within-12M dose metrics and 18 changes in the matched-size gap. It uses 100K paired-query resamples with seed2026101751. Only the final 300K matched-size comparisons have a primary screen: both B15 gains at least one percentage point with positive family95 lower bounds, broader/continuity differences at least −0.005, and all twelve recall/continuity cohort-macro comparisons at least −0.01. Intermediate and within-size comparisons remain descriptive; no automatic promotion or further dose is allowed.

This holds successful update count fixed, not all data-pipeline properties. The existing graph builders/accuracy and expected per-point exposure differ. It is not an isolated causal estimate of sample count. Earlier 2M/4M30K results were close and do not guarantee a benefit from larger support. The historical fit forecast is 1.896 hours for both heads, or 2.441 hours with 20% headroom and 600 seconds. Fresh measured timing must fit the three-hour GPU window; the whole study has a 3.5-hour window. Admission requires recorded final attraction and 400K evidence review plus actual predecessor exit. Neither a new GPU window nor a fit has been admitted.

CPU preparation passes in 27.41 seconds: every registered input byte is rehashed, nested IDs and evaluation disjointness are rechecked, original parent states/runtime match, ten sign-sensitive contrast oracles pass, the nested optimizer/RNG clone is isolated, all frozen modules import without CUDA initialization, and the real controller refuses missing admission before creating a window. An earlier unfrozen preparation assertion distinguished OrderedDict from dict although every model tensor was equal. The preserved diagnostic documents the correction to tensor-wise comparison; no frozen worker or scientific result was changed.

The new package reserves 6 GiB, bringing the campaign storage plan to 203.85 GiB. About 396.0 GiB remains free at 11:55:57 UTC, above the 150 GiB floor. Existing 400K preparation remains unadmitted pending the final attraction review. Final queries remain sealed and no 125M projection is started. The existing LargeVis library note0032 now links these local limits and the matched-size design; the library remains at 276 summaries.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-weighted-u0250000.json` (SHA256 `cd45eceb32a279bf8ead510f0c642c4651753f83205bdc148dfc24d0305c526a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/snapshot-audits/2d-k300-weighted-u0300000.json` (SHA256 `bdd552c06b46edca5ed93333677118500e34de56c85ce85b09207beb84cb10d0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/contract.json` (SHA256 `8dab7504ada4221c76b787555521e0e792b37a570188ef527a5ac76bea56614e`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-code-v1/manifest.json` (SHA256 `3eb1bf9e109192d4df9e543d088a00871f2c383b4d61ac91c22b9d54d609c4b4`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/preparation.json` (SHA256 `9cb24b2b7437839c7ca7659b125b38508e9cdd2a87ab523e74b4d50fa8fce9c7`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/size-dose-preparation-diagnostic-v1/complete.json`.


## 2026-10-17 12:36 UTC: attraction family closes; 3D t-SNE completed; bounded 400K admitted

All eight attraction fits and sixteen 250K/300K milestones are complete. The independent final audit verifies every checkpoint/export, optimizer count, CPU inference witness, both-panel metrics and cohorts, then independently replays the 126-contrast family with 100K paired-query draws. It passes in 100.82 seconds; maximum bootstrap floating-order discrepancy is 1.01e-15. No alternative passes the registered improvement-and-retention screen against both the common uniform15 control and the historical native300K model. The eight observed fit-job windows total 14,920.75 seconds (4.145 hours), including their loading/projection overhead.

Weighted300 finishes with original/dense B15 of 5.3027% / 1.2013% in 2D and 9.4067% / 3.0960% in 3D. These trail common uniform15 by 0.6427 / 0.2000 and 0.3933 / 0.1413 percentage points, respectively. The width-by-weight interaction is positive for original B15 in both dimensions: 2D +0.8440 points, family95 interval [0.2907, 1.4133]; 3D +1.4800 points, interval [0.8382, 2.1377]. The dense interaction is +0.1827 points in 2D with an interval crossing zero, and +0.6973 in 3D with interval [0.2678, 1.1440]. Weighting offsets part of the wider graph's loss; this interaction does not establish a better map. These are adaptations of our native neural objective, not LargeVis fits. Both final PNGs are manually inspected and legible; SVGs and all 126 contrasts are exported.

The separately registered 3D t-SNE continuation completes its remaining 356 updates, reaching 2,250 actual updates. Fit time is 3,514.43 seconds (58.57 minutes), after the full-state restart qualification; the whole continuation program takes 3,778.94 seconds. State and result audits pass, including the 27-contrast/50K-draw replay. Original B15/B250/B2000 are 20.2627% / 45.6027% / 62.1387%; dense B15/B250/B2000/B16000 are 17.5219% / 45.3213% / 59.2947% / 71.8627%. Continuity is 0.9510931983 / 0.9645381259.

Relative to the 1,250-update snapshot, dense B15 improves 0.4219 percentage points with family95 interval [0.1908, 0.6556]. Original B15 changes −0.1387 points with an interval crossing zero. Original/dense B250 and dense B2000 decline with negative intervals. Against native300K, tight recall gains 10.5387 / 14.1779 points, but widest-budget recovery loses 5.8307 / 4.0200 points and the worst cohort-macro change is −6.7279 points. The learned-normalization-plus-cap2 control also wins on widest recovery. Both practical retention screens fail. The completed continuation figure is manually reviewed. The original six-hour attempt remains incomplete at five of six snapshots; its files and accounting are unchanged.

A new short 2D refinement tests a question left open by the failed tiny-scale initialization experiment. The native300K anchor layout has RMS radius 11.9271, versus 131.8065 for completed PCA t-SNE; the earlier tiny initialization reduced native scale about 85,474-fold. A training-only diagnostic therefore registers a single RMS match factor of 11.0510441549. Fresh normal-phase t-SNE starts at that established scale, without jitter or early exaggeration, and saves fixed 10/50/200-update snapshots. The same immutable p100 joint matrix is reused.

For unseen points, the method transfers softmax-weighted displacements of their thirty source-space anchor neighbors onto their original neural positions. It tests uncapped displacement and a cap of twice the old local radius. Unlike absolute neighbor placement, zero refinement is bit-identical to direct inference on all 2,005,000 evaluation rows, including signed zero. Scalar transport witnesses and cap checks pass. This is displacement interpolation, not LAMP's local affine fit. No evaluation metric selected the scale or snapshot schedule.

Compact t-SNE checkpoints keep coordinate, gain and momentum arrays plus parameters while referencing the immutable joint matrix externally. A first small canary fails an overly strict scalar-KL equality assertion; its failure and diagnostic are preserved. The diagnostic establishes exact optimizer arrays despite floating reduction differences, and separately frozen v2 explicitly allows only a scalar-KL tolerance. The full 2M check then passes four continuous versus two-plus-serialized-two updates with exact coordinate/gain/update arrays and unchanged parent/P. Its 8.53e-13 KL discrepancy is within the registered 1e-10 scalar tolerance. Qualification takes 49.84 seconds and its updates are discarded. This avoids copying the approximately 11 GB affinity matrix into every checkpoint; the main 2M optimizer arrays occupy 96 MB.

Production refinement completes all 200 updates in 483.96 seconds (8.07 minutes) at 12:34:20 UTC. Scoring and independent auditing of six variants across the registered 81-contrast family are running; no quality gain is claimed. The original fit/program deadlines remain 12:55:12 / 13:25:12 UTC. New diagnostics and the refinement reserve 2.04 GiB, bringing the campaign plan to 205.89 GiB. About 394.8 GiB is free at 12:35:42 UTC.

After final attraction audit, visual review and actual predecessor exit, a concrete decision admits the immutable native2M300K parents to one additional 100K segment in both dimensions. Controller3406251 starts at 12:34:17 UTC; 2D worker3406736 is live. Historical rates predict 57.11 minutes of fitting for both heads, or 78.54 minutes with headroom. These are forecasts. The fit/program windows end 14:04:17 / 14:34:17 UTC. New 400K results must pass their own state, metric and paired-comparison audits. There is no automatic 1M extension. The prepared 12M matched-dose study remains unadmitted until this result is reviewed. Final queries remain sealed and no 125M projection starts.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/comparison.json` (SHA256 `002a66d1d043b066e50d0fd546763e4a1a6f452c57c527ecb13dd050f28e16de`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-training-v1/result-audit.json` (SHA256 `d8a1febd883ee40d8d904453abe8ec45f10452a71bec0fd67419069538e6a3f0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/large-tsne-3d-completion-v1/summary.json` (SHA256 `67c7d74b6eb440fef8d5ed5486fbaefdb986b9323a65ea6999c92cf2209a594f`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/contract.json` (SHA256 `3ba1d2409ad31c1d765af5a3629a726b9406516470ffefd08582bafa7f60f813`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/full-restart-qualification.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/decision.json` (SHA256 `b9566172605fdff6a3ee4f6f54dcb4be5cb3d2adffa4ab365bf59041b4e7e72e`). Library entries0032/0033/0003/0267 link the evidence; the count remains276.


## 2026-10-17 12:45 UTC: short 2D refinement improves retained local recovery; 3D follow-up admitted

The short normal-phase2D experiment completes and passes its independent state, scalar-transport, metric, cohort and100K-resample audit. All81contrasts and six screens replay with maximum floating-order discrepancy8.74e−16. The scorer/auditor takes104.23seconds; the complete fit/qualification/scoring/render program takes658.34seconds. The four-panel PNG is manually inspected; SVG and81CSV contrasts are retained.

| Uncapped normal updates | Original B15 | Dense B15 | Original B2000 | Dense B16000 | Retention guards | Full practical screen |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Direct baseline | 6.0253% | 1.5173% | 67.2053% | 74.8840% | — | — |
| 10 | 7.6587% | 2.0560% | 67.2720% | 74.9720% | pass | fail |
| 50 | 8.4280% | 2.4000% | 67.2027% | 75.1160% | pass | fail |
| 200 | 8.2747% | 2.4840% | 66.4440% | 74.7747% | fail | fail |

At50updates, original/dense tight changes are+2.4027 /+0.8827percentage points, with simultaneous family95 intervals[1.9596,2.8507] /[0.6318,1.1442]. Both are positive, but the dense point gain misses the predeclared one-point threshold. Original/dense B250 improve1.5360 /6.2600points; dense B2000 improves2.2920points. Original widest recall changes−0.0027points and dense widest improves0.2320points. Continuity improves0.00051846 /0.00047203, and the worst cohort-macro change is−0.2032percentage points. The registered retention guards pass. This is a useful improvement at several scales despite the failed full practical screen; the threshold is not changed afterward.

At200updates, dense tight gain is0.9667points, while original widest recall loses0.7613points with family interval[−1.1308,−0.4053], and the worst cohort-macro change is−1.6309points. Longer refinement does not uniformly help. The cap2 variants suppress most tight gains; all three miss the practical threshold. None is promoted. These results use one fitted trajectory and reused development queries, so the paired-query intervals do not measure training-seed uncertainty.

A separately frozen3D analogue is now admitted. It retains fixed10/50/200normal steps, no early exaggeration/jitter, softmax-weighted displacement transfer and uncapped/cap2 variants. Native3D300K anchors are centered and rescaled by14.1444741080 to the completed3D PCA-tSNE training RMS. It uses the same p100 joint matrix, whose data/indices/indptr fingerprints agree between completed2D and3D fits. The3D optimizer uses Barnes–Hut,theta0.5,dof1,max-step-norm5,auto learning rate and16threads.

The stronger learned-logit-plus-cap2 result is registered as a second control alongside directnative300K. The135-contrast family includes six variants versus both controls at nine metrics and three cap-minus-uncapped contrasts. Each control comparison uses the same one-point tight improvement, positive simultaneous lower bounds, broad/continuity and twelve cohort-macro guards; an overall pass requires both control screens. This prevents a gain over the weaker baseline alone from being described as a new best result.

Preparation passes in20.46seconds: full input hashes,3D calibration agreement under two RMS formulas, identity disjointness, all135contrast signs, frozen imports and missing-decision refusal. A16-thread512-anchor Barnes–Hut compact-state restart matches continuous20 versus10-plus-serialized10 optimizer arrays exactly. All2,005,0003D zero-step outputs are bit-identical in both transport modes; independent scalar, constant-translation and zero-radius checks pass. These checks take2.35seconds. The full2M restart and timing check still precede production. Controller3420357 starts at12:44:18UTC; the fit/program windows are60/80minutes. Its three-GiB reservation brings the campaign plan to208.89GiB. Native400K continues independently on the GPU;12Mmatched-dose remains prepared but unadmitted. Final queries stay sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/summary.json` (SHA256 `4d943b0007a9b0ddae5ecea2002c9641560202beda716311ee3c64bac7f20e7d`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/result-audit.json` (SHA256 `6ffd7968e5bc65da6dac9fe89c88ddb0043d92c1aac9af79fe0e2d57c707eaa8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-transport-v1/figures-v1/visual-review.json` (SHA256 `abcb439ad46cc619abe52ae256dba3cb701cbae722b662b3b23ce9fd77164872`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v1/contract.json` (SHA256 `bd0e80dd6cff8897613f5058de3a9a341c0da8b6a5b9e2f3f514808140bb3cee`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-code-v1/manifest.json` (SHA256 `5cc47059893e02ac1a217dbd9d96859d84f4a590212047e19f677286be073e31`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v1/decision.json` (SHA256 `ea260e4d2e60f3483ab195245b84706aac67debb9350b121a0794d48940d0ad2`).


## 2026-10-17 12:53 UTC: 3D timing refusal preserved; larger bounded window qualifies; MLS reference added

The first3D refinement window refuses production after an exact full2M restart check. Four reference updates take52.8362seconds, yielding a4,082.72-second forecast with50% headroom and120seconds, beyond its remaining one-hour fit window. The controller and worker exit; only the discarded qualification checkpoint exists. There is no production fit contract, milestone or quality score. Its original window and failure receipt remain unchanged.

A separatev2 package changes the fit/program bounds from60/80minutes to90/110minutes. A frozen diff check verifies identical initialization bytes,scale,affinities,optimizer,update counts,transport laws,controls,135contrasts anddecision thresholds. Extra predecessor evidence and actual-exit checks are added. Preparation takes18.25seconds. The new window starts12:49:26UTC and ends14:19:26for fit,14:39:26for the complete program. This is a recorded successor after a timing-only refusal; no old window is reset.

The repeated full2M qualification passes in121.05seconds with bit-exact coordinates,gains,update andparameters, unchanged caller/P, and scalar-KL difference1.07e−14. Four updates take52.7117seconds; the margin forecast is4,073.38seconds(67.89minutes), which fits the new remaining window. Canary updates are discarded. Production worker3427043 is now fitting the fixed10/50/200milestones. Both attempts' costs and storage remain accounted. The campaign storage plan is211.89GiB, including threeGiB for each3D attempt;394.30GiB is free at12:52:16UTC. The GPU400K run remains active; no1M or12M fit is admitted.

The primary-paper review adds entry0276, Schaefer/McPhail/Warren's2006 Moving Least Squares image-deformation paper. Its local transformation construction gives a distinct possible transfer experiment beyond our current weighted translation. A proposed regularized affine displacement field in the existing map would reuse completed anchor motion andlookup, with direct andtranslation controls. It would use source-cosine weights andfinite neighbor support, so it would not inherit the paper's exact control interpolation or smoothness. No MLS experiment or quality result is registered. The library index now contains277summaries and keeps the earlier LAMP distinction.

The author PDF is retained with SHA256`d3775d00d11a44458f8b489527ea9bdf94f7de7018b6ca3d8a619a5ceacf17a5`,6,085,929bytes. A first5MiB bounded download was truncated; a preliminary diagnostic wrongly described that as a non-PDF response. The separate correction records the valid header/MIME and complete retrieval within20MiB. This download issue did not affect a scientific worker or result. The note and source-review receipt cite the primary paper and publication metadata. Final test queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v1/timing-refusal-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v2/contract.json` (SHA256`6fbe290d8036c0e2cfb4b4b9c3f0851f0dc66156bf40e3035fe00bdd3cb476c8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-code-v2/manifest.json` (SHA256`c74dfbe5d1c5e8088bb1ed4d31ab68a25c8cf9d6796df05364b3636956d0c956`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v2/full-restart-qualification.json` (SHA256`40e24f049acfe03165651d6879c0e6cff6463aa2030633e6e8e813765bee2e8f`), `gsv:/home/enjalot/code/latent-labs/research/markdowns/0276-moving-least-squares-deformation.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-mls-source-audit.json` (SHA256`bb19b1dcf53f74580a71a0d69a41e1b774344f63ae7007f70006be42d1c822a9`).


## 2026-10-17 13:20 UTC: affine transfer passes; rare extrapolation found; 400K2D adds little tight recall

The fixed-50-step 2D local linear displacement adaptation passes the registered gain-and-retention screens at ridge 0.1. Original/dense B15 is 9.7093% / 3.2413%, versus 6.0253% / 1.5173% direct and 8.4280% / 2.4000% weighted translation. Against direct, gains of 3.6840 / 1.7240 percentage points have simultaneous 36-family intervals [3.2093,4.1621] / [1.4307,2.0413]. Against translation, gains of 1.2813 / 0.8413 points have intervals [0.9733,1.5973] / [0.5960,1.0947]. Widest recovery is 67.3147% / 75.1933%; all broad, continuity and twelve cohort-macro guards pass. Ridge 1 passes against direct but misses the half-point incremental dense gain against translation. All scalar, metric, bootstrap and decision audits pass; the figure is manually reviewed.

A separate geometry diagnosis prevents premature promotion: 129 of 2,005,000 rows move more than five map units, 44 exceed ten and ten exceed twenty. Maximum movement is 52.55; the largest case moves from [3.04,−6.46] to [45.58,−37.31] while its weighted control center is [−6.80,−10.89]. These are rare off-support extrapolations, despite aggregate quality success. A separate fixed bound on the linear correction, relative to weighted control-movement variation, is the next test. No completed map or worker is changed. The MLS note now links this measured outcome and its limitation; the original source audit remains a proposal-time record.

The 2D400K continuation finishes its additional100K successful updates in 1,730.98 seconds. An independent interim audit validates state, inference and both panels. Original/dense B15 becomes 6.1707% / 1.5187%, only +0.1453 / +0.00133 points over300K. These are descriptive interim differences: the registered joint18-contrast analysis awaits3D completion, and no plateau or equivalence claim is made. The3D400K and normal-phase coordinate-refinement runs remain active. One million updates is not admitted. The storage plan is212.89GiB; about393GiB is free. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/summary.json` (SHA256`b281acbd92ea08b7833acd7023616e4db8035b1f5477e7d5a164dd715cfc2ba6`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/result-audit.json` (SHA256`ea0c4eb512a0f3c441d4227a3b5be2f0477c56b70e13442636c46067824a71e0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-transfer-v1/geometry-diagnostic-v1/complete.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/interim-2d-v1/complete.json` (SHA256`afe22beb09fe7006c060f4772145665f2e8545dc6ad8b123e3708d7413399315`).


## 2026-10-17 13:28 UTC: linear-only bound retains the2D gain;3D scoring pathname recovery

The separately registered linear-only bound passes all three control screens and the geometry screen. Original/dense tight recall is **9.6707% / 3.2480%**, versus6.0253% /1.5173% direct. Gains of3.6453 /1.7307percentage points have simultaneous27-family intervals[3.1875,4.1059] /[1.4413,2.0293]. Against weighted translation, gains are1.2427 /0.8480points with positive intervals. Widest recovery is67.2933% /75.1747%; broad, continuity and cohort guards pass.

The bound clips only the local linear correction to twice the weighted RMS centered anchor movement, preserving mean translation. It affects9,666of2,005,000positions(0.4821%), reducing maximum total movement from52.5511to3.2999map units and removing all129movements above five. Original tight recall falls0.0387points versus unbounded affine, with a negative interval; this small loss is within the prespecified retention tolerance, not equivalence. The worst cohort-macro change versus unbounded is−0.1505points, also within its0.2point guard. The independent audit checks every persisted position's geometric bound, scalar witnesses including the previous20extremes, all27contrasts and three decisions. Mapping takes11.57seconds and the full score/audit/render program54.03seconds. The figure is manually reviewed.

A3D counterpart is prospectively registered at13:24:54UTC, before any3D-refinement quality score. It fixes50normal steps, ridge0.1, the same linear cap, and three controls: direct native300K,50-step translation and the existing learned-logit-plus-cap2 winner. It requires a one-point tight gain versus direct and half-point gains versus both stronger controls, positive27-family intervals, broad/continuity/cohort retention and the geometric bound. The extra1GiB reservation brings the campaign plan to214.89GiB. This is a registered next test, not an observed3D improvement.

The3D coordinate fit completes, but its scoring check references nonexistent `fit_refinement.py` instead of the frozen `fit_refinement_3d.py`. The original attempt remains marked incomplete at13:26:07UTC, with no maps or scores produced. A separate scoring-only successor verifies the unchanged fit states and corrects that path while preserving the135contrasts and all thresholds. Its output uses the unused original scoring reservation; no retraining is needed. The GPU400K continuation remains active. Final queries remain sealed; no125M projection or independent-confirmation claim is made.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-v1/summary.json` (SHA256`6586b6ae936fcb04d73f693efe46619b2a924d94f4dc6309270d576cfffb9681`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-v1/result-audit.json` (SHA256`1d942e60e0258b1dc38f0815a3b3279a5eebf11b1ac8455ee62d397e8ac844d5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-intent-v1/intent.json` (SHA256`d9a0f3d46138ec56668093ce75f13e05efc440f88d68ca93e7b7150bb9feb901`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-v2/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/`.


## 2026-10-17 13:35 UTC:3D recovery audited; affine transfer improves two controls but misses stronger dense target

The separate3D scoring recovery completes and independently audits all135contrasts. The coordinate fit required2,054.05seconds(34.23minutes), with200actual normal-phase updates and unchanged affinities. Fifty-step translation reaches14.0387% /6.0307%original/dense B15, gaining4.3147 /2.6867points over direct inference with retention. Against learned-logit-cap2, its dense tight recall loses0.5933points with a negative family interval. At200steps, dense recall is6.2547%; its difference from that stronger control is unresolved and still below the practical target. All six candidates fail the combined two-control screen. The pathname failure remains preserved; recovery takes166.09seconds with no new fitting, and the figure is reviewed.

The prospectively fixed3D bounded affine transfer then reaches **15.1320% /6.8907%** original/dense tight recall. Gains versus direct are5.4080 /3.5467points, with27-family intervals[4.9293,5.8925] /[3.1581,3.9493]. Versus50-step translation, gains are1.0933 /0.8600points with positive intervals. Against the stronger learned-cap2 control, original tight gain is3.1093points, but dense gain0.2667points has interval[−0.1760,0.7173]; it misses the required half-point gain and positive lower bound. The overall screen therefore fails. Broad/continuity/cohort retention passes against all three controls. Widest recall is68.7547% /76.6680%, with small permitted losses versus learned-cap2. This is a useful tradeoff, not an established overall winner.

The geometric bound passes on all2,005,000positions;9,923(0.4949%)linear corrections are clipped and maximum total movement is2.8682map units. Mapping takes10.24seconds and the score/audit/render program44.01seconds. The independent scalar, all-row bound, metric and27-contrast audits pass; its figure is reviewed. Its science was fixed before the3Drefinement scores, but all quality measurements still reuse development queries. The MLS note is updated with both dimensions' outcomes. Final queries remain sealed.

Both native models have now reached400K; the3D fit's last100K completes and its projection/joint audit are finishing. Further training and the prepared12M matched-dose comparison remain subject to the completed evidence review. No automatic1M continuation. The campaign storage plan remains214.89GiB.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/summary.json` (SHA256`af0647e3306c9e9084b0d7b72d3a29a9670b43ee39c9dbf7d765c68565ae7ff5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-refinement-3d-score-v3/result-audit.json` (SHA256`631ded3d43dc81a4c314591afba37785322ca0cfabf862c3e879572cade3e16c`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-v1/summary.json` (SHA256`d77aa5d4ac2dd489dc5433f58a4ace889cab430d2648dbb3ed418398fb677299`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d-v1/result-audit.json` (SHA256`f1a1bc8f88d4a9333b6d8ddb933a06fbe8f69605cfc448f84fd5d6ca116e8d75`).


## 2026-10-17 13:38 UTC:400K marginal gains fail; unchanged1M declined;12M enters fresh qualification

Both native2M models complete400K, with full state/export/inference, metric and18-contrast audits passing. The last100K adds **0.1453 /0.00133percentage points** of original/dense tight recall in2D, and **0.0587 /−0.0267points** in3D. All four tight family intervals include zero. Neither dimension passes the one-point practical screen.2D retains broader recovery.3D loses0.5013points at the original widest budget, interval[−0.9668,−0.0419]points, and its worst recall-cohort macro falls1.0737points. Its registered broad/cohort retention screen fails. This is evidence against spending the remaining budget on the unchanged dose branch, not proof of convergence or equivalence.

The extra100K takes1,730.98seconds2D and1,764.80seconds3D; the whole paired extension takes3,638.02seconds(60.63minutes), including projection and audited analysis. Continuing400K→1M would cost about5.83hours of fitting at those measured rates, or7.16hours with20% headroom andtenminutes. No quality extrapolation is made. The evidence review closes this unchanged constant-LR branch at400K and does not admit1M. Prior checkpoints remain preserved; geometry follow-ups continue.

The prepared12M matched-successful-update study is now admitted for fresh full-resident CUDA restart and timing qualification. Only after that passes within its measured timing gate may production resume the immutable90K parents toward100K/200K/300K in both dimensions. This tests the existing larger-support pipeline under comparable update budgets; graph construction and per-point exposure remain confounds. All90contrasts and guards were frozen before fitting. The controller starts13:36:27UTC, with fit deadline16:36:27 and program deadline17:06:27. SixGiB was already reserved; total campaign storage plan remains214.89GiB, with roughly393GiBfree. Previous GPU owners have exited; the new worker uses the shared lease and device-memory watchdog. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/summary.json` (SHA256`c093996d32f1c95f84dbdce324c00194c84aebf828f81aea0eef6a816606f46c`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/result-audit.json` (SHA256`084e907cc4148e7f5d080eb02816217d525d0c854c731c876c4db732a0c4f4c2`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-extension-400k-v1/post400-review-v1.json` (SHA256`9493c1f0df9933e55116eb9dd121451298e1993860b478b16aa467b92e6c5de8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/decision.json` (SHA256`8cb7a3d75bcf526f6158289199145f41caa50346d99c428104edde386d5d04a7`).


## 2026-10-17 13:39 UTC:full12M CUDA restart andspeed qualify; production admitted

Fresh full12M GPU qualification passes in96.26seconds. For both dimensions,128continuous updates exactly match64updates plus serialization/reload plus64updates, including model, optimizer, AMP scaler and private/global RNG. Caller states remain unchanged; all qualification updates are discarded. Measured rates are61.96 /62.12successful updates/second; the paired210K-additional-update forecast is6,770.15seconds(1.88hours), or8,724.17seconds(2.42hours)with20%margin andtenminutes. This fits the remaining registered three-hour fit window. Peak device use is21.35GB, below the30GBwatchdog limit.

Production fitting is admitted. The controller first projects the100K/200K2Mcontrols on the dense reference panel, then runs12M100K/200K/300Kmilestones in both dimensions. No additional storage reservation or deadline change is made. The90-contrast score/audit follows the complete fit sequence. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/cuda-qualification.json` (SHA256`99361f685b38e354fa7574b9c206ba3ae0b4e835edfe3641fb5bde0bfd3fdaa5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/fit-admission.json`.

## October 17, 14:03 UTC: bounded 3D refinement passes; source-space transfer proposed

The separate 200-step bounded-affine test passes all four quality screens. Original/dense tight recall is **15.2933% / 7.2813%**, with widest recovery **69.4240% / 77.3933%**. Against the stronger learned-logit-cap2 control, tight gains are 3.2707 / 0.6573 percentage points with positive simultaneous 36-contrast intervals. Broad, continuity and cohort retention pass. Its overall result nevertheless fails geometry: eight of 2,005,000 reference/query positions move more than five units, with a maximum of 6.9632. All eight are reference points. The original result remains unchanged.

A separately frozen final-cap test radially limits total displacement to five units. It preserves every other position byte for byte and uses inward FP32 rounding to enforce the actual stored-coordinate bound. All five quality comparisons and geometry pass under 45 simultaneous contrasts. Registered recall metrics are unchanged from the raw 200-step map; continuity differences are below 4e-9 in magnitude. Gains against direct inference are **5.5693 / 3.9373 points**, intervals **[5.0341,6.1067] / [3.4927,4.3892]**. Gains against learned-cap2 have intervals **[2.7373,3.8059] / [0.1707,1.1453]**. The maximum final movement is 4.9999999831. This is a staged bound: the parent bounds its linear correction, then the final stage bounds total movement; no unchanged linear-only bound is claimed after that stage.

The final-cap program takes 44.02 seconds, including mapping, scoring, independent metric/bootstrap replay and rendering. All unaffected positions and all affected scalar witnesses pass; the figure is inspected. Two new one-GiB reservations bring the campaign plan to **216.89 GiB**, with about **392 GiB free**. The 12M models have both reached 100K successful updates and the 2D 200K continuation is active. The unchanged 2M dose branch remains closed at 400K. Final queries remain sealed; no full-corpus result is claimed.

The library now has **278 summaries**. New [entry 0277](../../research/markdowns/0277-out-of-sample-spectral-extensions.md) covers Bengio et al.'s out-of-sample framework. Revised [entry 0037](../../research/markdowns/0037-lle.md) uses Saul and Roweis's expanded primary treatment to qualify reconstruction weights, regularization and extension limits, correcting earlier blanket stability/scalability claims. A distinct proposed experiment would fit reconstruction weights in the 768-dimensional source vectors and transfer saved anchor displacements, testing information discarded by the current low-dimensional affine fit. Using t-SNE displacements, a neural base and movement caps is our adaptation. Source access and timing need qualification before a full-panel test; no result is claimed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-bounded-3d200-v1/summary.json` (SHA256 `7bfd62046f740eda614ee00d60868a080c1b97d3d5ce91b76f158171dc8b438d`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-3d200-v1/summary.json` (SHA256 `d01f95e49a05fe3324f2e32f868b6ae9bce1e84b357af9201fa53d4fb70324fe`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-3d200-v1/result-audit.json` (SHA256 `8c0176a9bea5e8f610aff8e8c957d47d0432cb54f6fa2e148fc49fa6e44adeaf`), `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-lle-oos-source-audit.json`.

## October 17, 14:18 UTC: source-space reconstruction fails its matched transfer comparison

The fixed source-reconstruction adaptation is complete and independently audited. It reuses the same thirty source neighbors and saved 2D 50-step / 3D 200-step anchor trajectories, with a trace-scaled regularized LLE solve, a correction bound and a final movement cap. Original/dense tight recall is **6.7973% / 1.8120% in 2D** and **10.9427% / 4.3027% in 3D**. These improve over direct inference, but all six gain/retention screens fail. Relative to the bounded affine leaders, tight changes are **−2.8733 / −1.4360 points in 2D** and **−4.3507 / −2.9787 points in 3D**; all four simultaneous 54-contrast intervals are strictly negative. Both dimensions also lose to weighted translation.

Geometry passes. The final five-unit cap is inactive in both dimensions, so that stage cannot account for the loss. The earlier correction bound affects 5,871 / 7,712 positions (2D / 3D). Maximum final movements are 2.8334 / 4.9170 units. There are 17,243,530 negative weights among 60,150,000 weights, and the maximum row L1 norm is 7.3746. All rows sum to one within 1.12e-15; independent constrained-solve witnesses differ by at most 1.25e-15. Full coordinate replay, zero-motion identity, metric witnesses and all 54 contrasts pass. Both figures are manually reviewed.

Computing shared weights and both maps takes **160.69 seconds**; the complete mapping/scoring/audit/render program takes **262.09 seconds**, with **10.01 GiB** peak process RSS and no GPU use. One additional GiB was reserved before execution, bringing the campaign plan to **217.89 GiB**; roughly **391.5 GiB** remains free. The 12M 2D model has reached 200K and 3D is continuing from 100K toward 200K. Final queries remain sealed.

The source-space test is not extended into a regularizer, neighbor-count or cap sweep. It rejects this fixed displacement rule, not LLE or all source-space methods. The bounded affine 2D 50-step and capped 3D 200-step maps remain the current leaders under their registered development screens. Literature notes [0037](../../research/markdowns/0037-lle.md) and [0277](../../research/markdowns/0277-out-of-sample-spectral-extensions.md) now retain this local counterexample beside the published methods. The original source audit remains a historical proposal record.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/contract.json` (SHA256 `39828463a12d25bfb5fef3c2ca12cb940e981304380d5addd07d21c36aae9da5`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/summary.json` (SHA256 `0c7396e56e211314baeeee560032f2cf89e8477ff9d9aef8844d6e107aff4a97`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/source-lle-transfer-v1/result-audit.json` (SHA256 `2d33d2f427297b20066c5832662e03e062ff94899198f7d6d4905bf102034659`).

## October 17, 14:41 UTC: coordinate-dose follow-up preserves its science after a timing refusal

The next fixed comparison resumes the complete saved optimizer states at **2D 50→100** and **3D 200→500** normal-phase coordinate updates. It retains the same 2M anchors, p100 affinities, initialization scales and bounded affine transfer. Controls are direct inference, the previous bounded affine leader, and weighted translation at the new coordinate endpoint; translation also receives the final five-unit cap. All 54 contrasts, bootstrap seed and gain/retention thresholds are fixed before new production updates or scores. This tests an intermediate 2D dose before the known 200-step retention loss, and a later 3D dose after the useful 200-step result.

Preparation exactly reproduces all 2,005,000 incumbent positions and zero-motion positions in both dimensions. Independent scalar checks and warm 512-anchor optimizer restarts pass. The original window's full 2M four-versus-two-plus-disk-plus-two checks also pass, preserving optimizer arrays, caller states and affinities. Measured four-step times are 21.40 seconds in 2D and 61.21 seconds in 3D. The resulting fit forecast is 80.97 minutes, or **125.45 minutes with 50% headroom and four minutes**. That exceeds the remaining 96.68 minutes of the original 100-minute fit allocation, so the run refuses production. Its 16 qualification updates are discarded; no new quality scores exist.

A separate v2 now uses a **150-minute fit / 170-minute program window**. A byte comparison verifies unchanged fit, scoring, rendering and small-qualification workers; the common module changes only its output roots. All scientific settings and predecessor input hashes match. The already-passed small checks are reused with their exact provenance, while fresh full-size restart and timing checks must pass before either production branch. The original refused attempt remains intact. Combined artifacts fit within the original three-GiB reservation, so no second reservation is added. Total campaign storage plan is **220.89 GiB**, with about **391 GiB free**.

The 12M neural run continues independently. A separate six-endpoint interim readout is prepared to show completed 100K and 2D 200K results, with checkpoint/export/inference and metric audits. It is descriptive only and changes neither the registered final 90-contrast analysis nor the 300K targets. It will run after the coordinate timing checks to avoid contaminating that benchmark. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-intent-v1/intent.json` (SHA256 `45c6343c35af6f0d6287c1c63fd2f963c087fde077a0998889f6e63028f3f0d8`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v1/timing-refusal-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/contract.json` (SHA256 `3dac47f6d54a877bf0272e9ce73e0f07c6daa00f3f398fe0ad4016e1e09efbbf`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/contract.json`.

## October 17, 14:53 UTC: 12M interim scores audited; coordinate continuation admitted

The separate six-endpoint interim readout completes in **107.01 seconds**, with checkpoint/update/export, CPU-versus-GPU inference and independent metric audits passing. At 200K successful updates, **12M-trained 2D has 5.4853% / 1.4000% original/dense tight recall**, versus **5.4960% / 1.3240%** for 2M training. The differences are −0.0107 / +0.0760 percentage points. At 100K, 12M versus 2M 2D gives 4.8093% / 1.2053% versus 5.0360% / 1.2053%; 3D gives 8.6747% / 3.0493% versus 8.5520% / 2.7787%.

These are descriptive means, not equivalence tests or significance claims. The 2D 200K continuity differences are −0.003350 / −0.003190, so the small dense tight increase is not the whole comparison. The fixed interim includes only the six checkpoints available when it was registered; later 3D 200K completion is not represented in its plot. The original final 300K targets, 90 contrasts and retention rules remain unchanged. Both 12M models have now completed 200K, and 2D is continuing to 300K. The interim plot is manually reviewed and stored separately from the final analysis.

The coordinate-dose successor passes fresh full-size restart and timing checks. Its new fit forecast is **4,630.40 seconds (77.17 minutes)**, or **7,185.61 seconds (119.76 minutes)** with margin, inside the remaining 146.89-minute fit window. Production is admitted at 14:43:26 UTC. The **2D 50→100 continuation finishes in 185.67 seconds**; the saved optimizer and coordinates remain available for the registered joint score after the 3D 200→500 branch finishes. No new coordinate-map quality result is yet claimed. The previous timing-refused attempt remains preserved; the storage plan stays **220.89 GiB**, with approximately **390 GiB free**. Final queries remain sealed.

A planning receipt records three unregistered directions: applying bounded affine transfer to the already-completed 2D 200-step snapshot; testing free anchor coordinates under the native pair loss to separate that loss from the current neural parameterization; and assessing a larger refined anchor support. None has a new fit admission or selected hyperparameters. The active studies continue, and unchanged neural training toward 1M remains closed. Any direct-coordinate comparison must disclose optimizer and regularization differences; it would not by itself prove a capacity limit.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/summary.json` (SHA256 `9ab614c1f30d9e517d8406cbc58f3b800d7eab767033ab0e014244ecce0c1c93`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-interim-v1/result-audit.json` (SHA256 `72c2d95cd6f30cf239d06daa2726984b856d3d144a38c9a278207914317e94e6`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/full-restart-qualification.json` (SHA256 `2a1bede9d779ad88b2c1d11e17c2776dd7261aaa5392bbc31e5d20810f5d0c43`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/next-directions-postinterim-v1.json`.


## October 17, 15:07 UTC: later 2D affine transfer misses incremental gain

The existing 200-step 2D t-SNE snapshot is now scored with the same bounded affine transfer as the 50-step incumbent. No additional coordinate training is used. Original/dense tight recall is **9.8333% / 3.3787%**, versus **9.6707% / 3.2480%** at 50 steps. The incremental gains are **0.1627 / 0.1307 percentage points**, with family intervals **[−0.0685, 0.3987] / [−0.0453, 0.3013]**. Both miss the prespecified half-point gain, and neither interval excludes zero. This is not an equivalence result.

The direct-inference and contemporaneous-translation comparisons pass. All broader/continuity/cohort retention guards and staged movement bounds pass; seven affine positions require the final five-unit cap. Maximum stored movement is 4.99999984 units. Against the 50-step incumbent, original B250/B2000 and dense B2000 decrease by 0.4613/0.3547/0.4707 points, with their family intervals below zero, though within the prespecified mean tolerances. The 50-step incumbent remains selected. The separate 100/500-step study is unchanged.

Preparation binds the completed snapshot and qualified unchanged math; fresh independent state, all-row geometry, scalar, metric and 27-contrast bootstrap audits pass. CPU execution plus rendering takes **70.03 seconds**; the new map computation takes **16.22 seconds**. Both figures are manually reviewed. The storage plan is **221.89 GiB**, with about **390 GiB free**. Final queries remain sealed.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/summary.json` (SHA256 `e08a948530878ed04981091149677a383ba873bcff25f9eae86ffe6078caf573`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/result-audit.json` (SHA256 `8f5b48bdd0d9562d050738264c88617f802fbb3a3acde9e600a42b9062197493`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-totalcap-2d200-v1/poststudy-review.json`.

## October 17, 15:30 UTC: native-loss coordinate test prepared; 12M admission failure recovered

A separate experiment now tests independent coordinates for the same **2M anchors**, initialized from the saved native 300K coordinates. It calls the pinned native sampler and loss unchanged: directed k15 positives, global uniform negatives including self-pairs, the existing kernel, capped negative BCE and detached geometry weights. A fresh dense FP32 coordinate table uses AdamW at **0.01**, zero weight decay and gradient clipping at one. Fixed snapshots are **10K, 50K and 100K additional successful minibatches in each dimension**. The last dose draws 163.8M positive pairs, or 81.9 expected positive-source selections per anchor.

This changes parameterization, optimizer units/state, weight decay and output precision. It is **not a pure capacity test**. A separate descriptive diagnostic scores actual anchor coordinates on the existing 512 training queries against 1,999,488 training references. Unseen-map scoring applies the qualified bounded affine transfer and compares with direct inference, the registered 2D50/3D200 t-SNE-affine incumbents, and contemporaneous translation. The fixed **162-contrast** family retains the practical tight-gain, broad/continuity/cohort and movement rules. Later stronger incumbents require a separate comparison. No head regression, new source-vector storage or quality result is claimed.

Independent CPU checks pass for the loss, coordinate gradients, repeated endpoint accumulation, self-pairs, clipping and detached fog membership. Maximum absolute loss/gradient discrepancies are **1.97e−7 / 1.10e−8**. Continuous32 versus16+disk16 coordinate/optimizer/RNG state is exact in both dimensions, including the next three sampled batches. These small checks took **2.84 seconds**. Before production, actual 2M GPU state replay and throughput must pass for both heads; qualification updates are discarded. The GPU window is90minutes and total program window120minutes, with a timing admission rule of 50% headroom plus240seconds. The library's [auxiliary-coordinate note](../../research/markdowns/0233-auxiliary-coordinates-parametric-embedding.md) retains the earlier failed deployed-head result and distinguishes this free-coordinate/transfer test from alternating training.

The 12M 2D model completes300K; its last100K fit takes **1,907.15 seconds**. The original controller then refuses the 3D300K segment at strict GPU admission because another compute process is reported. The failed segment directory is empty: **zero new 3D300K updates** occurred. Later observations show transient headless-browser GPU contexts; the initial rejected process was not captured, so its identity is not established. No external process is stopped and the GPU admission checks are not weakened.

A separate `matched-size-dose-recovery-v2` preserves all five completed12M milestones and resumes only **3D200K→300K**. The original14 endpoints,90 contrasts, seeds and quality rules stay unchanged. The complete model/optimizer/scaler/private-and-global-RNG state is checked before metadata rebinding. Fresh128 versus64+disk64 replay passes exactly; all1,280 qualification updates are discarded. Measured throughput is **52.606 updates/second**, forecasting **1,900.94 seconds** of remaining training, or **2,881.12 seconds** with the registered margin. Production is admitted; the new runtime waits on strict resource refusals while retaining locks, coordination and device checks.

The free-coordinate v1 controller correctly stops before opening a window when its predecessor fails. The separate v2 execution rebinds that predecessor to the recovered12M study; numerical workers and scientific settings stay unchanged. A preparation-only import probe initially loads a helper before its path-setting common module; that failed probe is preserved and a separate ordered-import check completes preparation without changing frozen workers. V2 is queued without a GPU claim. The original invalid witness-index preflight is also retained; its bounded-index correction precedes freezing and no quality scores were involved.

The free-coordinate attempts share a3GiB reservation, and the12M recovery uses its existing6GiB reservation. The total storage plan is **224.89GiB**, with about **390GiB free** against the150GiB floor. The independent3D coordinate continuation remains active toward500steps. The unchanged neural1M branch remains closed, final queries remain sealed, and no125M projection has begun.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-intent-v1/intent.json` (SHA256 `1be94e0baeb588828f19ebd8fdf25c2c3be4fc5e874a1de3ce5ee7d37a600769`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/contract.json` (SHA256 `6eeecd352f7286d589d9980b6ff35ab3ef0b2459a077fb7667bb47f0ebb9b933`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/preparation.json` (SHA256 `a896b14fbd480b98c7ec2693090d8a744cd83fed7016ce7577af81f9a3c2121a`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-v1/admission-failure-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/contract.json` (SHA256 `f6fe6b0286d6208ec854f5db21e11d86de212b742a3d4ade44521ea299e59ae7`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/cuda-qualification.json` (SHA256 `47b7c7ee411c1d95947e6417a30182542612a29beab1020c82ce8889857ccb5c`).

## October 17, 15:36 UTC: hierarchical side probe linked with evaluation limits

The shared library now contains **279 summaries**, including the concurrently added [HSNE note0278](../../research/markdowns/0278-hierarchical-sne.md). This corrects the15:30 status count of278; the existing paper entry and index row were preserved. The primary author PDF is pinned in the [source audit](../../research/reviews/2026-10-17-hsne-campaign-source-audit.json).

The separate [owner-requested hierarchical relayout probe](2026-10-17_hierarchical-relayout-probe.md) reports25.41% tight recall for hard tiling and25.08% for a global t-SNE fit on255K points. Its5K development queries participate in fitting, its native checkpoint/schedule differs, and its scorer has not been audited under this campaign. Its broad-recovery and density tradeoffs require independent review. These numbers are not added to the current inferential families. A possible evaluation-disjoint-anchor local-refinement/seam experiment is recorded as an **unregistered direction**; existing studies and storage reservations stay unchanged. Bounded distance motion alone supplies no rank-retention guarantee without information about boundary gaps.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-sideprobe-review-v1.json`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-hsne-campaign-source-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/literature-source/hsne-2016/pezzotti-etal-2016.pdf` (SHA256`633b43cc630f5f4a8cc7d860d00bb3d865b46b5a73adb5ab8631ba5eb6ff00d3`).

## October 17, 15:58 UTC: longer coordinate dose fails; training-window coverage audited

The fixed **2D50→100 / 3D200→500** coordinate continuation is complete. Both endpoints pass direct/translation comparisons and all broader, continuity, cohort and movement point guards. Neither passes the incremental incumbent screen. Retain **2D50 and 3D 200**; no further unchanged coordinate-dose extension is admitted.

| New endpoint | Tight recall, original / dense | Widest recall, original / dense | Additional fit time |
| --- | --- | --- | --- |
| 2D100, bounded affine | 9.8040% / 3.3360% | 67.1440% / 75.1013% | 185.67 s |
| 3D500, bounded affine | 15.3333% / 7.4187% | 69.5000% / 77.4867% | 3,919.11 s |

Tight gains over the retained versions are **0.1333 /0.0880 points in 2D** and **0.0400 / 0.1373 in 3D**. The simultaneous 54-family intervals are respectively **[−0.0743,0.3400] /[−0.0769,0.2516]** and **[−0.1387,0.2187] /[−0.0267,0.3053]** points. All cross zero and miss the half-point practical increment. This is not evidence of equivalence. The independent audit replays every metric, all 54 contrasts, all 6 control screens and complete optimizer states; maximum bootstrap discrepancy is 2.25e−15. Both figures are reviewed. The whole successor took 4,440.87 seconds, including qualification, fits, mapping, audits and plotting.

The separate hierarchical probe now has an **independent audit of its saved FP32 arrays**. The campaign scorer reproduces hard/global B15 of 25.4107% /25.0787%, with no map-boundary ties. Blend B2000 is 65.7933%, one query-neighbor credit above the earlier float64 report. Native scores reproduce exactly. This does not replay the original fits: all 5K development queries participated in their 255K layouts. Different sample size, native checkpoint and t-SNE schedule prevent attributing earlier broad-recall losses solely to placement or quantifying a causal seam penalty.

A separately registered CPU diagnostic fits128 centers on the **2M training anchors only**, using saved native 300K coordinates. Window sizes6000 and47059 were fixed beforehand; the latter preserves the original6000/255K population fraction. Exact source truth is reused only for the 512 training queries, with1,999,488 other training references. No new map is fitted or development quality used to choose windows.

| Dimension / points per window | All training anchors covered | Source-neighbor mass sharing any window | Source-neighbor mass with same chosen window |
| --- | --- | --- | --- |
| 2D /6,000 | 37.0348% | 20.0911% | 19.9870% |
| 2D /47,059 | 99.9089% | 84.2969% | 71.6927% |
| 3D /6,000 | 37.1551% | 24.0365% | 24.0365% |
| 3D /47,059 | 99.8443% | 86.3932% | 74.6094% |

For scaled windows,9.8177% /7.7995% of source-neighbor mass falls inside the query's chosen window but is assigned to a different window. These measure opportunities and boundary exposure, not achieved recall or a mathematical ceiling. Independent sparse-incidence reconstruction reproduces all 512 queries and all 2M coverage counts exactly. The diagnostic takes 20.88 seconds; independent reconstruction/plotting takes 1.29 seconds. A separate renderer fixes overlapping labels while preserving the first figures. No local-refinement fit is admitted yet.

The library now has **280 notes**, including source-pinned [HUMAP 0279](../../research/markdowns/0279-humap.md). [HSNE 0278](../../research/markdowns/0278-hierarchical-sne.md) now links the audited probe and its limitations; [MLS 0276](../../research/markdowns/0276-moving-least-squares-deformation.md) retains the negative longer-dose result. The added 0.5 GiB diagnostic reservation brings the campaign plan to 225.39 GiB, with389.72GiB free and the150GiB floor unchanged. Final 5K remain sealed; no 125M projection has begun.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/summary.json` (SHA256`f553baa85f9773b9747529fd735666a36f6bb6405743aa95de4712be89e43fd2`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/result-audit.json` (SHA256`b2917298e03b4a4bc2175feced500ca1dc1840ee533b9a0034bff6ec40df9ed0`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refinement-dose-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/training-coverage.json` (SHA256`5b58404646e9fc6c1fa93d9f8d07b82a2eba641749b35bfb1e36a6b819bf1f92`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/independent-audit.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1/window-coverage-v2.png`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-humap-source-audit.json`.


## October 17, 16:09 UTC: 12M matched-dose comparison complete; coordinate-table fits complete

Both 12M native models have reached **300K successful updates**. The recovered final 3D segment takes **1,829.48 seconds**; its saved optimizer state and FP32 exports pass independent audits. The original attempt's GPU-admission failure remains preserved. The final analysis covers all **14 endpoints and 90 registered contrasts**, with 100K paired bootstrap resamples; independent replay differs by at most3.33e−16. The figure is reviewed.

At 300K, neither dimension passes the practical tight-neighbor screen against the corresponding 2M model:

| Training rows / dimension | Original B15 | Dense B15 | Original B2000 | Dense B16000 |
| --- | ---: | ---: | ---: | ---: |
| 2M / 2D | 6.0253% | 1.5173% | 67.2053% | 74.8840% |
| 12M / 2D | 5.8293% | 1.5267% | 67.0040% | 75.1413% |
| 2M / 3D | 9.7240% | 3.3440% | 67.9693% | 75.8827% |
| 12M / 3D | 9.6507% | 3.3667% | 67.7933% | 76.4827% |

The 12M-minus-2M tight differences are **−0.1960 /+0.0093 points in2D** and **−0.0733 /+0.0227 in3D**. Their90-family intervals all include zero: [−0.6253,+0.2403] /[−0.2070,+0.2256] and [−0.5656,+0.4203] /[−0.3179,+0.3536]. The 2D cohort guard fails narrowly (worst macro change−1.0769points);3D retention passes. Dense3D B2000 gains **1.3867points**, interval[0.4170,2.3348], but this does not meet the primary tight-neighbor objective.

Additional training does help the12M models relative to their own90K checkpoints: tight gains are1.0267 /0.3787points in2D and1.0213 /0.3533 in3D, with allfour intervals positive. This does not establish an advantage over2M training. Equal global update counts imply sixfold different average per-anchor exposure; graph construction and accuracy also differ. These are conditional, single-seed development comparisons, not equivalence evidence or proof that larger samples never help. No further unchanged12M dose extension is admitted.

The native-loss coordinate-table experiment then passes full-size CUDA replay and timing in both dimensions. Its10K/50K/100K snapshots are complete:100K fits take **111.97 /115.29seconds**, with total GPU worker time229.35seconds. The GPU is released and the separate **162-contrast quality audit remains pending**. The resource watchdog observes a whole-device maximum of898,629,632bytes at2-second intervals. The qualification receipt's5MiB value was a stale sample within the10-second lease polling interval, not a peak bound; a separate observation receipt preserves and explains it. This resource accounting does not change any scientific settings.

The [HUMAP note0279](../../research/markdowns/0279-humap.md) now includes static author-code inspection at commit`ed17e21eac2ae352fa2c0810012dfbf6e5c7e682`: landmark updates are scaled, fixed initialization rescales axes, and the wrapper has no dimension parameter or unseen-vector transform. One dense FP32 copy of125,130,657×768 features is **358.00GiB**, calculated before graph/copy overhead. Sparse neighborhood multiplication may fill in. No package was installed or run; this is a constraint reference, not an admitted125M implementation. The library remains280 notes.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/summary.json` (SHA256`9a92b2ffeb64d7cf9c0af22b065c3485560d8306606c01965a35480e916412ce`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/result-audit.json` (SHA256`23e542c859c3d1fc59653e860af3afa2d3994a9c43750a785219c58256e27b28`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/matched-size-dose-recovery-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/fits/terminal.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/gpu-resource-observation.json`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-humap-implementation-audit.json`.


## October 17, 16:13 UTC: native-loss free-coordinate experiment complete and negative

All **six 10K/50K/100K endpoints** and **18 control screens** fail the registered quality rules. The independent audit reproduces all **162 contrasts**, every metric and complete coordinate/optimizer states; maximum bootstrap discrepancy is 2.35e−15. All movement bounds pass. The three figures are reviewed. The whole study takes **542.21 seconds**, including 229.35 seconds for GPU qualification/fits and 306.63 seconds for scoring and audit; both 100K fits together take227.25 seconds.

| Endpoint after 100K updates | Original / dense B15 | Original / dense widest recall |
| --- | --- | --- |
| Free coordinates + bounded affine,2D | 4.9867% /1.4680% | 66.4467% /74.7613% |
| Retained t-SNE affine,2D | 9.6707% /3.2480% | 67.2933% /75.1747% |
| Free coordinates + bounded affine,3D | 9.7787% /4.2360% | 69.9027% /78.2093% |
| Retained t-SNE affine,3D | 15.2933% /7.2813% | 69.4240% /77.3933% |

Some widest-budget and continuity scores improve in 3D, but the 100K map loses original B250 by **2.1253 points** against direct inference and fails the cohort guard. Dense tight gain over direct is 0.8920 points, below the one-point target; original tight gain is unresolved. Against the stronger incumbent, tight recall loses 5.5147 / 3.0453 points. No endpoint meets the combined goal, and additional unchanged free-coordinate dose is not admitted.

The separate actual-anchor diagnostic also deteriorates: on 512 training queries against 1,999,488 training references, B15 falls **1.6276→0.4818% in 2D** and **3.8542→1.7969% in 3D**. This rules out transfer as the only source of this run's tight-fidelity loss. It does not isolate capacity or prove the native objective has a quality ceiling: fresh optimizer units/state, zero weight decay and FP32 outputs differ from the neural run. A learning-rate or constraint control would require its own registration; none is automatically queued.

Retain the 2D50/3D200 bounded-affine incumbents. The next recorded directions are to measure actual t-SNE anchor quality on the same training truth, qualify a 4M refined-support comparison, and qualify local refinement with explicit boundary treatment. These are unregistered directions; no additional storage reservation or fit is claimed. The user-authorized 24-hour campaign remains active through 2026-10-18T00:25:27Z. Final 5K remain sealed and no 125M projection has begun.

The [auxiliary-coordinate note 0233](../../research/markdowns/0233-auxiliary-coordinates-parametric-embedding.md) retains this negative result and its parameterization caveats. The library remains 280 notes, including the source-pinned HSNE/HUMAP additions and their implementation limits.

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/summary.json` (SHA256`aded0db8e0045119a5a972bf4ad73a1a154ea822de973c77e750c4481cb3aa93`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/result-audit.json` (SHA256`97d5aaa3fa4f69b0be95ab7dd6bb911d8f0887266a1a80b0da6682cdbff2780f`), `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/visual-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-free-coordinate-v2/poststudy-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/next-directions-post-native-coordinate-v1.json`.


## October 17, 16:20 UTC: library and completed-study records checked

The library has 280 notes. All 406 checked local links resolve, and all 31 source hashes across six recent frozen manifests match. The three completed study summaries and independent audits match their terminal receipts. Cached running labels in `gsv:/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json` now point to the completion receipts; earlier progress snapshots remain recorded. The campaign GPU jobs have exited, and 388.43 GiB remains free. No new fit is admitted by this record check; the 24-hour campaign remains active.


## October 17, 16:39 UTC: fitted-anchor diagnostic and refined-mode placement complete

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-v1/`

The fixed diagnostic scores 512 fitted training queries and 512 unseen development queries against the same 1,999,488 training references. All probe queries are excluded from that reference list. The training queries participated in fitting. This is a conditional diagnostic across different query groups, not a causal estimate of transfer loss or a promotion test.

| Layout | Training B15 / B16000 | Unseen B15 / B16000 |
| --- | ---: | ---: |
| Native 300K, 2D | 1.6276% / 76.6406% | 1.2891% / 76.6667% |
| Short refinement 50, 2D; unseen affine | 15.1823% / 75.6380% | 3.3203% / 76.7708% |
| PCA t-SNE 2250, 2D; unseen mode | 20.8594% / 74.8958% | 21.2109% / 73.8542% |
| Native 300K, 3D | 3.8542% / 78.1901% | 3.6849% / 79.0495% |
| Short refinement 200, 3D; unseen affine | 26.1068% / 77.6042% | 8.1641% / 79.8177% |
| PCA t-SNE 2250, 3D; unseen mode | 28.0599% / 77.5130% | 26.6797% / 76.6536% |

Both native score matrices replay exactly. All 512 unseen placements per nonnative case replay exactly, and fixed full-sort map witnesses pass for every layout. Isotropic-frame reconstruction error is at most 1.07e-14. The CPU diagnostic takes **11.34 seconds**, with peak RSS **0.477 GiB**. Figure v2 clarifies actual-anchor versus unseen-placement labels without changing data.

That result motivates one separately registered absolute-mode comparison on the same 2D50 / 3D200 short-refined anchors. It fixes the existing 30 source neighbors, temperature 0.05, three mean-shift steps, bandwidth twice median nearest-other anchor spacing, and a final five-unit displacement cap from native inference. The uncapped version is diagnostic only. Both capped candidates must gain at least one point against direct inference and half a point against the retained affine map on both tight metrics, with positive family-adjusted intervals and unchanged broader/cohort guards.

The completed 54-contrast audit finds **both candidates fail retention**. Original/dense tight recall reaches **17.3440% / 13.4644% in 2D** and **20.0173% / 16.6373% in 3D**. Gains over retained affine are 7.6733 / 10.2164 and 4.7240 / 9.3560 percentage points, all with positive family intervals. But original B2000 / dense B16000 fall by **6.9107 / 6.1800 points in 2D** and **6.4360 / 5.2787 points in 3D**. Worst cohort differences are -7.8363 and -7.2037 points. The uncapped maps also lose broader recovery; applying the cap decreases all reported recall budgets further while improving continuity. A movement bound does not guarantee neighborhood retention.

All stored capped movements satisfy five units. The cap affects **143,003 / 116,163 rows** in 2D/3D. Independent scalar mode/cap witnesses have zero saved-coordinate error; every cap composition is checked, and bootstrap replay differs by at most 3.97e-15. Mapping both rules takes **40.23 / 42.32 seconds**. The original worker finishes the scientific audit, then fails while plotting eight raw original-panel budgets against three reported metrics. A separate renderer fixes only those axis values; original code, scores and failure are preserved. Launch-to-plot-failure is **160.64 seconds**, with rendering recovery **0.37 seconds**. The recovered figure is manually reviewed.

Retain the 2D50 / 3D200 bounded-affine maps. No automatic cap or bandwidth sweep is admitted. Next, qualify 4M refined support, including sparse-index width and resource costs; no larger fit is admitted by these results. The library's openTSNE note retains this distinction between fitted geometry and whole-map placement. The storage plan is **225.99 GiB**, with about **388 GiB free**; final 5K remain sealed and no 125M projection has begun.

Receipts: diagnostic summary `858de07590c7a4e81dca54cba2d70df4db23c577ec0dc72dac4741378bbe018e`, audit `e27caa71e5be336f6f466fc1ac9c44d91788d02ddc61ccd109d6b2435b93df33`; refined-mode summary `454660e470aa78889ae80c78c72343aef2027d0efbddc5a1075e1bb28f8bab44`, audit `e6d341fad32ca5b88a3ab15897b2d8d8555e52ae2c161cd9c097aaf3c285694a`.


## October 17, 17:04 UTC: 4M graph preparation active; native initialization complete

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-projection-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support-4m-feasibility-v1/`

The 4M feasibility check confirms exact nesting of existing 2M/4M identities and exclusion of both evaluation panels and final roles. Vector-family exclusions remain inherited from the qualified-selection receipt. On a fixed 4,096-row synthetic fixture, chunked conditional probabilities and the symmetric normalized matrix reproduce installed openTSNE bit for bit. Both 2D/3D optimizers accept int64 sparse indices and reproduce the int32 result. This does not qualify a full 4M optimizer or memory peak.

The maximum 2.4 billion symmetric entries exceeds signed int32 range. A worst-case FP64/int64 CSR alone needs **38,432,000,008 bytes**. The explicit persistent-array calculation totals **72.35 GiB** with workspace/checkpoint/headroom allowances, suggesting **75 GiB** for a future complete follow-up. The original44GiB estimate is insufficient. Full host transient allocation still needs a separate check. The feasibility diagnostic takes **5.47 seconds**, with no GPU use or corpus fitting.

Only graph preparation is initially admitted, with **25 GiB** reserved and a one-hour window ending **17:52:14 UTC**. Its full 4M CAGRA index is built. Sampled strict graph recall is **99.9371% at90** and **99.7689% at300**; respective tenth percentiles are100% and99.3333%. Placement recall30 is **99.7656%**, tenth percentile100%. Four independent full FP64 CPU boundary witnesses pass. Both searches pass their fixed acceptance rules on their first settings. Full graph/lookup arrays and final receipts remain in progress; they are not yet admitted as completed inputs.

At this observation, graph progress is **425,984 / 2,005,000 rows** in `searching_evaluation_to_anchors`. The index's RMM allocation peak is **26,624,000,000 bytes**, below its28GB limit. The two-second whole-device watchdog observes **27,199,012,864 bytes**, below30GB. These are different measurements; polling can miss brief peaks outside RMM. Both GPU locks and the shared resource protocol remain active.

A separately registered CPU preparation completes both4M native-coordinate arrays and FP64 centered/scaled initializations in **285.15 seconds**, concurrently with graph work. It copies the original2M coordinate prefixes exactly and projects only the added2M using the same2M300K weights. Three original-shape batches and three new batches per dimension replay bit for bit. Scales stay **11.051044154855315 /14.144474107966042**, with no jitter. The stage uses **1.46 GiB peak RSS** and **240,008,331 stored bytes**; dropping local source mmap pages after copied batches bounds resident memory without altering source data.

The projection uses an additional **0.5 GiB** reservation. Graph plus projection reserve25.5GiB of the proposed75GiB follow-up; the remaining49.5GiB is **not admitted**. The campaign storage plan is now **251.54 GiB**, with **367.58 GiB free**. Coordinate fitting still requires completed graph inputs, bounded-memory affinity construction, an independent optimizer restart/timing check, and a fixed quality contract. Final5K remain sealed. [Next execution requirements](../../../latent-basemap/experiments/openalex/comparison.json) preserve the2D50/3D200 retained maps while this larger-support preparation runs.

Projection receipt SHA256: `cb35527a8a72f51646f432e86c4348dbe923e4f989544c278a18c1f047c47a0a`. Feasibility receipt SHA256: `004d4f222e0fdb0c5d0e968094e52c6bf33a2d26e94514d81d2811db928da4f8`. The live observation is saved at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-preparation-review-v1.json`; do not treat its snapshots as terminal graph receipts.

## October 17, 17:28 UTC: 4M graph and affinities audited; fixed support experiment qualifying

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-affinity-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v1/`

The graph worker has exited successfully. Complete graph and placement preparation takes **844.36 seconds**, including **791.20 seconds of GPU work**. Whole-device polling observes **27,199,012,864 bytes**, while RMM tracks **26,624,000,000 bytes**; both limits pass and the GPU is released. A separate 9.47-second audit verifies all saved graph/search hashes and independent CPU cosine witnesses, with maximum graph-distance error1.38e-7 and placement-cosine error4.61e-7. A separate all-row projection audit confirms exact old2M prefixes and centered/scaled initialization errors below2.05e-12.

The new affinity builder matches installed openTSNE bit for bit on a fixed4,096-row read-only fixture, including neighbor index order. It computes conditional probabilities in4,096-row chunks, forms one directed transpose in RAM, and uses two8,192-row passes to count and save the symmetric matrix. This avoids allocating a full oversized sparse sum. The actual matrix has **1,875,521,824 entries**, with FP64 values and int64 indices; the actual count fits int32, although the preconstruction upper bound did not. The same immutable matrix will serve both dimensions.

Construction takes **280.10 seconds**; the enclosing watcher takes282.11 seconds. Its observed peak RSS is **30,281,060,352 bytes (28.20GiB)**, and host available memory never falls below100.97GiB at two-second samples. Stored study data is39,758,455,756bytes. Conditional total mass is4,000,000 and joint mass is1. The unchanged solver produces **12 rows outside realized perplexity95–105**, maximum178.2714. These rare exceptions are recorded; no affinity solver change or retuning is introduced into the comparison.

An independent17.34-second audit rehashes every saved array, checks conditional total mass with scalar summation, and checks forward/reverse joint probabilities and scalar entropy for fixed rows plus all12 outliers. Maximum pair error is3.31e-24 and scalar perplexity error9.95e-14. Full finite/range checks and the installed-solver fixture remain inherited from the completed builder; this audit does not claim an independently recomputed full matrix.

The remaining49.5GiB reservation is admitted, bringing the full4M allowance to75GiB and the campaign plan to**301.04GiB**. About330GiB remains free, above150GiB. A prospective fixed comparison is registered: **4M anchors, 50 normal2D updates and200 normal3D updates**, the same2M300K native models and scales, p100/k300 affinities, and the retained ridge0.1/linear2sigma/finalcap5 transfer. New-lookup zero-motion and scalar witnesses pass before fitting. Full4M continuous4 versus2+disk2 optimizer checks and measured timing are running; production requires those checks to pass within its20:27:27UTC fit deadline.

Primary promotion requires both tight gains of at least1percentage point over direct native and0.5points over retained2M affine, positive54-family intervals, broader-metric losses no worse than0.5points and cohort losses no worse than1point. Translation pluscap5 is a fixed diagnostic only. All54 contrasts will use100K paired bootstrap resamples and independent replay. Doubling support also changes graph density and automatic learning rate; this is a practical recipe comparison, not an isolated causal estimate of sampling density. No new quality score or full-corpus projection is claimed, and final5K remain sealed.

Affinity completion SHA256: `60715d42da45e7eb9ff4166094544d9cd76342bf3e49d7e9ba06310f5b1b7198`. Fixed study contract SHA256: `df9ac2ac9bc491bb9cdc2a00762b89d56788feef3b9d7dbd6d3abf5137f1d168`. The [openTSNE note](../../research/markdowns/0033-openTSNE.md) retains these as local implementation observations, not results of the paper.


## October 17, 17:31 UTC: multiscale affinity reference added

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0280-multiscale-sne-similarities.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-multiscale-sne-source-audit.json`

The library now has **281 notes**. [Entry0280](../../research/markdowns/0280-multiscale-sne-similarities.md) connects a distinct affinity-scale direction to the current local/broad-recovery tradeoff. Its claims are limited to the publisher abstract, verified institutional metadata and installed openTSNE implementation; the restricted journal full text was not read, and no numerical paper benchmark is asserted.

A possible next fixed comparison uses p30 and an equal p30/p100 probability average on the existing2M k300 graph, with the same native initialization,50/200 update counts and bounded-affine transfer. This changes attraction scale without introducing another unchanged dose extension. It is an unregistered direction requiring probability/implementation checks and its own resource and quality contract. The4M support experiment is unchanged and remains in full-size restart/timing qualification; no new quality observation motivates this proposal.


## October 17, 17:38 UTC: full4M restart passes; runtime-only successor launched

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/`

Both continuous4 versus2+disk2 full4M checks pass with exact coordinates, gains, updates and parameters. Scalar KL discrepancies are3.55e-13 in2D and7.18e-13 in3D, below the1e-10 diagnostic tolerance. Four-step reference costs are**23.0042 /132.8473seconds**. The combined fixed50/200 forecast, including50% margin and120seconds per dimension, is**10,634.88seconds (177.25minutes)**. This is a conservative forecast, not measured production time.

The original three-hour fit window has slightly less remaining time after qualification, so its registered timing guard correctly refuses production. Both processes exit; there is no fit admission, production checkpoint, map or quality score. The original failure, passed qualifications and timing review are preserved.

A separate successor launches at17:37:25UTC with a **four-hour fit window ending21:37:25UTC**, still within the authorized campaign. It reuses the passed full4M checks after rehashing all original inputs and confirming an identical fresh-embedding factory, identical production loop, optimizer parameters, and unchanged scientific settings. The earlier qualification files are hardlinked without changing their original bindings; scoring explicitly checks those inherited bindings. No passed optimization canary is rerun. The worker rechecks affinity fingerprints and the same measured forecast before starting fresh50/200 fits.

The54 contrasts, primary controls,100K bootstrap seed, transfer, geometry and quality guards remain fixed. There is no extra storage reservation, and about330GiB remains free. The original attempt was a runtime refusal, not a scientific negative result. Final5K remain sealed. The literature index now has281 notes, including the separate multiscale-affinity direction; that direction has no fit admission.

Successor contract SHA256: `17796968af0abaf7fde354e0d23409e6f75caaff6222ad91616f971c42e5c6cd`; scientific-settings comparison SHA256: `d256e4ae1d6d63cb3f235a9ba0203ecff0aecfd45642697c788d38beb42a43f9`.


### 17:39 UTC — Fixed4M production admitted

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/fit-admission.json`

At17:38:03UTC, the successor passes affinity/input/optimizer-parameter checks and admits the unchanged50/200 fits. The2D optimizer is advancing;3D follows in the same worker. Both endpoints will be scored only after the worker exits. The177.25-minute figure remains a conservative combined fit forecast, not an observed completion time. No new quality result exists yet; the campaign remains active.


## October 17, 17:46 UTC: earlier multiscale counterevidence retained; numerical preflight active

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/multiscale-prior-evidence-review-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-preflight-v2/`

The campaign already completed a291,556-anchor PCA multiscale experiment. At2,250 updates, its2D B15/B2000 is16.9147%/57.9560%, versus16.5445%/59.0720% for p100. In3D the mixture is17.3867%/59.9800%, versus17.5360%/60.8827%. Both use the250K-reference panel and mode placement. The new literature note now retains these canonical point estimates and their limits. They show a tradeoff, not a reason to assume an averaged objective will improve the retained native-layout maps.

A small training-only preflight now checks p30 and an equal p30/p100 average on a commonk300 support. It checks the installed averaged-affinity construction, sparse index width, scalar probabilities on512 fixed training rows, and a possible full-study storage/timing budget. It does not admit a full affinity build or corpus fit. The first preparation stopped before registration because a historical helper was assumed to exist in the wrong frozen directory. A separate successor pins and copies the exact scalar function from its original completed worker; the failed preparation is preserved. The two attempts share0.05GiB, bringing the campaign plan to301.09GiB.

The4M2D fit completes50 updates in239.42seconds at17:42:02UTC. Its3D fit is running. Scoring waits for both endpoints and worker exit; no4M quality conclusion is drawn from the optimizer loss.


## October 17, 18:09 UTC: common-support affinities audited; fixed four-fit family queued

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-preflight-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-build-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-refinement-v1/`

The training-only preflight completes in **5.58 seconds**. The installed openTSNE `Multiscale` construction and a normalized sum of separately normalized p30/p100 matrices match exactly on a 1,024-row fixture, including sparse index order. Five discarded updates per affinity and dimension produce exact int32/int64 coordinate agreement. On 512 fixed training rows, p30 on k300 versus p30 on k90 has mean total-variation distance **0.13579859** (maximum0.40008503). Thus truncating the narrower affinity to 90 neighbors would change more than its perplexity. Both new targets retain the original k300 candidate graph; zero-valued edges can still differ.

The full2M builder reuses the immutable completed p100 matrix and saves only new p30 and averaged matrices. Their nonzero counts are **924,754,840** and **924,809,226**, with FP64 probabilities and int32 indices. The normalizers are2,000,000 for the raw p30 symmetric construction and1.9999999999999998 for the sum of the two normalized matrices. Stored joint probability mass is1. Construction takes272.20seconds, or **274.13 seconds** including its external watcher. Observed peak RSS is **22,549,516,288 bytes (21.00GiB)**; stored data is **27,057,530,899 bytes (25.20GiB)**. Both builder processes have exited.

The unchanged raw Gaussian solver produces **942 of2M p30 rows** outside1% realized-perplexity error (0.0471%), with maximum138.4169. A separate **32.80-second** saved-array audit verifies every saved hash, the original p100 checkpoint/fingerprints, scalar conditional total mass, entropy on all942 flagged rows plus fixed rows, and forward/reverse p30 and averaged-probability witnesses. Maximum pair error is2.65e-23 and scalar perplexity error1.14e-13. The audit does not independently recompute the full matrix; full structural checks and the official-construction fixture remain inherited from the builder. No solver retuning is introduced.

A separate fixed family registers **p30 and mean(p30,p100), each in2D and3D**, on the same2M training anchors, exact native initializations, and **50/200 normal updates**. Source-neighbor lookup, local affine ridge0.1, linear2sigma bound and finalcap5 remain fixed. The four-case contrast ordering is checked independently before the workers are frozen. The **108 contrasts** use100K paired bootstrap resamples with independent replay. Both tight gains must be at least1percentage point over direct native and0.5points over retained p100 affine, with positive family-adjusted lower intervals; other metrics may lose at most0.5points, cohort macros at most1point, and movement stays at most5. Translation remains diagnostic only. This is exploratory reused-development evidence, not a fresh holdout confirmation.

At **18:06:35 UTC**, controller3871759 enters the CPU fitting queue behind the actual4M worker3835811. This is a resource gate, not a result dependency: independent4M scoring may overlap. Each affinity/dimension still requires a full2M continuous4 versus2+disk2 restart check, with exact coordinate/optimizer arrays and KL tolerance1e-10, before a measured-time forecast can admit fresh production. All qualification updates are discarded. A fresh fit window is created only after the CPU slot clears, capped at3hours and leaving at least15minutes for scoring before00:24:27UTC. No new production fit or quality result exists at this timestamp. The4M2D endpoint is complete in239.42seconds; its3D fit remains active.

The preflight attempts share0.05GiB, and the build plus fixed fit family share **40GiB**. Total campaign planned storage is **341.09GiB** with about304GiB currently free, above150GiB. No extra reservation is charged for queued fits. Retained maps stay unchanged, final5K remain sealed, and no125M projection is admitted here.

The [multiscale note0280](../../research/markdowns/0280-multiscale-sne-similarities.md) and [openTSNE note0033](../../research/markdowns/0033-openTSNE.md) now connect these implementation facts to the primary sources and earlier mixed small-support result. The library still has281 notes; no duplicate entry is added. The prior mixture used291,556 anchors, PCA initialization,2,250 updates and unequal k90/k300 supports. The present recipe is a distinct adaptation, not the first multiscale test and not a reproduction of the paper's full scale sequence.

Affinity completion SHA256: `d51e82008cc0ab4c908112404618214188a3570e3b4fd881ab3f4f3d46438c01`. New family contract SHA256: `a7c4ae22a5921c4c49f363d0a9fa7aa16b85000fb6752cd6719c8fb55018e22e`; frozen manifest SHA256: `057f080cbdd4916a0b0b536bcef559153150a93907da38a39cc74a281a17cf75`.


## October 17, 18:44 UTC: training-window graphs audited; local refinement launched

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/local-window-preflight-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/local-window-preflight-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-graph-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-refinement-v1/`

Four training-only windows, centers 0 and 64 in each dimension, test the local layout recipe before any new development scores. Each contains 47,059 of the same 2M training anchors. The exact installed development UMAP/PyNNDescent Python source is copied into a manifest-bound snapshot; its upstream revision cannot be verified because the recorded temporary source directory is missing. These experiments must not be attributed to a verified upstream release. The recipe uses Adam for 200 epochs, four CPU threads, seed equal to center ID, and centered native initialization scaled by its maximum absolute value. The engine additionally rescales each axis by its 5–95% interval. Weighted similarity alignment allows reflection and a positive scale; independent known-transform and SciPy fixtures agree within 3.56e-15.

The first preflight completes, but **all four default neighbor graphs fail** the registered mean-at-least-95% and tenth-percentile-at-least-90% source-k14 recall gate:

| Window | Sampled mean recall | Tenth percentile |
| --- | ---: | ---: |
| 2D center 0 | 94.1964% | 85.7143% |
| 2D center 64 | 92.8571% | 78.5714% |
| 3D center 0 | 93.7500% | 79.2857% |
| 3D center 64 | 94.6429% | 85.7143% |

The independent auditor reproduces these failures using full FP64 cosine sorts on all 32 fixed queries per window. A passed arithmetic audit does not turn the failed graph gate into a passed experiment. The first preflight and its 72.03-second monitored cost remain preserved.

A separately registered CAGRA graph build retains the same windows and acceptance thresholds. It uses normalized features, degree 64, intermediate degree 128, 64 search candidates, and cosine reranking to save self plus 14 neighbors. The four pilot graphs pass, admitting the remaining 252 within the original one-hour build window. All 256 complete in **632.32 seconds** including monitoring, with **909,115,392 bytes** observed whole-device peak and **359,294,544 bytes** peak tracked allocation. Its GPU-stage duration includes CPU audits; it is not a GPU-utilization measurement. Both builder processes exit and release the GPU.

A separate **99.56-second** full-sort audit recomputes 32 queries for every window: the minimum window mean is **99.7768%**, and every window's tenth percentile is 100%. All saved hashes, training roles, finite/distinct/self ordering and distance witnesses pass; the largest audited cosine-distance error is 7.21e-7. These sampled checks do not establish exactness of every graph row.

The replacement preflight supplies the completed pilot arrays unchanged to the same optimizer. All four graphs have 100% sampled recall, and all four layouts and alignment checks pass; the model's retained graph arrays are bit-identical to the supplied arrays. The monitored preflight takes **60.03 seconds**. Its forecast for the full fixed family, with 50% plus 600 seconds of margin, is **2,977.29 seconds (49.62 minutes)**. The expected warning that UMAP's own unseen-point transform is unavailable is irrelevant to the registered transfer, which uses our separate global source-neighbor displacement rule.

At **18:42:27 UTC**, the full local-window controller launches; production admission follows at18:42:47 after input hashing and timing checks. It fits 128 windows per dimension on the original 2M anchors, reusing the four completed preflight fits after binding checks. Each training anchor takes the aligned coordinates of its nearest center among containing windows, with center ID breaking exact ties. Uncovered anchors retain their native coordinates. The scorer independently reconstructs all 2M ownership assignments and every saved similarity transform. It then uses the unchanged source-30 lookup, cosine-softmax temperature0.05, ridge0.1 affine displacement, linear2sigma bound and total movement cap5. Translation is diagnostic.

The **54 contrasts** and 100K paired bootstrap draws are fixed before fitting. Primary controls remain direct native and retained p100 affine. Both tight gains must reach 1 percentage point over direct and 0.5 points over retained affine, with positive family-adjusted lower intervals; other metrics may lose at most0.5 points, and cohort macros at most1 point. Additional boundary checks split native development points by nearest/second-nearest center distance ratio above0.8: **585 boundary /4,415 interior queries in2D;374 /4,626 in3D**. Each group's nine metric differences must be at least−1 point against both primary controls. These are point-retention guards, not additional confidence intervals. No new quality scores exist yet. Different optimizer, affinity and locality choices prevent a causal claim about tiling alone.

The fit deadline is **20:42:27 UTC**, and the whole-study deadline is **21:12:27 UTC**. Four CPU threads overlap with the running 4M fit; later 4M scoring and affinity fitting may overlap within a maximum declared24 of32 CPU threads. The 4M 2D endpoint is complete, its3D endpoint is running, and the affinity family remains queued only behind that actual fit worker. The retained maps remain unchanged.

Local preflight/source files reserve1GiB; window graphs and the full fit family share4GiB. No second fit reservation is charged. Total campaign planned storage is **346.09GiB**, with **302.47GiB free** at18:44, above the150GiB floor. The final5K remain sealed and no125M projection starts here.

[CAGRA0281](../../research/markdowns/0281-cagra.md) adds the primary algorithm reference and keeps published hardware/throughput claims separate from our graph and map measurements. The library now has **282 notes**. The [source audit](../../research/reviews/2026-10-17-cagra-source-audit.json) pins primary sources and local evidence. Full-window contract SHA256: `ac7f7b231959ea7506790581b68bfd5f86ffd26ed41116f524c6d6397f3e4b14`; frozen manifest SHA256: `4fbf2e5ad07576c053bdcae3504c9d0e1aeeaaa9db6de66e122f1651fe90c1c4`.


## October 17, 18:47 UTC: existing UMAP comparison corrected

**Machine:** GSV
**Assets:** `gsv:/home/enjalot/code/latent-labs/research/markdowns/0001-umap.md`, `gsv:/home/enjalot/code/latent-labs/research/reviews/2026-10-17-umap-comparison-source-audit.json`

The existing UMAP note contained unconditional global-fidelity and runtime rankings, a t-SNE size ceiling of hundreds of thousands, and a claim that new points required refitting. Primary UMAP documentation, the initialization reanalysis, the openTSNE journal record and its transform API support a narrower comparison. The revised note separates initialization, implementation, fit size, transform and neural inference. It also distinguishes the current local Adam source snapshot from a verified upstream release. No new paper or experimental result is claimed; the library remains282 notes.

The mutable literature index now presents current campaign state once, linking to the dated records for historical counts and pending-to-completed transitions. Earlier experimental failures and original receipts remain preserved.


## October 17, 19:09 UTC: neural displacement regression fails the stronger prediction control

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/residual-teacher-preflight-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/residual-teacher-dose-v1/`

The successful short t-SNE layouts motivate a limited neural-transfer question: can a small network predict their displacement from native coordinates? This differs from regressing an entire unrelated layout, but the corrected September8 fixed-teacher result remains counterevidence (DINO B2000: direct0.8596, fixed teacher0.5825, alternating0.4391). It is not treated as a new discovery or a universal failure of distillation.

Both targets come from the same2M training anchors, with50/200 normal t-SNE updates in2D/3D, transformed back to native units and capped at5. A fixed split assigns1.9M rows to regression and100K to regression holdout. The holdout participated in the original teacher layout; this is a prediction-error diagnostic, **not unseen map-quality evaluation**. The comparison uses1,024 fixed holdout witnesses. Every source-30 translation/affine control neighbor belongs to the1.9M fit subset, excluding all100K holdout rows. A separate8,192-row training monitor measures the growing fit/holdout gap.

The fixed model is a768–1024–512–256–output SiLU network with zero-initialized output, source inputs scaled by sqrt768, AdamW3e-4, BF16 training and FP32 inference. It regresses bounded displacement using squared error. This is neither direct neural KL training nor an adapter reusing a frozen backbone. There is one seed per dimension. The2K pilot passes zero-output identity, exact same-process4 versus2+disk2 model/optimizer/sampler state, and inference batch checks. All qualification updates are discarded.

| Dimension | 2K heldout MSE,100K rows | 10K heldout MSE,100K rows | 10K neural MSE,same1,024 witnesses | Affine MSE,same1,024 witnesses | Neural / affine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2D | 0.07972708 | 0.08430466 | 0.08225160 | 0.04993888 | 1.6470 |
| 3D | 0.13278770 | 0.13702210 | 0.13361209 | 0.06236583 | 2.1424 |

The2K pilots beat the weak constant-mean feasibility control, but are already61.5% /98.2% worse than affine on the common witnesses. Because fitting costs only4.82 /3.67seconds including monitor inference, a separately registered successor checks **one fixed10K endpoint**, with4K/6K diagnostics. It first restores the earlier2-step canary in a fresh process and reproduces the original continuous4 model, optimizer and sampler arrays exactly, then restores the actual2K states and adds8K updates. Model, optimizer, targets and split are unchanged. Only the10K endpoint can qualify, requiring at least5% lower witness MSE than affine.

Both dimensions fail that stronger screen. Training-monitor MSE falls from0.07032→0.04114 and0.12274→0.06873, while full holdout MSE worsens. Earlier4K values remain visible rather than being selected after the fact. The fixed regression recipe is **closed with no further dose or map-quality fit admitted**. The result supplies no universal capacity claim, and it does not equate coordinate error with neighbor recall.

Independent CPU audits rehash all inputs and outputs, reconstruct all saved training/holdout error curves, replay1,024 model predictions per dimension, check every optimizer step counter, reproduce the saved-state comparisons and verify teacher-cap witnesses. CPU/GPU output differences stay below1.33e-6; MSE reconstruction differences stay below4.78e-14. The actual capped teacher coordinates respect5 units; separately rounding their displacement toFP32 produces a recorded maximum norm5.00000022 in3D, a representation detail rather than a cap violation in the coordinates. Both figures are visually reviewed.

The2K study takes **26.01seconds** including monitoring, and the continuation **48.02seconds**. GPU-stage durations are12.23 /37.30seconds and include CPU checks/inference bookkeeping; these are not GPU-utilization measurements. Observed whole-device peaks are7.079 /7.092GB. The GPU is released. Both studies share the original2GiB reservation, bringing the campaign plan to **348.09GiB**; about302GiB remains free above150GiB. The final5K stay sealed.

Meanwhile all256 local-window fits finish at19:06:33UTC in1,430.00worker seconds;2D and3D window loops take706.63 /717.93seconds. Independent ownership/geometry and map scoring are running. The4M3D fit is still active; the affinity family remains queued only behind that actual worker. No new map-quality result is claimed at this timestamp. The [auxiliary-coordinate note0233](../../research/markdowns/0233-auxiliary-coordinates-parametric-embedding.md) now records this separate regression counterexample. The library remains282 notes.


## October 17, 19:19 UTC: 4M support passes; fixed local windows fail

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/support4m-refinement-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-refinement-v1/`

The completed4M support experiment passes the registered primary screen in both dimensions. It retains the same2M-trained native base, nested anchor prefix, p100 recipe,50/200 normal updates, source30 lookup, ridge0.1 affine displacement, linear2sigma and total5-unit bounds. Enlarging support changes the graph, probability normalization and numeric auto learning rate; this is not a coverage-only causal estimate.

| Dimension | Original / dense tight recall | Change over2M affine, percentage points | Family95 intervals, percentage points | Original / dense widest recall |
| --- | --- | --- | --- | --- |
| 2D |10.2160% /3.8520% |+0.5453 /+0.6040 |[0.2147,0.8796] /[0.3267,0.8929] |67.2293% /75.1360% |
| 3D |15.9627% /8.2360% |+0.6693 /+0.9547 |[0.3177,1.0236] /[0.5737,1.3209] |69.4027% /77.5213% |

All broader, continuity, cohort and movement point guards pass. The independent auditor replays all54 contrasts and six control screens, validates actual50/200 optimizer counts and inherited restart qualifications, checks every geometric bound and scalar placement witnesses, and verifies both reference panels. Both figures are visually reviewed. Select these4M maps as current development leaders; preserve prior maps and all already frozen study controls. This remains reused5000-query development evidence, with final5K sealed and no125M projection or independent confirmation.

The2D fit takes239.42seconds;3D takes5,314.60seconds. The complete successor takes5,789.45seconds (96.49minutes), including scoring/audit and rendering, with33,720,369,152bytes (31.40GiB) observed peak fit RSS. The earlier timing refusal and original qualification cost remain separately recorded.

The independent window study completes all256 fits and evaluation in1,616.94seconds (26.95minutes). Original/dense tight recall is7.7773% /2.3800% in2D and12.0013% /4.9000% in3D. Relative to prior2M affine it loses1.8933 /0.8680 and3.2920 /2.3813points; all four family-adjusted intervals are negative. Both dimensions fail their primary screens and prespecified boundary-group retention checks. All2M ownership assignments, every similarity transform, stitched positions, scalar transfer, metrics and54-contrast bootstrap replay pass independent checks. Both figures are reviewed. The arithmetic is valid and the scientific result is negative. Close this fixed local optimizer/affinity/scale/alignment/hard-stitch recipe; it does not reject all local maps or prove that boundaries caused the loss.

The affinity-scale worker starts at19:11:04UTC after actual4M fit exit. All four full2M continuous4 versus2+disk2 checks pass, and production is admitted at19:16:45UTC. Its primary2M p100 control remains frozen. A later comparison with the newly selected4M maps must be identified separately. Current planned storage remains348.09GiB, with about301GiB free. A read-only fitted-anchor window diagnostic is being prepared to distinguish weak actual stitched layouts from unseen-placement loss descriptively; no new window fit is admitted.

The [MLS0276](../../research/markdowns/0276-moving-least-squares-deformation.md) note records the larger-support result as our adaptation. [HUMAP0279](../../research/markdowns/0279-humap.md) records the negative window result without attributing it to the paper. The library remains282 notes.


## October 17, 19:28 UTC: fitted-window coordinates also trail short global t-SNE

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-anchor-diagnostic-v2/`

A fixed existing-coordinate diagnostic scores512 fitted training queries and512 distinct unseen development queries against the same1,999,488 training-reference identities as the earlier short-t-SNE diagnostic. Training rows use their actual stitchedFP64 positions, without displacement caps; unseen rows use saved bounded-affine placement. No model is fitted and no parameter is selected.

| Dimension | Window actual-anchor B15 | Short-t-SNE actual-anchor B15 | Window unseen B15 | Short-t-SNE unseen B15 |
| --- | --- | --- | --- | --- |
| 2D |10.6771% |15.1823% |1.8490% |3.3203% |
| 3D |16.1068% |26.1068% |4.5182% |8.1641% |

The actual stitched anchors already lose4.5052 /10.0000percentage points at B15 relative to short globaltSNE. Unseen placement alone therefore does not explain the window recipe's loss. This does not isolate optimizer, affinity, scale, alignment or stitching, and the training/unseen groups contain different papers. It is a descriptive diagnostic, not an independent promotion test or estimate of causal transfer loss.

All input hashes, source/query roles and inherited control means pass. Full-distance-sort witnesses verify all nine budgets on eight queries per dimension; a fractional-tie fixture passes. All512 unseen placements per dimension replay bit-exactly and agree with independent scalar least squares. The successor completes in10.30seconds including monitoring, peaking at475,983,872bytes RSS. The first attempt stops at import time before creating scores because its local common module shadows the inherited scorer helper. That failure is preserved; the separate successor changes only the module name/output paths, with a checked settings diff, original deadline and shared0.1GiB reservation. A separate render revision clarifies training-versus-unseen legend labels without changing scores and is visually reviewed.

No further unchanged window fit is admitted. The4M-support maps remain the development leaders, and the affinity family continues. Planned storage is now348.19GiB; final5K remain sealed.


## October 17, 19:34 UTC: direct neural NCE kernel/noise feasibility

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-intent-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-math-v1/`

A distinct feasibility intent crosses native versus Student kernel shape and NCE prior ratio9.002442 versus500 in2D/3D. The proposed positive law is the existing global2M p100 conditional graph, and all cells would start from immutable300K native parents. The earlier learned-normalization experiment used k15 positives, while the p100 attraction factorial kept the native capped/fog objective. Their negative results remain counterevidence; neither tested this combination.

The Student coefficient matches the native kernel at probability0.5 and radius0.659149; this does not match all near/far geometry. Two independent uniform1024-row noise pools propose1,048,576 Cartesian pairs, with exact diagonal correction in expectation. Reused pairs are correlated. Both NCE ratios use the same vector count and estimator; m is the prior/negative-loss coefficient, not a count of independent samples. A constant positive-loss multiplier avoids changing overall loss units with m. Learned normalization starts from a training-only estimate, with its accuracy to be checked separately.

CPU fixtures pass in0.413seconds: scalar error at most1.11e-16; central-difference gradients; finite zero-distance gradients; complete off-diagonal expectation; and agreement with the exact toy-KL coordinate gradient as m increases. At the synthetic-only m1e6 limit, relative gradient error is at most1.27e-6. That limit is not a proposed production setting, and these tiny fixtures are not map-quality evidence.

The intent proposes100K additional successful updates per cell,50K diagnostic checkpoints and100K primary endpoints, conditional on actual CUDA qualification and a measured forecast. No GPU qualification or production fit is admitted yet. A shared2GiB feasibility allowance raises planned storage to350.19GiB; actual free space is about301GiB. Every later fit must finish inside the original campaign, preserve both GPU leases and resource floors, and leave time for scoring against the new4M leaders. Final5K stay sealed. [Primary-source audit](../../research/reviews/2026-10-17-nce-kernel-noise-source-audit.json) updates existing notes0209/0200/0273 without adding a duplicate paper; the library remains282 notes.


## 2026-10-17 20:00 UTC — global-p100 NCE factorial starts after qualification

All eight full-input CUDA cells pass scalar/gradient checks and continuous4 versus2+disk+2 restoration in separate processes. The independent post-preflight review verifies the complete state digests, saved optimizer counters, parent/graph/CDF provenance and elapsed-cost calculation. Total preflight wall time is62.03seconds; observed whole-device peak is11.615GB. This does not establish a quality gain.

Eight fixed100K-additional-update fits from native300K now run under their own frozen contract. Kernel(native/Student matched at similarity0.5), NCE prior(9.002442/500) and dimension(2D/3D) vary; all cells retain the same global-p100 positives and correlated1024-by1024 Cartesian noise estimator. The ratio changes objective weights/prior, not sampled-vector count. Both kernels use unchanged model architecture and inherited optimizer state, with a fresh learned normalizer.

A training-only uniform similarity fit aligns each head to native300K coordinates, followed by a fixed five-unit movement cap. These eight final maps are primary.50K bounded maps and100K raw heads are descriptive, with no early winner selection. A234-contrast family compares final maps with directnative300K/new4M-support affine and tests matched kernel/noise effects and their interaction. Both recall and continuity cohort macros are retained in the guard. All100K bootstrap replicates will be independently replayed.

The measured fit forecast is2.09hours including50% margin and600seconds overhead; this is an estimate, not an observed finish. The fixed fit deadline is23:00:36UTC and the whole-study deadline remains00:24:27UTC, inside the original campaign end. Independent GPU/CPU queues overlap the active affinity-scale fit. Additional storage allowance is6GiB, bringing planned campaign storage to356.19GiB; launch-time free disk is299.28GiB, above the150GiB floor. Final5K remain sealed; no125M projection is admitted. The4M maps remain the selected development result until a later candidate qualifies.

Assets: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-cuda-v1/post-preflight-review.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/contract.json`, and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/launch.json`. The282-note library updates existing entries0200/0209/0273 and adds a stage-specific source/production record; it does not duplicate those papers.

## October 17, 20:08 UTC: first NCE midpoint is descriptive, with no tight gain

The first native-kernel/low-noise2D cell reaches50K additional updates and passes independent checkpoint, alignment/cap and metric audits. Original/dense tight recall is5.8387% /1.5147%, versus directnative300K6.0253% /1.5173%. Continuity rises by0.0036663 /0.0032736, but original B250/B2000 and dense B2000/B16000 fall by0.8120/0.5333 and0.8360/0.5800percentage points. This midpoint is descriptive; no family inference, quality-based stopping or changed dose follows. All eight100K endpoints remain fixed and pending.

An independent CPU watcher now audits each immutable50K/100K checkpoint, including typed full-state digest, every model/normalizer optimizer counter, finite parameters/moments and RNG-state presence. At this first midpoint, model steps are350000 and normalizer steps50000;19 AMP overflow retries are recorded separately from successful updates. GPU fitting continues independently. The audit adds only small JSON receipts within the existing6GiB allowance; declared aggregate CPU use is24threads against the26-thread ceiling.

Assets: `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/first-midpoint-review.json` and `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-checkpoint-audit-v1/2d-native-low-u050000.json`.

## October 17, 20:38 UTC: affinity variants close; neural objective sweep continues

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-scale-refinement-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-4m-control-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affinity-completion-review-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-feasibility-v2/`

All four common-support affinity endpoints are complete. None passes the original 108-contrast screen against frozen 2M p100 affine. A separately registered 36-contrast comparison against the new 4M support leaders also fails all four candidates. This additional comparison was registered before affinity quality became available; it does not alter the original family. All eight tight-recall intervals against 4M lie below zero.

| Candidate | Original / dense B15 | Change vs 4M support, percentage points |
| --- | --- | --- |
| p30, 2D | 9.5587% / 3.3653% | -0.6573 / -0.4867 |
| p30, 3D | 15.1773% / 7.5773% | -0.7853 / -0.6587 |
| mean(p30,p100), 2D | 9.6040% / 3.3627% | -0.6120 / -0.4893 |
| mean(p30,p100), 3D | 15.2853% / 7.5507% | -0.6773 / -0.6853 |

Independent numerical, geometry, metric and complete bootstrap audits pass. The post-review checks source bindings and all original/additional point screens; original figures are visually reviewed. Keep the 4M support maps. The 4M comparison changes support size, graph and numeric auto learning rate as well as affinity; it is not an isolated bandwidth effect. The main controller takes 8641.26 seconds including its queue, with 4550.79 seconds in the fit worker. Additional comparison analysis takes 23.86 seconds; its wait is accounted separately.

The first three of eight NCE 100K-additional-update endpoints are scored and checkpoint-audited. B15 original/dense is 6.0000% / 1.4400% for native-low, 8.6453% / 2.2560% for native-high, and 4.3013% / 1.0400% for Student-low, all in 2D. None meets the required point gains over the retained 4M maps. Native-high improves tight recovery over direct native but loses 2.2147 / 2.5000 percentage points at the widest budgets. These are partial-family observations; all eight endpoints and the final 234-contrast analysis remain fixed. No early winner or changed dose is selected.

A descriptive actual-anchor diagnostic uses 512 training queries and 512 distinct unseen queries against 1,999,488 identical training-reference IDs. It is prospectively fixed for these new measurements but was designed after initial NCE map scores. Native-low/high actual training B15 is 1.4193% / 2.5911%, versus short-t-SNE 15.1823%; unseen B15 is 1.3802% / 2.2656%, versus 3.3203%. Thus unseen insertion alone cannot explain those two cells' deficit. Different objectives and optimizers prevent a pure capacity claim; distinct training/unseen papers prevent a causal generalization-gap estimate. The watcher will score all eight raw final heads without changing the primary map selection.

The new [Net2Net note0282](../../research/markdowns/0282-net2net.md) accompanies a CPU depth-insertion feasibility study. A trainable 2048-by-2048 identity/ReLU layer adds 4,196,352 parameters. Both dimensions preserve all1,026 FP32 witness outputs exactly; all eight FP64 loss/original-gradient checks pass, with nonzero added-layer weight/bias gradient norms. The check takes6.96seconds and peaks at1.196GiB RSS. Extra gradients change the global clipping norm. No CUDA, optimizer-continuation, runtime or quality claim follows, and no deeper production run is admitted. A timestamp-call preparation error is preserved in v1; v2 fixes only preparation/version paths before arithmetic. The library now has283 notes.

Additional reservations are0.05GiB for the affinity-control analysis,0.02GiB for the NCE anchor diagnostic and0.02GiB shared by depth-feasibility preparation versions. Planned campaign storage is356.28GiB. The campaign ends2026-10-18T00:25:27Z, Saturday October17 at8:25PM America/New_York (EDT), or7:25PM fixed EST. Final5K remain sealed and no125M projection has begun.

## October17, 21:08 UTC: six NCE endpoints; depth qualification queued

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-curve-snapshot-2104-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-cuda-v1/`, `gsv:/home/enjalot/code/latent-basemap/experiments/openalex/identity_depth_training_v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-intent-v1/`

Six of eight NCE100K endpoints and all12 corresponding50K/100K checkpoints are scored and independently state-audited. The published partial curves reconstruct their means from saved per-query arrays and are visually reviewed. No completed endpoint reaches the current4M-support tight-recall point scores. The3D native-low endpoint has original/dense B15 of10.3813% /3.6360%, and native-high14.0053% /4.8760%. Native-high improves over direct native by4.2813 /1.5320percentage points at B15, but loses1.5200 /1.4053points at the widest budgets. Final234-contrast inference remains pending; no early selection or dose change occurs.

A new depth qualification is registered before its CPU updates or CUDA work. It fixes four m500 cases across native/Student kernels and2D/3D, with the same300K parents and eventual100K additional successful updates as matching smaller models. The2048-wide identity/ReLU insertion preserves original parameters and adds4,196,352. In all four CPU optimizer checks, insertion preserves every inherited Adam byte and CPU RNG; one discarded witness update advances original counters300000→300001 and new-layer/normalizer counters0→1. Added weight and bias parameters change finitely. CPU qualification takes3.0657seconds with1,048,059,904bytes peak RSS.

The CUDA controller is confirmed live and waiting for the actual existing GPU worker's PID/start-ticks to exit. It claims no GPU while waiting; unrelated CPU scoring is not a gate. It will require1026 exact FP32/FP16AMP initial outputs, raw-gradient and scalar-objective checks, full2M continuous4 versus2+disk2 equality in separate processes, and four measured256-update timings. All canary updates are discarded. The prior GPU fit must complete, both leases must be acquired, at least two hours of campaign time must remain to begin, and active qualification is capped at20minutes. No deeper production fit is admitted yet.

The drafted production code preserves the qualified step, sampler and objective. Four final maps would enter a144-contrast family against matching smaller m500 heads, direct native300K and4M-support affine, plus deep-kernel and architecture/kernel contrasts. It keeps the same training-only similarity alignment, cap5 and broad/cohort guards. Its separate timing gate requires the measured four-fit forecast plus20minutes for scoring before the original campaign end. Added parameters change the global clipping norm, so this is not a pure capacity effect. AST, scorer-first import resolution and all matched control paths pass. Production preparation has not run.

A separate CPU-only intent fixes six coordinate blends:5%,10% and20% movement from the retained4M affine maps toward the existing2M short-refined mode maps. The existing final cap5 is reapplied identically to references and development queries. The prior direct-native/native-mode blends at25%/50%/75% failed; those results remain intact. This proposal changes both parents and strengths, and makes no assumption that recall mixes linearly. Its108-contrast family and all gains/retention guards are fixed before any blend score. Implementation/execution is still pending; no new fit, nearest-neighbor lookup or GPU work is involved.

The depth canary reservation adds1.25GiB and the blend intent adds0.5GiB, bringing the plan to358.03GiB. A later depth production reservation would be separate. Actual free disk is about296GiB, above150GiB. The library remains283 notes. Final5K remain sealed; no125M projection has started. Original campaign finish remains October17,8:25PM EDT /7:25PM fixed EST.

## October 17, 21:27 UTC: fixed coordinate blends close without replacing 4M support

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-seven-endpoint-snapshot-v1.json`

The six preset affine/mode blends are complete and independently audited. Both parent maps bind the same native frame and reference/query IDs. Each reference and development query receives the identical FP64 interpolation, FP32 storage and final native-relative cap5. All parent bounds, every candidate row, independent scalar witnesses, both metric panels, all108 contrasts and100,000 bootstrap draws pass their arithmetic and provenance checks. These checks establish implementation validity; none of the six candidates passes the scientific screen. The four primary tight-recall point gains at20% mode weight stay below the required+0.5pp on at least one panel in each dimension, while intermediate-neighborhood losses also exceed the allowed bound. No new alpha or cap sweep is admitted.

| Dimension / mode weight | Tight change vs 4M, original / dense (pp) | Full screen |
| --- | --- | --- |
| 2D / 5% | +0.0347 / -0.0067 | Fail |
| 2D / 10% | +0.0613 / +0.1240 | Fail |
| 2D / 20% | +0.4440 / +0.3387 | Fail |
| 3D / 5% | +0.0547 / +0.1840 | Fail |
| 3D / 10% | +0.0013 / +0.4013 | Fail |
| 3D / 20% | +0.3520 / +0.8307 | Fail |

Worker analysis takes351.47s; monitored elapsed time is354.30s with peak RSS0.726GiB. The figure at `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/refined-mode-affine-blend-v1/figures-v1/comparison.png` is visually reviewed. This consumes the previously reserved0.5GiB, without a second reservation. The earlier native/mode-blend failures remain separate and preserved. An auxiliary post-exit review initially rejects a string path in its hash helper before writing any review; its observed exit1 and v1 source are preserved. The v2 helper normalizes paths and passes. Frozen scientific code, scores and bootstrap draws are unchanged.

Seven of eight NCE100K endpoints now have complete metric and immutable-checkpoint audits. The newly completed3D Student/low arm has original/dense B15 of8.7813% /3.1187%, below direct native and the retained4M maps. Its widest recovery is71.5747% /79.6000%, improving over the4M map by2.1720 /2.0787pp. This is a tight/broad tradeoff, not a promotion. The eighth fit and234-contrast family remain in flight; fixed100K doses and selection rules are unchanged. The saved21:04 curves still describe the earlier six-endpoint snapshot.

The final fit's observed rate varied while a separate CPU workload shared the host. Our new CPU-only controller and worker threads were lowered to nice10; no other process was modified. The actual fit receipt and depth qualification, rather than a fixed extrapolation, gate the next GPU work. The deeper network has passed CPU optimizer checks; its CUDA qualification is still queued on the live NCE GPU worker. Production remains unadmitted and must pass the measured fit-plus-evaluation time gate. GPU and CPU scoring queues remain independent.

The4M-support affine maps remain selected on reused development data. Library count is283; the index's stale secondary count is corrected. Planned storage remains358.03GiB, with295.23GiB free against the150GiB floor. Final5K stay sealed and no125M projection has started. The campaign cutoff remains2026-10-18T00:25:27Z: Saturday October17,8:25PM Eastern local time (EDT), or7:25PM fixed EST. Full-corpus projection is a later stage.

## October 17, 21:49 UTC: neural factorial closes; qualified depth comparison runs

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-kernel-noise-training-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-final-figures-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-cuda-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-training-v2/`

All eight global-p100 NCE fits complete100K additional successful updates from the300K native parents. All16 immutable checkpoints,24 bounded/raw metric outputs and234 contrast definitions, means and saved intervals pass independent audits. The scorer explicitly replays all100,000 paired bootstrap draws. No candidate passes both practical controls; retain the4M-support affine maps. The3D Student/high arm does pass all gain, broader/cohort and movement requirements against direct native300K, but fails against4M support. Its tight recall is14.2960% /5.3160%, compared with the4M map's15.9627% /8.2360%.

| Final NCE arm | Original / dense tight recall | Passes full screen |
| --- | --- | --- |
| 2d-native-low | 6.0000% / 1.4400% | No |
| 2d-native-high | 8.6453% / 2.2560% | No |
| 2d-student-low | 4.3013% / 1.0400% | No |
| 2d-student-high | 8.0267% / 2.0333% | No |
| 3d-native-low | 10.3813% / 3.6360% | No |
| 3d-native-high | 14.0053% / 4.8760% | No |
| 3d-student-low | 8.7813% / 3.1187% | No |
| 3d-student-high | 14.2960% / 5.3160% | No |

Increasing the noise prior/weight from9.002442 to500 improves both tight means in every matched dimension/kernel comparison; all eight family-adjusted lower bounds are positive. The original/dense gains are2.6453 /0.8160pp for2D native,3.7253 /0.9933pp for2D Student,3.6240 /1.2400pp for3D native and5.5147 /2.1973pp for3D Student. Each comparison loses mean recovery at both widest budgets. The same Cartesian noise estimator is used in every arm; this changes objective weighting, not independent sample count. Kernel effects depend on dimension and noise weight. Student/high versus native/high loses0.6187pp of original-panel tight recall in2D, while3D gains0.2907pp there (interval crosses zero) and0.4400pp on the dense panel (positive family lower bound). These results do not justify a universal kernel ranking or an unchanged million-update extension.

The fixed actual-anchor diagnostic also completes. The best training-anchor B15 among these NCE heads is2.5911% in2D and7.0833% in3D, versus15.1823% /26.1068% for short t-SNE. The deficit therefore exists at fitted anchors; unseen placement alone cannot explain it. Different objectives, optimizers and distinct query cohorts prevent a pure capacity or causal generalization-gap conclusion. The diagnostic takes24.42s of active analysis. Final curves include every50K/100K endpoint and explicitly label the short-tSNE control's affine unseen placement. Both figures are visually reviewed; earlier snapshots are preserved.

The NCE controller takes5751.68s (95.86min), including concurrent evaluation. Its GPU stage takes5525.05s, including projection and CPU serialization; stage occupancy is not measured utilization. Whole-device peak is12.131GB. The separate post-exit review takes11.62s.

All four deeper-network CUDA qualifications pass in64.04s: initial outputs, original gradients and independent objective checks, exact4-versus2+disk2 state restoration, and full-input timing. The measured four-fit forecast is5620.27s (93.67min), including50% margin and600s overhead. Four fixed production arms add a2048-by-2048 identity/ReLU layer (4,196,352 parameters), keeping both dimensions and both kernels at m500 and100K additional updates. Original optimizer state is retained; adapter and normalizer counters start fresh. The144-contrast family uses native300K,4M affine and the matched smaller NCE arm. Added gradients enter global clipping, so this remains an architecture/optimization intervention.

The first production attempt exits before GPU use because its worker retains the old eight-case admission label. Its terminal record, source and errors are preserved; there are no checkpoints or maps. Recovery v2 changes that literal and output paths only; qualified scientific modules are byte-identical. An over-combined preparatory import smoke also fails before freezing; it is corrected to use the actual separate worker/scorer process imports. The real corrected worker preamble then executes through all admission, input and role checks without entering the GPU context. Production starts21:40:05UTC, and successful training updates are observed. Both shared GPU locks and independent CPU scoring remain in force. Original hard deadlines remain00:04:27UTC for fitting and00:24:27UTC for evaluation. The launch forecast plus20min evaluation reserve gives approximately23:33UTC (7:33 PMEDT); this is an estimate, not an extended deadline.

The failed and recovered depth attempts share one3GiB reservation, bringing planned storage to361.03GiB. Actual free space is293.67GiB against the150GiB floor. The literature library stays at283 notes; NCE/kernel/parametric-tSNE/Net2Net entries now distinguish these local results from paper findings. Final5K remain sealed and no125M projection begins. The campaign remains active through2026-10-18T00:25:27Z,8:25PM EDT /7:25PM fixed EST.

## October 17, 22:12 UTC: qualified fixed-anchor placement from the retained 4M map

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-2212-snapshot-v1.json`

The earlier partial-tSNE failure used291,556 PCA-initialized anchors, mode insertion, p5 conditional affinities and exaggeration1.5. A separately registered follow-up starts from the retained4M-affine map, holds the short-refined4M anchors fixed, and uses the same first30 cosine-softmax weights (temperature0.05) as affine placement. This changes support, starting positions and conditional objective relative to the older negative; it is not a single-factor causal ablation. The official [partial-embedding API](https://opentsne.readthedocs.io/en/stable/api/index.html#opentsne.PartialTSNEEmbedding) supports fixed-reference placement and cautions against automatic learning rates for added points.

Each of the2,005,000 reference/development rows follows the same independent insertion rule; there are no new-point interactions or anchor updates. The fixed settings are learning rate0.1, momentum0.8, exaggeration1, dof1, gradient-norm cap0.25 and no step cap. Two-dimensional forces use FFT interpolation with its standard domain restriction;3D uses Barnes–Hut theta0.5. The prospective endpoints are10 and50 completed updates in each dimension. Export inverts the exact parent center, scale and interpolation-grid shift, storesFP32, and applies the existing native-relative cap5. Four candidates versus native300K and4M affine form72 contrasts with100,000 paired draws, seed2026101838. Both tight gains, broader recovery, continuity, cohort macros and movement must pass the registered screen.

Qualification completes in346.16 monitored seconds with3.824GiB peak RSS. Independent scalar conditional-force checks match within1.90e-16; finite differences match twice the native force within1.34e-9. Both dimensions pass full4M frame inversion, unchanged-reference hashes, batch/permutation equivalence and exact coordinate/gain/momentum continuation across separate processes. The installed compiled routines require writable array buffers; a pre-freeze toy check catches read-only rejection, and copy-on-write mappings preserve all stored affinity hashes. The full2,005,000-row two-update probes, including final objective evaluation, take2.7449s in2D and110.5099s in3D. Their conservative forecast is5763.40s including50% margin,20min scoring and5min wrap. These are local checks and timing observations, not quality results or125M deployment benchmarks.

Production starts22:11:10UTC on four CPU threads at nice10, with GPU use disabled. Its launch forecast reaches23:47:14UTC (7:47PM EDT), within the unchanged00:24:27UTC study deadline and00:25:27UTC campaign cutoff. The first2D10-step checkpoint is observed. Qualification updates are discarded. The new study shares one4GiB allocation across qualification and production.

The two2D deeper-model primary endpoints are also scored and checkpoint-audited. Native-kernel tight recall is8.4520% /2.1053%; Student-kernel tight recall is7.8200% /1.9733% on the original/dense panels. Relative to their matched smaller heads, the changes are−0.1933 /−0.1507pp and−0.2067 /−0.0600pp. The fixed four-model144-contrast family remains pending. A new0.02GiB descriptive diagnostic reuses the same512 training queries,512 unseen papers and1,999,488 training references as the prior head diagnostic. Its first two results have lower actual-anchor tight recall but slightly higher unseen recall than matched smaller heads. These raw-head diagnostics use a different reference population from the bounded main panel and do not support a causal generalization-gap or pure capacity conclusion. All four depth cases remain included.

Planned storage is365.05GiB; actual free disk at the linked snapshot is291.48GiB, above150GiB. The4M-affine maps remain selected. Final5K remain sealed;125M projection stays outside this campaign. The prepared final depth renderer waits for both completed study and diagnostic, then requires visual inspection.

## October 17, 22:28 UTC: added depth closes; matched NCE-weight continuation registered

**Machine:** GSV
**Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/identity-depth-training-v2/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-anchor-diagnostic-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/depth-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-intent-v1/intent.json`

All four deeper heads complete100K additional successful updates. Their eight immutable50K/100K checkpoint audits, geometry, metric witnesses, all144 contrasts,12 control screens and100,000 paired bootstrap draws pass their numerical checks. No arm passes against all three controls: native300K,4M affine and the matching smaller NCE head. The3D Student deeper arm passes native300K alone, but remains below4M and fails the required incremental gain over its smaller match. Retain the4M-affine maps.

| Deeper endpoint | Original / dense B15 | Change vs smaller parent (pp) | Full screen |
| --- | --- | --- | --- |
| 2d-native-high-depth | 8.4520% / 2.1053% | -0.1933 / -0.1507 | No |
| 2d-student-high-depth | 7.8200% / 1.9733% | -0.2067 / -0.0600 | No |
| 3d-native-high-depth | 13.9200% / 5.0827% | -0.0853 / +0.2067 | No |
| 3d-student-high-depth | 14.1160% / 5.2320% | -0.1800 / -0.0840 | No |

Actual-anchor/unseen diagnostics also finish: training B15 is2.1484%,2.1875%,6.2109%,6.9401% in the table order, and unseen B15 is2.5391%,2.3047%,5.3906%,5.4818%. Relative to matched smaller heads, three fitted-anchor means fall and one rises slightly; three unseen means rise and one falls. The fitted-coordinate deficit versus shorttSNE persists. Different query cohorts and the effect of added gradients on global clipping preclude a causal generalization-gap or pure capacity conclusion. The diagnostic uses9.41s of active CPU analysis. Both final validation and actual-anchor figures are rendered and visually checked.

Monitored depth production takes2719.26s (45.32min). Its GPU stage takes2595.70s, including projection and CPU serialization; utilization is not measured by this duration. Observed whole-device peak is12.158GB. The fitter exits22:23:29UTC, followed by completed scoring and family analysis at22:25:25UTC. All associated controller, fitter, scorer and diagnostic PIDs have actually exited. Earlier pre-GPU failures and their original deadlines remain preserved.

A final3GiB NCE continuation intent is registered before new continuation quality or qualification. Its adaptively chosen parents are2D native/high and3D Student/high at100K NCE updates. Each has two fixed branches: another100K at m500, or a log-linear reduction from500 to9.002442 over50K updates followed by50K at the low weight. The negative sample count, positive affinities, kernels and learning rates stay fixed. Model, optimizer, learned normalizer, AMPscaler and every RNG/counter must resume intact. The constant branch controls for extra dose; this noise-weight schedule differs from the earlier cosine learning-rate anneal. Both selected parents still gain tight recall between50K and100K, while widest recovery declines, motivating the paired schedule test rather than an assumption that more training will solve the gap.

The new primary endpoint is200K NCE updates, corresponding to500K total updates on original model parameters;150K is descriptive. Four candidates, three controls and a within-dimension schedule contrast produce126 metrics, with100,000 paired bootstrap draws. Production is not yet admitted: source-state rebinding, schedule/first-step parity, matched sample draws, full-input fresh-process restart and timing gates are still required. The forecast must include50% fit margin,600s overhead and20min evaluation within the unchanged00:04:27UTC fit and00:24:27UTC study deadlines. No unchanged extension toward1M is newly authorized by this intent.

The fixed-anchor placement study remains active onCPU, with both2D endpoints saved and3D underway. Prepared consolidated figures will include both audited provider2D reference panels: original tight/widest15.1160% /56.6707%, dense10.3067% /64.4653%. There is no3D provider baseline, and its training membership is unknown. Campaign artifacts currently occupy roughly201GiB physically; their source data and older studies are outside that directory. Planned storage is368.05GiB and current free space is290.59GiB against150GiB. Final5K remain sealed; campaign cutoff stays8:25PM EDT /7:25PM fixed EST.


## 2026-10-17, 22:40 UTC — final NCE continuation qualifies and starts

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-code-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`.

All four full-input continuation checks pass in 48.04s. Provenance rebinding preserves the complete scientific state; the first loss, all model/normalizer gradients and resulting state exactly match the parent implementation. Each schedule passes four continuous updates versus two plus a fresh-process two, and paired schedules use identical sampled roles. Boundary and intermediate noise weights match the registered formula. Actual CUDA timing is 4.66–5.45ms per successful update with the complete2M feature/graph/CDF tensors resident. These qualification updates are discarded.

Four100K production continuations start at22:38:46UTC (6:38PM EDT). The measured raw training forecast is33.36min;50% margin plus600s overhead gives60.03min. Another20min is reserved for evaluation, giving a conservative completion around23:58UTC (7:59PM EDT). The fit cutoff stays00:04:27UTC and the study cutoff00:24:27UTC. Model Adam steps continue400K→500K and NCE/normalizer steps100K→200K; this does not revive the unchanged1M branch. Separate GPU and CPU workers are live.

The best validated maps remain the4M-support affine placements in both dimensions. The independent fixed-anchor t-SNE placement worker is at3D 45/50, with both2D milestones already saved; its final quality decision remains pending. The current storage allowance remains368.05GiB, with289.88GiB free. Full125M projection is not started and final5K stay sealed. The24-hour campaign target is still October17,8:25PM EDT /7:25PM fixed EST.


## 2026-10-17, 22:56 UTC — conditional placement closes most of the2D provider gap

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-tsne-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/affine-partial-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-dose-extension-v1/`.

Fixed-anchor partial t-SNE from the4M-affine start completes in1,920.83s (32.01min). All four coordinate states, geometry exports, source bindings, per-query score reductions,72 contrasts and eight control screens pass independent post-exit review. All100,000 bootstrap draws were explicitly replayed by the frozen scorer, and the independent review reconstructs every contrast column and saved interval. Both actual controller and worker processes have exited. The validation figure is rendered and visually inspected.

| Fixed endpoint | Original / dense B15 | Gain over4M affine (pp) | Full screen |
| --- | --- | --- | --- |
| 2D10 | 11.6040% / 5.1867% | +1.3880 / +1.3347 | Pass |
| 2D50 | 14.5813% / 8.6907% | +4.3653 / +4.8387 | Pass; selected |
| 3D10 | 17.9133% / 12.2013% | +1.9507 / +3.9653 | Pass; selected |
| 3D50 | 21.2120% / 17.4440% | +5.2493 / +9.2080 | Fails broader/cohort retention versus4M |

The selected2D50 map loses only0.2027/0.1480 percentage points of widest original/dense recall versus4M affine; selected3D10 loses0.1507/0.0320. All intermediate recall, continuity, cohort and native-relative movement guards also pass. The exploratory choice takes the highest dense B15 among passing registered endpoints in each dimension. These replace4M-affine as the selected development maps;4M remains their fixed anchor support and starting placement.

Against the supplied2D map's15.1160%/10.3067% tight recall, the remaining differences are0.5347/1.6160 points. Relative to4M affine, this closes89.09%/74.96% of the observed tight-neighbor gap. Provider fitting membership is unknown, so this is an external descriptive comparison, not controlled generalization superiority. The selected maps still preserve much stronger broad recall on these reference panels. Final5K remain sealed.

A fixed dose extension is now qualified and running: resume the complete2D50 coordinate/gain/momentum state to100/150 steps and3D10 to20/30. The actual full2,005,000-row parents reproduce their saved maps, and four uninterrupted updates match two plus a fresh-process two exactly in both dimensions. Fixed anchors, conditional affinities and optimization settings stay unchanged. Four endpoints are compared with native300K,4M affine and their matched prior partial map in a108-contrast family with100,000 draws. The primary gain and retention thresholds are fixed before new quality.

Measured four-step timing forecasts12.85min of additional fitting. With50% margin,600s overhead,20min evaluation and5min wrap, the conservative bound is54.27min, ending2026-10-17T23:50:21.549101+00:00. Production starts2026-10-17T22:56:05.153172+00:00; the fit deadline remains00:04:27UTC, study deadline00:24:27UTC and campaign deadline8:25PM EDT /7:25PM fixed EST. The separate four-case NCE continuation continues; its fixed controls remain unchanged even though the selected map has improved. Planned storage is370.05GiB; free space is288.66GiB against150GiB. Full125M projection is still pending.


## 2026-10-17, 23:13 UTC — 2D placement reaches the supplied-map tight scores

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-dose-extension-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-extension-final-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/placement-throughput-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/selected-map-overview-v1/`.

The fixed placement extension finishes in 866.34 seconds. All four saved states, 108 paired contrasts, 12 control screens and process exits pass independent review. The selected development maps are now 2D100 and the retained 3D10. The 2D150 endpoint fails the cohort guard versus 4M affine (worst macro loss 1.0214 percentage points); 3D20/30 fail broader retention against 4M. These fixed endpoint results do not justify extending the same dose further. The curve and both qualitative map-overview figures have been visually inspected.

| Selected map | Tight recovery, original / dense | Widest recovery, original / dense |
| --- | --- | --- |
| 2D100 | 16.3027% / 10.4120% | 66.8893% / 74.8733% |
| 3D10 | 17.9133% / 12.2013% | 69.2520% / 77.4893% |
| Supplied 2D map | 15.1160% / 10.3067% | 56.6707% / 64.4653% |

The selected 2D means are descriptively above the supplied map by 1.1867 / 0.1053 percentage points. The dense difference is small. These are reused development queries, and provider fitting membership is unknown; no untouched confirmation or cross-method significance is claimed. All registered native/4M/prior-placement retention and movement checks pass 2D100. The widest losses versus 4M affine are 0.3400 / 0.2627 points. There is no supplied 3D comparator.

Three of four neural continuation fits have finished; the final 3D annealed case is at 191,000 cumulative NCE updates as of 2026-10-17T23:13:03.004551+00:00. Its fixed final family remains pending. A performance-only CPU study starts at 2026-10-17T23:11:23.951004+00:00 using the selected states: four fresh processes with thread counts 4,8,8,4, each timing five discarded updates. Admission assumes no thread speedup and forecasts completion at 2026-10-17T23:34:17.465608+00:00. It does not change selected maps or recompute quality. The 1 GiB allowance brings planned storage to 371.05 GiB; actual free disk is 286.90 GiB against the 150 GiB floor.

The campaign deadline remains October 17, 8:25 PM Eastern daylight time / 7:25 PM fixed EST. Final 5K remain sealed. The 125,130,657-row projection remains a subsequent phase, with full-corpus wall time not yet measured.


## 2026-10-17, 23:47 UTC — late experiments close; fresh-query replay corrected

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/partial-midpoint-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/nce-weight-continuation-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/placement-throughput-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v2/`.

The fixed midpoint study completes in252.17s; all54 contrasts, six control screens, state/map hashes and process exits pass independent review. Neither endpoint changes selection. 2D125 gains only0.4560/0.3973 percentage points of original/dense B15 over2D100, below the required0.5 in both. 3D15 gains0.7240/1.2320 points over3D10 but loses0.5200 points of original B250 versus4M-affine, exceeding the0.5 retention limit. No further dose subdivision is admitted. Retain2D100/3D10, with tight recovery16.3027%/10.4120% and17.9133%/12.2013% respectively.

All four fixed neural continuations also finish and are independently audited. Their37.02-minute whole-study elapsed time includes a35.04-minute GPU stage, which includes projection and serialization and is not a utilization measurement. Both constant-weight and annealed200K NCE endpoints fail the joint native/4M/parent screen in both dimensions. Constant-weight extra dose improves tight means slightly; annealing recovers broad metrics while losing tight recovery. Model parameters reach500K cumulative updates. This does not reopen unchanged training to1M; its separate400K marginal test remains negative.

The4/8/8/4 CPU benchmark completes in612.36s. All coordinate, gain, momentum and exported FP32 arrays match exactly for five extra updates from the selected states. Median eight-thread speedup is1.2676x in2D and1.4995x in3D. Linear selected-dose optimization-only extrapolation to125,130,657 rows is7.05h serial at4threads or4.84h at8threads. This excludes source downloads, NN construction/search, native inference, affine initialization, frame setup, state I/O, export, titles and validation. The full selected dose at8threads and anchor-member policy remain unqualified. These are not complete delivery ETAs. Two timings per thread count do not define a confidence interval.

The consolidated frontier contains56 endpoints from14 audited families. Every plotted vector and the cost report's source hashes/arithmetic pass an independent overview review. Actual midpoint, NCE continuation and corrected frontier PNGs have been inspected. The supplied2D atlas remains a descriptive external comparator: its fitting membership is unknown. Reused development scores are not independent confirmation.

A separate5K query replication was registered before choosing IDs or viewing scores. Queries are sampled from the qualified pool after the first15M positions and exclude stored training/research roles; the same250K/2M reference coordinates are retained. The original attempt stops before quality because CPU native inference does not bit-match the saved GPU evaluator. A preserved successor restores the original GPU FP32/16384-row procedure and passes all16,384 old reference rows exactly in both dimensions. No parity tolerance, query identities, model, anchors, score or selection rule changes. Placement replay and subsequent production remain gated. The revised forecast uses the measured index-build portion of the earlier program, excluding its unnecessary4M graph/2M query searches; it reserves15min for fitting and8min for scoring, plus2min qualification, within the original deadlines. Both attempts share the original2GiB allowance. No fresh-query quality is available at this update.

The campaign remains active until October17,8:25PM EDT /7:25PM fixed EST. Final5K stay sealed and full125M projection remains a subsequent phase. Planned campaign storage is374.05GiB; approximately286GiB are free against the150GiB floor. The fixed maps and complete frozen artifacts remain available for handoff.


## 2026-10-18, 00:00 UTC — fixed maps replicate on 5,000 fresh queries

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v4/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-figures-v1/`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/production-handoff-v2.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-cost-summary-v2.json`.

The fixed 2D100/3D10 placement recipe passes all four native/4M control screens on 5,000 newly sampled query identities. All 45 paired contrasts, nine metrics, cohort reductions, source bindings, map exports and actual process exits pass independent post-completion review. The scorer explicitly replays all 100,000 bootstrap draws. Neither parameters nor selected maps change from these scores. The separately reserved final 5K remain sealed. These queries come from the qualified unused pool tail with training/research roles excluded; their source embeddings may have been seen by earlier unsupervised clustering.

| Fixed map | Tight recovery: original / dense | Widest recovery: original / dense |
| --- | --- | --- |
| Native 2D300K | 5.7907% / 1.4187% | 66.9267% / 74.7440% |
| 4M-affine 2D | 9.9200% / 3.7467% | 67.1893% / 75.1773% |
| Selected 2D100 | 15.8227% / 10.1533% | 66.7533% / 74.8640% |
| Supplied 2D atlas | 14.9093% / 10.0013% | 56.6320% / 64.4547% |
| Native 3D300K | 9.3373% / 3.0600% | 67.7667% / 75.2293% |
| 4M-affine 3D | 15.5600% / 8.0853% | 69.1680% / 76.7880% |
| Selected 3D10 | 17.5200% / 11.7760% | 69.0733% / 76.7307% |

Against 4M-affine, selected tight gains are 5.9027/6.4067 percentage points in 2D and 1.9600/3.6907 in 3D; all family-adjusted lower bounds are positive. Broader, continuity, cohort and movement guards pass. The 2D original widest loss versus affine is 0.4360 points, within the fixed 0.5-point guard but with limited margin. The external provider differences are +0.9133/+0.1520 tight points; simultaneous intervals are [0.1893,1.6387] and [-0.5212,0.8459]. Dense tight superiority is unresolved. Provider fitting membership remains unknown, and these fixed-reference measurements do not establish full125M retrieval quality.

The preserved recovery chain contains a failed CPU-versus-GPU exact replay, a neighbor-worker interpreter error, and a whole-program admission refusal. GPU native inference now matches all16,384 original reference rows exactly; both affine and selected placements replay old witnesses exactly. No tolerance or scientific threshold was relaxed. The separate fixed source-search stage was prospectively admitted for timing/qualification and finishes in70.05s, with mean strict source-k30 recall99.8112%, p10=100%, peak GPU27.199GB and host RSS44.008GB. Once it finishes, the measured remaining-stage forecast permits separate production admission under the original deadlines. Ground truth, fresh placement and scoring finish in210.14s. All failures and admission records are preserved; all attempts share the original2GiB allowance.

The final fresh-query figure is rendered and visually inspected. The production handoff pins the replicated recipe, all six original 2M/4M/12M by2D/3D model hashes, canonical125,130,657-row membership, title-only preview policy and existing external-search client. The selected coordinate pair needs2.331GiB. A full FP16 embedding cache needs179.001GiB and does not fit above the150GiB free-space floor; bounded streaming is required. Optimization-only125M estimates remain4.84h at8threads or7.05h at4threads, excluding acquisition, NN lookup, initialization, state/export I/O and package delivery. Full selected-dose8thread execution and anchor-member treatment still require qualification.

All experimental jobs in this late queue have exited and the GPU is released. The campaign stays active for final review through October17,8:25PM EDT /7:25PM fixed EST. Full125M projection and the Latent Craft dataset package are subsequent work; they are not reported complete.


## 2026-10-18, 00:13 UTC — original campaign requirements checked before cutoff

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-preclose-audit-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-closeout-report-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-attempt-ledger-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/dose-final-400k-figures-v2/`.

The preclose audit checks334 evidence files against the original scope and recorded user steering. Both initial p30 t-SNE fits use exactly the same291,556 training-prefix anchors, disjoint from evaluation, and finish2250 iterations with all750/1250/2250 milestones scored. Both unchanged neural paths reach400K successful updates with all immutable model/checkpoint/projection hashes retained. The recorded02:59UTC amendment made1M conditional after the user's question about experimental breadth; the final100K marginal decision closes that unchanged branch. Literal1M training was not completed and is not claimed. Its remaining cost estimate is5.83h raw fitting for both dimensions or7.16h with the recorded margin.

The original live dose chart stopped at300K. A separate final figure now includes15K–400K without rewriting that history, and draws the supplied2D comparison only in2D panels. Its means are checked against saved per-query scores and the audited400K summary. Actual PNG inspection caught crowded endpoint labels; a preserved successor fixes them and shares y limits per budget. The final figure is visually reviewed.

All160 stored OpenAlex GPU-watch records are closed, with largest sampled whole-device allocation27.199GB and lowest recorded free disk306.878GB. These include earlier preparation and are sampled guard records, not proof of continuous utilization. The current free-space floor passes. Relevant literature notes are present and indexed; the library contains283 notes.

The original priority controller, primary scoring watcher, density scorer, cohort watcher and overview watcher are still live, confirmed byPID/start-tick identities. They retain their original cutoff and no fitting work remains in their queues. Earlier statements that experiment jobs had finished refer to fits/evaluations; these monitoring processes have not yet exited. The final goal remains active until the24-hour window ends and their actual exits are verified. No new quality tuning follows the successful fresh-query replication.


## 2026-10-18, 00:26 UTC — 24-hour OpenAlex campaign complete

**Machine:** GSV · **Assets:** `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-closeout-report-v2.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-completion-audit-v1.json`, `gsv:/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/campaign-monitor-closure-v1.json`.

The original window ended at 00:25:27 UTC (October 17, 8:25 p.m. EDT / 7:25 p.m. fixed EST). All five original monitoring processes have now exited, verified by their PID/start-time identities. The final 334-file audit passes, the OpenAlex GPU claim is released, and 285.35 GiB remains free against a 150 GiB floor. Failed attempts and successful successors remain separate in the attempt ledger. The full campaign wall time is 24 hours; overlapping phase durations are not added together as elapsed time.

Retain the 2M-trained 300K heads with 4M short-refined support and bounded conditional placement (2D 100 / 3D 10 updates). Fixed fresh-query tight recovery is 15.8227% / 10.1533% in 2D and 17.5200% / 11.7760% in 3D on the original/dense reference panels. All four native/affine practical screens pass. The supplied 2D atlas scores 14.9093% / 10.0013%; the dense difference is unresolved, and its fitting membership is unknown. No quality tuning follows replication. Reserved final tests remain sealed.

The unchanged neural trajectories finish at 400K successful updates. Their final 100K gives no resolved incremental tight gain, and 3D fails retention. The recorded conditional continuation decision does not justify another 600K unchanged updates; literal 1M was not completed. Same-anchor t-SNE and the subsequent 2M/4M support studies, matched 12M comparison, objective changes, deeper heads, local windows and placement alternatives are completed and reviewed. Negative findings and relevant primary papers are retained in the library.

Full 125M projection, shared titles-only pages, representative cluster labels and search-to-map integration remain next-phase work. The selected pair needs 2.33 GiB; full embeddings must stream. The measured 4.84–7.05-hour optimization-only estimate excludes acquisition, source NN search, initialization, export and package delivery. It is not an end-to-end ETA. The complete 8-thread path and anchor-member policy remain unqualified.
