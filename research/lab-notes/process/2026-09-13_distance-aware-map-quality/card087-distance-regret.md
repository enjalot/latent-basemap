# Card087: are missing exact neighbors replaced by comparably close points?

Prospective CPU-only measurement extension, 2026-09-13. No training, new encoder truth search, GPU allocation, promotion gate or retrospective gate relaxation. Root owns implementation/scoring/audit; runner supplies a read-only source/extractor review. Existing085 training and frozen086 queue remain untouched.

## Motivation and literature

Card078's full103.8M reference study found uniform2M B250≈.0803, compared with≈.7633 on250K references. This is exact recovery of a reference-specific fifteen-neighbor set. It does not measure how far alternative displayed neighbors are from the query in encoder space. Near ties could make exact IDs brittle; equally, poor recall could reflect substantially worse alternatives. This study distinguishes those possibilities, not assuming either.

ANN-Benchmarks implements distance-threshold epsilon recall and a ratio of returned-to-ground-truth distance sums alongside its recall reporting. Read-only reference pinned to commit a9f29bbb2dba759462f038e4379cf997656ef013, ann_benchmarks/plotting/metrics.py; its epsilon threshold is (1+epsilon) times the kth true distance. Our analogous metrics explicitly use unit-normalized DINO chord distance, separate per-query summaries from a pooled ratio, and handle zero denominators explicitly. This is not a new ANN method or a benchmark reproduction. Source: https://github.com/erikbern/ann-benchmarks/blob/a9f29bbb2dba759462f038e4379cf997656ef013/ann_benchmarks/plotting/metrics.py .

## Fixed cohorts and policies

Reuse900 already-exposed Card032 queries,100/source, and exactly its nested250K and103,815,850-reference tiers (all900 queries excluded). Reuse fixed Card078 original023/ranked073/uniform075 coordinate arrays and existing audited encoder15 truth. No outcome-selected model/query subset. Three heads and both tiers are reported regardless of direction.

For each query/head/tier, persist the closest250 map candidate IDs and exact float64 map squared distances, using deterministic global-ID ordering for exact map-distance ties. Direct-map policy takes the first15 candidates. Encoder-reranked policy chooses the closest15 in encoder space WITHIN the250 candidates. This latter policy explicitly requires access to encoder vectors and reranking; its benefit is not attributed to unaided visual browsing. Report exact-ID recall for both and historical B250 min/expected/max; preserve boundary-tie diagnostics. Candidate-extraction preflight found no B250 boundary ambiguities in the stored six head/tier panels. Unexpected ambiguities still must be reported and handled, not silently discarded.

A shared query-specific random250 reference candidate set, drawn without replacement using seed87087 and the same reference exclusions, supplies random-direct15 and random-reranked15 controls. The same random IDs are used across heads. Keep true15 reference IDs and the archived16th boundary candidate for precision auditing.

## Distance metrics fixed before extraction

Compute query/candidate/retained-truth vectors through one CPU float64 normalization and Euclidean chord-distance implementation on the same storedFP16 features. Persist distances and IDs. Recomputed retained-truth similarities must agree with the archivedFP32 truth within a declared4e-6 absolute similarity tolerance; report maximum errors and any candidate closer than retained truth beyond this tolerance. The archive is an exhaustiveFP32 encoder search, not a newly certified full-corpusFP64 ranking. Do not silently upgrade that guarantee, clamp distance-ratio results to one, or substitute newly discovered candidates into truth.

For each direct/reranked/random policy, report:

- Exact-ID recall15 against the archived truth, and all250 candidate recall against the same truth.
- Ratio of sums of fifteen returned chord distances to sums of the fifteen retained-truth chord distances; pooled ratio, per-query median/quantiles and equal-source mean of defined per-query ratios. A zero denominator and zero numerator is defined as one; zero denominator with positive numerator is undefined and separately counted. Also report absolute mean chord-distance excess for every query so these cases remain visible.
- Distance-threshold coverage at epsilon0,.01,.02,.05,.10: fraction of the fifteen returned points no farther than (1+epsilon) times the recomputed retained-truth15th radius. This is not exact-ID recall or a semantic correctness score.
- True15, direct15, reranked15 and random distances by source and reference tier. Report the random baseline to expose high-dimensional distance concentration; a ratio near one alone does not prove meaningful semantic equivalence.

Source-stratified paired95% query-bootstrap intervals (2000 draws,seed87088) describe uniform-minus-ranked and uniform-minus-original for coverage at1% and5%, mean chord excess and exact-ID recall. Queries are exposed development data; no seed-replication or semantic-equivalence claim. These are descriptive comparisons with no winner/promotion threshold and no historical gate changes.

## Resource and integrity contract

CPU only, CUDA hidden,2threads,16GiB process-tree memory cap and3600s wall cap. One low-D tree/tier/head at a time; no full103.8M×1536 temporary or embedding scan. Gather only bounded candidate/query/truth rows with verified pool/complement ID mapping, release mmap pages, persist completed candidate stages for restart. Source raw-file fingerprints and manifests must agree with078/032; accessed row identities and content hashes are retained. Existing raw-stream history supports source identity without rehashing the entire embedding corpus. File mutation or missing data stops the study.

Independent checks: synthetic duplicate/zero/reranking/random/monotonic-epsilon cases, pinned upstream threshold arithmetic, wrong-ID/precision controls; all900 candidate-set recall matches stored078 bounds; direct full-map distance scans for fixed audit queries verify nearest250 extraction independently of the KDTree; separate scalar distance/arithmetic audit checks persisted results. Keep incomplete, failed and repaired attempts distinct. No inference through a neural model and no GPU service is authorized by this protocol.

Pre-extraction precision clarification: the archived independent audit reports maximum stored-score error1.27159e-6 and used4e-6 tolerance. Before collecting any new candidate distances, this protocol adopts that inherited4e-6 engineering tolerance rather than the draft1e-6. Original draft retained. Report queries whose1% radius allowance is smaller than this score tolerance; no guarantee of a new exhaustiveFP64 ranking or semantic equivalence.
