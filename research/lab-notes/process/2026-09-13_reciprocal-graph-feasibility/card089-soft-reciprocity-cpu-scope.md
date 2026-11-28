# Card089 CPU feasibility: preserve support, test reciprocal-pair confidence

Root CPU-only scope, 2026-09-13. No GPU release, new graph search, fresh-query access or training. Existing085/086/088 runtimes and root scorers remain untouched. Owner window ends2026-09-13T23:50:55Z.

## Evidence and question

Primary literature: Dalmia and Sia, Clustering with UMAP: Why and How Connectivity Matters (2021), https://arxiv.org/html/2108.05525. Their connected mutual-graph/path-neighbor results concern downstream clustering on benchmark image/text data, not this neural DINO map. UMAP documentation warns that strict mutual graphs isolate points and require connectivity repair: https://umap-learn.readthedocs.io/en/latest/mutual_nn_umap.html. This proposed weighting test is neither their algorithm nor evidence of their reported benefit transferring.

Root training-only diagnostic at overseer-codex/reciprocity-readiness-20260913/result.json finds29.5526% reciprocal directed edges in the fixed2M×15 graph; strict mutual retention isolates357979/2M points and reduces the giant component from.9999245 to.7386505. Highest training-radius decile has36.3155% zero-reciprocal rows. These are source/radius graph statistics, not false-edge or band-causality labels. The support contains five real-image source strata (no synthetic training rows); arriving/synthetic evaluation cohorts remain separate. Diagnostic uses only existing neighbor IDs/source/radius arrays, no embedding/model/query scan.

Does reciprocity supply useful positive-pair confidence beyond simply favoring closer-ranked neighbors, while preserving every existing edge and approximately equal source-row sampling mass? Density gradients can make legitimate neighbors nonreciprocal; earlier sparse-region regressions and fuzzy-weighting negatives remain counterevidence.

## Proposed smallest matched design for review

Reuse the existing fixed2M original15 graph and original023 trained half-scale3D endpoint. Two NEW60K successful-update constantLR1e-4 continuations, fresh AdamW, unchanged086 weighted-CDF replacement/binary-label/uniform-negative recipe. Propose reusing086 all_one60K as the matched baseline ONLY after static source/data/recipe identity and same-device fresh8 and retained-epoch+8 exact-state compatibility pass; baseline not yet trained, so reuse remains conditional. If compatibility fails or baseline does not complete, stop for root decision on a newly costed matched baseline rather than quietly treating a mismatched control as equivalent.

- reciprocal: raw per-edge weight4 when i selects j AND j selects i; otherwise1.
- rank_count_control: for row i with m_i reciprocal neighbors, weight4 for exactly the m_i nearest ORIGINAL ranked neighbors; otherwise1. This keeps each row’s favored count and weight multiset fixed, but replaces reciprocal selection by distance rank. No learned or evaluation-driven ordering.
- Normalize each row’s weights to sum15 before stored-FP32 conversion, so expected positive SOURCE exposure is preserved within audited numerical tolerance. The two treatments must have identical actual stored row sums and sorted per-row weight multisets. No edge deletion/floor; m=0 andm=15 rows reduce to all ones in both treatments. Report FP32 row-mass error and actual CUDA CDF mass; do not claim exact uniformity beyond measured tolerance.

Ordered endpoints, parent/radii/feature rows, loss coefficients, noise law, attempted cadence, successful dose and snapshots are shared. Actual attempted/successful exposure by reciprocal/nonreciprocal and favored/unfavored must be persisted; do not equate sampling weights with labels or total attraction.

## Prospective decision to finalize before GPU

Root owns scorer and final gates. Proposed primary requires reciprocal AUC improvement>=.005 with paired95% lower>0 versus matched all_one, AND positive paired95% AUC contrast versus rank_count_control for the claimed benefit beyond rank. Both are required for the reciprocity claim; rank_count_control is not an opportunistically selected candidate. Retain the same original023/historical075/matched-control source, sparse, B250/B2000, continuity/trustworthiness/radius/global-distance guards as088. Final exact guard comparator set and score identities must be frozen before release. No new outcomes, threshold relaxation, semantics claim or public replacement.

## Bounded preparation and cost

Runner first independently reviews root diagnostic and checks archives for a duplicate. CPU work<=8GiB/2threads, no GPU, no feature/query loads; preserve diagnostic source/result hashes. Then inspect cost and compatibility of two weights-only arms reusing086. Planning ceiling3600 GPU-occupancy seconds including data/loading/device compatibility/canaries/preflights/retries/controller and two full60K arms;1600 per new arm. This is not measured admission. If it cannot fit, return evidence to root before any resource revision. GPU process tree<=32GiB plus root CPU<=16GiB, both actual leases, no swap, deadline unchanged.

Prepare isolated data/runtime readiness only if there is no duplicate/blocking diagnostic error. Do not create a root release or launch. Prioritize the assigned read-only085 score review when its results arrive. Root will review/freeze the final design and score protocol before any GPU authorization.
