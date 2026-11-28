# Card087: full-density neighbor distances

2026-09-13. Root-reviewed descriptive result; no promotion gate or public default replacement.

## What was tested

Three existing DINO3D heads (original023, ranked073 and uniform075) on the same900 exposed, source-balanced queries. References contain250,000 or103,815,850 points, excluding all900 queries. Map selection uses exact low-D distance with global-ID tie ordering. Encoder distances are unit-normalized Euclidean chord distances of storedFP16 inputs remeasured inFP64. The retained exhaustiveFP32 encoder truth is reused, not relabeled exhaustiveFP64 truth.

Direct15 means the nearest15 map points. Reranked15 means the best15 encoder neighbors inside the nearest250 map candidates. The latter requires embedding access. A shared seeded random250 control supplies direct and reranked baselines.

## Main findings

For uniform075, pooled returned/true distance totals are:

| Reference | Direct map15 | Best15 within map250 | Best15 within random250 |
| --- | ---: | ---: | ---: |
| 250K | 1.202161 | 1.028845 | 1.736907 |
| 103.8M | 1.622728 | 1.236552 | 2.456471 |

Maps produce closer candidates than random sampling. But the full-reference deficit is not explained away by a modest tolerance: with a5% allowance beyond the query's true15th-neighbor distance, only1.5333% of uniform's direct15 and18.0074% of its reranked15 qualify. At250K, those values are35.0593% and91.5778%. Full-reference exact-ID B250 remains8.0296%; no gate changes. A5% distance allowance is a declared descriptive choice, not a semantic-equivalence threshold.

Compared with ranked073 at full reference, uniform has lower direct-neighbor mean chord excess by0.0081229, paired95% CI[0.00312594,0.01313716] for the reduction. Its reranked excess reduction0.0034468 has CI[-0.00007789,0.00708065], crossing zero. Direct/reranked epsilon-coverage and exact-ID advantages over ranked are not established by these intervals. Lower average distance therefore adds one specific improvement, not universal dominance or a reliable tight-neighbor recovery gain.

Compared with original023 at full reference, uniform reduces direct mean excess0.0184825 and reranked excess0.0101753 with positive intervals; reranked5%-coverage improves1.6667 percentage points, CI[0.4370,3.0224]. Direct exact-ID point estimates are lower, not higher. Comparisons involve distinct continuation histories and exposed queries, not an isolated causal or fresh-confirmation claim.

## Audit and resource limits

Primary independent audit271 checksPASS: raw distance panels, persisted metrics, paired intervals and six exhaustive low-D candidate searches. Separate supplemental audit914 checksPASS: omitted summaries, seeded random IDs, eligibility/uniqueness, precision arithmetic and three raw-row/boundary checks per arm/tier. Full production tie counts are not independently exhaustively audited. Producer reports no ties at either candidate cutoff in these panels; report scope remains explicit.

No undefined distance ratios, negative reranked excesses or queries with1% allowance below the archived4e-6 precision tolerance. Maximum remeasurement/archived similarity difference1.85637e-6 at250K and2.05182e-6 at full reference. Three actual-entry precision-fault controlsPASS, including the intended assertion and no receipt on failure. None proves a new exhaustiveFP64 encoder neighbor search.

Main CPU service attempts used875.8290wall seconds, including68.5223seconds of the stopped read-ahead attempt. The separate sparse-read pilot took0.5857seconds; supplemental audit service1.2151seconds. These are wall measurements, not CPU core-seconds, and exclude manual review and other tiny canaries. No GPU training or model inference occurred. Read-ahead repair usedMADV_RANDOM; original attempt and unchanged scientific definitions preserved.

## Implication

Report exact identity and distance quality together. At this density, even encoder reranking within a250-point map neighborhood leaves a meaningful encoder-distance gap. That motivates investigating candidate coverage and local detail, while preserving the map's role as a global overview. It does not establish human semantic mistakes, explain every visible band, or justify replacing the public demo. The matched fresh-uniform085 GPU run and directed-membership086 queue continue independently.

Canonical evidence: `gsv:/data/latent-basemap/sandbox/overseer-codex/card087-score.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card087-closeout.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card087-distance/independent-audit.json`, `gsv:/data/latent-basemap/sandbox/overseer-codex/card087-distance/supplement-audit.json`.
