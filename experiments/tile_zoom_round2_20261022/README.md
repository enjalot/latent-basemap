# Tile insertion and hierarchy continuation

Execution of the approved second round, October 22–23, 2026. The immutable
registration, data bindings, source snapshots, job receipts and outputs live at
`/data2/latent-basemap-research/tile-zoom-round2-20261022`. Historical inputs live
under the separate first-round root and remain unchanged.

The knowledge-base plan is
`/home/enjalot/code/latent-labs/guides/plan-tile-insertion-round2-20261022.md`;
the matching dated process notebook records changes and failures. The original
October 23 17:41:40 UTC deadline and cumulative 8 GPU-job-hour / 120 CPU-core-hour
/ 15-GiB output caps carry forward. New fits stop three hours before the deadline.

## Scientific objects

- **Parent:** accepted source-vector projector and cached coordinates for the
  actual training support. Parent coordinates define every owner path.
- **Source anchors:** exact nearest 15 training vectors by FP32 cosine, with
  TF32 disabled and stable-ID ties. This is separate from evaluation truth.
- **Coordinate fit:** one independent bounded residual per training row in
  one final layout; Adam and the original UMAP kernel. Only training graph
  edges enter fitting.
- **Insertion:** unseen records optimize independent residuals against fixed
  training coordinates. Same-owner positive anchors, deterministic ID-based
  negatives, fixed owner bounds and an identity fallback for empty positives.
- **Evaluation:** all 4,096 exposed dev queries against exact population-specific
  source truth. Global eligibility and loaded-leaf eligibility are separate.

The 262K screen rejected 0/16/64 insertion steps under the common quality
margins; all primary and selected scale layouts use 256. Later, separately
registered small screens tested anchor-centred parameterization and lower
learning rates at 64 steps; none qualified a common shorter schedule.
Explicit binary-tree sums remove the
row-alignment dependence found by the stronger qualification. The old first-round
layouts remain retained as their own numerical version.

`GraphInsertion` records the same qualified operations in a CUDA graph. Adam's
CPU bias-correction constants are recorded for all 256 steps; the replay resets
parameters and moments and copies new inputs. It does not switch to capturable
Adam's numerically different path. Every shard checks its first full batch
against canonical insertion, plus permutation/single-record and containment
witnesses. Graph and canonical source hashes are pinned by qualification.

## Entrypoints

| Module | Purpose |
| --- | --- |
| `scheduler`, `queue`, `jobs` | Bounded lease-aware jobs and immutable dependency records |
| `qualify`, `insertion_diagnose`, `graph_qualify` | Numerical qualifications; failed revisions retained |
| `screen`, `dose_report` | Matched 262K insertion dose selection |
| `anchors` | Actual-2M exact source-anchor cache and cost canaries |
| `geometry`, `fit`, `fit_qualify` | Uniform/adaptive ownership and graph coordinate optimization |
| `place` | Independent insertion shards and CPU assembly |
| `score`, `compare`, `readout`, `diagnostics` | Global ranks, paired intervals, factorial effects and decisions |
| `viewport` | Own/touching-leaf eligibility plus independent scalar replay |
| `tile_export`, `review_artifacts` | Compact payloads and independent all-row reconstruction |
| `conditional`, `followup_readout` | Registered seed, hierarchy-at-scale and 3D follow-ups |
| `replication_extension` | Separately registered DINO 2M optimization-seed repeat, after original reserves |
| `graph_dose`, `warm_qualify`, `warm_screen`, `warm_readout` | Bounded anchor-centred insertion screen |
| `step_size_insertion`, `step_size_graph`, `step_size_qualify`, `step_size_screen`, `step_size_readout` | Explicit smaller-rate variants and matched replay timing |
| `boundary_bridge` | Normalized factorial versus the ordinary unnormalized recipe |
| `audit`, `figures`, `delivery` | Independent arithmetic/provenance/cost review and retained report |
| `finalize` | Metadata-only closure after every receipt, audit, decision and delivery |

Use the retained job specification and source snapshot for exact replay; these
commands intentionally refuse to overwrite completed artifacts. Numerical work
must be scheduled under the campaign resource contract. No protected/test role
is exposed by this package's source reader.

## Hierarchy and boundary definitions

Uniform layouts use levels 3, 4 and 5. The adaptive layout starts at level 3,
refines the most occupied training leaf with lexicographic ties, stops before
exceeding the occupied uniform-level-5 leaf budget, and has maximum depth 6.
Artifact key `z6` identifies this adaptive layout; individual leaves retain
actual depths 3–6. Unseen points follow the frozen split nodes, including empty
children. Neighbor loading includes every leaf whose closed bounding box touches
the query owner, including corners and unequal-depth neighbors. It is a display
policy, not a guarantee of source-neighbor coverage.

The 2×2 boundary study changes local/full-graph positive support and
local/25%-global negative pairs independently. Batch totals are 1,638 positive
and 14,746 negative weights. All four fits use the same tile-only insertion.
Optimization-seed repeats keep the parent seed and insertion draws fixed.
The extra DINO level-3 seed repeat tests the combined method against the accepted
parent as its primary contrast, and reports the isolated learning contrast
separately. It does not replace the selected level-4 hierarchy follow-up.

## Delivery and closure

The output root's `delivery/README.md` presents the research decision, figures
and seven CSV tables. `delivery/final-manifest.json` is the terminal authority
for failed-inclusive cumulative resource accounting and completed job receipts.
Its `original_window_fully_elapsed` field distinguishes completion of the
registered work from expiration of the original time window.

All scientific and artifact-review receipts precede the final numerical audit.
The research decision then gates report delivery, followed by source-provenance
and cost audits. The idle queue must be stopped before metadata finalization.
Closure rejects pending jobs, changed audited scores, undisposed failures,
unreviewed outputs and cumulative budget overruns. Cancelled-before-start
scheduling revisions remain recorded separately from failed numerical jobs.

## Tile payload

Each role has a uint32 row-order array, FP32 offsets and one byte of face bits
per record. Tile metadata supplies lower/upper bounds and actual leaf depth.
The row-order array indexes the bound original role's stable IDs and coordinates;
IDs are not duplicated in the payload.

For dimension `d`, the lowest `d` mask bits choose lower/upper face. The next
`d` bits preserve negative zero. Decode each coordinate as
`FP32(FP64(lower + face * width) + FP64(offset))`, then apply negative-zero bits.
Every exported row is independently reread, reconstructed at the uint32 bit
level, checked against its frozen parent bounds and included exactly once in
the stable-ID set. Large exports combine 2M training and 8M projection records.
Pan/viewport state never changes a cached coordinate.
