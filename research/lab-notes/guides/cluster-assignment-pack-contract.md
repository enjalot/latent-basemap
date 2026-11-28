# Cluster assignment pack — v1

**September 18, 2026:** handoff contract for research-produced cluster variants.
The visualization agent owns rendering. The September 18 release contains 33
audited packs and a frozen incoming-point interface. See the
[visualization handoff](cluster-visualization-handoff.md) for exact scope,
score semantics and validation; semantic review remains pending.

## Files

| Artifact | Required content |
| --- | --- |
| `manifest.json` | Pack/version, corpus and representation identities, exact input/ID digests, model/analysis-transform/assigner/calibration hashes, fit/inference recipes, scope and quantitative review status. |
| `nodes.parquet` | Canonical node ID, parent ID, depth, leaf flag, native source-node mapping, population, residual population, optional provisional description. |
| `assignments/part-*.parquet` | One row per source point, including unassigned and invalid inputs, with fields below. |
| `shards.json` | Ordered shard paths, row counts, source-ID coverage/digests, completion state and checksums. Only completed immutable shards are publishable. |
| `exemplars.parquet` | Typical/diverse/boundary member source IDs per node, selection method and split; content fetching stays separate. |
| `evaluation.json` | Matched comparison population, exclusions, coverage, quality, fidelity, stability, rare-group, rejection and cost results, with audit links. |
| `lineage.parquet` (optional) | Previous/new node IDs, overlap and split/merge/unmatched relations. Never silently reuse an ID for a different cluster. |

Pack identity includes the **corpus, representation, cluster model, assignment
model and calibration versions**. Display map identity does not determine pack
identity. Optional `compatible_maps` entries certify a row/source-ID join, not
that the map was used to train clustering. Multiple maps can use one pack, and
one map can use multiple independent packs. DINO and CLIP packs may cover the
same source IDs but their scores and cluster IDs are not interchangeable.

## Point fields

| Field | Meaning |
| --- | --- |
| `source_id` | Stable source ID; fixed-width integer or string in Parquet. Send wide integer IDs to JavaScript as decimal strings. No float32/float64 ID transport. |
| `accepted_node_id` | Canonical accepted leaf/internal node, or null for unassigned/invalid. |
| `status` | `leaf`, `internal`, `unassigned`, or `invalid_input`. |
| `reason` | Frozen reason code, such as native noise, low support, ambiguous siblings, or invalid vector. Do not label all rejected points as proven novelty. |
| `candidate_node_id` | Optional best candidate even when rejected; never treated as an accepted label. |
| `membership_strength` | Optional native discovery/prediction membership score. Null if not applicable. |
| `assignment_score` | Optional assigner score with exact semantics in the manifest: local-child probability, path score, margin, etc. |
| `support_score` | Optional distance/support evidence, with direction and units declared. |
| `calibrated_confidence` | Optional validated confidence estimate, otherwise null. Manifest names the calibration target (usually teacher agreement), population and scope. Never relabel raw strength as semantic confidence. |
| `accepted_depth` | Depth of accepted node; null when unassigned/invalid. |

Additional top-two candidate scores may be retained if justified by storage and
recalibration needs. Store no dense full-population membership matrix by
default. A global root is structural; accepting only that root counts as
unassigned, not meaningful cluster coverage.

Scores are typed by method and version. UI thresholds may preview choices,
but a new accepted-label operating point gets a new calibration/assignment
version and recalculated coverage and quality. The visualization must preserve
the pack's native noise/acceptance status unless explicitly showing a separately
identified preview. Rendering noise as a group is a presentation decision; it
does not create a semantic cluster.

## Required validation

- The manifest is sealed only after every declared shard completes and hashes
  match. Keep partially written outputs separate.
- Source IDs join exactly to the declared corpus. Partition coverage is complete
  and disjoint; explicit ID sidecars support sparse/noncontiguous source IDs.
- Every accepted/candidate ID resolves to the same pack's node table. Parents
  form an acyclic hierarchy. Node populations distinguish inclusive descendant
  counts from points accepted directly at an internal node.
- `leaf` and `internal` statuses match the node type. Unassigned/invalid rows
  have no accepted node. Applicable scores are finite and within their declared
  domains; missing scores remain null, not fabricated zeros.
- For each node, inclusive population equals direct residual population plus
  the disjoint children's inclusive populations. At the corpus level, accepted
  leaf + accepted internal + unassigned + invalid counts sum to all rows.
- Reloaded inference on frozen canaries preserves assignment, hierarchy path,
  score semantics, normalization and source joins within the declared numerical
  contract. Batch-size/shard boundaries cannot silently change labels.
- Joining the same pack to old and fine-tuned display maps preserves every
  source-ID/assignment/status pair. No clustering recomputation is triggered.

Delivery states are `prepared`, `quantitatively_reviewed`,
`visual_review_pending`, and `confirmed`, with explicit evidence. These are
workflow states, not interchangeable semantic-quality guarantees.
