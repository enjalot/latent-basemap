# Stable cluster assignments for existing maps

**Owner direction: September 18, 2026.** Deliver quantitatively compared cluster
assignments for BL, Jina and MONET DINO/CLIP maps. A separate agent owns the
visualizations. This plan updates the execution priority of
[the hierarchical clustering plan](plan-hierarchical-basemap-clustering.md);
the older plan's proposed budgets and unfinished milestones are not evidence
of completed work.

## Architecture and stability contract

Use the frozen source embedding as the common input to two independent paths:

1. Source embedding → display UMAP → 2D/3D coordinates.
2. Source embedding → frozen cluster model / assigner → versioned cluster ID,
   assignment status and score evidence.

The clustering path must not read display coordinates or a mutable display
checkpoint. It may contain PCA, EVoC's internal embedding, or a dedicated
clustering UMAP; those are separate, frozen analysis components. If HDBSCAN is
fitted after a transform, native approximate prediction must use that frozen
transform. A separately qualified source-space assigner can instead reproduce
the fixed discovery labels; this is a distinct prediction method and must be
evaluated and named as such. EVoC's discovery embedding must not be assumed to provide an
out-of-sample transform: the pinned public estimator has no public predict or
transform method; qualify a source-embedding assigner instead.

Changing only the display map must produce **zero assignment/ID churn** for
unchanged source IDs and vectors under an unchanged clustering bundle. Test
this by reusing the exact assignment shards with old and fine-tuned maps;
measure spatial fragmentation separately. A visually split cluster is not
silently reclustered. Fine-tuning the source encoder, changing normalization or
PCA, retraining the clusterer, or changing calibration creates a new version
and requires a migration/stability comparison. Persistent labels within one
frozen model do not demonstrate stability across refits.

## Target inventory and first milestone

| Target | Known metadata | Binding still required |
| --- | --- | --- |
| British Library CLIP (owner selected) | 1,080,814 book-image thumbnails encoded with openai/clip-vit-base-patch32, 512 dimensions, L2 normalized. Inputs: `gsv:/data2/monet/bl-clip/`. One existing CLIP arrival map places these rows after 4M MONET rows. | Verify book-family IDs, valid-image mask, source-ID and map-row joins. Preserve segment plus filename stem as the source key until uniqueness is checked. Do not confuse standalone BL with the 5,080,814-row combined view. |
| Jina | Existing 2D/3D projection manifests declare 30,000,000 rows and 23 ordered source/language blocks. | Encoder/checkpoint/prompt lineage, source document/family IDs, exact embedding and map manifests. Do not infer compatibility from the name Jina alone. |
| MONET CLIP | Existing 3D manifest declares 103,816,750 rows: pool 19,344,847 followed by complement 84,471,903. | Bind pool/complement identities, vectors and validity masks independently of display checkpoint. |
| MONET DINO | Existing 2D/3D manifests declare the same population size and pool/complement layout. Their schema string still says CLIP. | Verify actual DINO vectors/checkpoint and any PCA transform; the stale schema name is insufficient evidence. Keep DINO-1536 and PCA-768 distinct. |

These are metadata observations, not full payload/identity certification.
The first deliverable is a 1M-scale comparison pack per selected representation,
with a small common schema and explicit quality status. Reuse audited CLIP
centroid results as controls wherever identities match. BL provides a useful
approximately 1M product target; it does not replace representation-specific
Jina, DINO and CLIP evaluation. Discovery size and assignment population size
are separate: a 100K–1M discovery model can assign 30M/100M points without
performing a full-size density fit.

## Focused candidate comparison

Compare three families on matched discovery/query IDs and family exclusions:

- Existing spherical centroid hierarchy with greedy parent routing as the
  scalable control. Include a wider/shallow tree only where the previous
  retention result justifies it; do not repeat completed width/depth grids.
- EVoC discovery with actual layer memberships, native strengths and a
  separately qualified source-space assigner. Finish correctness relevant to
  the chosen bounded fit; do not let a general GPU reimplementation replace
  the cluster-quality milestone.
- HDBSCAN on a frozen analysis representation, beginning with the existing
  PCA or higher-dimensional UMAP recipe that has usable coverage. Keep a
  supported `approximate_predict` baseline before distilling assignment.

Start bounded discovery pilots, then promote only contenders whose quality,
coverage and measured costs justify the next rung. Do not tune every parameter
cross-product. Compare at similar granularity and matched coverage; preserve
the all-query denominator. Methods need not share the same number of clusters,
but group-size distributions and coarse/fine levels must accompany comparisons.

## Confidence, abstention and new points

HDBSCAN labels noise as -1 and exposes membership strength through
`probabilities_`; `approximate_predict` returns labels and strengths for new
points against a fixed clustering, including unassigned points. Soft membership
vectors are also available. This prediction mode cannot discover new clusters.
Use prediction-compatible cluster-selection settings and verify the installed
version, rather than assuming all fitting parameters are respected at inference.

EVoC exposes `membership_strengths_` and `membership_strength_layers_`. Its
strengths describe membership in the fitted discovery hierarchy. They are not
the same quantity as a distilled classifier's confidence, and neither is a
calibrated probability of semantic correctness. Noise is produced by density
and cluster selection, not merely by one global confidence slider.

Every inference result supports:

- **Leaf assigned:** evidence supports a specific group.
- **Internal assigned:** evidence supports a parent but not a particular child.
- **Unassigned:** insufficient support for any accepted branch.
- **Invalid input:** malformed/missing/zero vector according to a frozen policy;
  report separately from legitimate ambiguity or novelty.

Keep the best candidate separate from the accepted label. Never turn a native
noise label into an accepted cluster just by lowering a display threshold.
Store raw scores and the calibration version. Choose operating points from
held-out risk-versus-coverage curves, report micro/macro and rare-group risk,
and test omitted-group challenges. A 0.9 score is not a promise of 90% semantic
accuracy. Previous omitted-group models accepted approximately 45% of affected
queries with no correct leaves at one such cutoff; this remains a regression
case, not a solved property.

When arrivals accumulate, monitor support, rejection and population drift.
Discover structure in a separate residual sample and publish a new hierarchy
version with split/merge lineage only after comparison. Incoming points do not
cause an in-place refit or renumber previously published clusters.

## Quantitative comparison before visual review

1. Identity and structure: exact source/map joins, valid parent relationships,
   no cycles, and population conservation including noise and internal nodes.
2. Source-space quality: neighbor retention, boundary separation, group-size
   distribution and rare-group recovery. Evaluate on held-out families where
   metadata permits; otherwise explicitly label the exclusion limitation.
3. Stability: three fixed discovery seeds for finalists, nested-sample checks,
   aligned membership overlap and noise transitions. Separate refit stability
   from the guaranteed display-only invariance above.
4. Assignment: micro/macro teacher fidelity at multiple coverage values,
   rare/coarse/fine cohorts and omitted-group rejection. Teacher agreement is
   not semantic accuracy. Retain the original plan's 95% coarse / 90% fine
   agreement as proposed operating targets, always with coverage reported.
5. Cost: cold and warm end-to-end inference, peak host/device memory, transfer
   and I/O time, model size and shard bytes. Do not extrapolate kernel-only
   timing to 100M production throughput.

Deliver all retained candidates with the same scorecard. Quantitative screening
is followed by blinded representative, diverse and boundary examples for the
visualization/review agent; no semantic winner is declared solely from a metric.

## Scale and handoff

Use approximately 1M → 5M streamed validation → 30M Jina / 103.8M MONET as the
assignment ladder, with measured projections at each step. British Library is
its own approximately 1M population. Use resumable, immutable shards and stable
IDs; do not allocate an N-by-number-of-clusters probability matrix at full scale.

Each candidate exports a [cluster pack](cluster-assignment-pack-contract.md):
representation and model manifests, canonical tree, per-point assignment/status,
documented scores, exemplars, evaluation results and optional version lineage.
The other agent swaps packs over an independently selected map version using
source IDs. No visualization implementation or agent notification is required
to start this research preparation.

The old autonomous program remains closed. This continuation preserves its
receipts and costs, and does not re-enable persistent watchers, inbox retries or
evening wake-ups. Respect the standing September weekday 2–7 PM Eastern GPU
restriction and both GPU leases. Prepare useful GPU work independently of
unrelated CPU scoring; release only a bounded stage whose correctness and
resource requirements are satisfied. No 24-hour unattended window or 100M fit
is inferred from this plan.

## Sources

- [HDBSCAN prediction](https://hdbscan.readthedocs.io/en/latest/prediction_tutorial.html)
- [HDBSCAN strengths and prediction API](https://hdbscan.readthedocs.io/en/latest/api.html)
- [HDBSCAN soft memberships](https://hdbscan.readthedocs.io/en/latest/soft_clustering.html)
- [EVoC public estimator source](https://github.com/TutteInstitute/evoc/blob/main/evoc/clustering.py)
- Existing project measurements: [research report](http://gsv.local:5194/baseline-comparison-data/research-program-20260916T2011Z-report.md)

## September 18 execution finding: incoming prediction

The frozen analysis-UMAP transform was not batch invariant on the tested 256
queries: leaf labels changed for 18.75% of BL, 3.91% of Jina, 12.11% of MONET
CLIP and 10.55% of MONET DINO queries when batch size changed from 256 to 37.
Native UMAP-to-HDBSCAN prediction is therefore excluded from the delivered
incoming-point interface. Discovery labels remain available through a frozen
source-space HNSW five-neighbor assigner, qualified separately against the
fixed teacher. Native discovery members and native noise retain their saved
memberships when exact source IDs and unchanged vectors are supplied.

The initial comparison has three discovery seeds per method/domain. Refitting
clustering does change partitions; immutable display-independent assignment is
the stability contract. The first visualization release uses 100K discovery
rows per fit, approximately 1M comparison populations, and streamed full-corpus
centroid assignments. This is not a full-corpus density fit or proof of semantic
quality. See the [visualization handoff](cluster-visualization-handoff.md) for exact completed scope.
