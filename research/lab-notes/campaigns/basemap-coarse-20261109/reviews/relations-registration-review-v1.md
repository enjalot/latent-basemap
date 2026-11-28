# D2 independent diagnostic registration review

Reviewed November 08, 2026, 09:46 PM EST. Scope: only [relations-v1.md](../registrations/relations-v1.md) and [relations-roster-v1.json](../registrations/relations-roster-v1.json). No code, models, numerical arrays, P2 quality outcomes or computations were inspected or run.

**Disposition: the offline diagnostic design is supported, pending the narrow precision amendments below.** Execution still requires completed/reviewed/committed P2, root adoption and resource reconciliation; this review does not open those gates.

1. Make the negative-sampling limit unambiguous: 16 total rounds, comprising one initial candidate draw and at most 15 retries, with pending queries retained in original batch/row order. “Retry ... at most 16 rounds” can otherwise mean 17 total draws. Preserve the stated per-source/per-tier generator streams and first-draw tie policy.
2. Distinguish point-estimate direction from a resolved change: the latter requires the paired 95% development interval to exclude zero. Any surrogate/coarse disagreement must name the affected contrast, source, reference tier and coarse metric. A loss of one recall does not imply every recall/tail metric deteriorates.

The estimand is specific and suitable for its narrow question. Each query averages five equally weighted source-rank pair losses against a fixed sampled negative; the whole training bank averages all five positives for every original A anchor. The fixed A-only scale and squared-distance epsilon define a common dimensionless surrogate. Saved-coordinate FP64 losses are explicitly separated from optimizer FP32 traces and omit the calibrated coefficient. They therefore describe the unweighted surrogate, not the full training objective. For MSE models and the teacher, “training-bank loss” names an evaluated A population rather than asserting that this exact surrogate was optimized.

The graph's stable-ID exclusion, unique-reference requirement, rank positions, FP32 tie ordering, source-prefix search, seed assignments, positive/negative masks and differing cosine reductions are prospective. FP64 witnesses quantify arithmetic differences without redefining the graph. This graph does not replace the campaign's exact mass-15 truth. The source ranks are fixed counts across tiers, so the 2M and 4M graphs also differ in their relative source-neighborhood scale.

All sixteen student instances and both source-specific fixed teachers are included. Teacher-coordinate/frame and original training-graph hashes are bound; future student coordinates are identified by the frozen parent rosters and audit paths. Original query panels and closed protected populations remain intact. Development is the inferential population; fitted panels retain their separate identities. Training-bank means are finite-population descriptions, and development-minus-training intervals hold those observed bank means fixed. Family pairing is preserved for teacher, horizon, loss and size contrasts.

The different A versus reference populations, pair draws and reference sizes are explicitly acknowledged, preventing a train/unseen gap from uniquely identifying causal overfitting. Better surrogate loss with worse named coarse metrics can show disagreement for these contrasts, not a universal failure mechanism. Prior exposure to P1 and six P2 point results is disclosed. Neither selection pools nor placement dependencies change.

The prospective maximum is 360 GPU-stage seconds for graph construction, zero useful-fitting time, plus at most one reserved CPU-core hour for verification/reporting. Root must reconcile paid work and the routing/E1/adaptive/consumer reserves before launch. All implementation, input authentication, witnesses and defect repair remain root-owned. Later independent review should receive scalar results only.

No job, commit or push was performed by this reviewer.

## Final disposition — November 08, 2026, 09:48 PM EST

**PASS for the amended D2 offline diagnostic registration.** The card now fixes 16 total candidate rounds, initial draw plus at most 15 retries, with pending-query order preserved. It also separates point-estimate directions from paired-interval-resolved changes and requires metric/source/tier-specific mismatch claims. The roster retains the same two source/tier graph recipes, seeds, loss constants and 360-second GPU-stage maximum. These resolve the outstanding requests without changing the estimand or admitting new fitting. Execution remains conditional on completed/reviewed/committed P2, root adoption and live resource reconciliation. No selection-pool change, protected-population access, implementation certification or numerical work is authorized by this review.
