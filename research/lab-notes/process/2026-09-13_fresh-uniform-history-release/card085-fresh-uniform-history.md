# Card085: fresh uniform-negative training and common finishing

Root protocol, September13 2026. CPU preparation authorized now; no GPU before immutable root release and measured admission. Card084 remains running and frozen. The owner window ends23:50:55UTC.

## Question and fixed design

Can the practical uniform-negative recipe work from the same untrained initialization, or does its useful finishing result depend on ranked pretraining? Two new stages, on the exact original0232M DINO1536 support, binary fixed15 graph, half-strength radii, untrained3D initialization and optimizer settings:

- U400:400K successful positive-LR updates at the verified original023 fresh-training LR/schedule. Uniform policy is the legacy075 nonself sampler with base repulsion1; inherited band1/cap4 retained. Historical R400=023 is the matched-stage control only after compatibility validation.
- U400→U60: reset optimizer explicitly and apply60K successful updates at1e-4 under the same legacy075 uniform finishing policy. Historical R400→U60=075 is the total-dose/schedule control only after compatibility validation.

No attraction term from084, no new draw, new graph search, parameter sweep, inverse-CDF sampler substitution or new projection corpus. This compares whole practical policies, including weighting and random-number consumption; it is not a pure sampler intervention. It is a partial history/finishing design, not a complete interaction factorial. Uniform400 vs historical460 alone is not a matched-dose inference.

## Historical control admission is conditional

Before root release, audit actual023 and075 admissions, model/train_stats, frozen source and loaded-module provenance. Verify actual LR schedule/range (do not rely on prose), reduction, radii, sampler, precision, optimizer and successful-step accounting. Reconstruct original untrained tensors exactly. A same-device short replay under original and proposed runtime must establish numerical compatibility of the unchanged historical path, including optimizer/sampler states and an epoch boundary. Metadata additions may differ only when declared and shown not to change numerical state. Use complete actual production support for measured throughput; tiny graph canaries alone do not establish a full-data execution match.

If historical controls cannot be matched, STOP readiness for root revision. Do not quietly claim matching or launch a new ranked arm. Root may separately decide whether a full new matched control pair is worth its additional cost.

## Frozen quality screen

Two prespecified endpoint contrasts:U400−R400 and U460−R400U60. EACH requires rank-overlap AUC gain>=.005 with paired97.5% interval lower>0, using2000 source-stratified paired panel bootstrap samples, seed85085. All existing point guards apply versus the matched-stage control and original023: AUC loss<=.005; equal-cohortB250/B2000<=.005 and each source<=.01; pooled sparse deciles8–10<=.005 and each<=.01; T15/C15<=.005; local-radius Spearman<=.01; disjoint-pair CPD<=.01. A passed point guard is not confidence-bounded noninferiority.

Use the frozen existing250K reference, actual10,660 validation rows (eight sources1200, diffusion-aesthetic1060), and common1800-point panel. These are exposed development data. Same-head query uncertainty is not seed uncertainty. No snapshot selection, gate relaxation or public replacement; any promising candidate requires a separately frozen fresh confirmation.

## Budget and execution

Proposed card cap10,800GPU seconds (3h) includes device canaries, measured preflight, setup, checkpointing, both training stages, controller and failed attempts. Provisional stage maxima9000s fresh and1500s finish within the card cap, subject to joint measured admission and current window balance/deadline. If full400K+60K does not fit, stop; do not truncate. Global VRAM<30GiB, process-tree RSS<32GiB, both actual external GPU flocks, one heavy GPU job. Core/data/scorer isolation and full identity-bound resumable checkpoints required; genuine mid-epoch/epoch twins and exact wrong-identity failures gate training. Root owns release, CPU scoring and next allocation; runner owns assigned CPU preparation.
