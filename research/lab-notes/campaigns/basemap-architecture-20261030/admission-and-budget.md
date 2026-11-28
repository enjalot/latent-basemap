# Admission and resource ledger for the future program

**Prospective contract, October 30, 2026. Nothing is admitted or reserved by this file.** This implements the independent [COST-1–COST-6 audit](reviews/portfolio-cost-audit.md) and the [information/reuse contract](implementation-map.md#reuse-admission-is-an-exact-metadata-join). It supplements the selected scientific cards; it does not rewrite their frozen history or permit dropping an indispensable comparator.

## Finite portfolio ceilings

| Resource | Planning ceiling and interpretation |
| --- | --- |
| GPU work | 48 aggregate occupied GPU-stage hours, including pilots, failed attempts, preparation/projection/diagnostics while reserved, and all model fits. The provisional buckets are 19 breadth +18 selected depth +6 shared +5 reserve. |
| CPU work | 240 CPU-core hours across the numerical program. Bind allocated worker cores and occupied intervals, and record actual user/system CPU time separately. Do not count the same worker interval twice when tasks share a process. |
| Concurrent CPU work | At most four numerical worker cores across this campaign, including active trainer/sampler workers; one numerical library thread per worker. The then-current machine/coordination limits may be stricter. Initial cost probes have the smaller limit below. |
| Host memory | At most 32 GiB aggregate process working memory for this campaign, with stricter card limits retained. Include mapped pages, loader/pinned buffers, optimizer/checkpoint copies, index construction and scorer buffers; do not count only new tensors. |
| Device memory | At most 27 GiB for this campaign and within the then-current aggregate coordination ceiling. A card's smaller explicit device cap remains binding. At most one heavy GPU task; no parallel-device multiplication of the 48-hour allowance. |
| Retained artifacts | At most 4 GiB of new numerical retained artifacts in aggregate. Scientific records and required checkpoints determine a measured retention plan; the sum of optional card maxima is not automatically committed. |
| Physical disk peak | At most 6 GiB of simultaneous newly owned retained files plus scratch, including atomic-write copies and temporary exports. This is a ceiling, not a claim that six GiB is currently available. |
| Destinations | Bind a numerical campaign directory on `/data` or `/data2`, with both volumes retaining a **60 GiB free-space floor** or any stricter applicable policy. The public KB holds small reports/manifests, not numerical caches. Refresh availability and other commitments before every admission. |
| Per-card wall stop | At most 96 hours from its first admitted numerical task to completion, with a smaller numeric limit registered where the forecast supports it. Queue delays and resource loss remain recorded; this limit does not grant more GPU or CPU work. |

These ceilings are planning choices to make the program finite. They are not measured throughput, reserved resources or changes to another campaign. If the selected roster cannot fit, reduce optional work, select fewer complete cards or preserve a deferred question. An unadmitted resource request is not a scientific rejection. The future program must first wait for the active universality campaign to close and reconcile its final artifacts.

The published active-batch account at 06:04 UTC reported only 1.97 GiB above the `/data` floor and 3.61 GiB above the `/data2` floor. Neither supports a six-GiB single-volume peak from that snapshot. No current-campaign deletion or future cleanup is assumed. A later available-space check is required even for a smaller forecast.

## A card is a complete comparison

Before any pilot, select one immutable card version and write its task roster. For every fit include source/roles, initialization, all mandatory arms, successful-update endpoints and LR horizon, event/gradient rules, producer dependencies and required exports. Keep the exact primary contrast and the smallest exposure that the card is allowed to interpret. Optional density or extra states are removed before the decisive control.

Materialize a separate scorer roster with `profile_id`, coordinate/source identities, query/reference counts and ordered-role hashes, eligibility/view/transform/dimension, checkpoint, required metrics, source-truth dependency, projection producer, scorer algorithm, CPU/GPU owner and cache lifetime. Several candidate budgets may share one exact rank calculation; different transformed maps need their own qualified coordinates/indexes. Source-distance excess, inverse-budget tails, complete ties, hidden-code profiles and interval summaries are included explicitly.

For each phase, list simultaneously live source/feature buffers, graph/sampler state, activations, optimizer and transaction snapshots, reference caches, indexes, score tiles, checkpoint write copies and retained outputs. Report full host/device/volume peaks. Preserve required common checkpoints and exact-resume state. Cleanup may remove only this program's explicitly owned reconstructible scratch after its dependent receipt is validated.

## Exposure addenda for cost reductions

The following are prospective portfolio restrictions on optional cost reductions, not changes to completed work:

- **M3 R2:** choose the largest fully affordable common endpoint from `{100000, 80000, 59626}` before viewing any candidate quality. The final value is `max(2*29813, 2*max(ceil(E_OA/1638),ceil(E_MONET/1638)))` for the registered edge counts, hence 59,626. It permits two rank-refresh intervals and more than two directed-positive-edge permutations. Require the committed event stream to expose at least 95% of positive-incident support rows and 95% of directed positive graph weight in every arm; retain zero-degree and omitted-cohort counts. Keep the fixed 650,874-update LR horizon and all three arms in both sources. A shorter prefix is not a scientific screen under this card. The floor is an exposure prerequisite, **not** proof of convergence, power or sufficient optimization.
- **P4 R2:** retain 80,000 successful updates as the minimum for this version. A smaller endpoint would require a separate prospective card with a support/observer exposure rationale; it is not an arbitrary pilot-selected integer.
- **Other cards:** use only their explicit documented common endpoints or complete narrower endpoints. P1's routing-only fallback cannot establish decoder or dimensional utility. P2's 81,920 prefix keeps both roots. P3's omitted diagnostic can withdraw its corresponding attribution claim, but cannot remove its four primary fits/scores. A changed source roster requires a new card before outcomes.

An active learning curve, failed exposure rule, saturation or numerical problem leaves the result scoped as underexposed, optimization-limited or invalid where appropriate. Passing the floor does not turn a short negative into a family rejection. Third-round cards must bind their own numeric minimum before admission; these two addenda do not supply it by analogy.

## Bounded cost-only qualification

The first probe for an exact card has caps of **0.10 GPU-stage hours, 1 CPU-core hour, 30 minutes elapsed, 8 GiB total process-host peak, 1 GiB new scratch on a named volume, and 64 MiB retained receipts**. Use at most two CPU workers, one numerical thread each. Bind its numeric full-device cap; apply every stricter card constraint, including M3's 4 GiB new-host and 8 GiB full-device limits. No development quality is used for admission choices.

These are first-probe limits, not a claim that the complete qualification fits them. A scratch-updated pilot model is discarded; production starts from the registered initial state unless a producer task was explicitly declared as production and charged accordingly. End the probe at the first exhausted cap and retain what was measured.

If required measurements remain, one named subsequent cost-only tranche or a prospectively substituted staged probe can be selected within the card's existing qualification allowance or a recorded reserve transfer. Register its finite GPU/CPU/wall/memory/disk caps, missing paths and scale, retained assets and owner **before** it starts. A staged probe may exercise paths sequentially, but must reproduce each simultaneous production working set. No automatic restart follows. Exhaustion means incomplete qualification, not infeasibility of the architecture.

Measure complete forward/backward/optimizer/event paths, not only the novel block. Include unique-endpoint extremes, transactional replay, caches and warm producers, rank-refresh projections/sorts, canonical arithmetic, cold load/compile, checkpoint and export behavior. Use at least two steady timing windows when affordable; missing cold or steady paths remain forecast uncertainties.

Measure scorer/index liveness at the intended reference count using permitted training/calibration rows or registered synthetic stress coordinates. Include tied/clustered cases, largest-budget source gathers and high-dimensional scoring where required. Small reference timing alone cannot qualify a large index's memory or every exact-rank algorithm. Random-initialized geometry does not guarantee trained-geometry timing; protect the remaining scoring allocation against observed drift.

Sum measured per-arm variable work, fixed preparation, periodic tasks, profile/observer work and failure allowance. Apply at least the card's multiplier and a **1.25 variable-work headroom factor** where no larger factor is specified. Avoid multiplying a measured complete step's components a second time. Do not average a slow arm into a fast arm's rate. A fit may begin only when already charged work plus the complete remaining contrast and scoring forecast fits its revised cap and all resource commitments.

## Ledger and prospective transfers

Every task has an immutable ID, exact card/recipe hash, producer/consumer IDs, resource owner and original/revised cap. Every occupied interval has one owner. Record attempted work, actual charges, remaining commitments, outcomes and the artifact hashes it produced. A producer is charged once and attributed to every consumer; historical cost is inherited context, while newly performed validation/load/conversion still costs work.

For GPU accounting, maintain `charged + nonoverlapping remaining commitments <= 48`. The same rule applies to the CPU total. Bucket transfers preserve the sum of bucket ceilings and are registered before spending. The 5-hour reserve is not a second owner for a card's internal failure allowance.

If a full card exceeds its slot, remove optional scope first. A named reserve transfer can preserve a distinct complete comparison; record amount, donor, replacement scope, revised cap and remaining commitments. Otherwise use its documented common lower endpoint or select a different complete card prospectively. Debit every failed pilot and preparation task before fallback. Changing a recipe after seeing quality is an exploratory selection decision, not cost-only admission.

Diagnostic continuation has a separate cumulative counter: `D <= .15*A`, where A is the branch allocation admitted before that work, and D also fits the remaining allowance. Unselected conditional requests do not enlarge A. Keep at most one diagnostic continuation for the same question. A new primary comparison requires a new question, contrast, selection record and commitment; relabelling a failed continuation cannot evade the cap.

For each volume v, let F_v be freshly measured free bytes, C_v outstanding incremental commitments not yet reflected in F_v, G_v the prospective additional peak physical growth, and L_v the applicable floor. Require `F_v − C_v − G_v >= L_v`. Already written files have already reduced F_v; do not subtract them a second time. Separately check total owned live bytes and aggregate retained commitments against the 6/4 GiB caps. Do not book a deletion saving until that owned scratch was safely removed and availability remeasured.

The ledger is complete only when producer compatibility, task ownership, scoring work and artifact lifetimes are instantiated for the selected roster. Empty fields leave the card proposed. This research session supplies the contracts and audited alternatives; it creates no numerical execution state.
