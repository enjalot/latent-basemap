# P3 round three revision: cost statistic, row identity and projection coupling

2026-10-30. This is the binding amendment to the frozen [proposal](round3-proposal.md) and [math](round3-math.md), responding to [R3-1–R3-3](../../reviews/p3-unrolled-placement/round3-review.md). All three findings are accepted. The original files and their receipts remain unchanged. No fit, teacher, checkpoint, metric, source role, architecture, loss, or budget is added.

The comparison remains conditional on a useful, numerically qualified R2 final 163,840-update L teacher T in each admitted source space. P and D inherit its identical frozen 371D feature function and fit the identical 64-unit static residual head on the same events. D alone adds the frozen 35D teacher-output loss. The maximum remains four consumers and 1.25 incremental GPU-stage hours across two qualifying spaces; one qualifying space requires exactly P and D within .75 hours. Including the complete R2 producer screen gives eight fits and 3.50 hours. R3 replaces the fine-only conditional question if selected, rather than accompanying it. All failed attempts retain their debit inside the 48-hour portfolio.

## R3-1: distinguish mean work from the measured tail endpoint

The original statement that an 80% shared **mean** cost prevents a 20% singleton p95 improvement is withdrawn. It does not follow from Amdahl accounting. Consider 100 synthetic requests: shared cost 1 each; teacher field .01 for 94 requests and 3.01 for six; student head .005 each. Shared mean cost is about 84.03% of teacher mean, while the left-quantile teacher p95 is 4.01 and student p95 is 1.005. The p95 ratio is about .2506. This is a counterexample to the reasoning, not device timing evidence.

For **fixed additive work or per-request additive means**, write `C_T=C_shared+C_field` and `C_S=C_shared+C_static`. Then the familiar mean/fixed-work speedup bound `1/(1-p)`, with `p=C_field/C_T`, applies, as does the mean-work break-even count `C_extra/(mean_time_T-mean_time_S)` when its denominator is positive. Separately measured component means are usable only to the extent their decomposition represents the actual execution path. Fusion, allocation, scheduling and transfers can invalidate an isolated-kernel sum.

For a quantile, a different argument is available only if a common per-request variable X is a **genuine pointwise lower bound** on the student's complete path: `C_S(r)≥X(r)` for each coupled request r. Monotonicity then gives `Q_.95(C_S)≥Q_.95(X)`. That could bound the p95 ratio when combined with a qualified teacher quantile and uncertainty. An isolated trunk benchmark does not automatically supply such an X, and sums of component p95 values are not p95 totals. This optional mathematical check is not a new required observer or admission gate.

The actual R3 cost admission and final serving rule remain the registered **end-to-end host-input-to-host-output singleton p95 comparison**, with the optimized fused/tiled teacher and the full frozen-feature/static path. The final ratio's paired cycle-bootstrap 95% upper bound must be below .80; the original batch-throughput guard is also retained. The fixed nonzero pilot head and permitted training/calibration inputs remain. The complete cost pilot must make that end-to-end target plausible without consulting consumer quality; a component mean or the .665% nominal arithmetic reduction cannot by itself rule it out. A wide timing interval remains incomplete qualification, not an impossibility result.

Report mean work, singleton p95 and batch throughput separately. The small arithmetic reduction and increased resident parameter count remain substantial economic objections. They are not measured tail-latency conclusions.

## R3-2: bind the entire cache's IDs and spread the bounded direct check

The first-128-only direct validation is replaced by **exactly 128 distinct training-row checks spread across the frozen production tile plan**. This uses the existing direct/cache qualification allowance and does not add a full teacher pass, a new role, or more unique direct-check rows. Freeze the tile boundaries and validation IDs before computing any consumer outcome.

For N=1,000,000 training rows, construct the validation indices as follows:

1. Include indices 0 and N−1. Let the ordered interior production tile boundaries be `b_0,…,b_(K−1)`; a boundary b starts a new tile.
2. If K≤31, select all boundaries. Otherwise select boundary indices `floor(j*(K−1)/30)` for j=0,…,30. Include both b−1 and b for each selected boundary. Thus early, late and representative interior joins are tested, using at most 64 indices so far.
3. Until there are 128 indices, sort the selected indices and choose the largest gap between successive indices; break equal gaps by the smaller left endpoint. Insert the floor midpoint of that gap. Export the final sorted indices, corresponding stable IDs, tile-plan hash and selection-algorithm version.

This deterministic rule does not assume that the first tile is representative. It is a bounded spread check, not exhaustive proof that every numerical row is correct.

Before either fit, verify **all** cache metadata: exact N, exact ordered equality to the frozen training-role ID list, uniqueness, producer/source/canonical-preprocessing hashes, dimensions, dtypes, row counts, and complete expected tile coverage without overlaps or holes. Write a receipt per completed tile binding its row range, ordered source-ID hash, producer identity and output hash. Hashing output bytes alone does not prove that those values belong to the stated source IDs.

For each of the 128 selected stable IDs, resolve the canonical source row through the frozen source-role mapping independently of the cache writer's index arithmetic; run the qualified direct T feature/target path once. Compare the canonical feature and target **bytes** against the cache row that the production endpoint gather actually returns for that ID. Exercise a predetermined reordered list and repeated IDs through that same gather, comparing with the 128 direct results already obtained; this adds gather checks, not additional teacher calls. P's feature columns and D's feature/target columns must select the same intended source row. Include the source-row identity in the receipt.

Wrong row bindings, duplicate/missing IDs, mismatched direct bytes or a failing production gather are **implementation validity failures**. Stop before fitting, preserve the failed receipt and offending sampled rows, and repair only within the remaining qualified budget. Retain the full failed cache only if it fits the existing retention/liveness plan; otherwise discard that owned reconstructible scratch after validating its failure receipt, before building a replacement. Such failures cannot be recorded as a valid compiler negative. Passing the bounded sample does not prove that no untested numerical corruption exists; complete role/tile checks, canonical producer qualification and receipts remain necessary.

The accompanying tiny [fixture](round3-revision-fixture.py) rejects a later-tile cyclic row shift that passes an early-only sample, rejects a duplicate ID, and rejects a misjoined endpoint gather. The fixture uses synthetic scalar records. It does not qualify any real cache or source loader.

## R3-3: retain the joint projection's hidden-to-display path

The student removes **recurrent hidden-state evolution**. It retains a shared hidden layer and a joint 35D ball projection. The earlier unqualified statement that its auxiliary ζ cannot subsequently affect y is corrected.

Let the preprojection output be `u=(h,v)`, with hidden h∈R^32 and display v∈R^3. Inside the radius-8 ball, y=v and the projection's hidden-to-display cross derivative is zero. Outside it,

`y=8v/||u||`,

`∂y/∂h = -8 v h^T / ||u||³`.

Thus hidden outputs affect the displayed scale through one noniterative normalization. For one nonzero hidden value h=12 and one display value v=5, y=40/13; replacing h by zero gives y=5. The cross derivative at (12,5) is −480/2197. At the radius boundary use the original qualified endpoint convention rather than pretending the classical derivative is unique there.

Add this cross-block direction to the already required static-head/projection finite-difference or JVP qualification, covering an interior point, an exterior point and the registered boundary convention. Test the actual constrained/full head path, not a display-only substitute. Keep all 35 preprojection components, their norm reduction and the associated serving arithmetic. No hidden-state clamp fit, separate head, or new ablation is introduced.

The claim that can survive a successful comparison is narrower and useful: this release can retain the specified source-rank behavior without the teacher's six recurrent field steps. It may still depend on teacher-learned features, shared student activations and joint projection coupling. Neither result establishes that the field was necessary during training.

## Explicit ledger and qualification clarifications

The existing timing roster is substantial work. Per model/space it includes 200+1,280 singleton rows and `(20+100)*4,096` batch rows: **493,000 total rows**, including warmups and repeated calibration IDs. Across T/P/D and two spaces this is **2,958,000 projected rows**, of which **986,000 are teacher rows**. These are additional to the two million training teacher rows and two million clean-reference teacher rows across both spaces. Direct/cache checks, cost-only pilot work and final student training-error passes are separate tasks. Reusing a teacher score does not remove the teacher-reference outputs required for pointwise error measurement.

The maximum feature-gather traffic is 4,381,843,128,320 logical bytes per consumer, or **17,527,372,513,280 bytes across four fits**, before target and activation overhead. The .60-hour fit planning allowance corresponds to 3.296 ms per successful update before other overhead, or 2.637 ms if that allowance itself contains the 1.25 variable-work headroom. These are implications of a forecast, not measured throughput or new independent thresholds. Complete admission must fit all work within the unchanged cap; otherwise the card remains unadmitted or receives a prospective explicitly funded revision before outcomes.

The ten primary and six hidden profiles, own-map query/reference pairing, all-reference error maxima, source-rank gaps in **ordinary distance units**, exact-tie rules, exposure checks and six registered final B15 contrasts remain unchanged. The finite-precision certificate remains conditional on outward enclosures that include the error maxima, their addition, boundary norms and final comparison; absent qualified arithmetic, report only a numerical indicator. It never replaces actual source-neighbor scoring or acts as an additional promotion veto.

All numerical execution must also satisfy the [common admission contract](../../admission-and-budget.md), including first-probe caps, complete simultaneous working-set accounting, retained/scratch ceilings, volume floors and the cumulative diagnostic restriction. This revision supplies no numerical execution state. Its three synthetic fixtures are the only newly executed calculations.

## Later evidence context, without changing frozen R3 history

The [06:45 update](../../evidence/context-update-0645.md) separates larger fitted native support from denser insertion anchors, and within-window insertion changes from additional local geometry. These are distinct interventions in the active universality campaign. They reinforce the need to match source input and producer information before crediting this learned operator; they supply no empirical support for the operator or compiler. The original R3 cutoff is preserved.

R2 remains the preferred first P3 screen. This R3 comparison remains deferred pending its original useful-teacher and measured serving prerequisites. If a future admitted student retains useful source ranks but fails cost, retain the static/training-stage result and reject only the serving economics for that release/workload. If the cost-only prerequisite fails before fitting, there is no student-quality result to infer. R4's raw-input student, currently a separate research question, is not added to this roster or used to reinterpret an R3 failure.
