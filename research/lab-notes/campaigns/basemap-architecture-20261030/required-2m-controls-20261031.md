# Complete the 2M controls before the architecture program

**October 31, 2026 — execution handoff amendment; no numerical work started here.** The owner selected: **“Complete controls first, then run the full 48 GPU-hour architecture program.”** This supersedes the earlier instruction to leave the 2M proposal outside the next execution sequence. It preserves the architecture allocation and the original reviewed research history.

The sequence is **A: mandatory 2M controls → verified completion and interpretation → B: Structured Basemap Architectures**. The [manager prompt](manager-prompt-20261031.md) and [machine-readable sequence](execution-sequence-20261031.json) implement this decision. The previous [architecture amendment](program-amendment-20261031.md) still governs phase B. Neither the controls' time nor a controls overrun may be silently charged to its 48 hours.

## A. The four required cells

| Source | Training support | Hidden width | Output | Successful updates |
| --- | ---: | ---: | ---: | ---: |
| OpenAlex DenseOn | Existing A 2M family manifest | 1024 | 2D | 650,874 |
| OpenAlex DenseOn | Existing A 2M family manifest | 2048 | 2D | 650,874 |
| MONET DINO PCA-768 | Existing A 2M family manifest | 1024 | 2D | 650,874 |
| MONET DINO PCA-768 | Existing A 2M family manifest | 2048 | 2D | 650,874 |

Use the [capacity proposal's complete 2M recipe](../basemap-universality-capacity/batch2/next-batch-proposal-2026-10-31.md#1-fill-a-missing-global-support-row), the original [work/exposure definition](../../../guides/plan-basemap-universality-capacity-20261027.md#8-experiment-u2--cross-training-size-with-parameter-count-and-training-work), and the exact compatible 1M/4M execution specifications. Resolve runtime details from those specifications rather than reconstructing a recipe from this table. Freeze seed 42, canonical preprocessing, family/duplicate exclusions, loss, sampler, initialization rule, optimizer and full-horizon learning-rate schedule before outcomes.

Bind `train_A_2000000` by actual ordered IDs/counts and hashes. Construct and qualify the **two actual 2M source graphs and their fuzzy targets**. A sliced 4M graph is not the same target. This is a narrow exception to the architecture program's prohibition on new large source graphs: it permits only the two necessary graphs from existing embeddings for phase A. It adds no dataset or protected evaluation role, and does not authorize other graph investigations.

Keep the 323,102 prefix and 650,874 endpoint under the unchanged full schedule, plus the applicable dose checkpoint `round(323102 × actual_n / 2000000)` when inside the horizon. At exactly 2M that dose checkpoint is the short prefix, so do not create a duplicate fit. Preserve the original training/validation curve observations and exposure accounting. Actual successful updates, pair events, distinct rows and graph mass matter; equal update counts across widths do not imply equal FLOPs.

## What must be analyzed before A is complete

Use the same exposed query families, exact 1M/4M reference identities, compatible source truth and arithmetic as the endpoint comparisons. Reconcile retired arrays and checkpoint availability before admission; reconstruction and reprojection are charged work. Existing inference weights do not imply that optimizer state or full reference arrays still exist.

At both common work checkpoints, report:

- **Support:** 1M→2M and 2M→4M at each fixed width, alongside the existing 1M→4M result.
- **Capacity:** width 1024→2048 at fixed support/work, with the newly completed 2M row beside the 1M and 4M rows.
- **Interaction:** whether the support response changes with width; distinguish reference-population growth from training-support growth.
- **Complete profiles:** all six inspection budgets, zero recovery and inverse-budget tails, source/region coverage and source-distance error, density/collisions, movement and complete training/serving costs. Preserve paired family intervals and their conditional-on-fit/support interpretation.
- **Learning behavior:** training versus validation, work/exposure and dose views, including evidence that optimization remains active. A flat retrieval curve does not establish sufficient coverage or an optimum.

Use the common metric/tie/exclusion contracts. Never substitute within-window source truth for full-reference truth. Populate an updated capacity table and a readable answer to: **what did the intermediate support row change about the apparent 1M/4M plateau?** One support stream, one seed and this width range do not establish a general scaling law or representation of every rare region. Full-corpus projection of all four new models, extra seeds, 3D fits, the 524k row and width4096 are outside this prerequisite.

## Separate resource account

The [stage forecast](../basemap-universality-capacity/batch2/next-batch-forecast-2026-10-31-v2.json) estimates **12.333 GPU-stage hours and 135.433 allocated CPU-core hours** for the complete four-cell question, including graph/fuzzy construction, archives, projection and scoring. These are planning bounds from older runs, not current admission or measured costs of the new jobs.

Use the following **manager planning envelopes**. They are finite operational allocations for this handoff, not an instruction to spend to the ceiling or additional owner-specified deadlines:

| Resource | A: controls | B: architecture |
| --- | ---: | ---: |
| Aggregate occupied GPU-stage hours | 16 | 48, unchanged |
| Allocated CPU-core hours | 180, including 8 protected for reconciliation/closeout | 240, unchanged |
| Concurrent numerical worker cores | 4, one numerical-library thread each | 4, unchanged |
| Aggregate host / full device memory | 32 / 27 GiB, or stricter current limits | 32 / 27 GiB, unchanged |
| Newly retained numerical artifacts owned by this phase | 6 GiB | 4 GiB, unchanged |
| Simultaneous retained plus scratch owned by this phase | 9 GiB | 6 GiB, unchanged |

The controls envelope leaves **3.667 GPU hours** and **36.567 CPU-core hours** beyond the stage forecast and the protected 8-CPU-hour closeout allocation. Charge qualification, failed attempts, resumed work and resource-holding waits. The historical forecast has some allocations of five or nine cores; it **cannot be copied unchanged into a four-core execution contract**. Remeasure the intended concurrency and reforecast the complete path with the common ≥1.25 variable-work headroom. GPU/CPU reserve is not automatic permission for a scientific continuation.

Apply the common first-probe limits from [admission-and-budget.md](admission-and-budget.md), exact role/reuse joins, memory liveness, source-truth/scorer inventory, failure accounting and bounded diagnostic rules. Freeze and independently review the complete phase-A comparison and resource registration before production admission; the earlier proposal is not an execution closure. Register a finite phase-A wall stop from its complete measured critical path, no later than 96 elapsed hours from its first admitted numerical task. These controls have no shortened scientific fallback: a partial horizon or missing cell does not satisfy the prerequisite. If the complete job cannot fit, preserve resumable evidence and report the specific blocker; do not substitute architectures or call the controls complete. A larger control envelope requires a separately recorded decision, never borrowing from B.

The controls-only storage components are four retained fits at 0.85 GiB each, two graph/fuzzy targets at 0.9 GiB each, 0.25 GiB query/profile evidence and 0.30 GiB metadata/closeout: **5.75 GiB retained**. Replacing one 0.85 GiB archive with a 2.7 GiB live fit plus 0.35 GiB scoring scratch gives **7.95 GiB serial physical peak**. These inherited estimates require measurement of checkpoints, write copies, graph intermediates and scorer caches; they are not proofs of feasibility. Do not import the separate proposal's sharing/root jobs or its root-filesystem destination.

Across both phases, retained controls remain counted: **at most 10 GiB combined new retained data and 12 GiB combined new physical data** (A retained≤6 plus B physical≤6). Keep per-phase limits as well. A phase transition does not turn new data into free inherited storage. Use named numerical directories on `/data` or `/data2`, retain both 60 GiB volume floors after outstanding commitments, and preserve existing scientific artifacts. Fresh metadata checks at preparation found approximately 329 GiB/300 GiB free on those volumes; that observation expires before execution and creates no reservation. Retire only explicitly owned reconstructible scratch after consumer/retention verification.

The combined execution ceilings are therefore **64 GPU-stage hours and 420 CPU-core hours**. The expected controls bound plus the full architecture allowance is about 60.3 GPU-stage hours; actual total spending may be lower. “48 hours” continues to mean architecture GPU occupancy, not a two-day wall-clock deadline.

## Completion barrier and phase transition

Before the first architecture numerical task, write a versioned `controls-completion.json` and a readable `controls-review.md` in a new execution record. The completion record must contain:

1. All four exact cell identities, status, checkpoint/receipt hashes, full successful-update counts and finite/reload qualification results.
2. Both graph/fuzzy target identities and qualified source-role/preprocessing bindings.
3. Mandatory scorer/contrast inventory with every required profile complete and valid, the updated 1M/2M/4M capacity table, and full learning/exposure evidence.
4. Charged resources, retained/retired asset manifest, no live numerical control jobs, and a completed artifact/comparison audit.
5. A separate result for validity, mechanism, application utility and promotion. Valid negative results count as completed; invalid/incomplete comparisons and queued jobs do not.
6. The review's consequences for B: what the support curve does and does not justify changing, exact remaining uncertainties and any prospective amendment. Record an independent reviewer and disposition of material objections; unresolved validity/completion objections block transition.

The manager should proceed to B automatically once this barrier passes, without asking the owner again. Reconcile results into the research guide and dated learning records. Preserve the original and October 31 plans as historical versions. The new controls do not automatically replace frozen architecture parents, cancel families, open confirmation data or justify universal claims.

## B. Preserve the amended architecture program

Keep the **19 breadth +18 selected depth +6 shared +5 reserve = 48 GPU-stage hours** allocation and all eight initial families, subject to complete-card resource admission. The order is P1, P4, P2, P3, M4, M2, M1, M3. Preserve the early mandatory learned2/32 comparison, the retained-overview P2 local-access preference, the learned-window-first density registration, and resident-native serving baselines.

SHARE-2LEVEL remains a five-arm/two-source **design-pending alternative to D1**, not an added study. It needs a complete frozen card and independent review closure. Bind and qualify the amended density contract before execution. No result can bypass controls, exposure, whole-roster cost or the four-decision exploration framework. Under the common 240-CPU-hour/4-GiB-retention limits, summed optional card maxima are not guaranteed commitments; use measured complete forecasts and preserve explicit unadmitted dispositions rather than shrinking decisive comparisons.

Keep a question-level learning record for every completed, stopped or unadmitted investigation, a charge-once ledger and a short brief at least every six elapsed hours while active. Each record ends with what was learned, what remains unestablished and the next discriminating question. The final synthesis should explain useful model-size/support/reference-density/window-resolution ranges, the limits of each inference and why any direction stopped. It must be understandable without the chat transcript.
