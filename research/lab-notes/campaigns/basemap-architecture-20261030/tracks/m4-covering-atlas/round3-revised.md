# M4 round 3 revision: explicit state and decision dispatch

October 30, 2026. This addendum supersedes only the corresponding API, dispatch, interpretation and resource passages in the frozen [proposal](round3-proposal.md) and [math](round3-math.md). The original two fits, targets, successful-update endpoints, ten scientific gates, source eligibility, complete-view payload and 1.50-hour conditional card are unchanged. The [independent review](../../reviews/m4-covering-atlas/round3-review.md) is the reason for these repairs. No corpus, model, graph, GPU or queue work was performed.

## R3-1: selection state and displayed population are separate revisions

Choose the **separate-revision contract**, without historical payload pinning. `population_revision` on `select_viewport` names an immutable summary snapshot. Rename it in the response to `selection_population_revision`, and return its `selection_counts={N_R,N_c,N_V}`. The response also records the requested revision, coordinate/policy releases, requested/effective region and selected view. It does not assert that a future scene load will contain those same references.

The service retains at most two complete summary snapshots: current and immediate predecessor. Publication atomically installs the new complete snapshot; the former predecessor is retired. A retained predecessor can be selected explicitly and returns `STALE_SELECTION_SNAPSHOT`. An expired requested revision returns the registry T decision with `REVISION_EXPIRED`, `selection_population_revision=null`, and selection counts N/A. An unknown revision returns the same population-independent fallback with `REVISION_UNAVAILABLE`. Neither resolves silently to the current summary. Missing or producer-incompatible state uses the existing `FALLBACK_REGISTRY`; malformed/corrupt state remains an error. A response records all applicable reason flags, with the primary status precedence below.

`load_view(selection_token, payload_revision="latest")` obtains the **current** complete membership index and names it `payload_population_revision`. Only `latest` is supported by this initial loader; requesting an old payload returns `HISTORICAL_PAYLOAD_UNSUPPORTED` before streaming. The loader returns actual `payload_counts={N_R,N_c,N_V}` for the same effective region when its compatible current summary exists, otherwise N_V is N/A and N_R/N_c come from the membership index. The selected owner's IDs/coordinates are loaded in full. It returns `POPULATION_CHANGED_SINCE_SELECTION` whenever the two non-null population revisions differ, and `REGISTRY_SELECTION` if selection did not consume a population. A missing live payload is `PAYLOAD_UNAVAILABLE`; it does not relabel another population as the missing one.

An immutable membership read handle is implemented with a **bounded read lease on the existing index**, not copied historical ID arrays. During a load, publication of append batches waits while the handle streams the current membership and immutable coordinates. The lease lasts at most 30 seconds; failure to finish closes the stream with `PAYLOAD_TIMEOUT`, discards its incomplete client staging scene and leaves the previously committed view unchanged. There is no automatic retry. Append preparation may continue within the existing two-snapshot transaction; publication waits or the request fails. This is a proposed concurrency contract requiring qualification, not an achieved throughput claim. Large owner payloads that cannot meet it are an operational limitation.

The handle needs at most 64 bytes of lease/revision/count metadata within the already reserved 4,096-byte header; it introduces no per-reference sequence column or unbounded snapshot history. Existing membership-index ownership, read-lock bookkeeping, socket buffers and client staging must be measured. The whole loaded scene remains at least `20*N_c` bytes; transactional client staging can transiently coexist with the previously displayed scene, so the actual client peak includes both. This does not fit inside or disappear into the small selector-state claim. If the existing loader cannot provide the handle within the registered caps, qualification is incomplete; do not add an unpriced historical index.

Example trace (one owner and one focus containing every reference):

| Event | Selection state | Actual load state and status |
|---|---|---|
| Publish r10 with IDs {a,b}; select r10 | r10, counts (2,2,2), choose view j | No payload claimed yet |
| Append c, publish r11 | Retained summaries r10/r11 | Current payload is r11, three IDs |
| Load the previous selection using `latest` | Token still records r10/(2,2,2) | r11/(3,3,3), same j, `POPULATION_CHANGED_SINCE_SELECTION` |
| Select retained r10 again | r10/(2,2,2), `STALE_SELECTION_SNAPSHOT` | Future load still uses current revision |
| Publish r12 after adding d | r10 retired; retain r11/r12 | Current payload r12, four IDs |
| Request selection r10 | T fallback, revision null, counts N/A, `REVISION_EXPIRED` | `latest` loads r12/(4,4,4), `REGISTRY_SELECTION` |
| Request historical payload r10 | No reinterpretation | `HISTORICAL_PAYLOAD_UNSUPPORTED`; no stream |

All scientific comparisons remain **matched at one fixed reference roster P**, with live-summary revision and payload/reference revision both P. S_static alone consumes its declared R_s summary but is scored against P, with both identities reported. A serving choice made from an older live summary is not a matched-current-population result. Coordinates remain persistent under append; this does not make a selection's utility population invariant.

## R3-2: common score operator and fallback precedence

All score-producing region policies use the following operator. Decode T's serialized FP32 scores to FP64; decode summary utility pooling from its integer sums directly in FP64 as `sum(v_j)/(65535*N_V)`. Do not recompute an unquantized point-predictor pass. F uses those three pooled values. F_b uses `clip(v+b,0,1)`, where each serialized FP32 b was fitted and clipped to [−.25,.25]. S/FNN use their registered clipped outputs, converted to FP64 for the decision. Nonfinite/out-of-range scores are a numerical error, not another fallback.

```
margin_select(scores, m0):
    j = smallest view ID attaining max(scores)
    gap = FP64(scores[j] - scores[m0])
    return j if gap > FP64(0.01) else m0

table_select(c, V):
    if NO_FIT_OWNER[c]: return (0, NO_FIT_OWNER)
    if T[V].fit_count < 16 or T[V] is absent:
        return (m0[c], NO_REGION_FIT)
    return (margin_select(decode_FP32(T[V].scores), m0[c]), TABLE)
```

The threshold is strict. Exact arithmetic equality with the represented FP64 threshold retains m0. T's FP32 storage is part of its decision contract: for example stored `(0, FP32(.01), 0)` remains below the FP64 threshold, while replacing that second value by its next larger binary32 value exceeds it. T `(.500,.509,.100)` with m0=0 chooses 0. Tied maxima choose the smallest ID only when the maximum clears m0 by strictly more than .01; a tie involving m0 keeps m0. The **same table operator** supplies admission headroom, fallback and final evaluation. There is no alternate plain-argmax T arm.

Dispatch is ordered as follows. Error statuses have no selected view; a registry fallback returns a view plus cause flags, including `NO_REGION_FIT` or `NO_FIT_OWNER` when applicable.

| Precedence | Condition | Decision and metadata |
|---:|---|---|
| 1 | Invalid coordinate/policy release, input, corrupt summary or incompatible supplied schema that cannot be parsed safely | Error; no silent table recovery from corruption |
| 2 | Valid point rectangle / unsupported line / cross-owner positive-area rectangle | Existing `POINT_REGISTRY` m0 / unsupported error / `CROSS_OWNER_UNSUPPORTED`; no population consumer |
| 3 | Requested live snapshot missing, expired or producer-incompatible | `table_select`; population used null, selection counts N/A, reason flag records exact cause |
| 4 | Valid live snapshot and `NO_FIT_OWNER` | Force 0; report actual selection-snapshot counts and flag; no neural computation |
| 5 | Valid live snapshot with owner N_c=0 | `table_select`, `EMPTY_OWNER`; zero owner/focus counts reported |
| 6 | Valid live snapshot with N_c>0 and focus N_V=0 | `table_select`, `EMPTY_REGION`; actual counts reported |
| 7 | Valid nonempty owner/focus | F/F_b/S/FNN compute their registered scores and call `margin_select`; T independently calls `table_select` |

For the `select_region` registry API, population validation/empty guards are inapplicable: after release/rectangle validation, it calls `table_select` and reports selection counts N/A. A missing T row is not a reason to suppress a valid S/FNN decision; T is the fallback and comparator, not their support mask. Errors in an available supplied snapshot are validated before NO_FIT_OWNER to avoid concealing corrupt state.

**S_static is an explicit research policy, not a claim of current-population serving.** Its consumed summary is always the frozen R_s snapshot. After common release/input validation it resolves and validates R_s; its NO_FIT_OWNER and empty-owner/focus guards use R_s counts. Its token reports `selection_population_revision=R_s`, `selection_counts` from R_s and `STATIC_SUMMARY`; actual evaluation/payload counts remain those of P. Live P is not consulted to decide whether S_static may run. If R_s focus is empty and live P is nonempty, S_static uses T with `STATIC_EMPTY_REGION`, while S may run. If R_s focus is nonempty and live P is empty, S_static runs S on R_s, while live S uses T with `EMPTY_REGION`. Both are scored against the identical complete P reference population. This is precisely the intended information ablation, with its fallback-rate difference visible. Missing/corrupt R_s uses the same missing/error rules, labeled static; it never substitutes the live index.

## R3-3 and R3-4: the residual family and the decision language

The region oracle is unrestricted over three complete views. It can expose headroom that neither bounded residual consumer can exploit. With pooled v=(.99,.01,.01), the closed envelope `clip(v+[-.25,.25],0,1)` makes score 0 at least .74 and scores 1/2 at most .26. With m0=0, both architectures must choose 0 for every parameter value even when true A=(0,1,0). T=(.6,.2,.2) also chooses 0, so the existing oracle admission gate can pass while this architecture is incapable of closing its gap. Finite tanh outputs have an open correction range; even the optimistic closed envelope already proves the obstruction.

The exact decomposition still reads `point-oracle loss = within-region heterogeneity + regret to the unrestricted region oracle`. The second term includes summary information loss, bounded-correction approximation error, training/optimization error and the .01 decision margin. It is not wholly learnable selector error. A negative result remains scoped to this bank, input summary, correction radius, training recipe and exposed cohort. No radius change is allowed after seeing evaluation. A correction-feasible oracle is optional bookkeeping only if it fits the existing diagnostic allowance; it is not an added mandatory endpoint, fit or source scan.

The original phrases “fixed controls recover the headroom” and “summary error/fallbacks dominate” are diagnostic interpretations of registered outcomes, not new numerical vetoes. Only the frozen ten endpoint rules, stated headroom/support gates, validity checks and resource qualification determine the prospective scientific decision. Any further veto would require a new prospective registration before outcomes.

## Common resource contract and unchanged recommendation

The [common admission contract](../../admission-and-budget.md) overrides looser historical local limits: the first cost probe uses at most **.10 GPU-stage hours**, and both `/data` and `/data2` retain at least **60 GiB** free after commitments. All stricter R3 caps remain: eight wall minutes, .15 CPU-core hours, 1 GiB host, 512 MiB incremental device state, 256 MiB own scratch and 32 MiB pilot retention. A later named cost-only tranche, if needed, must be registered inside the existing .15-hour qualification slot; it is not an automatic restart. The full card stays at **1.50 incremental hours**, or **4.50 including its complete 3.00-hour R2 prerequisite**; no new fit or control has been added. Apply the common 6-GiB physical peak and 4-GiB aggregate retained-artifact ceilings across all admitted cards, including producer state. The fixed-roster scoring case and live append/load traces both enter the already-required qualification.

Preserve the exact prior recommendation: **prefer this round 2 screen if the immediate allocation asks for better displayed neighbor fidelity. Prefer the repaired round 1 screen if compatible switches are the primary question. Do not combine their objectives or run both automatically. Native 3D and the wide-head control may make either extra mechanism unnecessary; the portfolio should retain that possibility.** R3 remains conditional depth after a useful R2 bank and its own explicit admission. These specification repairs establish neither corpus utility nor executable cost.
