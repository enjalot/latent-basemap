# P2 round 2 — independent closure

**Both objections are closed at the design level.** The revised card can proceed to future implementation and cost admission as a two-root screen with one conditional three-head follow-up. This closure does not authorize execution, establish trained quality, or certify production arithmetic. No additional fit is requested. Prefer the revised R2 candidate for the before-compression/access question if it qualifies; R1 remains the design-closed fallback within the same portfolio.

Reviewed [round2-revised.md](../../tracks/p2-anchor-attention/round2-revised.md), SHA256 `8ff6cd8c495266b6590c37540e6bc38d3cae00c9e6d2bf925f727e2406e71cf2`, the [response](../../tracks/p2-anchor-attention/round2-response.md), SHA256 `2850dffceaafdc887e315aeb61fffb016b2f33c6a8663a3be7a1c664dd158f33`, and [revision manifest](../../tracks/p2-anchor-attention/round2-revision-manifest.json), SHA256 `7ca5f47e3400a750d1e113dae8850e16a23b3de3b84698c7faa77e65d129852d`. The [frozen review](round2-review.md) remains unchanged at SHA256 `35e95d32bdf6ff3a5db138aa8081bbf1049ea748ab5764f8e3c459ad9bc275c9`. The revision explicitly supersedes the old funded decoder and local estimand while preserving historical files. Its evidence boundary remains October 30, 2026 at 04:06 UTC; no newer campaign outcome is introduced here.

## Objection disposition

| ID | Closure | Actual repair verified | Remaining qualification |
|---|---|---|---|
| **R2-1 — shared22 decoder confound** | **Design closed** | Revised §4 funds H_g with a 2,048D raw value path through chart-dependent gating, instead of the shared22 MLP. The exact roster is H_f full attention, H_p p-only attention and H_g full-value gating. Equations, differential, initialization, counts and admission costs are updated; the old MLP is explicitly unfunded. | Implement and qualify those three paths. A positive result concerns the specified attention and gated mechanisms, not all MLPs or attention necessity. |
| **R2-2 — primary local selection and aggregation** | **Design closed** | Revised §6 fixes nearest-one j*, the reference window defined by common nearest-two memberships, full-source truth, budgets, base query weights, paired family uncertainty and invalid-cell treatment. Secondary views/unions/oracles cannot pass the primary gate. | Bind actual role IDs, query-family/sampling manifests and tensors; implement the scorer and verify identical C/candidates across methods. |

There is no remaining mathematical or comparison-design blocker from the review. Future validity and utility are separate from this design closure.

## R2-1: the repaired value path and its limits

The revision now funds

```text
v = vec([T0,Z])                         # 2048 raw values
r = SiLU(affine48→19([p,e_j]))
g = 1 + affine19→2048(r)
H_g(x,j) = affine2048→3(g*v) + affine32→3(p)
```

For fixed chart j, the derivative includes `Wout diag(g_j) J_v`, in addition to the gate/p derivatives. Thus a direction annihilated by `J_p` need not be annihilated by H_g. The nineteen controller features are not a common nineteen-dimensional value code. This addresses the exact concern in R2-1; merely copying the full input tensor into the removed 2096→22→3 model would not have done so.

The removed model's factorization through `z(x)=Wv[vec(T0),vec(Z),p] in R22` and its joint rank bound are now acknowledged in §§4 and10. The source-dependent projection remains historical, not the funded comparator. There are exactly three conditional heads and no added encoder or fourth head.

I independently recounted H_g: chart embeddings256, controller931, gate output40,960, value output6,147 and p skip99, totaling **48,393 parameters / 193,572 FP32 bytes**. Leading matrix work is **92,128 operations plus2,048 gate products**. The three heads total **143,503 parameters / 574,012 weight bytes**. The revision correctly reports that H_g is838 parameters, or1.762%, larger than either attention head. It does not conceal the attention head's higher leading arithmetic or pad the gate with artificial work.

Initialization is now sufficiently explicit for implementation: chart embeddings are copied across all heads; H_f/H_p copy corresponding initial tensors including L; their affines and norms have declared initializers. H_g starts with a zero gate-output affine, hence g=1, while its other affines use the named Xavier policy. These classes do not have identical initial functions, and the revision no longer implies that they do. Zero outer weights initially block some interior gradients but allow outer gradients; the existing qualification allowance contains the corresponding small implementation check. No tuning sweep is added.

The remaining model-class difference is correctly stated: H_g's controller receives p and chart identity, while attention's keys also receive full bank features. Both preserve a raw value path before chart-dependent reduction. A win over H_g therefore concerns these conditional computations and their optimization at actual cost. It is not a theorem that every non-attention model is weaker. This was the scoped repair requested by the review, and no broader comparator roster is needed for closure.

## R2-2: the scored view is now the served default

For each query, the revised primary selects `j*(q)` by source-centroid distance with immutable chart-ID tie-breaking. It then uses exactly

`V(q)={r in full_reference_role: j*(q) in nearest_two_memberships(r)}`.

H_f, H_p, H_g and unchanged root coordinates use that same chart, candidate set, identity exclusions, source-top-15 mass and query weight. This makes root/same-window a filtering-controlled geometry comparison. No budget-dependent or outcome-dependent choice of chart is permitted.

The six budgets remain15/250/2000 and the declared ceiling-rounded fractions of the full eligible reference population, with actual window clipping recorded. Complete boundary ties remain fractional. The revision defines C and R explicitly, scores a valid empty window as zero, and requires C to reproduce exactly across coordinate producers. It preserves `1−R=(1−C)+(C−R)` and does not rebuild truth inside a chart.

The primary has one weighted contribution per query. The ordinary4,096-query self-weighted panel uses equal weights; if its role manifest specifies unequal inclusion probabilities, normalized inverse-inclusion weights must be frozen before the pilot. Missing required sampling information blocks admission. Extra rare strata and chart-balanced means cannot silently enter this primary. The fixed, shared family-bootstrap procedure and2,000 percentile replicates are stated; their intervals remain exploratory and conditional on this fit.

Failure handling now prevents favorable denominator changes. A positive-weight query whose selected chart is invalid or support-limited makes the complete primary incomplete/unscorable and withholds a complete pass. The evaluator cannot move that query to its second chart, substitute overview geometry, drop it, or renormalize over successes. A supported-only descriptive panel is prospectively defined from common training support/event exposure and cannot replace the primary. An operational overview fallback remains a separate pipeline result. These distinctions directly close R2-2.

The replayed toy policy check illustrates, rather than estimates, this distinction: its default coverage is0.75, a two-view union gives1.0, and an invalid default chart affecting0.25 query weight produces a missing complete primary result. The actual source populations and scorer are still untested.

## Rank, information-access and readout interpretation

The revision preserves the valid real-arithmetic identity `J_T^T J_T=I+AA^T`. Since rank(A)≤256<768, the ambient minimum singular value is exactly one. This statement applies to the retained unnormalized bank; it does not guarantee an injective learned code, good source ranks, or FP32 persistence.

The sixteen-chart rank48 construction is now explicitly confined to the larger jointly defined output family. A fixed pair of eligible3D charts has only six coordinate components, so the witness is **not** a rank32 lower bound for the top-two serving interface or the corpus. The revised gated control can realize the registered-family construction without attention. The replay checks rank48 for the full construction and rank6 for the two-chart restriction. None of these checks measures the fitted architecture's rank or useful source dimension.

The full/p-only conclusion is also properly narrowed: additional computed features may help this specified decoder on the selected frozen parent. The retained `x(t)=(t,t²), p=t` example shows why such a gain need not imply information loss by p. The revision explicitly avoids a claim of information-theoretic necessity, and notes that the two root arms do not isolate early versus late compression because both have late compression.

A weak global3D readout remains distinguishable from a failure of the bank or local-access idea. The card's rule against an automatic local continuation after unacceptable root behavior is a resource/selection rule, not a family-wide negative result. No retained-incumbent overview is added by this revision. Any later combination with one would require its own explicit producer/support/preprocessing dependencies, resident state, routing/frame contract, duplicate computation and complete budget. This closure adds none of those dependencies or fits.

## Remaining implementation and empirical qualifications

The unchanged A/G roots remain the nearly parameter-and-leading-arithmetic-matched primary contrast. The common source-centroid route, pointwise feature axis, frozen preprocessing and frames, source-role discipline, rank-based code endpoint, six-budget/tail/cohort gates and support requirements survive. Placement still promises point-selected named views, not arbitrary viewport zoom or proven useful resolution at100M.

Before any future admitted execution, the following are implementation obligations under the repaired design:

- Bind exact code/build, role IDs, source ordering, sampling/family weights, all initial tensors and decay masks. Verify fixed input/token axes and frozen encoder behavior.
- Apply identical successful scientific events, requested chart IDs, retry/rollback rules and retained qualified endpoints to the **whole three-head contrast**. Inherited references to a root “pair” must not become a two-head shortcut. A failed required head cannot produce a complete local pass.
- Qualify the actual FP32/no-TF32 training and timed serving paths, including singleton/reorder/mixed-batch/reload outputs, memberships, local coordinates and frame behavior. Charge any canonical per-record fallback at its actual cost.
- Remeasure all revised head paths with encoder recomputation, routing/construction, event hashing, snapshots, qualification and scoring. Preserve the hard pilot cap, actual-prefix continuation forecasts,1.20 time allowance, timestamped80% memory threshold and common cost-selected horizons. Shorten all three heads together before their quality outcomes or leave the local contrast unrun.
- Implement the default-view scorer and invalid-cell policy exactly; demonstrate identical eligibility/C across heads and retain exposure/payload/failed-cell accounting.

These require no additional scientific arm. They are not established by the small Python checks. Trained source-neighbor quality, actual distinct supervision, measured latency/memory, useful local payload, seed/basis/support robustness and any promotion decision remain empirical unknowns.

The card remains a **six GPU-stage-hour replacement candidate within the entire48-hour portfolio**. The revision retains the original cost-selected continuation schedule rather than silently adopting the review's optional prefix-parent reallocation. Any coordinator substitution must freeze a new parent/horizon and ledger before head outcomes. A move back to R1 must retain already spent R2 pilot work in that ledger; it does not create a new entitlement.

## Verification and frozen record

The [closure check script](round2_closure_checks.py) independently verified the three supplied revision hashes, all listed dependency hashes, and29 unique files covered by the R1/R2 researcher and reviewer manifests. The frozen R2 review and all checked earlier artifacts are unchanged. I inspected the submitted check script before replaying it: because it normally writes its receipt in the researcher directory, the wrapper redirects only that single output path into this review directory. The original source and frozen receipt remain byte-identical.

The [replay](round2-revision-checks-replay.json) agrees with the submitted revision receipt after excluding timestamp and live process-memory accounting. The [closure receipt](round2-closure-checks.json) records preservation, independent counts and resource limits. This was one short pure-Python process at nice19, empty CUDA visibility, four thread variables set to one,512MiB address-space and10-second CPU caps; measured Python peak RSS was17,668KiB with one thread. No GPU, trained model, corpus, source graph, numerical reserve, queue, controller or other unpublished R2 draft was accessed.

The [closure manifest](round2-closure-manifest.json) freezes this disposition. **R2-1 and R2-2 are design closed; runtime qualification and empirical evaluation remain pending.**
