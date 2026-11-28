# P2 response to independent round-1 review

**Disposition: accept all R1–R6 repairs; retain the narrowed architecture hypothesis.** The proposed experiment is now A versus a full-interface residual-mixer B, with direct-code C admitted only when the cost pilot permits it. The prior four-arm roster, compressed-token primary baseline and raw-loss-only mechanism gate are withdrawn. No execution or quality claim follows from this response.

The complete new specification is [round1-revised.md](round1-revised.md). Original proposal, math, bibliography, checks and manifest remain unchanged. The evidence boundary advances to **2026-10-30 03:36 UTC**, using the coordinator's supplied update. The first submission's earlier timestamp remains a historical boundary, not a retrospective error. The revised file incorporates the corrected neural-versus-native overview context and does not claim any later live result remains pending.

## R1 — exact operation and dynamic-mixing attribution

**Accepted.** Revised §§2–3 derive both exact identities: fixed initial queries produce sixteen normalized scalar gates, and the first token affine is an anchor-conditioned diagonal quadratic bank of `u0`. The gating weights can change with the record because the tokens change, but online query/key comparison against an independently varying initial query is unnecessary. The GATv2 result is explicitly removed as an argument selecting this mechanism over an MLP.

A retains the dynamic eight-slot SAB; B retains the same complete `Z1:[8,64]` interface, initial gated read and surrounding modules, replacing only SAB with `Z1+reshape(512→32→512(flatten(LN(Z1))))`. Its 33,440 parameters differ from SAB by 32. The revised hypothesis concerns this dynamic mixer versus this joint residual MLP, not all attention versus all MLPs. A/B versus C addresses the entire feature/pooling package; it does not separately identify quadratic features or gating.

The new [synthetic checks](round1-revision-checks.json) reproduce the pooling identity to 2.23e-16, quadratic identity to 3.34e-16 and its analytic gradient identity to 4.45e-16. These are algebra checks, not fitted performance. **Remaining:** whether the dynamic mixer helps learning, and whether a different matched MLP could do better, require future experiments.

## R2 — information interface and direct-code control

**Accepted.** The compressed `64→8` token control no longer carries any primary claim. The revised checks explicitly construct the invisible coordinate-nine perturbation and the full-read change of 1/64; the text limits this to an interface counterexample, not proof of harm on the learned manifold.

B's full-width residual preserves `Z1` before its learned update. C keeps the exact stem, `u0`, final `512→32` code projection and root decoder, replacing the complete anchor/pooling/mixer package by `32→128→512`. Root counts are A **462,371**, B **462,339**, C **452,579**. C's 901,888 leading FLOPs make its cost advantage explicit. C substitutes for the old contextual arms rather than increasing the roster.

“Shared” now means byte-identical initialization of corresponding modules, with saved hashes. A/B train end to end, so their realized front ends can diverge. This is the mixer intervention including upstream adaptation, not a comparison on frozen identical learned features. Both use the same successful events, loss and optimizer policy. **Remaining:** frozen-feature causality and an architecture-by-auxiliary-objective interaction are not tested; the unilateral no-auxiliary arm is removed.

## R3 — scale-invariant geometry and loss calibration

**Accepted.** Revised §5 withdraws the 10% raw pair-loss mechanism gate. The independent counterexample is reproduced: multiplying all codes by two improves the specified BCE mixture by **20.2255%** with unchanged ordering.

The primary code endpoint is a fixed-panel, tie-accounted, chance-corrected neighbor-overlap score averaged over K=64,256,1024. The useful margin is +1 pp with paired interval excluding zero. It is invariant under positive scalar rescaling. The actual 3D B15 +0.5 pp endpoint remains separate, with prospectively stated broad-budget, zero-tail and cohort harm limits. Both planned checkpoints remain visible.

Loss uses fixed event IDs and explicit positive/near-negative/other-negative reductions. A fixed grid selects a positive scalar on training-calibration pairs only; its frozen heldout loss is reported without modifying deployed coordinates. A loss-only result is labeled better surrogate fit/calibration. **Remaining:** a rank-panel result need not transfer to full-reference routing or the 3D display; those outcomes remain separate, and exposed development intervals do not establish seed or confirmation robustness.

## R4 — common route, supervision and decoder labels

**Accepted.** Revised §6 separates causal chart geometry from own-code routing. The causal chart experiment uses one training-only router: sixteen source-input centroids fitted on a declared 65,536-ID subset of A1M, then frozen. Both arms receive exactly the same nearest-two memberships, eligible original positive edges, chart selection, within-chart negatives and successful chart-event schedule. The extra ≈48 KiB centroid state and ≈24,576 leading FLOPs are charged to both. This is fixed learned centroid routing, not source-neighbor lookup or an inherited A4M model.

Frozen A/B root representations feed identically initialized instances of the **same attention chart decoder**. Root/all, root/common-window and chart/the same window distinguish filtering from local geometry. Cross-arm geometry differences concern the root representation under this decoder, not an attention-free atlas. Own-code routers at J=16,64,256 receive coverage/payload measurements only; no architecture-specific own-router decoder fit is hidden in the roster.

The correct neural A4M overview coverage/payload context is stated; native insertion costs remain separate. Fixed sixteen-chart studies explicitly leave 100M resolution unresolved. **Remaining:** the common source-centroid route may have poor coverage, and route quality is not guaranteed by its being controlled. Shared chart decoder capacity, seam quality and per-chart training support remain empirical prerequisites.

## R5 — compiled cost, complete working set and feasible roster

**Accepted.** Revised §§7–8 distinguish ordinary from folded export arithmetic: A 4.064M→3.146496M FLOPs; B 3.588864M→2.671360M. The value map is moved after weighted pooling, and frozen query/key factors become scalar gates. Floating-point reassociation produces a separately versioned candidate export; exact coordinate identity is not presumed. The quadratic-bank rewrite is not assigned an unmeasured speedup.

The complete scientific batch has up to 32,768 endpoint occurrences; its token tensor alone is 512 MiB. A bounded pre-outcome slice-size probe and timed pilot select a common feasible accumulation size. The specification charges all probe work, other activations, optimizer, source loader, event hashing, actual unique endpoints, complete placement APIs, preprocessing, router, requested charts, indexes and cached coordinates. Timings remain unmeasured.

The six-hour request stays within the 48-hour portfolio. Initial A/B prefixes require a common-rate approximation of 75.85 updates/s; C raises it to 113.78. The deeper card prioritizes the same A/B pair and distinguishes the 100.21/133.92 updates/s partial-transfer schedules from the **234.14/s** needed for four full endpoints with two reused prefixes. Paired chart fitting needs 52.01/s in its reserved slot. Admit with measured per-arm times plus a 20% allowance and <80% available-memory use; omit C first and preserve equal scientific work. **Remaining:** actual throughput, working set, preprocessing latency, chart costs and total artifact size require a future execution admission. They cannot be closed by this algebra-only revision.

## R6 — successful-event identity and bound implementation

**Accepted.** Revised §4 binds scientific event counts, ordering, seed families, weighted positive sampling, uniform nonself negatives, objective/reductions, fixed lambda, radial kernel/clipping, FP32/no AMP/no TF32, temperature, LayerNorm epsilon, initialization, AdamW details, clipping, full-horizon LR indexing and exact continuation. Root and chart have separate declared schedule horizons. IDs, source graph weights, code/build fingerprints and cumulative event witnesses must be materialized before admission.

An event batch is indexed by the **committed** update ID and retained until commit. Nonfinite loss, gradients, tentative parameters or optimizer state reject the attempt and restore the last committed state. One identical replay is allowed; repeated failure aborts the paired comparison at the last common committed prefix. A failed event is never consumed or replaced by another batch. No unilateral AMP rescue, skipped-step relabeling or hidden schedule restart is permitted. Longer successful runs can be retained descriptively, but paired evidence uses the identical committed exposure.

Raw-encoder and canonical-768 APIs are separate and apply preprocessing exactly once. Qualification covers root, code, memberships, every named chart and displayed frames under singleton/reorder/mixed-batch/reload operation. The actual deployment kernel must meet exact persistence; an unqualified fast batch path cannot supply timing claims. **Remaining:** this is an executable-level contract, not tested trainer/export code. Library/build fingerprints, manifest payloads, end-to-end checks and the runtime recipe hashes must be instantiated and verified before future fitting; their absence is an admission blocker.

## Verification and closure request

[round1-revision-checks.py](round1-revision-checks.py) ran in one CPU process at nice 19, explicit empty CUDA visibility and thread variables set to one, with a 512 MiB address-space cap and ten-second CPU cap. It completed immediately at about 16 MiB maximum RSS. It used no NumPy, PyTorch, corpus, trained model or accelerator. Results check exact identities, the compression and rescaling counterexamples, parameter/FLOP arithmetic and necessary throughput thresholds only. They do not validate a training implementation.

The revision asks for **design-review closure of R1–R6**, with the future execution/quality prerequisites above retained. No mathematical separation or empirical benefit has been manufactured. The surviving opportunity is a small structured-code map with named reusable charts; the clean A/B comparison can now say whether this particular dynamic mixer contributes beyond gated pooling and an ordinary joint residual function.
