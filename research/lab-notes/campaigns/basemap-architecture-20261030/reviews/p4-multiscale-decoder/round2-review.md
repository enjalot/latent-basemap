# P4 round 2 independent review: projected feature planes

**Disposition: repair then test as an alternative screen; retain the repaired round-one J/C/R_HX screen as P4's first choice if only one is funded.** The submitted mechanism is coherent and materially different from FiLM. Its arithmetic checks out. I found no mathematical blocker to a bounded experiment, but four specification/accounting repairs remain below. Projected locality and generalization remain empirical questions, not reasons to reject the family.

Reviewed the frozen [proposal](../../tracks/p4-multiscale-decoder/round2-proposal.md), [math](../../tracks/p4-multiscale-decoder/round2-math.md), [source ledger](../../tracks/p4-multiscale-decoder/round2-sources.md), checks and manifest. Proposal SHA256: `0cbc1fd6d0c7f0d95a58a62bbc2883c460c04f64927539c9fbaa4cc2c5db1432`. Complete reviewed hashes and reviewer artifact hashes are in [round2-review-freeze.json](round2-review-freeze.json). No other second-round track was read. Earlier P4 submissions, reviews and closures remain unchanged.

## What survives

The model preserves frozen parent coordinates P and neck H. Each point's complete standardized `[H,x]` vector t reaches the head, along with a fixed 32D address u and 256 interpolated features. Sixteen pairs of address coordinates each select four vertices in each of four learned 2D tables. A small head produces a capped 3D displacement. The plausible benefit is allocating many coefficients to different projected locations while using few of those coefficients per point. This is not a new dimensionality-reduction theorem or evidence for semantic zoom.

This satisfies contract F in exact arithmetic: placement uses one canonical x and immutable parent, preprocessing, Q, statistics, tables, head and release ID. It does not consume the other arriving records or search a support set. Both parent and field views contain the complete eligible population. Region selection searches a view's placed-record index; it does not change coordinates. The index should carry the population revision required by the navigation contract, independently of the immutable map release. No continuous transition, local chart improvement or union-of-views recovery is claimed.

The full H+x access in **both** Fourier controls is a substantive improvement over an information-mismatched decoder comparison. G versus D_FF is a legitimate package comparison at nearly equal resident parameter count. It changes feature basis, learned allocation, head depth and active work together. The proposal already acknowledges this. A win would justify that package on this workload, not identify learned table updates as the unique cause. A frozen-initial-grid ablation could isolate that narrower cause later; it is not a fourth mandatory first-screen fit.

## Independent primary-source verification

I read the following primary method sections, rather than relying on the proposal's summaries:

- **Fourier Features, §§3–5, Eqs. 2–8.** Eq. 5 uses sine/cosine of `2π bᵀv`; Eq. 6 gives a stationary feature kernel. The learning-dynamics argument invokes an infinite-width/small-step NTK approximation and squared-loss regression. Section 4 explicitly studies densely sampled low-dimensional coordinates. These statements support a fixed frequency-basis comparator, not a stationary-kernel or convergence claim for this finite full-input BCE head. Per-channel centering/scaling and the t bypass also prevent importing the paper's constant-norm Fourier-only argument unchanged. [Primary paper](https://arxiv.org/html/2006.10739v1)
- **Instant-NGP, §3/Fig. 3, §4.** The paper interpolates trainable grid features, concatenates scales and auxiliary inputs, and backpropagates into looked-up vertices. The `2^d` corner dependence remains after hashing. Section 4 ties runtime to fused CUDA, cache scheduling and particular optimizer behavior, including skipped zero-gradient table updates; its reported coordinate experiments are 2D/3D. The proposed dense FP32 AdamW implementation therefore inherits the representation idea, not those speed results or sparse-update semantics. [Primary paper](https://arxiv.org/html/2201.05989v2)
- **K-Planes, §3.1 Eqs. 1–2/Fig. 3 and §3.2.** It uses every coordinate pair, bilinear interpolation and a product across planes; scales are concatenated. Products create intersection localization, and the paper uses known spatial/time axes and corresponding priors. Sixteen selected projected planes followed by concatenation do not inherit that product localization. The proposed nonlinear head can learn interactions, but must establish their value experimentally. [Primary paper](https://arxiv.org/html/2301.10241v2)

I also independently inspected `init_grid_param` and `interpolate_ms_features` in the [official K-Planes implementation](https://raw.githubusercontent.com/sarafridov/K-Planes/main/plenoxels/models/kplane_field.py): pair enumeration, products within a scale and concatenation across scales agree with the paper. This moving source is evidence of implementation structure, not a pinned dependency. I did not independently re-audit SIREN or tiny-cuda-nn's complete kernel; no verdict depends on their unverified details.

## Mathematical audit and new counterexample

The address Jacobian, bilinear continuity/derivative kink, quadratic interpolation error bound and output-rank limit in the submission are correct under their stated conditions. The sequential interpolation proof needs pure second derivatives because each one-dimensional interpolation operator has sup-norm at most one; a mixed term is unnecessary. It concerns interpolating a known smooth feature, not learning unknown vertex values from pairs. The grid bank remains C0, generally not C1.

For the actual normalized nonlinear head, write `g̃_c=(Σ_v α_v T_vc−μ_c)/s_c`, and let `A_c(t)=∂F/∂g̃_c` be a three-vector. Then

```
∂F(t)/∂T_vc = A_c(t) α_v(u(t)) / s_c
K_table(t,t') = Σ_(plane,level,c,v)
    α_v(u(t)) α_v(u(t')) A_c(t) A_c(t')ᵀ / s_c².
```

Here A includes the leaky activation, both dense layers and the component-cap/tanh derivative. The scalar fixed-linear-head kernel in the submitted math is a valid special case. Each coefficient has compact support in a projected plane, whose preimage can extend across distant source regions. Head updates, Adam moments and weight decay are global effects. Neither a source-space local optimizer nor uniformly bounded sensitivity follows. The first screen freezes Q, so large address derivatives concern input sensitivity; address-learning gradients become an additional issue only in the conditional follow-up.

**Visited marginal vertices do not establish joint support.** Consider two varying plane coordinates a,b, with all other coordinates fixed. Training observes `(a,b)=(-.5,-.5)` and `(.5,.5)`; the new query is `(.5,-.5)`. For every proposed resolution, every query vertex in each plane was already touched by training. Nevertheless the two capped maps `F_a=tanh(.4a)` and `F_b=tanh(.4b)` agree on every training point and disagree at the query by approximately .39475. Both are representable through linear plane features and a suitable small leaky head. Distinct rows in unused directions can inflate every marginal visitation count without resolving this ambiguity.

This is not a forced collision or a proof that G generalizes worse than D_FF. The full-input head may solve the task. It shows why per-vertex visitation must be described as marginal support, not proof that a newly combined location is supervised. The proposal already cautions against source-locality and dedicated-joint-cell interpretations; this strengthens that caution. A bounded existing-label/source-distance probe or a small held-out combination fixture can diagnose the issue without an exponential joint occupancy table or another corpus graph.

The original cap and clamp limitations survive: each coordinate displacement is at most `r0/√3`, each point at most r0, and a parent distance-order inversion gap greater than `4r0` cannot be repaired. The enclosing ball is weaker than the component box. The exact-zero branch and clamp can leave pair gradients ineffective. The proposal preserves these restrictions and qualification requirements; it does not promise success merely by adding tables.

Independent [scalar checks](round2_independent_checks.py) and [receipt](round2-independent-checks.json) verify the full normalized nonlinear table derivative (maximum finite-difference discrepancy `4.37e−12`), the marginal-support construction, the range counterexample below, and accounting. They used one nice-19 process, empty CUDA visibility, single-thread environment variables, a 10-second timeout and a 256 MiB address-space limit; resident high water was about 12 MiB. These are double-precision scalar fixtures, not backend FP32, training or corpus evidence.

## Stable objections and repairs

### R2-1 — Medium: the primary Fourier comparator still needs an executable frequency definition

**Evidence.** Proposal line 69 specifies Gaussian vectors with standard deviations `{1,4,16,64}` and sine/cosine pairs, but not whether the argument is `ωᵀu`, `2π ωᵀu`, or a rescaled `[0,1]` coordinate. These differ in bandwidth and aliasing; they are not interchangeable labels for the same control. The primary source chooses a specific convention. The initial shared-head comparison also depends on a fixed channel order. Seeds and future byte hashes do not resolve the absent formula today.

**Minimal repair.** Give the exact equation, coordinate domain, frequency units/distribution and channel ordering; freeze the producer and generated arrays before outcomes as already planned. Add a tiny known-frequency fixture that distinguishes the chosen convention. Keep the package-level interpretation of G–D_FF. Either convention can be defensible; there is no request for a bandwidth sweep or another fit.

**Closure evidence.** Revised equation and fixture agree, and the future execution manifest includes the chosen basis, calibration producer and array hashes. At present the contrast is scientifically sensible but not uniquely executable.

### R2-2 — Medium: bounded addresses and fixed calibration do not control trained feature scale

**Evidence.** The submission correctly says the output cap is not a Lipschitz bound, but it does not complete the feature-range/conditioning audit. Real-valued u lies in `(-1,1)^32`, with `||u||₂<√32`. Standardized t has no declared global bound. Tables start in `[-1,1]` but unconstrained AdamW does not keep them there; initial feature statistics do not standardize subsequent features. For a released table channel, let `M_c=max_v |T_vc|`. Convex interpolation yields

```
|g̃_c(u)| ≤ (M_c+|μ_c|)/s_c,
|∂g̃_c/∂u_1| ≤ (n−1)/(2s_c) · max_horizontal_edge |ΔT_c|.
```

Thus every finite released table has a computable bound, but the design supplies no training-independent constant for it. A checkerboard 2×2 table with entries ±1 has zero feature at calibration coordinate `(0,0)`; a floor scale .001 gives normalized value 1000 at a corner. This is a valid extreme fixture, not a prediction about the 16,384-row calibration. Initial normalization also does not preserve equal feature amplitudes between G and Fourier arms as G learns.

**Minimal repair.** Distinguish address, raw-table, normalized-feature, full-input and output ranges. Add per-block feature magnitude/scale-floor/adjacent-slope diagnostics, with calibration and checkpoint summaries for every arm, and a declared finite-value/range qualification policy before fitting. Record the deterministic per-release table bounds above. Existing cap/clamp monitoring should identify whether large feature or readout scale is responsible for saturation. Numerical failure or a changed normalization/clipping policy must create a new registered recipe. No globally bounded-input theorem, extra regularizer or guaranteed conditioning is demanded.

**Closure evidence.** A revised range statement and bounded diagnostic/qualification specification, with actual FP32 observations remaining future implementation gates. The conditional learned-Q arm needs its own address-gradient and near-zero-row audit; its `1e−8` rejection alone is not a modest gradient bound.

### R2-3 — Medium: complete the observer ledger before calling visitation cheap

**Evidence.** Proposal line 92 promises both distinct-positive-anchor and distinct-all-row counts, repeated event counts and per-cell source-region mixtures, then charges 348,160 integer vertex counters. Distinct positive and all-row counts require two logical banks, or one equivalent two-field structure: 696,320 counters. With int64 this is 5,570,560 bytes, plus two row bitsets (250,000 bytes for one million indexed rows). A separate repeated-count bank adds 2,785,280 bytes. Region mixtures can be larger and need a bounded representation. One million unique endpoint rows can cause up to 256 million vertex increments for the all-row bank alone; this is bounded, but not free. Repeated-event observation can be much more expensive unless aggregated from fixed addresses/event frequencies.

**Minimal repair.** Specify counter semantics/dtypes/overflow handling, positive-weight versus nominal-corner visitation, distinct endpoint universe, repeated-event aggregation, and a fixed bounded label/probe plan. Put observer buffers, work and compilation in the cost-only pilot. Because Q and events are identical across arms, a shared exposure producer can be charged once and attributed to all three. Model-specific gradient/feature diagnostics remain per arm. The implementation may use packed/vectorized operations; a literal 64-call Python sampling loop is a sketch, not a latency commitment.

**Closure evidence.** Corrected count/state ledger and prospective full-workload timing requirements, retaining the existing rule to defer or reduce a common registered horizon if the whole comparison cannot fit. Actual device timing is not required in this literature round.

### R2-4 — Low: ambient nullity is not a count of lost data dimensions

**Evidence.** Math line 15 correctly identifies Q's ambient nullspace, then says removing the bypass would impose “that large additional information loss.” With orthonormal rows its ambient nullity is exactly 1504. But t is the graph of H(x) together with x, so its intrinsic dimension is at most 768, and the finite source support may be much smaller. A projection can be injective on a one-dimensional support or a finite set despite its large ambient nullspace; the independent fixture demonstrates this.

**Minimal repair.** State rank at most 32 for the address path and distinguish ambient, on-support and local differential information loss. Do not quantify 1504 lost data degrees of freedom. Keep the full-input bypass: it remains a sound way to avoid forcing all distinctions through the projection.

**Closure evidence.** Corrected paragraph; no new experiment is needed.

## Capacity, serving and experiment audit

| Quantity | G | B_FF | D_FF |
|---|---:|---:|---:|
| New resident trainable parameters | 1,860,611 | 467,971 | 1,861,499 |
| Potentially active trainable parameters for one point | ≤468,995 | 467,971 | 1,861,499 |
| Grid scalars read per point | ≤1,024 | 0 | 0 |
| Dense MACs, including supplied parent and Q counts | 4,058,880 | 4,059,136 | 5,451,464 |
| FP32 new weights + gradients + two moments, bytes | 29,769,776 | 7,487,536 | 29,783,984 |

The active G total includes its entire 467,971-parameter head. Dense AdamW touches resident state regardless of sparse pointwise table participation. All parameter/MAC totals reproduce independently from the supplied parent count; I did not inspect a checkpoint to verify that inherited architecture. The 4 KiB lookup number is logical FP32 scalar reads, not measured traffic or complete training cost. Address/corner buffers, gradient accumulation, trigonometry, memory transfers and parent/source preparation remain outside the MAC columns. The claimed 25.5% dense-MAC reduction is correct and does not imply the 20% latency threshold.

The serving disclosure is unusually useful: 32D addresses alone cannot reproduce this decoder. Full t caching costs 6,144N bytes, while a fixed 3D endpoint costs 12N bytes before IDs/index. Each of two stored global views needs its coordinate payload/index unless inherited storage is reused and explicitly attributed. Cold load, source/PCA preparation, parent execution, complete point placement, bulk reference projection, index construction and view switching are distinct measured workloads. Per-point timing must not conceal reference construction or one-time field loading.

The roster contains three new fits, each with 80,000 successful updates and 16,384 events/update: 131,040,000 positive plus 1,179,680,000 negative events per arm, or **3,932,160,000 events over all three fits**. These totals are correct. Forward deduplication preserves event multiplicity. Parent A4M exposure, calibration rows, graph endpoints, source preprocessing and upstream encoder provenance must retain their union accounting; this is not a one-million-total-information experiment. There is no new latent warm producer to hide. Shared source events, negative rejection/false-negative accounting, kernel/clamp and successful-update cursor are well specified at design level; actual implementation/replay hashes remain prerequisites.

The 2.50-hour sum is correct, but is a ceiling forecast. It includes three fits and leaves only .35 GPU-stage hours for projection/scoring qualification; the actual evaluation/checkpoint schedule and the revised observer bill must fit it. CPU work has its own 12-core-hour initial ceiling. Dropping optional one-million-reference or window probes before mandatory controls is sensible. No result-dependent shortened horizon or dropped D_FF is acceptable. The 3–5-hour address-learning follow-up is a separate competing request, not an entitlement against the aggregate 48 hours.

The clean 65,536/262,144 reference tiers, complete ties, exposed-query uncertainty, broad recovery/tail metrics and separately defined relation-error endpoint are suitable for a first screen. The relation-error weights describe a different held-out objective from the sampler and are explicitly defined; that is acceptable. One fit per arm does not establish initialization/support robustness. Active short-prefix curves, reachability/clamp failure, missing support or incomplete controls must restrict negative conclusions as proposed. Freeze the exact contrast/interval and efficiency-workload rules before outcomes.

## Smallest discriminator and coordinator handoff

For the stated **package** question, retain the submitted three-fit G/B_FF/D_FF roster, one MONET native3D cell, shared event stream, and the two mandatory clean reference tiers. Make G–D_FF primary; publish B_FF and retained P even when they win. The first screen should answer whether projected tables improve unseen display recovery or complete-placement cost at near-equal resident parameters. It need not settle learned-versus-frozen feature causality, train Q, add SIREN, create charts or establish full-density success.

If the later claim specifically becomes “learning table values caused the benefit,” the economical next discriminator is G against its frozen initial tables with the same head, normalization and event budget. It could replace B_FF in a prospectively revised three-fit card; it should not silently expand this one. A perturbation that zeros trained levels is not that control.

Prefer R1 first because its repaired J/C/R_HX contrast answers the direct display-gradient question and permits compact-code serving. R2 is the stronger alternative when the portfolio wants to test local parameter allocation. Scores from independently specified R1/R2 cards are descriptive unless exposure, sampler, objective and work are aligned; no new cross-round head-to-head fit is required now.

**Handoff:** strongest insight is many resident coefficients with sparse pointwise use while retaining all H+x information. Most serious scientific uncertainty is whether projected sharing generalizes beyond marginally covered training locations; most concrete pre-registration repairs are the Fourier definition and full observer/range ledger. No family rejection follows from the counterexamples. Repair the four items, then consider the bounded alternative within the existing **48 GPU-stage-hour total**. This review authorizes no execution or allocation.
