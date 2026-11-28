# M1 R4 independent review: finite margin accounting

**Frozen 2026-10-30. Recommendation: retain the theory and conditionally select the saved-output analysis; no required design repair found.** This review does not admit numerical work, replace the coordinator's R1 breadth choice, or award an additional .15 hours. The researcher may reasonably prefer R3 for cost and interpretability while the coordinator prefers R1 for a distinct nonflat mechanism.

Reviewed proposal SHA256 `a165eae01e01cf4bf6fc24aae332664e85a18839ffb6b7131ea04a4892f46c2b`; math `b2ba66af5e7f01f13f0dfb1be3c7e72ba6eadc67a08d9002d6d5159388408376`; sources `6e34f60545a97e0d36a7cc3a9d5f560b7fea57f0024c6637fd560598b4c6da14`; manifest `57738694dadae1e64e3b75cd2321f361f7f551a7b1702b0199f73237b29b0f08`. All manifest-listed R4 artifacts match their hashes. Earlier reviews and submissions are preserved.

The actual proposal is an analysis of an already complete R3 comparison, not another map. It asks how much finite source-target recovery can be certified using sufficient hidden-distance and routing margins. Its persistent maps, sixteen fixed prototype IDs, common-U chart heads, frames, source inputs and serving APIs remain R3's. It measures native-router coverage separately from hidden and displayed recovery in common-U windows. It does not compose an unfitted native-router/head system, add a lookup service, or turn a hidden result into improved root replacement.

## Independent derivations and stable findings

### R4-1 — Verified: interval-box bounds include complete ties and every competitor

For a fixed eligible target, increasing its score or decreasing another score cannot improve its fractional cutoff inclusion. Set its score to U_n and every competitor to L_i. If A competitors are strictly below U_n and T equal it, the target's inclusion is exactly `clip((B−A)/(T+1),0,1)`. Reversing the endpoints gives the upper bound. This proves sharpness for each target over the independent interval box; it does not assert that simultaneous extrema for all targets correspond to one Euclidean embedding. The weighted sum remains a valid lower bound without that stronger claim.

I independently enumerated 1,000 three-reference interval boxes with integer endpoints 0–3 and budgets 0–3, checking 96,000 target/budget/realization cases using exact rational arithmetic. The lower and upper formulas attain the actual minima/maxima over each box, and the stated full-retrieval implication holds. See [receipt](round4-review-check.json). This differs from replaying the author's random fixture. It used one nice19 process, a 512 MiB address-space cap, a 10-second CPU cap, no GPU visibility and about .21 CPU seconds/16 MiB RSS.

The equality convention matters. With exact scores `[1,1]` at B1, each target has mass 1/2. Counting only strictly lower competitors in a full-recovery test would incorrectly certify both. The proposal correctly uses `L_i≤U_n` for its integer-budget full-recovery test and separates strict/equal counts for fractional inclusion. Population-fraction budgets must retain the inherited conversion to integer candidate counts; a continuous noninteger slot budget is not that full-recovery theorem.

Source boundary ties are also retained: the target list need not contain exactly fifteen records, although its fractional source mass sums to fifteen. Excluded source targets contribute zero, and all eligible references—not sampled negatives—enter the competitor counts. Appending references changes the certificate's population. No required repair.

### R4-2 — Verified: the R1 product bound is sound, with limited scope

For curvature −c, the exponential map's radial differential factor is one and its transverse factor is `S(√c r)=sinh(√c r)/(√c r)`. Put both chart logarithms in a tangent ball of radius `R=max(ρ_q,ρ_i)`. Integrating exp along their tangent segment gives `H≤S(√cR)‖Δlog‖`; integrating the nonexpanding log along the hyperbolic geodesic gives `‖Δlog‖≤H`. Parallel transport to one fixed orthonormal frame is an isometry. Adding the unchanged Euclidean contribution therefore gives

`E² + H²/S² ≤ ‖Δt‖² ≤ E² + H²`.

This uses the actual R1 factor units, with no extra curvature multiplier. Dividing by `E²+H²` gives the stated contribution-weighted ratio. The origin-radius cap supplies only prototype-centered radius at most eight; the bound must use every competitor's radius, not just a nearby positive's radius. No radius filter or native curved-window head is silently introduced.

The close-margin counterexample is credible precisely because even a distortion factor near one need not preserve ordering. R1's internal flattening factor and R3's change relative to u describe different transitions; neither alone compares source quality. The note expressly avoids that invalid comparison. No required repair.

### R4-3 — Verified: routing radii and the missing 3D lower bound are kept separate

For an arbitrary metric, each prototype distance changes by at most the query movement, so a winner/runner-up gap greater than twice that movement preserves the winner. For Euclidean coordinates, subtracting squared prototype distances produces the bisector affine inequality. Its distance from an interior query is the stated gap divided by twice the prototype separation; the nearest boundary is the minimum over all distinct prototype competitors.

The one-dimensional example `q=0; prototypes=1,1.1,−1.2` is decisive: the second-nearest prototype gives a boundary 1.05 away, while the third gives one .10 away. The general metric half-gap .05 is conservative. The exact all-bisector radius applies equally to U, bounded φ and free f. Deduplicating coincident centers by the existing fixed stable-ID rule preserves the real router's winner; nontrivial boundary ties have zero open stability radius. Native score error still needs its own qualification.

A 32→3 Jacobian has a kernel, so a lower bound on all open-set directions is unavailable. More concretely, with identity hidden coordinates, q=0, a=e1 and b=2e4, projection onto the first three axes changes distances 1,2 into 1,0. Fourteen closer references embed this into a top15 loss. This defeats a hidden-conditioning-to-display guarantee without rejecting useful maps on restricted finite populations.

The proposed finite-pair residual condition is valid: the reverse triangle inequality gives `‖AΔt‖−ε_q−ε_i`, and the nonzero row-space singular value supplies `σ_min‖PΔt‖`. A projection-residual premise is needed to replace that norm by a fraction of `‖Δt‖`. Rank deficiency or large residuals make the bound vacuous. Measuring the necessary residuals for every competitor is a finite diagnostic, not an unseen-input theorem. No required repair.

### R4-4 — Verified design boundary: native finite containment is not a global network certificate

The native protocol checks the actual FP64 score used by ranking against each computed interval. A failed containment widens to `[0,+∞]`; a tighter interval is used only after separate containment and intersection with the existing interval. Thus both interval families enclose the observed finite score set, even if the real-function theorem alone would not justify the rounded path. Nonfinite actual scores invalidate the profile. Integer cross-products protect rational cutoff comparisons, while rigorous aggregate labels require directed rounding of nonnegative sums/division.

This is a valid a posteriori certificate. It does not save retrieval computation, establish uniform tanh/encoder error, or qualify new records. Actual-score containment is substantive work and is correctly priced as such. The tightened-minus-worst lower bound is nonnegative by construction; a positive interval describes how informative the chosen certificate became, not improved geometry or an independent treatment effect. The free comparator's absent global bound is N/A, not a poor score. The proposal states these limitations, so no required repair is needed.

An optional implementation aid is to preserve a named fixture for the `[0,+∞]` fallback, complete source-boundary ties, and target-self subtraction in streamed counts. These are already implied by the specification and future qualification roster; this review does not require another current experiment or fit.

## Primary-source audit

I independently opened the primary papers and checked the relevant results:

- [Dyer, Vegter and Wintraecken, §3.2 Lemma8 and §3.3 equation14](https://link.springer.com/article/10.1007/s10711-015-0069-5) give the curvature comparison factors and the integrated differential argument. Constant negative curvature supports the specialized derivation above. Their triangulation conclusions are not imported.
- [Behrmann et al., Theorem1 and Lemma2](https://proceedings.mlr.press/v97/behrmann19a/behrmann19a.pdf) justify residual invertibility and forward/inverse bounds under a genuinely contractive residual branch. Their warning that finite power iteration can underestimate the norm supports retaining certified upper norms. Two .25 residual factors yield R3's `.75²` and `1.25²`; no source metric appears in this theorem.
- [Tsuzuku et al., §4.1 Propositions1–2](https://proceedings.neurips.cc/paper/2018/file/485843481a7edacbfce101ecb1e4d2a8-Paper.pdf) use a decision margin divided by a valid Lipschitz bound. They do not turn invariant membership into useful source coverage. The proposal's use is appropriately limited.
- [Dasgupta and Gupta, Theorem2.1](https://cseweb.ucsd.edu/~dasgupta/papers/jl.pdf) gives a sufficient dimension and squared-distance distortion on a fixed finite set. The square-root ratio in the neighbor-gap transfer is correct. A large sufficient dimension is not a necessary-dimension theorem, a trained-head qualification or an unlimited-arrival result.
- [Mishne et al., §§3–4](https://proceedings.mlr.press/v202/mishne23a/mishne23a.pdf) distinguishes coordinate representation and finite-precision behavior. It supplies no blanket exemption for this native tangent-input implementation. The proposal preserves that boundary.

## R4-5 — Cost and experiment audit: coherent request, affordability unproved

The ordinary saved-output analysis adds no optimizer updates. Its .15-hour request is `.03 qualification + .05 regeneration/export + .04 scores/counts + .03 reserve`. The standalone total is `1.80+.15=1.95`; exact E32-only reuse gives `1.35+.15=1.50`; .15 incremental requires the **complete** compatible R3 producer/operator/three-head/result roster. These are alternatives, not three commitments or free missing controls. R1 theoretical comparisons do not purchase an R1 fit.

The 512-query subset is fixed by a declared hash rule before outcomes and still uses the full reference population. All native coverage, three hidden-code, four displayed, and two interval-accounting profiles remain explicit. Existing severity/tail receipts keep their original query scope. The code arrays total 768 MB and four 3D exports total 48 MB before other buffers, compatible in principle with the declared 1.25 GiB scratch cap only if the required liveness schedule actually fits. Full regeneration, ties, exact rank scoring, source-target extraction, counters and report work must be measured; the dense arithmetic tally is not a time forecast.

The extra eight CPU-core hours, eight-GiB full host/device limits, 64-MiB retention, 24-hour analysis wall stop, parent/global ceilings and 1.25 forecast headroom are explicit. The first GPU probe is bounded by the stricter .03-hour local slot. A full-profile forecast failure leaves the card unadmitted; it cannot drop f or U-root. Treating this as a new shared/depth analysis requires explicit selection; treating it as a diagnostic requires fitting the remaining cumulative 15% diagnostic allowance. No current execution or extra allocation is authorized. No required design repair; complete measured cost/native qualification remains open.

## Decision and minimum next action

The strongest surviving insight is that useful guarantees require all-competitor margins at each actual transition, including eligibility and final emitted coordinates. An invertible hidden map alone supplies too little. The strongest remaining objection is practical: this finite certificate audit requires essentially the scores it explains, and its sufficient bounds may be uninformative. That is an empirical information-value question, not an invalid mathematical claim.

The smallest useful future study is the declared analysis **only if** the complete R3 package is independently selected and qualified, with its fixed query roster and all controls. There is no reason to fit R3 merely to obtain an attractive theorem, and no theorem here requires replacing the coordinator's R1 breadth choice. R1 and R3 remain different questions; native curved routing is still outside the R1 four-head initial comparison.

Required repairs: **none**. R4-1–R4-5 are stable reviewed findings and future gates, not hidden demands for new experiments. A short researcher response confirming this scope and preserved hashes is sufficient for independent closure. No GPU, corpus/model/checkpoint load, protected outcome, graph rebuild, runtime/queue edit or child agent was used. The only execution was the tiny exact-rational synthetic check and metadata hashing.
