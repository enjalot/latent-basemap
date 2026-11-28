# M1 independent adversarial review, round 1

**Recommendation: repair then test the minimal form.** The bounded Euclidean–hyperbolic code is a plausible inductive bias for a frozen router and a shared chart decoder. Its central geometric formulas are correct. The present experiment can compare three complete recipes, but it does not yet isolate the off-origin chart mechanism, and its inherited and local sampling objectives need an executable specification before admission. The spherical/attention extension should remain deferred.

This reviews [round1-proposal.md](../../tracks/m1-curved-geometry/round1-proposal.md), [math.md](../../tracks/m1-curved-geometry/math.md), [sources.md](../../tracks/m1-curved-geometry/sources.md), the submitted scalar checks and [round1-manifest.json](../../tracks/m1-curved-geometry/round1-manifest.json), frozen at **2026-10-30 03:22:06 UTC**. The proposal SHA256 is `c06319d5e79e3bf3b0197435661d29f18a6a78cfac3651fbe21beba4b702a152`; the five proposal/math/source/check file hashes independently matched the manifest. No other track draft informed this review.

The independent [arithmetic script](round1-independent-checks.py) and [results](round1-independent-results.json) are new reviewer artifacts. They use pure Python, CUDA hidden, the required thread limits, nice 19, a 512 MiB address-space ceiling and a ten-second CPU ceiling. They contain no corpus, checkpoint, learning or GPU work. Their FP32 results simulate rounded scalar operations and do not qualify any production kernel or autograd implementation.

## What is actually proposed

A pointwise network maps a canonical 768D embedding to 16 Euclidean coordinates and 16 bounded origin-tangent coordinates. The latter parameterize a hyperboloid of curvature −c. Source-pair losses train the hidden metric and a Euclidean 3D root. After freezing that encoder, sixteen prototypes chosen from common training IDs define persistent memberships. Each named chart applies an off-origin logarithm, parallel transports to a fixed orthonormal frame, and feeds the resulting 32D vector plus an 8D chart token to a shared 3D decoder. A training-only similarity transform supplies each chart's displayed frame.

The root satisfies contract **F**; the named charts satisfy contract **A**, conditional on a complete frozen routing/fallback policy. Inference needs the new embedding, a map version and, optionally, a named chart ID. Persistent state includes preprocessing/PCA, encoder, two decoders, curvature, sixteen prototypes, chart tokens, similarity transforms, membership/overlap rules and any radius thresholds. Stored record memberships and coordinates grow with the served population. No query-batch context, source-anchor lookup or layout optimization is required by the minimal mathematical definition. The full attention design also remains pointwise if its keys and values are genuinely frozen state.

Three paths must remain separate:

| Path | What can improve | What would establish it |
|---|---|---|
| Hidden supervision | The encoder learns a more useful representation; this can improve the root | Actual root/source scores and hidden diagnostics under matched training |
| Hidden metric used for routing | Fewer true neighbors are excluded at a specified payload | Full-source coverage at matched load; root coordinates can be held fixed |
| Off-origin chart coordinates | A finite shared decoder more easily produces useful local 3D geometry | Same frozen code, eligibility, decoder capacity and pair events, with and without that transform |

A root gain cannot be credited to an inference-time curved decoder: its input is the raw bounded tangent code. Better hidden ranks cannot substitute for Euclidean ranks in the published chart. The proposal makes both distinctions explicitly, which is a strength.

## Independent source audit

These are independently inspected primary works, not acceptance of the proposal's bibliography on trust. None establishes reusable MONET/OpenAlex 3D display quality.

| Source inspected | Exact claim checked and result | Boundary of the adaptation |
|---|---|---|
| [Ganea et al., Hyperbolic Neural Networks](https://papers.neurips.cc/paper/7780-hyperbolic-neural-networks.pdf), §2.3, Lemma 2/Eqs. 10–11; §3.2 after Eq. 26 | Exp/log are inverse maps. Compositions conjugated through one origin can collapse to a Euclidean composition. The proposal's cancellation warning is supported. | The paper uses Poincaré coordinate tangent vectors; the proposal correctly converts to orthonormal tangent units. Off-origin chart features are a new basemap adaptation, not a display guarantee from this paper. |
| [Chami et al., HGCN](https://arxiv.org/pdf/1910.12933), Proposition 3.2/Eq. 5; §4.5, Theorem 4.1 and Appendix B.2/Eq. 20 | With K=1/c, the submitted Lorentz exp/log formulas have the right scale. Scaling coordinates while changing K scales all intrinsic distances; a corresponding decoder change can preserve link reconstruction. | The scaling theorem assumes free embeddings, suitable decoder parameters and infinite precision. It does not show that c is redundant under this proposal's fixed kernel, cap and norm penalty. HGCN's graph-neighborhood information is also absent at M1 serving. |
| [Mishne et al., Numerical Stability](https://proceedings.mlr.press/v202/mishne23a/mishne23a.pdf), §3, Propositions 3.1–3.3; §4.1, Eqs. 6–7 and Remark 4.1 | The orthonormal Poincaré parameterization includes the factor 1/2; the matching Lorentz parameterization preserves origin distance. Representation limits and optimization behavior are distinct. | Tangent parameterization does not make arbitrary materialized Lorentz inner products or chart logs safe in FP32. The scalar origin-radius experiment in M1 is narrower than the needed off-origin qualification. |
| [Gu et al., mixed-curvature product spaces](https://scispace.com/pdf/learning-mixed-curvature-representations-in-product-spaces-2enawqzg2q.pdf), §2/Eq. 1; §3; §3.1/Eq. 2; Lemma 1 | Riemannian product squared distances add. Sectional curvature depends on the tangent plane; homogeneity does not disappear. The ring-of-trees construction explicitly uses an ℓ1 product. | The proposal correctly declines to transfer that construction to its ℓ2 product. The paper optimizes fitted coordinates against graph distances, rather than a source-free pointwise projector against the present sampled BCE objective. OpenReview challenged the browser; this author paper was inspected through the proposal's PDF mirror. |
| [Sala et al., Representation Tradeoffs](https://proceedings.mlr.press/v80/sala18a/sala18a.pdf), §§3.1–3.3, Proposition 3.1 | Low-distortion tree constructions involve a precision–dimension–path-length tradeoff. Arbitrarily low tree distortion is not a fixed-FP32 capacity guarantee. | The paper's fitted tree metric is not the existing embedding source metric, and neither its intrinsic ranks nor its tree construction establishes Euclidean screen ranks. |
| [Bachmann et al., Constant Curvature GCNs](https://proceedings.mlr.press/v119/bachmann20a/bachmann20a.pdf), §2, Theorems 2–3/Eqs. 4–8 | The signed-curvature formulas have a differentiable zero-curvature limit, with explicit exclusions for spherical singular cases. | This supports a carefully implemented optional extension, not a global nonsingular spherical tangent frame or a trained pointwise basemap result. |

I also inspected the official [HGCN hyperboloid implementation](https://raw.githubusercontent.com/HazyResearch/hgcn/master/manifolds/hyperboloid.py): `sqdist` clamps the acosh argument and caps squared distance at 50. The proposal is right not to adopt these guards invisibly. I did not independently audit CO-SNE; no review conclusion relies on it.

The local body count was checked against `latent-basemap/basemap/pumap/parametric_umap/models/mlp.py`. The objective audit additionally followed `core.py::_low_dim_qs` and the training loss at lines 2405–2479, `experiments/scale_explained_20261026/dose_fit.py::champion_config`, and `experiments/sandbox/image_map_pipeline.py::_CHAMPION_500K`, read only. This matters for R1: the inherited recipe is more specific than a generic UMAP BCE.

## Mathematics: what survives independent checking

Let α=−c⟨p,h⟩L and A=1−c⟨p,q⟩L. Since ⟨p,p⟩L=⟨h,h⟩L=−1/c,

\[
\langle h-\alpha p,h-\alpha p\rangle_L=(\alpha^2-1)/c.
\]

Multiplication by `acosh(α)/sqrt(α²−1)` therefore gives a log vector of norm `acosh(α)/sqrt(c)`, exactly the intrinsic distance. No extra √c belongs in the submitted log formula.

For a tangent u at p, set β=⟨q,u⟩L and

\[
u'=u+\frac{c\beta}{A}(p+q).
\]

Then ⟨q,p+q⟩L=−A/c, so ⟨q,u′⟩L=0. Also ⟨p+q,p+q⟩L=−2A/c and ⟨u,p+q⟩L=β; the two added terms in ⟨u′,u′⟩L cancel. Thus the submitted transport preserves tangent norm. At the origin its time component is zero and dropping that component supplies orthonormal Euclidean tangent coordinates. The sign and units are correct.

The independent 240-case FP64 check tested tangency, norm preservation, log-norm versus intrinsic distance, exp/log inversion and transport round trips. Its largest absolute residual was **5.81×10⁻¹⁴**. A separate 18-case finite-difference check of squared distance at coincidence recovered twice the pullback metric, with maximum relative error **3.27×10⁻¹⁰**. These validate the identities and units on synthetic inputs, not production gradients.

The hyperbolic polar metric is

\[
ds^2=dr^2+\left(\frac{\sinh(\sqrt c r)}{\sqrt c}\right)^2d\Omega^2.
\]

Relative to ordinary tangent polar coordinates, the exponential map's radial singular value is 1 and transverse singular value is `S(t)=sinh(t)/t`. Integrating the derivative along a straight tangent segment inside the radius-ρ ball gives the proposed upper bound. The globally nonexpanding hyperbolic logarithm gives the lower bound. The spherical lower bound additionally needs the stated convex safe ball. These are correct flattening bounds; they are neither a 32→3 embedding theorem nor a rank theorem.

An explicit **rank reversal even in a small chart** strengthens that last distinction. In H² of curvature −1, with chart prototype at the origin, take origin-tangent coordinates

\[
q=(0.4,0),\quad a=(0.39,0.08),\quad b=(0.482,0).
\]

All three lie within radius 0.5, where S=1.04219. The tangent display gives distances `q→a=0.08062258 < q→b=0.082`, while intrinsic distances are `q→a=0.08275477 > q→b=0.082`. This example needs no encoder error and no dimension loss: the 2D chart can be embedded exactly in the proposed 3D output. Fourteen closer points can turn it into a source15 cutoff error. A small distortion bound can still lose a tight neighbor when margins are small.

The proposal's scaling identity is also correct: with c′=c/σ² and tangent vectors multiplied by σ, distance multiplies by σ. The independent scalar residuals were zero to the printed precision. Fixed kernel units and a differentiable norm penalty remove the simplest exact compensation, but do not establish a uniquely inferred population curvature. Collinear origin-tangent pairs actually have **exactly** curvature-independent intrinsic distance, not merely a zero first-order curvature term.

Finally, differentiating the stated unclamped BCE gives `∂ℓ/∂d=2b(p−q)/d`, as written. The derivative of the inherited guarded/reweighted loss has additional factors; that implementation distinction is R1.

## Severity-ranked objections and repairs

### R1 — High: the effective training objective and local pair stream are not yet fixed

**Type:** experimental validity and implementation specification. **Location:** proposal §§3, 8; math §5.

Matching negative IDs does not, by itself, match their effective objective. The inherited champion uses the standard `umap` kernel with `a=1.9328`, `b=0.7905`, binary positive targets, `neg_tanh_gamma=4`, and `fneg_weight=1`. In `core.py`, the latter adds detached weights according to each model's current displayed distances relative to its batch p90 radius. Rank-window sampling has another negative-weight correction. The proposal removes adaptive rank sampling, but does not say whether the rank correction, fog weights and soft cap apply to the root, metric and chart losses, or how a Euclidean p90-radius rule extends to a product manifold. Its displayed derivative is for plain BCE before these changes.

The local phase is more underdetermined. `E[(i,k) in W_j]` could mean filtering the global stream, sampling a chart then a pair, sampling retained edges then a chart, or independently conditioning positives and negatives. These are different objectives and costs. In sixteen balanced windows, if all positives remain local, filtering a 10%-positive globally uniform stream retains only 1/16 of its negatives and raises positive prevalence to **64%**. Restoring the original count by rejecting global negatives instead costs sixteen candidate draws per accepted negative on average. Overlap can also duplicate negative events while only positive events receive the stated inverse-multiplicity correction.

**Repair:** give a branch-by-branch loss/sampler table: kernel and target mode; q guard; negative cap; rank correction; fog weighting or its explicit removal; reduction/normalization; source-edge weighting; chart-selection probability; accepted positive/negative ratio; overlap weights for both labels; update horizon; and RNG keys. For the cleanest primary mechanism test, use a prospectively registered fixed-weight loss in all new arms, or bind any adaptive weighting as an intentional part of the recipe rather than calling weighted event exposure matched. Specify local sampling without silently rebuilding source truth. Report per-chart local positive endpoint exposure; 95% coverage in the global stage does not certify that every chart learned local geometry.

**Closure evidence:** a compact synthetic event fixture must reproduce the written objective exactly, including overlap and a known-positive pair sampled in the negative role; show accepted event counts and weights under two different memberships. This is an admission prerequisite, not a demand for a corpus result during research.

### R2 — High: the “local geometry only” comparison does not identify off-origin flattening

**Type:** invalid mechanism attribution if interpreted as isolating the chart transform. **Location:** proposal §8, readout 2; math §2.

The common E32 windows do isolate candidate eligibility. However, the E32 and curved encoders were trained under different metric losses, and their chart features also differ. A curved-chart gain can therefore arise entirely from a better learned code, even if the off-origin log contributes nothing or harms it. The proposal says all three mechanisms need ablations; the card has no same-code chart ablation. Conversely, a loss on E32-selected windows would not reject the native curved-window pipeline.

**Repair:** on the **same frozen curved encoder**, prototype IDs, common windows, pair events and decoder initialization, fit the chart once with `PT Log_p(h)` and once with the ordinary tangent displacement `v−v_p`. Keep the Euclidean block and token unchanged. This adds a small decoder fit, not another body fit. A same-code radial-displacement feature can be a conditional later diagnostic. For routing, score the same frozen curved codes under the curved distance and an origin-tangent Euclidean distance; retain the three fresh-arm comparison to test total recipe utility. These conditional swaps and the fresh-arm comparison answer different questions.

Also construct the cheap balanced overview tree on the **fresh E32 root** using training-only calibration. The retained 4M-trained overview tree is useful context, but does not by itself distinguish a new hidden metric from a better partition rule at matched support.

**Closure evidence:** amend the contrast ledger to separate total encoder-plus-chart effect from the same-code log-transform effect; add explicit training and serving costs for the new decoder and tree. A matched same-code log gain would support the claimed chart bias. A tie would retain a possible hidden-supervision or routing benefit while removing the log operation from the explanation.

### R3 — High before execution: no qualified numerical path yet exists for the actual chart

**Type:** implementation risk, not a false geometric theorem. **Location:** proposal §§3, 7, 10; math §7.

The submitted script checks scalar polar distances, an angular derivative and extreme-radius rounding. It never evaluates the proposal's actual off-origin log or transport and does not check their backward pass. The cap is not enough to make materialized FP32 Lorentz inner products accurate near coincidence. In the independent scalar simulation, at c=1 and radius **3.9**, the rounded same-point α is `1.00006103515625`, giving a spurious direct-acosh distance **0.01104849**. The same value occurs for an angular separation 10⁻⁷, whose stable FP64 distance is **2.4691×10⁻⁶**. Four of 45 tested scalar pairs had α<1; twelve positive distances collapsed to α=1. These are witnesses against a naive implementation, not measured failures of an implementation that has not been written.

Clamping α to one can turn distinct records into identical chart features and zero gradients. Merely evaluating an already rounded ambient inner product in FP64 does not recover lost input precision. The cancellation-avoiding distance formula does not automatically stabilize `h−αp` or transport. The cap also has radial derivative `sech²(||a||/4)`, which vanishes toward saturation; its occupancy must accompany encoder gradient diagnostics.

**Repair:** specify where FP64 begins, how origin-tangent prototype state is stored/reconstructed, and stable coincidence/near-coincidence branches for distance squared, log, transport and curvature gradients. Qualify the same primitives intended for runtime, including c=.01/.25/1, c=0 control, the origin, antiparallel points, coincident points, separations spanning precision limits and points near the actual cap. Test norm/tangency/inverse identities, finite differences of the composed chart, finite forward/backward results and route/display tie incidence. Exact coincidence must not rely on a numerically incorrect `acosh` input. Any deliberate tolerance/clamp changes the tested function and needs an audit count.

**Closure evidence:** a tiny CPU qualification report for those primitives and analytic/finite-difference gradients, with numerical tolerances justified by input precision. My FP64 arithmetic check is an independent reference, not a substitute for that qualification. GPU throughput and batched parity can remain explicit future prerequisites.

### R4 — Medium: raw norm control plus the chosen radial warp does not isolate metric scale

**Type:** mechanism confound and incomplete regularizer specification. **Location:** proposal §§3, 6, 8; math §§5–6.

The radial control is the spatial part of the Lorentz exponential. For `w(v)=sinh(kr)v/(kr)`, its Jacobian has radial singular value `cosh(kr)` and transverse singular value `sinh(kr)/(kr)`. Hyperbolic Exp has intrinsic radial singular value **1**, with the same transverse singular value. At kr=4 these are 27.308 versus 1 radially, and 6.822 transversely. Thus the control is useful and deliberately different, but matching its raw tangent norm and scalar count does not match metric distances, radial conditioning or the balance between the E and H blocks. A win against this warp establishes a win against this particular warp, not against all radial/scale explanations.

The norm penalty is described as using training-only running moments, but its numerical targets, endpoint weighting, coefficient and differentiation are absent. Detached EMA statistics alone cannot send a gradient into the encoder. A simple differentiable choice would use `M=B⁻¹Σ||v_i||²` and `(M−m²)²`, whose derivative is `4(M−m²)v_i/B`, while using detached running statistics only for diagnostics. The target must be feasible under `||v||<4`.

**Repair:** state the penalty precisely and report each factor's contribution to pair distance, its gradient share, radius/angular distributions and c. Add a cheap fixed-code Euclidean block-scale router diagnostic, or strengthen the E32 arm with one learned bounded block-scale scalar in place of the curved arm's scalar, with all ranges prospectively fixed. A training-only fixed scalar calibration of factor distance units is another explicitly different control. Do not promise that any one such control makes learned c a physical or fully identifiable quantity. State whether the pseudocode's actual cap is `r<4`—as written, implying `sqrt(c)r<4sqrt(c)`—rather than a c-dependent intrinsic radius of `4/sqrt(c)`.

**Closure evidence:** exact scale-loss equations and gradients, a named scale alternative with no development tuning, and a narrowed interpretation of the radial comparison. No fourth full encoder fit is required merely to repair the claim.

### R5 — Medium: the useful chart regime and overlap margin have not been operationalized

**Type:** unresolved empirical assumption and incomplete routing contract. **Location:** proposal §§3, 6, 10; math §§4, 8.

The origin cap does not establish a small prototype-centered radius. At c=1, two allowed points with tangent coordinates ±3.9 along one axis have prototype distance **7.8** and the displayed flattening bound is **156.45**, not 6.82. The supremum under the written radius-4 cap is distance 8 and bound **186.31**. Sixteen prototypes have no demonstrated covering-radius property. This does not invalidate the conditional bound, which the proposal correctly states; it leaves its practical antecedent untested.

The rank-reversal example above shows why even the small-radius subset needs actual source-to-hidden-to-tangent-to-display diagnostics. No rank argument follows from a latent covariance spectrum alone, and the already acknowledged 32→3 rank obstruction remains. A useful low-dimensional relevant subspace, adequate encoder fidelity and sufficient neighbor margins are separate assumptions.

Finally, the nearest-prototype stability proof only certifies top-1 membership. For top-2 overlap, the relevant set margin is `d_(3)−d_(2)`, not `d_(2)−d_(1)`. A large primary margin can coexist with arbitrarily unstable secondary membership. The API exposes radius flags without defining their threshold or whether they change placement; an explicit user-selected distant chart also needs a declared behavior.

**Repair:** state whether minimal-model radius flags are diagnostics only or cause whole-view fallback. Fix any policy and thresholds on training/calibration, and report its excluded mass and payload. Measure hyperbolic prototype radii, S(t), edge-weighted/record-weighted radius tails, tangent 3D residuals and actual displayed recall, keeping each diagnostic's population explicit. Report both top-1 and top-2 gaps and their intrinsic perturbation certificates. If a query falls back to the root, rank every eligible reference in that same root view; do not silently mix individual fallback coordinates with another chart's candidates.

**Closure evidence:** complete routing/project pseudocode, the top-2 gap derivation, and a prospective radius/margin/display audit table. The present absence of a corpus covering-radius result is **not** a fatal objection; the future minimal experiment should measure it.

### R6 — Medium: complete-pipeline comparison and cost roster need reconciliation

**Type:** cost risk and comparator scope. **Location:** proposal §§5, 8–9.

The minimal parameter arithmetic is correct: **3,586,471 trainable scalars + 720 frozen prototype/frame scalars = 3,587,191**, before the explicitly omitted metadata. Dense arithmetic for one root and one chart is **7,163,392 multiply/add FLOPs**. The full scalar total **3,671,049** also adds correctly under the stated ambient-state convention. This is not the problem.

The forecast does not bind decoder successful updates, accepted local pair counts, or the exact projection/scoring roster. As written it needs three common-window decoders plus a native curved-window decoder, and R2 adds another decoder unless one is deferred. The E32 native decoder equals its common-window decoder; the radial native-window decoder does not. A complete curved A pipeline cannot be said to beat the radial A pipeline if only the curved one is trained on its native windows. Report that comparison as missing or fund its counterpart. Both the 1.5× training multiplier and the 0.30-hour aggregate chart allowance are forecasts requiring a cost-only pilot, especially if log/transport needs FP64.

A curved router coupled to the **fixed E32 root** is an informative diagnostic. If that combination becomes the proposed serving system, a new point generally needs two encoders, not the single-trunk latency/state in the M1 cost table. An encoder is not free just because the reference coordinates were precomputed. The single-trunk native M1 pipeline must be scored separately.

**Repair:** enumerate all fit/checkpoint/decoder/projection/score stages and retained artifacts before admission. Include accepted-pair sampling, caching, frame fitting, common-window and native-window heads, exact map scoring, failure reserve, and cold/warm serving. Store either intrinsic prototype coordinates and reconstruct at load, or count the extra 16 FP32 Lorentz time coordinates if cached; this is only 64 bytes but clarifies the state convention. Keep source/PCA preprocessing, record IDs, chart memberships and display caches outside the network-only subtotal but inside complete cost. Add the required scale/code-swap diagnostics inside the cap by deferring optional native-pipeline or sphere work if necessary.

**Closure evidence:** a stage table with explicit horizons and a rule that rejects/narrows the entire matched roster prospectively when the measured forecast exceeds its cap. The proposed **2.5 + 5 = 7.5 GPU-stage hours** is 15.6% of the entire **48-hour** portfolio; it is a possible conditional request, not a reserved allocation. Eight such full requests would total 60 hours. The existing language about portfolio competition is appropriate.

### R7 — Low for M1, blocking for its optional extension: spherical frame and control dimensions remain incomplete

**Type:** optional implementation and parameter-comparison risk. **Location:** proposal §4.

The spherical radius restriction around a prototype prevents a local log ambiguity, but does not by itself make parallel transport from that prototype to one shared origin unique. A prototype can be antipodal to the chosen origin even when all its local points are safe. Use a deterministic frozen tangent basis per prototype or an explicitly safe transport path. Define whether a failing query selects a root **view** and how failing references are excluded; pointwise substitution must not create an unscored mixture of frames.

The equal-head-width E65 control also has **65 local tangent coordinates**. With its 8D token and 32D attention value, its natural chart input is 105, compared with the curved model's 104; a `105→256` layer has 256 more weights. The proposed 97D root input can match, but every decoder is not automatically parameter-matched by matching the 65-output latent head.

**Repair/closure evidence:** a full dimension/state table for the actual Euclidean control and an explicit spherical-frame/fallback algorithm, or keep this extension outside both initial admission and any claimed result. The minimal E16×H16 experiment does not depend on resolving these optional details.

## Minimum discriminating future experiment

The cheapest useful research target is **whether curvature adds value beyond a pointwise learned code and a simple partition at the same candidate eligibility or payload**. It need not evaluate the full E32×H16×S16 model.

1. **Before admission:** close R1's exact loss/sampler specification and R3's tiny primitive qualification; fix cap units, norm targets, overlap/fallback policy and the stage roster. Preserve the proposed A1M support, common clean1M references, graph and family roles. The study is exploratory and cannot promote a replacement.
2. **Three encoder fits:** keep E32, E32-radial and E16×H16 under the same frozen pair-ID stream and newly explicit objective. Use the common schedule and checkpoints already proposed, with matched activation and body precision. Record successful and attempted updates, skips, distinct positive recipients, per-factor gradients and fixed-wall-time views. A changed sampler remains a new recipe, not an incumbent continuation.
3. **Routing readout:** compare native routers at the predeclared K/overlap settings and payload criterion. Also score curved codes with a flat/block-scale metric and the fresh E32 overview tree; these need no new body fits. Keep E32 root coordinates fixed for this diagnostic. Report C, excluded mass, payload distribution and routing margins; specify whether these extra readouts are descriptive or enlarge the multiplicity family.
4. **Fixed-eligibility chart readout:** train the three proposed shared decoders on the same E32 windows, plus the same-code curved-encoder tangent-displacement ablation from R2. Fix accepted local pair events and weights. Measure Euclidean display B15/B250/B2000 and fractional budgets, excluded versus eligible-but-missed mass, zero/inverse tails, severity, collisions, boundary cohorts and frame transitions. Measure radius and neighbor-margin conditions alongside the score, rather than replacing the score with them.
5. **Complete A pipeline only if its matched roster fits:** fit native-window decoders for curvature and the relevant strongest fresh control. If this cannot fit, the initial result concerns routing/common-window mechanisms; the full-pipeline question stays for the conditional follow-up. Do not take its cost allowance from a control after seeing quality.

The original four primary contrasts and paired family intervals are a reasonable start. A new primary same-code contrast must be included in the declared family; alternatively label it a secondary mechanistic diagnostic and keep its uncertainty conditional. Checkpoint and payload rules must stay fixed. Query-family intervals describe these fits, support, partition and references, not seed robustness. A second seed or OpenAlex transfer has to compete for the remaining portfolio allocation.

Interpret outcomes narrowly. A curved encoder whose ordinary tangent chart performs as well as its log chart supports a learned-code explanation, not off-origin flattening. A better curved router with no displayed gain supports an eligibility component only; its serving combination and cost still need evaluation. A hidden-metric gain alone is surrogate mismatch. A failed adequately exposed, numerically qualified comparison rejects this bounded recipe at its tested work, not hyperbolic models as a family. Radius/payload mismatch or unfinished learning curves should remain inconclusive rather than being converted into a negative.

## Local evidence and freshness

The current reports support the proposal's main causal distinctions: the 307-record ReLU collision is an activation failure; the old medium-model MONET dense B250 result is not the new small-body baseline; teacher coordinate consistency and source-neighborhood quality are different; window exclusion and local geometry have separate controls; and current exhaustive atlas insertion carries 192 MiB of source support plus measured lookup cost. The fitted CPU crowding experiments remain transductive evidence and do not prove a neural 3D impossibility result.

One freshness update should enter the revision. The [batch2 report](../../../basemap-universality-capacity/batch2/report.md), read at its **03:22:30 UTC** update, now contains OpenAlex full-work native3D B15 **+2.075 pp [1.851, 2.318]** and MONET serving-92,722,800 B250 **4.883%→8.451%**. These came after M1's recorded evidence snapshot and are not an error in the frozen original. They strengthen the descriptive native3D context; they do not change the need for the fresh matched M1 controls. No underlying protected outcomes were opened.

## Coordinator handoff

The strongest surviving idea is a compact, pointwise learned router plus named shared-decoder charts; it removes the existing atlas's source-anchor dependency and gives curvature a concrete, testable role. The most serious objection is that the effective sampled loss is not fully specified, while the proposed local comparison conflates representation learning with the off-origin log transform. The minimum repair is an exact loss/event specification and one same-code decoder ablation, preceded by real primitive qualification. The central geometry is valid; there is no family-wide mathematical rejection. Keep the initial 2.5-hour request conditional on measured admission, and the five-hour follow-up unallocated within the common 48-hour portfolio. Useful Euclidean learned windows can survive a negative curvature result.
