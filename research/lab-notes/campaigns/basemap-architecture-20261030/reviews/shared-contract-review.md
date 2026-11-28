# Independent audit of the shared comparison and navigation contracts

**Disposition:** retain these contracts with the clarifications below. They correctly separate architecture, training, eligibility, persistence and utility, and explicitly make the causal controls a menu rather than a universal roster. No finding requires a new GPU fit to repair the shared documents. S1–S3 block only the affected interpretation or capability claim if left ambiguous; they do not block the minimal point-selected A experiment. S4–S6 are bounded design improvements, not portfolio admission gates.

Reviewed October 30, 2026, approximately 04:10 UTC: [comparison-contract.md](../comparison-contract.md), [navigation-contract.md](../navigation-contract.md), and the relevant calculations/contrast table in [density-and-capacity.md](../density-and-capacity.md). No other track draft or revision was read. The existing P1 review is unchanged. No GPU, corpus/model load, new graph, protected outcome, queue or controller access occurred.

## Findings

### S1 — High, conditional interpretation blocker: fixed router is not sufficient for exactly fixed coverage

The comparison contract says, “A fixed-router contrast should reproduce the same C exactly under the registered arithmetic.” The useful invariant is narrower:

`C_q = Σ_j w(q,j) 1[j ∈ V(q)]`

is identical when the query/reference identities, full-source truth weights and eligibility sets are all identical. Freezing router parameters alone does not fix eligibility when its encoder/preprocessing changes. Freezing the *entire* membership function still does not fix C across density tiers, because the eligible reference roster and current source truth change.

A simple density witness: an initial reference population has 15 true neighbors of q, all admitted to q's chart. Insert 15 closer records assigned to another chart. The frozen router and every old coordinate are unchanged, but current source15 coverage falls from one to zero. Original-target coverage remains one. This is exactly why the density note's two target definitions are useful.

**Repair:** replace the sentence with: “For a geometry-only contrast with identical query/reference identities, full-source truth and frozen eligibility sets, C must reproduce exactly. Freezing memberships includes every upstream transformation used by the membership rule. Density comparisons can change current-neighbor C even under a frozen release.”

In the density table, the routing row can say “measure C before changing geometry; optionally score unchanged overview coordinates within each candidate's memberships.” C itself does not require a local projector. Requiring a common chart decoder across incompatible chart-ID systems would unnecessarily prevent a clean routing-only test.

**Closure:** revised invariant and table wording. This is a reporting/specification repair, not another control fit.

### S2 — Medium, conditional API blocker: region selection must disclose population/index dependence

The navigation table permits reading placed-record indexes, but `select_region(rectangle, release)` shows no population/index input. A deterministic rule can choose different views after records arrive even when the release is unchanged. For example, selecting the chart containing the most currently visible records changes when additional records alter that count. Freezing the *policy* does not freeze its answer over a changing index.

That behavior is compatible with persistent coordinates and may be desirable. It should not be hidden, nor should an unnecessarily strong selector-invariance requirement prohibit it.

**Repair:** distinguish two valid policies:

- Registry-only selection: `select_region(rectangle, release)` depends only on immutable release metadata and gives the same view list for the same rectangle.
- Population-aware selection: `select_region(rectangle, release, population_revision)` also depends on a declared placed-record/index snapshot; return that revision with the result. Coordinates remain persistent while the selection can evolve.

Likewise, say the release freezes the **membership function/policy**, not a complete membership roster containing every future record. A population revision is not a new geometry release unless the coordinate functions actually change.

**Closure:** the API exposes the dependency, or declares a registry-only policy. Point-selected views need no region-selector implementation to pass their narrower contract.

### S3 — Medium, conditional metric blocker: cross-chart displacement needs a common frame and admissible correspondences

The navigation audit asks for canonical endpoint displacement at a switch. Subtracting canonical coordinates from unrelated named frames has no gauge-independent meaning, and 2D-to-3D subtraction is not defined. A fixed release makes each coordinate persistent, but does not make the frames commensurate. Similarly, a top-one partition has no admissible same-record overlap: evaluating a record in another chart is outside its serving membership unless the API explicitly allows that diagnostic.

The contract already notes that a nonlinear point transition is not necessarily a camera transform. Extend that distinction to the score definition.

**Repair:** register three separate measurements where applicable:

1. Canonical within-view fidelity, eligibility and appearance/disappearance.
2. Shared-ID transition residual on admissible overlap, after a training-fitted, frozen transition and with a specified scale-invariant normalization; use heldout overlap IDs for assessment and declare zero-radius/ill-conditioned cases.
3. User-visible motion under an explicit camera/common-display-frame mapping. For different dimensions or no such mapping, report the discrete change and source-neighbor turnover, with displacement N/A.

Native frame movement can remain informative when its coordinate/display convention is fixed. It should not be treated as a universal seam metric. No-overlap cases should be N/A, not zero or an automatic failure.

**Closure:** a short metric-applicability rule. This preserves the contract's useful permission for point-selected named views without seamless pan.

### S4 — Medium, optional budget clarification: “sufficiently capable post-hoc transition” must be bounded by the claim

The overlap-training row requires comparison with independent charts and a “sufficiently capable” post-hoc transition. This is a good warning against defeating a deliberately weak affine control. As an unbounded requirement, however, it can become an endless transition-model search within a 48-hour portfolio. A flexible map can also fit finite correspondences without supplying stable unseen navigation or a useful camera transform.

**Repair:** state that each card names one prospective post-hoc family, input interface, training correspondences, regularization/conditioning constraints and work cap. Both sides must have the same available information for the claimed operation. Evaluate the post-hoc fit on heldout correspondences. A bounded affine control supports “better than this affine transition”; a claim of advantage beyond nonlinear post-hoc alignment needs the additional chosen nonlinear control. It does not need to exclude every possible transition family.

Use the same rule elsewhere: matched parameter count, active FLOPs and GPU time are different controls, and the primary comparison should choose the relevant one rather than requiring three complete rosters. “Graph-free counterpart” should mean removing the specified graph intervention while preserving shared upstream information, not removing every inherited graph-supervised feature.

**Closure:** scope the control family in the shared wording; individual cards then bind it. This requires no new mandatory fit beyond the comparator already needed for the chosen primary question.

### S5 — Low, optional information-ledger clarification: unknown upstream exposure should remain unknown

The “distinct information exposed” item asks for the union of encoder/PCA fitting, parent support and downstream exposures. That is correct when identities are available. Complete upstream encoder training identities may be unavailable, and partial provenance should not make every otherwise valid basemap experiment inadmissible.

**Repair:** require an exact known-role union for the current basemap/PCA/router/teacher information where manifests exist, plus a separate inherited-exposure ledger for known counts, provenance and unknown identity overlap. Record shared upstream dependencies once in cost accounting and attribute them to every descendant. Never claim encoder-unseen evaluation from basemap-family exclusion alone. Do not add mutually overlapping counts as though they were a distinct union.

**Closure:** permit explicit unknowns while narrowing unseen claims. This is disclosure, not a request to reconstruct unavailable pretraining data.

### S6 — Low, optional mathematical precision: the projection heuristic needs a regular projected density too

The exponent `B_competition ≍ k^(d/m) N^(1−d/m)` is a reasonable scoped projection calculation. Source-local uniformity supplies `r_k ≍ (k/N)^(1/m)`, but the next step also needs a finite positive, locally regular density for the projected population at the query image. Source-local regularity alone does not control all other points along the projection fiber. The nonlinear paragraph already mentions regular image density; make that assumption explicit in the projection setup as well.

Under densities `ρ_m` and `ρ_d`, the more explicit heuristic is

`B ≍ N ρ_d V_d c^d [k/(N ρ_m V_m)]^(d/m)`,

where c describes a typical angular projection factor. Fixed m,d and nondegenerate constants give the displayed exponent. This remains a typical-scale argument, not an exact rank expectation or a corpus law.

I independently checked the cited [Facco et al. primary article, Results equations (1)–(7), and its scale-dependent-dimension discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610237/). Its neighbor-shell derivation assumes locally constant density, and its interpretation changes with neighborhood scale. It supports the caution about plugging a finite-sample estimate into a universal law; it does not establish the projection competition exponent itself.

**Closure:** add projected-density regularity and label constants/query conditioning as already intended. No new synthetic run is needed.

## Mathematics and denominators that are already correct

The full-reference truth denominator, independent source/map tie convention, `R≤C`, and decomposition `1−R=(1−C)+(C−R)` are correct. Leaving `R/C` undefined at C=0 is correct. Fixed fractional budgets must use full R, with actual clipped budgets and window sizes reported. Conditional-mean recall and the ratio of summed masses are different estimands; if both are reported, label them separately.

The weighted-mean statement in the navigation note is correct: differentiating `Σ_i a_ic ||p_i−m_c||²` gives `m_c=Σ_i a_ic p_i/Σ_i a_ic` for positive chart mass. Empty-chart centers are undefined. The source smoothness energy admits constant assignments as a degenerate minimum, which the note properly leaves to the separate balance/confidence design. Neither loss proves hard chart connectedness or selective footprints.

The coordinate-error bound is also correct. With per-point errors at most ε in a common frame, a pair distance changes by at most 2ε, and the difference of two candidate distances changes by at most 4ε. An ideal gap greater than 4ε is a sufficient ordering condition. Coordinate MSE does not give that uniform bound, as the note states.

The separation between pointwise coordinate persistence, discontinuous default selection and actual perturbation robustness is sound. Fixed-memory attention or fixed-step per-record optimization can satisfy F; the contract properly avoids disqualifying them merely because their internal computations are elaborate. Updated arrival geometry still needs a separate T interpretation.

## Budget and admission conclusion

The explicit menu is the strongest protection against mandatory-control inflation. Keep it prominent. A card should choose one primary mechanism question, its decisive comparator, its complete existing-truth profile and its cost forecast. Feature/dimension/conditioning/sharing/overlap/seed questions need not all be answered by the same first screen. A useful package result can proceed with component attribution unresolved.

Navigation geometry non-inferiority is appropriate for the specific claim “navigation improved while fidelity was retained.” It should not be read as a prerequisite for observing a navigation mechanism or reporting a navigation-versus-geometry tradeoff. If retention intervals are inconclusive, report that uncertainty without turning it into a family rejection or demanding an unbudgeted precision expansion.

The current notes correctly avoid requiring a product build, a new large graph, full-catalog projection or an exhaustive density/capacity grid. Preserve those limits. The final research report can close on its dated evidence snapshot; refreshing baselines after the active campaign finishes belongs to future execution admission, not an extension of this bounded research loop.

**Recommended repairs:** apply S1–S3 before treating their statements as validity gates; bound S4 before admitting an overlap-attribution card; adopt S5–S6 as inexpensive clarifications. No new GPU allocation is recommended by this audit.

Reviewed hashes: comparison `897ae8bfc5d9c9d4424e27b3f00e98911023c6fa35264ee88819186f2addc052`; navigation `0ae5d0c86576f1743e6ca4d8802e50c552703551eccbdc38749ee7016f5934fa`; density `90162ab8c6baf50aa79f066cb82ff3d298f18d471762206f133224366dd44ee6`.
