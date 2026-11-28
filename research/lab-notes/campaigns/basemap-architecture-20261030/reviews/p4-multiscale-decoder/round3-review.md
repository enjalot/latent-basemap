# P4 R3 independent adversarial review

**Recommendation: repair then conditionally test the existing three-arm card.** The rank-four field construction, compilation identity, full-input dense comparator and state accounting are coherent. I found no fatal mathematical error. Four scoped repairs remain: a numeric minimum for any shortened screen, interpretation of a table-irrelevant tie, an unambiguous record-selection frame, and the exact parent-inclusive byte threshold. None requires another mandatory fit. R1 remains the first P4 allocation; R3 is a useful alternative when fixed-window local geometry and coefficient sharing are the selected question.

Reviewed frozen proposal SHA256 `4caa4bb2bfd87f3cef7ce9dcda1ff28e2f5570a3f873bb19d5853e25ba10f916`, math `b4a4ae012178c94cfc1097449a6d055f8e05dc3768c1e8049452b72f9845585e`, sources `c9090a805cd947f00e87dc0a3a52c801d7fcf41a31f8e55d307ba1255806a92d`, and submission manifest `cdf28274758e5130cfc39bff83490b094bb5f87b6dcba15f2cbefa37a9459146`. See the [review freeze manifest](round3-review-manifest.json), [independent scalar checks](round3_independent_checks.py) and [receipt](round3-independent-checks.json). No other R3 track, corpus, model/checkpoint or protected outcome was read. Earlier reviews and the portfolio cost audit/closure remain unchanged.

## Actual mechanism and surviving value

The frozen native3D MONET parent supplies the overview, a 768D neck and a coordinate-only 16-leaf router. The new local functions additionally receive canonical x, so the standardized 1536D `t=[H,x]` is available to every fitted arm. A frozen 16D projection, chart moments and arctangent define eight two-dimensional address planes. S mixes four multiresolution table banks into each chart; I learns every chart table separately; D has a shared trunk plus independent 46-hidden-unit local heads, each with a direct full-input bypass. All use the same fixed eligibility and local source objective.

This is contract A: persistent named detail views plus an unchanged parent, with no sibling overlap, candidate union or arrival-time fit. It does **not** train a better coarse representation or router. Its defensible mechanism is a lower-dimensional parameterization of chart-specific fields, potentially useful when chart patterns are reusable. Local standardization can allocate resolution within projected chart ranges. Both are hypotheses about allocation/regularization; neither removes projected aliasing, establishes semantic correspondence or proves joint support.

The proposal correctly identifies its strongest deployment limitation: linear basis mixing can be compiled away. For the canonical compiled release, there is no indispensable dynamic hypernetwork computation. A smaller fitted coefficient file can coexist with larger one-chart resident state. This is a useful result even if the field never wins on source recovery.

## Independent primary-source checks

- **ACORN:** §3.2, Equations 1–3, generates a feature grid from a block index and then interpolates/decodes many local queries. §3.3, Equations 7–9, instead makes partition refinement an error-driven, budget-constrained discrete optimization. R3 imports grid reuse while freezing its router; that distinction is correct. ACORN's physical blocks and learned partition do not establish correspondence between standardized semantic charts. Its §7 also does not guarantee cross-block continuity. [Primary paper](https://arxiv.org/html/2105.02788v1).
- **TensoRF:** §4.3, Equations 11–14, especially Equation 12, evaluates multilinearly interpolated tensor factors without first reconstructing all voxel corners. This supports the computational precedent, while R3's chart-mode matrix identity follows directly from linearity. TensoRF uses known spatial axes, a rendering objective, separate factor/decoder learning rates, regularization and progressive upsampling (§§4.4–5). Its empirical results do not transfer to this fixed-grid local pair-loss recipe. [Primary paper](https://arxiv.org/html/2203.09517v1).
- **KiloNeRF:** §§3.3–3.5 describe teacher distillation, later image fine-tuning, occupancy/sampling work and grouped evaluation of many local MLPs. The explicit warning that naive execution can be slower supports pricing D's grouping and paging rather than inferring speed from small heads. R3 does not claim those teacher or occupancy producers exist. Its dense control is a fair full-information architectural alternative, not a reproduction of KiloNeRF. [Primary paper](https://arxiv.org/html/2103.13744v1).
- **Local Implicit Grids:** §3.3, Equations 2–3, blends decoded scalar values in overlapping cells of one physical frame; §3.4, Equation 4, optimizes latent codes from observations at inference. Those assumptions are absent here. R3 appropriately claims neither smooth sibling transitions nor per-arrival optimization. [Primary paper](https://arxiv.org/html/2003.08981v1).

The source ledger is materially accurate. None of these sources supplies a semantic low-rank-chart guarantee. No paper performance number was used as a cost estimate in this review.

## Mathematics and a stronger attribution counterexample

For `T=AB`, `A_cr=.5 tanh(E_cr)`, flattening each chart's table gives rank at most four. This is a statement about raw table coefficients. Per-chart feature normalization, nonlinear decoding and the full `t` bypass prevent interpreting it as a rank-four bound on final local geometry. The proposal already respects that distinction.

With `G=∂L/∂T`, direct differentiation gives `∂L/∂B=AᵀG` and `∂L/∂E=.5 sech²(E) ⊙ (GBᵀ)`. The stated basis kernel is correct: cross-chart coupling contains `A_c·A_d`, multiplied by interpolation overlap and decoder/normalization Jacobians. Individual cross-chart terms can be negative even though the complete Jacobian Gram matrix is positive semidefinite. The compiler commutes with interpolation in real arithmetic; frozen normalization afterward does not invalidate that identity. Backend bit parity still needs the chosen compiled path.

The independent fixture extends the rank-five witness. At the feasible rank-four approximation `AB=diag(1,1,1,1,0)` to `I₅`, both factor gradients vanish for squared feature error, while an independent-table step of size .1 lowers loss from .5 to .405. A separate two-chart example has opposite coefficient rows and zero bases: both factor gradients vanish for the **feasible rank-one** target `(1,1)`. These are exact scalar illustrations of parameterization effects, not predictions for the registered random initialization or full neural decoder. Equal initial S/I functions do not match optimization geometry; dense AdamW decay on E and B also differs from decay on T.

The strongest attribution counterexample is simpler. Let every shared-hidden weight multiplying `g` be zero. The leaky network can still exactly transmit raw input using

`(LeakyReLU(x)-LeakyReLU(-x))/1.1 = x`.

Every possible S/I table bank then yields the same displayed geometry. S can satisfy noninferiority with 57.7% fewer new weights without demonstrating that shared fields encode useful detail. Even **nonzero** functional field dependence is insufficient: a chart-constant feature can translate every point by the same vector, changing coordinates and feature Jacobians while preserving all pair distances. The fixture verifies both cases exactly. This is an identification limit, not an argument to remove the full-information bypass.

The range and interpolation bounds in the math note are valid under their stated assumptions. Bounded addresses/coefficient values do not bound learned bases, standardized full input or future output; the finite-release scans and floor-amplification diagnostics remain necessary. The `4ε` neighbor/distractor margin condition follows from two endpoint errors per distance and is sufficient, not a tie guarantee. The negative pair loss has zero coordinate gradient at an exact collision despite epsilon regularization; its gradients can also become large near that scale. Nonfinite stopping and collision/gradient diagnostics are meaningful qualifications, not evidence that optimization will succeed.

## Stable objections and minimum repairs

### R3-1 — Medium: shortened scientific exposure is still an arbitrary integer

**Evidence.** The card specifies 80K updates but allows a common shorter resource-limited horizon without a numerical minimum. The new [root admission contract](../../admission-and-budget.md) explicitly requires R3 cards to bind their own floor. Reaching .999 of positive-degree anchors checks coverage; it does not define an adequate optimization prefix. The original 40K/80K observations and observer rebuilds also need a definite schedule if the horizon changes.

**Minimal repair.** Keep 80K as this version's minimum, or freeze a finite alternative ladder with a stated exposure rationale and matching observation/observer schedule before any quality. If no complete endpoint fits, defer all three arms. No arm, source-input path or decisive scorer is removed. This blocks only an unspecified shortened screen, not the stated 80K card.

**Closure evidence.** An explicit numeric floor/ladder in the revision and manifest, with the no-admission disposition and unchanged LR horizon. No new fit is requested.

### R3-2 — Medium: a neutral result does not identify a useful sharing prior

**Evidence.** The card says `S≈I≈D` can leave a “compression-prior finding.” The bypass and chart-translation counterexamples show that no-harm source recovery plus coefficient reduction can occur without useful field geometry or beneficial transfer. Occupancy, nonzero coefficients, parameter gradients and output sensitivity do not individually close this inference. I contains every S table state, but a successful whole package need not use that branch.

**Minimal repair.** Label a neutral outcome a retained-utility package/coefficient-redundancy result, leaving useful field contribution and cross-chart transfer unresolved. Preserve the full-input control. Existing calibration passes may report functional branch sensitivity, clearly as a dependence diagnostic. If a stronger geometry attribution is desired later, predeclare a frozen field-clamp/removal function and score both its queries **and references** under the same eligibility, charging its full projection/scoring work. That is optional scoped follow-up; it is not a fourth mandatory fit or a requirement to enlarge this first screen.

**Closure evidence.** Corrected decision language separating package retention, field dependence, field geometry and sharing causality; any optional intervention names its global function and cost rather than combining clamped queries with ordinary references.

### R3-3 — Medium: the region-record selector lacks a coordinate-frame predicate

**Evidence.** `select_region(box3d,release)` explicitly uses a root-coordinate box. `select_records(box3d,view,...)` then names placed-record index results without specifying whether the same box is tested against P coordinates or the selected local coordinates. Those can select different records. Also, leaf regions include strict `>` faces; intersecting their closed bounding-box approximations can return an extra view for a degenerate box exactly on a split. The scalar fixture demonstrates both ambiguities. Point routing is already well specified and need not change.

**Minimal repair.** Define the exact record predicate. For example, a root-box request selects `{i:P(i)∈box and c(i)=view}` and returns local coordinates, while a local-box request is a separate explicitly tagged frame/API. It is also valid to support only one of these. Bind box open/closed faces and exact halfspace intersection, including a point box on a split. Keep population revision, eligibility/fallback and no-union semantics explicit.

**Closure evidence.** A precise frame-tagged predicate and a tiny boundary/translation fixture, plus future index-versus-scalar parity qualification. No corpus test is needed now.

### R3-4 — Low: the complete-weight threshold has a definite ceiling

**Evidence.** The quoted counts are correct, but the parent-inclusive FP32 weight saving is

`(1,811,459-767,043)/(3,546,371+1,811,459) = 19.493265%`.

Equal additional Q/statistics/tree/preprocessing bytes make this fraction smaller. Under this accounting it is necessarily below the default 20% complete-byte criterion, rather than merely something that “can” be below it. The declared one-chart resident mode is also larger for S: 3,416,332 versus 2,023,436 new bytes for I, before common state. These do not preclude a quality gain or measured work advantage.

**Minimal repair.** State the exact upper bound and distinguish a new-coefficient compression result from an admitted complete-byte system win. Retain the quality route and any honestly measured work route, without assuming they will succeed. A different serialization/compression plan needs its own matched artifact accounting.

**Closure evidence.** Revised threshold language and complete-state denominators in the result table. No architectural change or extra fit is required.

## Controls, events, serving and full cost audit

S/I are a nested representation comparison with byte-matched initial effective tables and decoder; later factorization, regularization and optimization differ. D differs by only 851 new parameters from I and sees the same `H+x`, address, chart and local-event information. Its extra hidden depth and Fourier basis are disclosed package differences. There is no need to add a constant-chart control to this particular question. Parent-in-window scores separate filtering from newly fitted geometry, but do not isolate chart conditioning by themselves.

The local positive sampler has the correct fixed-parameter mass: `(1/A)(w_ij/d_i)(A d_i/W)=w_ij/W`. Independent negatives retain zero contribution for empty allowed sets rather than changing the anchor law. Future qualification must implement the exact exclusion set and empty-set detection, budget rejection attempts/index construction, preserve successful-event replay, and apply the declared dense optimizer policy even for unused chart values. Coverage, retained degree/mass, graph-zero rows and negative-empty mass remain distinct. The 4M parent and upstream exposure are attributed; A1M graph endpoints outside the declared row universe correctly block producer qualification.

Parameter counts, table counts, optimizer-state bytes, compiler MACs and one-chart paging figures reconcile. `G0=8*2*(8²+16²+32²+64²)=87,040`. The common parent and full-input work are correctly not free. At 80K, each arm attempts 491.52M pair events and up to 983.04M endpoint appearances before reuse. Potential observer support is not a nonzero-gradient count. The stated 216,361,168-byte observer/calibration allowance reconciles and correctly excludes source/graph/model/evaluator memory. The two support rebuilds can perform 768M chart-bank additions in aggregate. These are counts, not runtime measurements.

The mandatory final scorer roster is **ten profiles**: S, I, D, filtered parent and global parent at each of two reference tiers. It requires four coordinate functions per tier; filtered/global parent can share identical coordinates but have different eligibility/rank profiles. Before earned parent/subset reuse this is 1,310,720 reference-row function evaluations, plus queries and diagnostics. A deliberately loose full-scan ceiling is 6.711B geometric query/reference opportunities; eligibility indexes can reduce actual work. Exact truth, complete ties, inverse tails, severity gathers and intervals still need a measured algorithm. The nine calibration passes are diagnostics, not nine extra full-reference profiles. No 40K full-reference or optional1M pass should be silently added.

The 2.50h stage ceilings sum correctly, and `1.25*nominal_complete_work+.20<=2.50` limits nominal nonreserve work to 1.84h. Neither that arithmetic nor the small weight files proves admission. Qualify parent/H recomputation, grouping, compilation/backward, exact sampler/index work, shared observer production, cold/warm paging, peak lifetime overlap and all ten profiles under the root bounded-pilot contract. The .15h producer credit is legitimate only for the exact complete available producer, with one owner and paid loading/checking. Required checkpoint/receipt retention must fit 512 MiB, reconstructed scratch 2 GiB, full host/device 8 GiB and the stricter aggregate/destination limits. No old-campaign cleanup or unverified truth reuse is assumed.

The noninferiority margins and fixed C are appropriate. Before admission, the selected scorer manifest still must resolve natural-query weights, the simultaneous query-family interval producer, supported cohorts, exact clipped budgets and the zero-control/no-eligible-candidate rule for relative p95 severity. These are implementation/estimand bindings already required by the card and root contract. One fit per arm, two modest reference tiers and an active short LR prefix support scoped exploratory findings only.

## Smallest discriminating test and coordinator handoff

After the four repairs, keep **one source, the three stated fits, one fixed tree and 80K minimum**, with the final two-tier ten-profile roster. S versus I asks whether the factorized package retains local source recovery with fewer fitted coefficients; S versus D protects against a simpler full-input local decoder explaining the useful result. The unchanged parent scores preserve the routing-versus-geometry decomposition. Do not add a rank sweep, another seed, learned router, constant-chart fit or1M density pass to this first card. A tiny synthetic stationary example is a qualification aid, not a replacement for this source test.

The strongest insight is the exact distinction between coefficient compression and deployed compiled/paged state. The most serious attribution limit is that useful whole-model recovery need not use the field branch. The minimum numerical experiment remains the submitted three-arm comparison after scoped repairs, subject to full measured cost. R3 can occupy P4's 2.50h replacement envelope if admitted; it receives no additional tranche from the 48h program. Prefer R1 first; select R3 when local-window allocation is a distinct portfolio priority. A useful dense-local result survives even if shared fields lose.
