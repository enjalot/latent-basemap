# M4 round 1 adversarial review

Frozen 2026-10-30 03:49 UTC. Preserve this review when recording the researcher response and closure.

**Recommendation: repair then test the minimal form.** The useful idea is a frozen collection of named local maps, with a separate pointwise 32D representation and explicit same-record correspondences. The submission does not need a covering-space interpretation to justify that experiment. Its primary seam criterion needs repair before it can discriminate useful coupling from coordinate shrinkage. The proposed flow also has a stronger restriction than the text identifies: its Jacobian determinant is spatially constant.

Reviewed the frozen [proposal](../../tracks/m4-covering-atlas/round1-proposal.md), [math](../../tracks/m4-covering-atlas/math.md), [source ledger](../../tracks/m4-covering-atlas/sources.md), and both tiny-check receipts. No other researcher draft was read. The proposal SHA256 is `9893d9dc5ea48c41c786b24932d21b5d1710d793019e778a061b582e0141feb6`; math is `82a5f63efdbc90c2f3e7716b4f0de8a991375541a7af59e5d5e56205a8722517`; source ledger is `c3c040bd574197e82acf99b90f8a5f846dac92743fe2f300c1b6c8b87065c972`.

This is a design review. No GPU, trained model, corpus array, protected outcome, source-neighbor reconstruction, queue or controller was used. Independent standard-library algebra is in [review_checks.py](review_checks.py) and [review-checks.json](review-checks.json). It ran once at nice 19, with the five specified environment settings, one process, a 256 MiB address-space limit and 12,756 KiB measured peak resident memory. These checks establish mathematical counterexamples and accounting, not corpus quality.

**What is actually proposed, and what survives.**

For a preprocessed 768-vector, the system evaluates an inherited frozen 2D overview, uses a frozen overview tree to select an owner and at most two extra chart memberships, evaluates a separate `768→…→32` body, and returns a `32→128→d` local head for each requested eligible chart. The input, requested chart and atlas version determine the output. Reference insertion adds cached records and postings; it does not redefine existing coordinates. That is a valid A contract alongside the retained F overview, assuming the promised numerical parity qualification passes. It is not a T arrival optimization.

Canonical placement and Euclidean ranking do not use transitions at inference. Transitions affect local coordinates only through their training gradients and support a separate navigation/correspondence operation. Once the heads are frozen, deleting all transition weights leaves every canonical endpoint and every within-chart ranking unchanged. Thus the scientific question is whether this particular compatibility regularizer improves the tradeoff between local source geometry and correspondence error. It is not whether covering topology improves a global Euclidean map.

The strongest feature is the explicit I/P-flow/A comparison: the same hidden representation, memberships, source events and head shapes, with independent heads, post-hoc transports, and joint training. Keeping the chart label avoids the measured conflict created by regressing one coordinate against incompatible local targets. Direct source supervision avoids simply reproducing the coordinate-average floor. A model with about 27.45 MiB of weights and no source-anchor lookup could also have a useful serving tradeoff against H1, though it must pay for a second body and duplicated chart records.

**Severity-ranked objections and required responses.**

| ID | Severity and type | Objection | Repair and evidence needed to close |
|---|---|---|---|
| R1 | High — invalid mechanism criterion | Initial-radius-normalized overlap MSE can improve by shrinking all coordinates. The stated seam gate does not require geometry non-inferiority for a navigation-only success. | Add a scale-invariant primary seam comparison or enforce a common displayed scale; retain absolute movement and scale drift. Add source-geometry harm gates for navigation-only claims. Demonstrate that a pure similarity rescaling cannot pass the mechanism gate. |
| R2 | Medium — mathematical restriction and empirical capacity assumption | Additive shears followed by a global affine map have constant determinant. Well-conditioned, variable-area chart transitions lie outside this family. A joint win may mean endpoints conformed to this restriction while frozen independent charts could not. | State the constant-volume-ratio hypothesis. Either retain it as a deliberately narrow intervention with a variable-volume post-hoc capacity diagnostic, or give both P and A the same bounded variable-volume family and revise counts/costs. Qualify on the smooth counterexample below. |
| R3 | Medium — implementation/serving risk | Membership does not guarantee a learned transition exists. The API accepts any pair of memberships, but only empirically supported pairs receive transforms. Root-to-detail navigation is also outside the specified sibling transition API. | Freeze and return transport availability separately from chart membership; reject or return an explicit canonical-only switch for missing/unsupported pairs or components. Check atlas versions. State the root/detail and non-common-record switch policy. Test empty support, unsupported pairs and version mismatches. |
| R4 | Medium — mechanism identification | Pair agreement already bounds the same-point triple defect. A versus I or P-flow cannot isolate a benefit from the triangle penalty. | Call the initial intervention combined overlap regularization and make triple defect descriptive, or compare pair-only A against pair-plus-triple A at matched exposure. A triangle in the adjacency graph remains insufficient. |
| R5 | Medium — reproducibility and cost risk | The overlap/triple/Jacobian sampling dose is unspecified, and “registered pair objective” does not identify the actual kernel. The current trainer defaults to a different radial formula from `math.md`. | Freeze the kernel flag, `a,b`, graph-target/weight semantics, negative sampler, event normalizer, overlap/triple counts and sampling probabilities, Jacobian frequency, optimizer/schedule and endpoint reuse. A small scalar loss/gradient qualification and the proposed throughput forecast must bind those exact settings. |
| R6 | Conditional medium — learned-routing comparison | The ambitious branch trains the router jointly, yet promises coupled/uncoupled models with the exact same router. Its training order and inherited information are not specified. | Before admitting that branch, prescribe a shared router construction/freeze stage and fixed membership stream for both head comparisons, or label a joint-router comparison as a separate intervention. Do not infer a coupling effect from changed coverage. This does not block the fixed-router pilot. |

R1 is a blocker for the stated **mechanism decision**, not a proof that the architecture cannot help. R2 is a proved expressivity restriction, not proof of an appreciable finite-sample fitting floor on these corpora. R3 and R5 are repairable implementation requirements. R4 can be closed by narrowing the claim without adding a fit. R6 applies only if the alternative learned-sheet experiment is selected. None warrants rejecting local charts as a family.

**R1: a scale canary passes the proposed seam threshold.**

Let the current heads be `y_a,y_b`, with transition `T`, and scale every chart by `s>0`. Carry the transition as `T_s(u)=s T(u/s)`. Then

```text
e_s(x) = T_s(s y_a(x)) - s y_b(x) = s e(x),
J_Ts(s y_a) = J_T(y_a),
L_overlap,s / L_overlap = s²                 (fixed initial radii),
rank_j ||s y_c(q)-s y_c(j)|| = rank_j ||y_c(q)-y_c(j)||.
```

The same scaling applies to the triangle numerator. It preserves transition singular values, invertibility, exact collision identities and every within-chart neighbor order. Conjugation is feasible at least for the identity/affine subfamily, and for suitable interior parameters in the larger family. Therefore zero collapse and the Jacobian violation-rate guard do not remove the ambiguity.

The independent 17-point fixture uses `s=sqrt(0.89)=0.943398`: absolute MSE falls by **11%**, all coordinates remain distinct, both complete neighbor orderings remain unchanged, and the identity transition still has singular values `[1,1]`. Normalizing by the final centered training radius instead makes the error ratio one. This is a counterexample to interpreting the present score as an intrinsic compatibility improvement. It is not a claim that the trained optimizer will exploit this direction or that the fixture defeats a fully optimized P-flow.

The relational objective resists some shrinkage but does not remove the pressure. For one event, with `q_s=(1+a(s r)^(2b))^-1`, differentiating the stated BCE gives

```text
d BCE(t,q_s) / d log s = 2b (t-q_s).
```

At a stationary relational scale, the weighted sum of that derivative is zero. An imperfect overlap penalty contributes `2 λ_o L_overlap` in this direction, and the triangle penalty contributes similarly. Where the scale-conjugated transport stays feasible, adding these terms pushes toward a smaller radius. This is an actual objective interaction, not only a plotting concern. The 1% relational-loss check during lambda calibration does not establish final scale equivalence.

Close R1 by defining a primary seam quantity in units that do not reward a free similarity change. Options include fixed release-scale normalization per chart, or a final training/calibration-radius-relative residual, with the radius, centering convention, fit-time treatment and inference freezing fully specified. Retain the existing fixed-initial-radius result as an absolute-motion diagnostic. Publish final/initial radius ratios and a shrink-only canary. Do not estimate normalization from development outcomes or quietly refit view frames per query.

A navigation-only claim also needs a declared geometry retention rule. It need not demand a positive B15 gain, but it should establish non-inferiority against I/P-flow within prospective margins at B15/B250/B2000, zero-retention and supported boundary cohorts. An interval containing zero is not evidence of retention. Apply the criterion to the actual canonical destination coordinates; a low transported error does not excuse damaged endpoint neighborhoods. The proposal's own final paragraph says sacrifice of source geometry would fail the mechanism, while its formal mechanism gate currently omits that requirement.

**R2: invertible is not the same as a general chart transition.**

For the two additive shears, write `a=s1'(u1)` and `b=s2'(u2+s1(u1))`. Their Jacobian is

```text
J_S = [[1 + b a, b],
       [a,       1]],       det J_S = 1.

J_T = Q diag(exp(alpha1),exp(alpha2)) J_S,
det J_T(u) = det(Q) exp(alpha1+alpha2), independent of u.
```

Three cyclic additive couplings in 3D have the same volume restriction. The inverse construction and the submission's loose 4.5/6.75 global Lipschitz bounds are otherwise valid. The independent finite-difference check finds determinant `0.96` over 441 points, with maximum numerical deviation `4.53e-11`.

Consider two completely valid coordinate descriptions related by

```text
F(u,v) = (u + 0.25 tanh(u), v).
det J_F(u,v) = 1 + 0.25 sech²(u).
```

This is a smooth global diffeomorphism; its singular values lie in `[1,1.25]`, well inside the proposed diagnostic range. Its determinant is not constant. Thus no proposed transition equals it on an open region containing different `|u|` values. There is no branching, orientation ambiguity or monodromy to blame. Finite sampled correspondences may still be fit approximately; the argument does not supply a universal numerical MSE lower bound for an arbitrary finite overlap.

This restriction is standard for additive coupling: [NICE, equations 3–4 and sections 3.2–3.3](https://arxiv.org/pdf/1410.8516), supplies the unit determinant and analytic inverse. A bounded affine coupling can introduce spatially varying scale while retaining an explicit inverse; see [Real NVP, sections 3.2–3.3, equations 4–8](https://arxiv.org/pdf/1605.08803). Such an extension still needs measured distortion and matched P/A capacity. These density-model papers do not establish basemap usefulness.

The cheap repair is not necessarily a larger joint model. First acknowledge the hypothesis, and give independent charts a modest variable-volume post-hoc diagnostic if the constant-determinant P-flow fails. If it removes A's apparent seam advantage without moving any endpoint, the explanation is post-hoc transport capacity. If A retains a scale-invariant advantage with preserved geometry against that diagnostic, its regularization case becomes stronger.

There is also a narrower gauge caveat. Functional covariance `T'_ba=G_b T_ba G_a^-1` is correct, but the exact two-shear/tanh/last-affine parameterization is not guaranteed closed under independent rigid coordinate changes. Bounded tanh shears have a restricted asymptotic affine part; arbitrary input rotations can leave that class. Run the proposed gauge canary using explicit frozen pre/post wrappers, or qualify a reparameterization. Do not mistake a failed refit within the small family for violation of the mathematical conjugation law.

The `[0.5,2]` singular-value band is a distortion diagnostic, not a neighborhood guarantee. Even `diag(2,0.5)` has zero proposed Jacobian penalty while changing a query's closest point from `(1,0)` to `(0,1.5)`. The submission already recognizes this distinction; R1's geometry gate makes it operational.

**Coordinate cocycles, holonomy and monodromy: mostly correct and worth preserving.**

For injective charts of the same dimension, `T_ba=phi_b phi_a^-1` gives inverse and triple identities on actual shared domains. The submission correctly uses the same record in all three charts and does not mistake an adjacency triangle for a triple intersection. Its heads need not be injective and its capped boxes need not form an open cover; consequently the model has no automatic atlas theorem. A reciprocal globally invertible flow does not make either head injective or identify the correct overlap restriction.

The pair-to-triple bound can be re-derived by adding and subtracting `T_cb(y_b)` and `y_c`:

```text
||T_cb(T_ba(y_a))-T_ca(y_a)||
 <= L_cb ||T_ba(y_a)-y_b||
    + ||T_cb(y_b)-y_c|| + ||y_c-T_ca(y_a)||.
```

This confirms the bound in `math.md` and motivates R4. Triple improvement may be entirely inherited from pair improvement. A distinct triangle-training effect needs an ablation; a decrease in the defect alone is not evidence that a cocycle penalty was necessary. Chained coordinates are sensibly excluded from canonical insertion, so accumulated products do not secretly define the serving map.

The distinction from connection holonomy is correct: tangent vectors transported between different base points can return rotated around a curved spatial loop. The distinction from covering monodromy is also correct: lifting a base loop can change the sheet, whereas changing coordinates of one fixed lifted point should not drift. The degree argument against a global continuous section of the double circle cover is valid. No such cover or history-dependent lift is implemented here. Variable membership counts describe the actual address construction; they should not be reported as an inferred sheet count or topological invariant of MONET/OpenAlex.

The circle-fold caution is also sound. The stated angular map has derivative `1+2 cos(20 theta)`, hence it folds despite uniformly small reconstruction error. It refutes the cited proof's injectivity inference; its image is still a circle, so it does not by itself refute every topology conclusion in that paper. Retain the submission's careful limitation.

**Independent primary-source checks.**

| Primary source and exact location checked | What it establishes; implication for M4 |
|---|---|
| [Paluzo-Hidalgo and Ike, pinned v1, Definitions 3.1–3.5, Proposition 3.7, section 4.1–4.3](https://arxiv.org/html/2602.22873v1) | Exact chart assumptions already include injectivity and exact reconstruction; transition inverse/cocycle identities then follow. Approximate theory uses uniform value/differential bounds, non-degeneracy and domains containing intermediate decoded points. Sample-average losses do not supply those hypotheses. The arXiv header is February 26, 2026, while the displayed manuscript date is August 24, matching the ledger. No unseen neural-projection guarantee follows. |
| [Coomans et al., pinned v1, section 3.1 equations 4/7, section 3.2 Encoding, section 3.3, Appendix C equation 18](https://arxiv.org/html/2610.33577v1) | Verified the October 24, 2026 preprint and authors. Encoding evaluates every chart encoder for its evidence router; one-decoder sampling is a different operation. The portal constraint matches distributions and does not ensure pointwise inversion; the appendix adds an optional round-trip loss. The M4 ledger accurately states these limits. Its cheap linear router is a proposed adaptation, not the paper's evidence router. |
| [Schonsheck et al., CAE, Definition 1, Theorems 1–2 and Appendix A proof of Theorem 1](https://arxiv.org/pdf/1912.10094) | Verified the exact below-reach argument criticized in the submission. Two close reconstructions do not force the distinct source points to be identical. The construction/sampling theorem concerns a manifold representation under geometric/density assumptions; it is not an optimizer-recovery or source-neighbor-generalization result for this model. |
| [Cohen et al., sections 2.1–2.3 and Figure 2](https://proceedings.mlr.press/v97/cohen19d/cohen19d.pdf) | The gauge is a local tangent frame; component transformation and kernel constraints express equivariance on supplied geometry. Path-dependent parallel transport is distinct from a same-point coordinate transition. M4 implements no such gauge-equivariant convolution. |
| [Singer and Wu, equation 2.5, Assumption 5.1, Theorem 5.3 and Appendix B](https://pmc.ncbi.nlm.nih.gov/articles/PMC3886882/) | Orthogonal frame alignment and the connection-Laplacian limit assume smooth manifold/sampling conditions. They concern tangent transport and a dataset-based operator. Nyström extrapolation discussed in section 7 does not make M4's frozen neural heads inherit that result. |
| [Robinett et al., atlas representations, section 2.1 equation 1 and Discrepancy Between Charts](https://arxiv.org/html/2510.17772v1) | The empirical data structure deliberately relaxes exact coordinate/transition compatibility and measures discrepancy. Its manifold approximation setting supplies no automatic guarantee for 2D/3D unseen embedding populations. This supports explicit domains and discrepancy records, not the topology narrative. |
| [Stolberg-Larsen and Sommer, Definition 1 and Algorithm 1](https://arxiv.org/html/2102.00264v2) | The authors explicitly use approximate chart/inverse pairs. Their inter-chart geodesic construction has stored sample graphs and path search. It is a useful architectural precedent but a different ranking and serving contract. |

These were read in the primary texts, not inferred from search snippets. The additional NICE/Real NVP checks support the expressivity objection above. I did not independently audit the full Batson autoencoding paper, the tangent-proxy paper, or the mutable official atlas implementation in this round; none is needed for a decisive objection. The source ledger largely survives review. Recent preprints and fitted-manifold demonstrations provide architecture ideas, not evidence that limited basemap training support covers a much larger unseen population.

**Serving, tensor and cost audit.**

| Item | Audit |
|---|---|
| Input and hidden tensors | `x:[B,768]`, `g0(x):[B,2]`, `h(x):[B,32]`, head output `[B_c,d]`. In a routed implementation `B_c` varies by chart; grouped small GEMMs and scatter/gather costs need measurement. The 32D body influences the displayed coordinate, but not minimal routing. |
| Frozen learned state | Independent algebra confirms 3,545,346 overview parameters, 3,576,096 hidden-body parameters, 4,482/4,611 per 2D/3D head and 103/204 per transition. For K=16,E=32 the total is 7,196,450/7,201,746, or 28,785,800/28,806,984 FP32 bytes. The ambitious d2 total of 9,366,466 is also arithmetically consistent. |
| Other frozen state | Preprocessing/PCA, tree cuts, expanded boxes, owner/tie/cap rules, chart IDs, scale/centering state, orientation bits, supported edge/component mask, and version/manifests. The missing transport-availability state in R3 is small but semantically necessary. E is a measured edge count, not automatically 32. |
| Placement arithmetic | The quoted maximum-membership dense counts, 14,251,520 and 14,252,288 FLOPs, are correct for overview + h + three heads. They exclude nonlinearities, dispatch, copies and ranking as disclosed. MONET PCA adds about 2.36M dense FLOPs and about 4.72 MB matrix payload. No source search is needed for the specified minimal API. |
| Coordinate cache | The lower-bound formula is correct. At 69,722,800 records, 2D at mean multiplicity 1.25 is **2,161,406,800 bytes** and at multiplicity 3 is **3,625,585,600 bytes**, before offsets, chart posting lists, index overhead and application state. In 3D those become 2,510,020,800 and 4,462,259,200 bytes. Weight size is not system size. |
| Ranking and payload | A brute-force query scans its selected chart, `O(|V_c|d)`, plus top-B/rank bookkeeping. A bound on multiplicity does not bound the largest chart population or its p99 payload. Training-balanced owner leaves can be imbalanced on unseen data. Report actual rows, bytes and complete selected-view latency. |
| Training working state | The 262,144×32 cache is indeed 32 MiB. A fully materialized FP32 262,144×768 input copy is 768 MiB; chunked existing-source access avoids a new retained copy but not I/O. A directed 15-neighbor graph has up to 3,932,160 edges; destination uint32 plus FP32 weight alone is 30 MiB if source rows are implicit. Adam weights/gradients/moments and activations are additional. |
| Supervision/work | 32,768×512 gives 16,777,216 positive events per head arm; negative events are 50,331,648. Distinct endpoints and eligible edges, not those totals, measure information. Duplicated chart events require division by `m_ij` and an original-event normalizer; averaging a flattened duplicate list silently changes the equation. R5 must freeze this. |
| Forecast qualification | Without endpoint reuse, h pretraining can require up to 134,217,728 forward endpoint evaluations. Dense forward arithmetic is about 0.959 PFLOP; a rough 3× forward/backward approximation is 2.88 PFLOP. The 0.55-hour allowance would require roughly 1.45 TFLOP/s sustained before preparation/cache overhead. This is a feasibility target, not measured throughput. Overlap Jacobian backpropagation and many small chart operations may dominate the head-stage forecast despite tiny parameter counts. |

The pointwise structure is appropriate, but mathematical independence does not establish byte parity. The proposal correctly requires singleton, mixed-batch, reorder, reload and precision qualification and charges a canonical per-point execution path if needed. The currently read trainer's generic `transform` batches requests and does not itself supply that qualification. R3 should also test routing near exact cuts, points outside the training coordinate extent, absent transitions and atlas-version mismatches without consulting other arrivals.

An arbitrary camera point has no input identity or certified membership and cannot be transported by this API. A nonlinear point correspondence also does not define one rigid camera transform. Keep these as explicit UI limits. A discrete root/detail switch, with a declared appearance/disappearance policy and measured endpoint jump, is a complete minimal contract; continuous navigation quality should be claimed only after intermediate-frame evaluation.

**R5's specific implementation trap.** The read-only trainer at `basemap/pumap/parametric_umap/core.py` sets `low_dim_kernel="legacy_lp"` by default. Its `_low_dim_qs` distinguishes `1/(1+a ||delta||_(2b))` from the stated `1/(1+a (||delta||²)^b)` standard kernel. Bind `low_dim_kernel="umap"` if the mathematical formula is intended, including its zero-distance derivative handling. Merely extending the default trainer to 32 outputs would not implement the written objective. Also bind whether source edge weights control sampling, BCE target `t`, external weight `w`, or a specified combination; those are different effective objectives.

**Measured-failure and exposure audit.**

The submission accurately preserves its 02:40:24 snapshot and avoids treating H1's fitted/unseen populations as a paired generalization estimate. It addresses incompatible coordinate labels, discloses candidate exclusion, and changes the placement contract enough that the short historical expert negative is not a family rejection. It does not address missing source information, insufficient distinct support, arbitrary high local dimension, or density growth merely by calling the representation an atlas. Its frozen h can itself become the bottleneck; a poor I/A result should be qualified by h's training and held-out relation diagnostics, not relabeled as a transition impossibility.

I independently read the required goal amendment, hierarchy plan, completed check-in, batch2 atlas/window/seam/insertion reports, design-space round2/depth reports, evaluation and metric guides, universality plan, latest topic log, model and relevant trainer code. The [batch2 report](../../../basemap-universality-capacity/batch2/report.md), updated 03:26:53 UTC, now has completed OpenAlex native3D: at 650,874 updates, B15 improves 2.075 pp [1.851,2.318] on its primary clean1M panel. The [native3D-detail report](../../../basemap-universality-capacity/batch2/native3d-detail.md) now records MONET local-window B15 gains of 3.626 pp at 65,536 unseen references and 3.024 pp at 262,144. Those are different fitted architectures/populations from M4 and are context, not matched M4 controls. Add them in a dated revision rather than rewriting the frozen submission's pending statuses. OpenAlex local-3D paired profiles were still pending when read.

The inherited overview was fitted on 4M examples; MONET PCA and the encoder have broader inherited exposure. The proposed 262K fit is correctly not a 262K-total-information experiment. Freeze exact role/source/preprocessing hashes and reuse a graph only when endpoint membership and metric agree. Reusing a graph built on more points would change the information condition even if only 262K center rows are sampled. Existing development queries are exposed exploratory roles, and query-family intervals condition on the fitted h, router, support draw and head seed.

The whole-reference source denominator, fixed query owner, unchanged-coordinate filtering control, fractional budgets based on full R, and fixed-target density ladder are all correct. Preserve the weighted-tie definitions rather than implementing the illustrative set-count formula literally. Report `1-R=(1-C)+(C-R)`, leave conditional retention undefined at `C=0`, and preserve all chart/boundary tails. Equal coverage in the fixed-router comparison is an invariant to check, not a reason to omit coverage. No chart union or hidden-code ranking belongs in this primary result.

**Minimum discriminating future test.**

Keep one space and the proposed 262,144 training support, 4,096 unseen queries and nested 65,536/262,144 clean reference panels. Before fitting, repair R1/R3/R5, freeze the same h/router/memberships for every head arm, and fix exact overlap/triple support and event schedules. Use the same family roles, preprocessing, source graph, source events, initialization convention and successful-update checkpoints. F0 and F0-filter require no new fit. Existing native3D is descriptive context unless all roles and conditions match.

The indispensable learned comparison is **I + post-hoc P-rigid/P-flow versus A**, with identical overlap record exposure and transform update budgets. Keep C if the complete comparison fits; it is useful for detecting the simpler shared-frame explanation. Either make A pair-only in the first screen or declare pair-plus-triple as one combined intervention; do not make a distinct triangle claim without the R4 ablation. If the restricted P-flow is clearly capacity-limited on calibration, a bounded variable-volume post-hoc fit on I is a cheaper next discriminator than a second large joint model. It should replace optional breadth within the cap rather than automatically enlarge the experiment.

Use a primary scale-invariant overlap residual, absolute endpoint movement, final/initial radii and held-out p50/p95/p99. Include supported/unsupported overlap mass, distortion singular values, inverse numerical error, actual-triple defect, and a no-transition policy audit. Bootstrap whole query families with all their chart incidences together; do not treat the same record appearing on several edges as independent evidence. The proposed support-count floors are useful feasibility rules, not certificates that a flow is identified throughout its domain.

Alongside the seam panel, use exact full-panel source truth and the registered six budgets, source-distance excess, zero/inverse-budget tails, exact/near collisions, density/occupancy, boundary/core and per-chart distributions. Apply a navigation-only retention gate as well as the separate positive-utility gate. Include fitted and unseen diagnostics with matched density and target conventions. A zero seam residual and a poor source map is surrogate fitting, not compatibility success.

| Observation | Permitted interpretation |
|---|---|
| A lowers scale-invariant held-out seam error and retains I's source geometry; P-rigid/P-flow cannot explain it | Evidence for useful joint compatibility regularization at this work/support setting; navigation-only if geometry does not improve. |
| A only lowers fixed-initial-radius error while radii contract | Scale-sensitive surrogate improvement; no demonstrated intrinsic correspondence gain. |
| A's seam gain disappears with the modest variable-volume post-hoc control | The original P-flow was too restrictive; independent charts remain preferable absent another benefit. |
| I and A both beat filtering but match each other | Support for conditional local maps; no incremental transition-training value. |
| A improves overlap but violates geometry retention | A measured seam/geometry tradeoff, not the declared successful mechanism. |
| No valid held-out overlaps/triples, insufficient distinct exposure, poor common h, or incomplete matched fits | Inconclusive or resource-limited for the corresponding claim. This does not reject the atlas family. |

Retain the proposed 200-update qualification and exact scoring-cost pilot before any future admission. A dense 4,096×262,144 FP32 distance matrix alone is 4 GiB; bounded scoring must stream rather than silently exceed the 2 GiB retained-artifact forecast. Charge graph preparation, all lambda candidates, failed/skipped work, post-hoc fits, I's compute continuation, projection and truth/scoring. Equal head updates, equal distinct events, equal parameters and equal GPU-stage hours remain different comparisons. If the fixed 3-hour cap cannot complete the causal comparison, narrow the declared scope before running; do not shorten only one arm or spend the whole portfolio on this track.

**Budget and coordinator handoff.**

The 3-hour initial stage and conditional 4.5-hour deeper stage are plausible **forecast envelopes**, not validated costs or entitlements. At most 7.5 hours for M4 would be 15.625% of the complete 48-hour GPU-stage portfolio. The submission's example `8×3 + 4×4.5 + 6 = 48` is arithmetically correct, but it requires selection of only four deeper directions and full accounting of shared work. This review authorizes no execution. Do not automatically combine the two-space, 3D and learned-router alternatives.

The strongest surviving insight is explicit chart identity plus source-trained local heads and measured overlap correspondences, with no averaging of incompatible teacher coordinates and no support lookup at insertion. The most serious objection is that the current seam gate can be won by scale contraction and does not enforce source-geometry retention. The minimum useful test is a repaired I/P-flow/A comparison with fixed routing and scale-invariant held-out seam error; the constant-determinant restriction should be disclosed and diagnosed before interpreting a joint win. Reject any inference of covering topology, holonomy or unseen-projector guarantees from these losses, while retaining the practical named-chart experiment.
