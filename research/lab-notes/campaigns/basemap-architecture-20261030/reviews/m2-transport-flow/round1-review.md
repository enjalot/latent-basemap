# M2 round-one adversarial review

**Disposition: repair then test the minimal form. Defer continuous transport.** The frozen proposal has a legitimate A-contract and unusually careful limits on its flow claims. Its useful hypothesis is that a source-aware, frozen router plus a chart head that retains more than the overview coordinates can improve unseen chart placement. The particular value of entropic transport and invertibility remains empirical. I found no error in the stated convex objective's gradient, coupling inverse, coverage decomposition, parameter totals, or density counterexample. I did find a missing exact routing baseline, a material baseline-identity confusion, and unresolved graph, distillation, experiment-dependency, and cost specifications.

This is a review of [round1-proposal.md](../../tracks/m2-transport-flow/round1-proposal.md), [math.md](../../tracks/m2-transport-flow/math.md), [sources.md](../../tracks/m2-transport-flow/sources.md), and the two tiny-check files named in [round1-manifest.json](../../tracks/m2-transport-flow/round1-manifest.json). The proposal SHA-256 is `a60c9ead2fab5b17b6735f74470c7168386c8af0d4c337f346126715e2757b8d`; all five manifest hashes matched in the independent check. The original submission remains untouched.

I read the common/reviewer briefs, repository instructions, relevant published campaign reports and evaluation rules, and the runtime MLP, radial-kernel and BCE source. I did not read another track's proposal, inspect protected numerical outcomes, load a corpus/checkpoint, run training, rebuild a graph, use a GPU, or change a queue. The coordinator's [03:36 shared evidence correction](../../evidence/context-update-0336.md) was checked against the underlying public-in-repository reports; it contains no other track's design.

## What is actually proposed

The minimal system evaluates two inherited 4M-trained networks on the canonical 768D input: a 2D overview and a 16D code. A small frozen network assigns up to two of 16 chart memberships. A shared six-layer coupling network, conditioned on chart ID, transforms a padded 32D state before selecting the first two coordinates. The graph and transport table are training information; they are not queried at placement time. Each query and its eligible references are evaluated in the same named chart. That is a coherent A-contract. The overview remains the original F map. Nothing here improves its global coordinates.

| Operation | Actual inputs and persistent placement state | Assessment |
| --- | --- | --- |
| Global overview | Canonical embedding, inherited `f0`, preprocessing and frame | Pointwise F; unchanged in the minimal test. |
| Routing | Canonical embedding through inherited `g16`, normalization, learned router, frozen overlap/tie rules | Pointwise; no arrival balancing or support lookup. Hard decision margins still matter. |
| Named-chart placement | Both encoder outputs, chart ID/embedding, normalization, six coupling layers, output selector | Pointwise A. Invertibility applies to the ambient chart-conditioned transform only. |
| Complete viewer | Overview/local coordinate caches, IDs, memberships, tile/index and loading state | Population-dependent state remains. Placement independence does not imply constant total serving cost. |
| Ambitious path | New joint root/32D trunk, router, 40D velocity field, chart/time features, fixed RK4 grid | Another recipe with additional optimization and numerical obligations. Its endpoint cannot inherit an exact-flow inverse guarantee from the discretization. |

The strongest surviving mechanism is information retention: when `f0(xa)=f0(xb)` but `g16(xa) != g16(xb)`, a head receiving both can distinguish the records. This is shared by the residual control. It is not a benefit unique to a flow, nor proof that the proposed source-edge optimization will learn the distinction.

## Independent primary-source audit

These checks concern equations and assumptions, not reported generative-model benchmark gains.

| Source independently checked | Verified claim and boundary |
| --- | --- |
| [Cuturi 2013](https://papers.nips.cc/paper/2013/file/af21d0c97db2e27e13572cbf59eb343d-Paper.pdf), §2 and §4, Eq. (2), Lemma 2 and Algorithm 1 | The fixed-marginal entropic problem has a unique scaled-kernel solution. This supports the proposal's zero-graph case. Adding its convex Laplacian term preserves uniqueness but changes stationarity; ordinary Sinkhorn no longer solves that problem in one scaling pass. The paper does not provide the graph-to-hard-router guarantee. The exact analytic extension derived below is an additional consequence of M2's squared prototype costs. |
| [Dinh et al., Real NVP](https://arxiv.org/html/1605.08803v3), §3.1–3.3, Eqs. (2)–(5), (8)–(9) | The block-triangular Jacobian and inverse are as claimed. The determinant ignores conditioner derivatives even though conditioning does not; bounded scale outputs do not bound shear. The likelihood construction assumes a same-dimensional density transformation. M2 correctly declines to apply it to its zero-padded singular population or final projection. |
| [Lipman et al., Flow Matching](https://arxiv.org/html/2210.02747v2), §3, Eqs. (5), (8), Theorems 1–2 | Conditional field averaging produces the marginal field, and the conditional and marginal regression objectives have equal expected gradients under the stated positivity/regularity assumptions. This is not a paired-record endpoint theorem. M2's crossing example is a valid warning, explicitly outside the positive-density theorem's literal hypotheses. |
| [Tong et al., OT-CFM](https://arxiv.org/html/2302.00482v3), §3.2.3, Eq. (17), Proposition 3.4 and minibatch paragraph | The dynamic-OT conclusion uses an appropriate optimal coupling, regularity and the zero-smoothing limit. Minibatch coupling introduces approximation and re-pairs samples. M2 correctly refuses to interpret it as identity-preserving supervision. I independently checked the paper's algorithmic description, not its linked implementation. |
| [Onken et al., OT-Flow](https://arxiv.org/html/2006.00104v3), §§2–3, Table 1 and Appendix B | The density endpoint, potential parameterization, kinetic cost and HJB regularizer belong to one specific objective. Fixed RK4 with discretize-then-optimize is a real implementation choice. M2's arbitrary velocity and graph-ranking endpoint do not inherit its optimality equations or task-specific speedups. The proposal states this correctly. |
| [Dupont et al., Augmented Neural ODEs](https://arxiv.org/html/1904.01681v3), §4 Proposition 3 and the following finite-sample discussion | Regular exact flow preserves topology. The paper itself separates continuous regions from finite samples that may squeeze through gaps. The result does not establish a quality ceiling for M2's projected finite atlas. |
| [Cornish et al. 2020](https://proceedings.mlr.press/v119/cornish20a/cornish20a.pdf), §2 Theorem 2.1, Corollary 2.2 and §2.1 | Approximating a measure with non-homeomorphic support can require diverging bi-Lipschitz constants. This is a useful warning about a well-conditioned density transport, not a family-wide obstruction for the proposed singular lift and projection. |

The proposal's Brenier, densMAP and spline references were not independently re-read in this review. Its densMAP access limitation is explicitly disclosed, and none of my conclusions depends on an inaccessible densMAP method equation. The anisotropic linear reversal is independently checkable without relying on a density-preservation citation. No checked primary source establishes unseen basemap quality for this architecture.

## Re-derived mathematics and discriminating counterexamples

### The objective is coherent, and its zero-graph baseline is simpler than proposed

With the stated undirected-edge convention, `tr(QᵀLQ) = Σ_E w_ij ||Q_i−Q_j||²`. For `ε>0`, `λ>=0`, positive marginals and finite costs, entropy gives strict convexity and the graph term is convex. The interior gradient is

\[
\nabla_Q F=C/n+(\epsilon/n)\log Q+(\lambda/S)LQ.
\]

My independent feasible-direction finite difference agrees to `2.87e-12`. This verifies the factor of two and the normalization in M2's stationarity equation. It does not validate an unspecified finite-iteration solver.

At `λ=0`, write the scaling solution as `Q_ic = u_i exp(−C_ic/ε) v_c`. Eliminating the row multiplier gives

\[
Q_i=\operatorname{softmax}_c[-\|h_i-\mu_c\|^2/\epsilon+\log v_c]
=\operatorname{softmax}_c[2h_i^T\mu_c/\epsilon-\|\mu_c\|^2/\epsilon+\log v_c].
\]

Thus the fitted zero-graph teacher has an **exact frozen linear-softmax extension to any unseen code**. Keep the prototypes/dual biases, or export the equivalent weight matrix and bias. For `m=K=16`, that is 272 FP32 values, 1,088 bytes, excluding shared normalization. It needs no new graph, assignment solve or student fitting at query time. Freezing these weights provides the required insertion contract. It guarantees neither unseen occupancy balance nor good hard coverage.

The independent four-point calculation matches the finite Sinkhorn assignment within `1.11e-16`; its soft totals are `(1.2,2.8)` but hard counts `(1,3)`, also illustrating the hard/soft distinction. At positive graph weight, stationarity instead includes the row-dependent term

\[
-\frac{n\lambda}{S\epsilon}(LQ)_{ic}.
\]

Predicting that graph-dependent correction from `h` is the actual new amortization problem. A graph student must beat the exact zero-graph extension, not just an imperfect distillation of it.

### Soft smoothness and small distillation loss do not control hard routing

For costs whose chart-dependent differences are the same for every row, `Q_i=π` is feasible, has zero graph energy, and minimizes entropy by Jensen's inequality. It is the unique optimum. More generally, on a connected graph, taking `λ` large drives `Q` toward this constant assignment. If one mass in `π` is strictly largest, all hard owners eventually become that chart. Coverage can then look excellent only because the payload has become the whole population.

For an equal-mass two-chart teacher `Q_i=(1/2,1/2)`, let a student output

\[
p_i=(1/2+\delta s_i,1/2-\delta s_i),\qquad s_i\in\{-1,+1\}.
\]

The signs can encode any hard partition that the input features permit. Its per-row distillation excess loss is

\[
D_{KL}(Q_i\|p_i)=-\tfrac12\log(1-4\delta^2)\rightarrow0.
\]

On an eight-node clique, a four/four split cuts `16/28 = 57.14%` of the edges even as the soft graph energy tends to zero. At `δ=1e-6`, mean KL is approximately `2e-12`. The teacher's exact argmax tie rule instead puts all eight points in one chart. Neither arbitrarily good soft fit nor soft balance supplies a useful hard partition. This counterexample refutes a possible implication, not M2's entire router family; M2 already warns qualitatively about the issue.

A usable qualification should connect distillation to margins. If teacher owner gap `m_i=Q_i,a−max_{b≠a}Q_i,b`, then `||p_i−Q_i||∞<m_i/2` preserves the owner. Pinsker's inequality also gives, for any `γ>0`,

\[
\Pr[\text{owner disagreement}]
\le \Pr[m_i<\gamma]+2\,\mathbb E D_{KL}(Q_i\|p_i)/\gamma^2.
\]

This is deliberately conservative. An ordinary unweighted mean KL does not control source-edge-weighted disagreement or overlap decisions, so report those directly. An overlap rule also needs its second/third-rank and threshold margins. Calibration must qualify the serialized hard API and its actual payload, not the soft table.

### Ambient invertibility imposes no general anti-collapse property on the display

Let `u` contain the retained input features, let `w∈R^d` be spare zero coordinates, and let `F(u)∈R^d` be any smooth function, including a non-injective or constant one. The augmented map

\[
\Phi(u,w)=(w+F(u),u)
\]

with any remaining coordinates carried along is invertible: recover `u` from the second block and subtract `F(u)` from the first. Its absolute determinant is one. On the actual support `w=0`, its displayed first block is exactly `F(u)`. In particular, `F≡0` collapses every displayed point while preserving every input in the ambient state.

This strengthens the proposal's shear example. A flexible augmented invertible family can contain essentially arbitrary projected heads; any practical advantage of the specified six couplings comes from finite architecture, regularization or optimization, not a general endpoint topology guarantee. It does not prove that these exact six layers equal the stated residual MLP at fixed width. The same-input residual comparison remains the right experiment.

The density claim is also correctly limited: `T=diag(.1,10)` has determinant one, yet sends the reference distances `(1,.2)` to `(.1,2)`. Thus exact density transport and controlled volume do not preserve source-neighbor order. A single global similarity preserves ranks, whereas an anisotropic or nonlinear postwarp can change them in either direction.

## Severity-ranked objections and closure requirements

### R1 — High: the principal routing baseline unnecessarily introduces distillation error

**Type:** potentially invalid comparison; exact mathematical repair. Proposal lines 153–155 make R2 a learned approximation to the `λ=0` transport teacher, with nearest prototypes as the other cheap control. Nearest prototypes omit the column dual bias, and R2 can fail to reproduce an analytically available router. A graph-versus-R2 gain could therefore include an avoidable baseline approximation failure.

**Repair:** add `R2-exact`, the frozen linear logits derived above, with the same codes, prototypes, ε and target masses as R2/R3. Keep R2-distilled if matching student optimization is itself useful. Register parity on target rows and qualify its unseen hard assignments, overlap and payload. Store its small inference weights explicitly rather than continuing to say every prototype is training-only for this arm.

**Closes when:** the revision includes its formula, state, parity criterion and compulsory routing-only contrast. A future R3 advantage must survive comparison with R2-exact at disclosed loading. This repair needs no additional head fit.

### R2 — High: the cited overview result belongs to a different parent and serving pipeline

**Type:** evidence/denominator/dependency error. Proposal lines 34 and 142 highlight `61.55%/73.89%` coverage as the already successful overview comparison. Those are H1's **native** 65,536-support global chart with full-support frozen insertion, measured at 262,144 unseen references. They are not observations of the proposed inherited neural `f0`.

The directly relevant [H0 neural-window report](../../../basemap-universality-capacity/batch2/hierarchy-window-report.md) already reports 16-window clean1M coverage of **79.60% OpenAlex and 91.16% MONET**, with mean payloads **62,515 and 62,540**. Its tree is fitted on 16,384 independent alignment-fit coordinates. The [H1 seam report](../../../basemap-universality-capacity/batch2/seam-report.md) explicitly charges root insertion for the weaker contextual figures. These are different support/reference populations and cannot form a paired neural-versus-native contrast.

**Repair:** bind R0 to the actual A4M small neural parent, its preprocessing, hierarchy-fit role and clean1M identities. Retain H1 as separately labeled native context with support-search dependencies. State whether the existing H0 tree is reused or a new neural tree is constructed. Any extra alignment-fit information must appear in exposure accounting. Keep the large-width A1M collision diagnosis as context too: the minimal system uses different small A4M parents and is not yet a repair experiment on that failed checkpoint.

**Closes when:** the revised evidence table and experiment card distinguish both overview parents and use the correct R0 baseline. Timestamped history need not be rewritten; this is a preserved revision correcting applicability, not a demand to anticipate future results.

### R3 — High-priority empirical prerequisite: qualify the hard router before crediting transport

**Type:** unresolved empirical assumption with a demonstrated surrogate failure mode. The objective is strictly convex, but useful hard source coverage, occupancy and predictable graph corrections do not follow. The proposed diagnostics are sensible; they are not yet a precise admission rule for chart training or a result-interpreting rule.

**Repair:** specify training-only choices for ε/λ and a bounded calibration protocol; report teacher entropy, owner and overlap margins, hard occupancy, edge-weighted hard retention, student disagreement, and actual reference/query payload tails. Record the constant-assignment/collapse case explicitly. Apply the proposed coverage-versus-loading screen to the served student, not its teacher. A failed soft-to-hard or teacher-to-student stage should produce a routing-specific disposition.

**Closes at design review when:** these gates, failure labels and calibrated identities are explicit. Whether useful hard routing exists remains a future numerical question. Do not demand a theorem of corpus generalization or call ordinary uncertainty a mathematical blocker.

### R4 — High: the million-row graph and exact fitting recipe are not yet operationally identified

**Type:** implementation/role risk; no leakage has been demonstrated. An arbitrary 1M subset of a retained 4M graph does not automatically possess 15 internal neighbors per row. Retaining all endpoints expands the row union; dropping external endpoints changes the graph, degrees and isolated-row exposure. The stated `n×16` target table and 120 MB edge estimate assume a particular choice that the proposal does not bind.

The pseudocode also fits prototype costs on `coarse` while routing uses `normalize_h(coarse)`; an explicit statement must connect those coordinate systems and their ε/λ units. “Pinned source BCE” does not select a runtime recipe: current `core.py` supports distinct `legacy_lp`, `umap` and `gcauchy` kernels, negative weights and sampling policies.

**Repair:** name an existing, role-compatible graph/row manifest—prefer an already retained exact A1M graph if that is intended—or define the induced-graph policy and disclose lost edges. State graph symmetrization, weights, isolated-node handling, fixed prototypes/normalization, ε/λ calibration, solver step and stopping rules, student optimizer/horizon, kernel `a,b,alpha`, positive targets, negative count/pool/weights, move-radius definition and move weight. Counts must distinguish graph rows, target recipients, positive/negative endpoints and inherited 4M exposure.

**Closes when:** a compact recipe/asset-binding table makes the proposal implementable without inventing a new graph, hidden row expansion, or outcome-dependent tuning. No corpus loading or graph rebuild is requested during this review session.

### R5 — Medium: the 2×2 identifies conditional head effects, not a pure router–geometry interaction

**Type:** causal-comparison scope and artificial dependency. Within a fixed router, residual-versus-flow on identical pairs, negatives and penalties is a valid head comparison. Across routers, memberships change the eligible graph, negative population, cohort exposure and possibly radius normalization. Therefore the difference of those head contrasts is an interaction between **complete recipes**, not solely the effect of graph-informed routing on a fixed geometry learner.

Moreover, graph-router success is not technically required to test a flow head. The existing exact/prototype/neural-overview routers can support the head question. Calling all four fits compulsory risks turning a routing failure or forecast miss into an unnecessary geometry no-test.

**Repair:** retain separate estimands: routing-only C/loading at unchanged overview coordinates; head effect conditional on one frozen router; combined-pipeline comparison. Register one fixed control router for the minimal two-head test before outcomes. Add the second pair if the graph branch qualifies and the allocation fits. If keeping all four arms, explicitly label changed pair distributions and do not infer a pure interaction. A further fixed trained head evaluated under different memberships would be a useful filter-only check, but is not mandatory if the causal claim is narrowed.

**Closes when:** the dependency diagram and result interpretation are changed. A fresh shared 32D/3D trunk later also changes activation and supervision; a root endpoint from the same trained trunk controls head corrections, but does not alone identify the causal value of auxiliary high-D trunk training.

### R6 — Medium: the roster and payload scale need a measurable cost bound

**Type:** cost/utility risk, not a demonstrated infeasibility. The model counts and linear FLOPs check out. But the `0.80 h` head allowance does not identify how many optional controls receive the full 65,536-update horizon, how many negative events occur, or where endpoint gathers execute. Four compulsory heads already require 262,144 successful updates: about **11.0 ms per update on average** inside that allowance. If per-router affine and monotone controls plus one 2D flow also receive that horizon, nine heads imply about **4.88 ms per update**, before failed/skipped work. Neither rate is ruled out; neither is established by a parameter count.

Sixteen charts also mean roughly 6.25M rows per balanced window at 100M population before overlap. Good clean1M results at this chart count do not settle useful viewer resolution at corpus scale. Training examples per chart, number of charts and served payload are separate axes.

**Repair:** enumerate fit/evaluation arms and horizons, negative events, caches and new artifacts; use a cost-only prospective pilot to bind end-to-end stage time and peak memory. Separate cached inherited projection from new work, and report both marginal and inherited lifecycle information. Retain source/PCA, routing, memberships, local coordinates, IDs, indexes and loading costs. Label the 16-chart study a mechanism test at its measured payload; defer a bounded resolution/density contrast if it cannot fit.

**Closes when:** the revised roster has explicit substitutions/stopping rules and a forecast formula based on measurable throughput. The 2.5 h screen is 5.2% of the entire 48 h portfolio; the 5.5 h follow-up would bring M2 to 8 h, 16.7%. Those are requests, not entitlements, and eight tracks cannot all receive them.

### R7 — Medium: identity initialization is not a learned collision-removal mechanism

**Type:** implementation/optimization risk with an explicit counterexample. The current radial BCE is clamped to a finite probability interval. At an exact display collision, the squared-distance gradient is zero; inside the upper-affinity clamp it is flat. If every relevant display pair is collapsed and the head starts at exact identity, movement is also zero, so retained information alone supplies no initial separating gradient. A two-point map `y=(-θ,+θ)` has identical clamped negative loss at `θ=0` and `θ=1e-5`; gradient at zero is zero. Other noncollapsed neighbors can break symmetry in a real mixed population, so this does not prove the actual small-model test is stuck.

There is a second initialization detail to pin: with contiguous 16/16 masks, `z=(y2,h16,zeros14)` puts only two `h` coordinates in the block initially conditioning display updates. At exact identity, layers updating the other block receive no display-loss gradient through later zero-initialized conditioners. This is a transient optimization bias, not an expressivity theorem. Equal parameter totals do not remove it.

**Repair:** specify actual masks and normalization safeguards, and include a tiny identity-start derivative/perturbation qualification. Either narrow collision language to an expressivity statement, or define a deterministic retained-input perturbation shared by the relevant matched controls if collision escape is tested. Preserve initial movement and do not silently alter initialization after seeing outcomes.

**Closes when:** the revision states what is and is not being claimed, and makes the mask/initialization qualification part of the recipe. It need not demonstrate a corpus gain during this literature review.

## Serving, state and exposure audit

The stated 2D minimal count is correct: `3,545,346 + 3,559,696 + 2,128 + 25,152 + 256 = 7,132,578` parameters, or 28,530,312 FP32 bytes. The corresponding linear forward count is 14,245,888 FLOPs per point and one chart, with nonlinear, memory and framework costs additional. The same-input residual is 25,503 parameters including embeddings versus 25,408 for the coupling head; its linear forward work is comparably close. These are meaningful architecture controls, although optimization dynamics differ.

The ambitious model's 3,611,546 parameters and 32 field evaluations for eight RK4 steps also add correctly. Its lower resident parameter count does not make its training cheaper, and the joint trunk fit is a new source of uncertainty. Exact ambient inversion, reverse numerical replay and stable display ranks are three different properties.

No hidden query-time source search is present in the proposed neural API. That is a genuine systems difference from the native atlas, subject to measurement. To show a point, however, the service still needs canonical source access/preprocessing or cached encoder outputs. Calculating all chart coordinates on demand changes I/O and computation, not the need to account for them. At mean 1.1 local memberships, the quoted 16.8 bytes per row for 2D coordinates is correct; the 1.68 GB at 100M excludes IDs and indexes. The new analytic R2 baseline adds about 1.1 KB and must be included in its own export manifest.

Both inherited networks remain 4M-exposed. New 1M chart supervision does not convert the system into a 1M-trained map. The H0 hierarchy adds its declared alignment-fit information. The MONET PCA and encoder exposure are inherited as well. The proposed full-source denominators, actual student membership evaluation, source/map tie handling, fitted-versus-unseen separation, family-conditional intervals, and no-promotion status are appropriate and should survive revision unchanged.

## Minimum discriminating future experiment

1. **Bind and qualify the substrate.** Reuse a specific existing 1M graph and the two fixed A4M neural parents. Freeze preprocessing, roles, normalization, prototypes, router hyperparameter-selection rule and direct source truth. Qualify the solver, exact zero-graph formula, serialized owner/overlap rules and rowwise inference without scoring a protected role.
2. **Test routing without a new geometry fit.** Compare the correct neural H0 router, nearest prototypes, R2-exact, and R3 student; retain R2-distilled as an amortization diagnostic if used. Score C, zero-C, degree/cohort errors and loading tails with the same clean1M query/reference identities and unchanged overview coordinates. Apply the prospective routing margin to actual served membership at comparable loading. Teacher-table quality remains a training-only diagnostic.
3. **Test the head independently.** On one prospectively fixed qualified control router, train only the retained-input residual and six-coupling head on exactly matched pair streams, weights, successful-update checkpoints and penalties. Compare against unchanged overview coordinates restricted to those same memberships. The proposed 16,384/65,536 checkpoints are useful if unique endpoint/cohort exposure is adequate; repeated events must remain separate from support size. Add affine and 2D-only controls only with explicit costs, or prioritize one that resolves an observed ambiguity under a predeclared rule.
4. **Add the second router's two heads only if useful and affordable.** This yields the proposed 2×2 complete-recipe contrast without making the entire geometry branch depend on graph-transport success. It cannot identify a pure router interaction unless supervision is held fixed or the claim is restricted.
5. **Retain the full outcome profile.** At minimum retain all six budgets, C/R decomposition, zero fractions and inverse tails, source-distance excess, source cohorts, collisions, boundary/interior and sibling/root motion, numerical batch/order/reload invariance, complete projection/loading cost, and fixed-fit family uncertainty. The dense/fixed-original-target extension is a later question, not implied by a clean1M win.

The strongest simpler explanation is ordinary retained-input residual regression plus a good frozen partition. A flow that improves only over the original overview, but not the matched residual, does not establish a flow mechanism. A router that improves only over R2-distilled but not R2-exact does not establish a useful graph correction. A reduction in soft energy, density discrepancy or occupancy imbalance without the intended hard coverage/rank improvement is surrogate mismatch. A failed short test with inadequate row exposure remains limited to that intervention and horizon.

A repaired 1–3 h initial card, retaining the proposed 2.5 h ceiling subject to a measured pilot, is a reasonable candidate for portfolio consideration. There is no current reason to fund the continuous-flow or optional FM branch before the simpler routing/head mechanisms separate. The conditional 5.5 h card must compete with the rest of the 48 h portfolio and cannot be automatically triggered by a favorable surrogate.

## Independent check record and coordinator handoff

[round1-checks.py](round1-checks.py) and [round1-check-results.json](round1-check-results.json) contain only standard-library synthetic arithmetic: frozen-file hashes, the exact zero-graph extension, soft-to-hard failure, objective finite differences, an arbitrary projected-map lift and clamped-BCE collision initialization. They ran with an empty CUDA visibility variable, all required thread caps, nice 19 and a 256 MiB address-space limit; peak RSS was about 15 MiB. They establish mathematical/implementation fixtures, not corpus prevalence or learned quality.

**Strongest insight:** the graph-free transport is already a tiny exact frozen classifier; the graph term's prospective contribution is a graph-dependent correction that must survive amortization and hard membership.

**Most serious repair:** use that analytic baseline and the correct, much stronger neural overview coverage baseline, then pin the graph and hard-router qualification before interpreting gains.

**Minimum useful test:** routing-only coverage/loading plus a fixed-router residual-versus-coupling comparison on the same retained inputs and actual pair stream. The second router's head pair is a conditional extension, not a technical prerequisite.

**Recommendation:** repair then test the minimal form; defer the ODE. The specified claims that density correction, soft balance, small KL, or ambient invertibility would by themselves preserve hard display neighborhoods are mathematically false. The proposal mostly avoids those claims already. Its actual empirical architecture hypothesis survives and can be tested within a small fraction of 48 hours after the repairs above.
