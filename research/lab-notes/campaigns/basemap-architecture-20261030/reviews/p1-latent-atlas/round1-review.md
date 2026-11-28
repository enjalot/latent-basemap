# P1 independent adversarial review — round 1

**Disposition: repair then test the minimal staged form.** The proposal specifies a real persistent named-view map and a plausible mechanism. I found no family-wide impossibility or fatal mathematical error in that mechanism. Two repairs are needed before an experiment can make the intended architectural attribution: distinguish chart conditioning from the local training recipe, and make the sampler implement one unambiguous objective. The higher-dimensional routing claim also needs either its matched learned-2D control or an explicitly narrower package claim. The full late-joint model should remain conditional.

**Reviewed submission:** [round1-proposal.md](../../tracks/p1-latent-atlas/round1-proposal.md), [math.md](../../tracks/p1-latent-atlas/math.md), [sources.md](../../tracks/p1-latent-atlas/sources.md), and both tiny-check artifacts, frozen at the hashes in [reviewer-checks.json](reviewer-checks.json). Proposal SHA256: `4da460c5643f8423ef43760744a2b41abb50e4cd4f89e77968c6a19bcfb1fcc5`. Review frozen October 30, 2026, 03:41 UTC. The coordinator's [03:36 factual context update](../../evidence/context-update-0336.md) was read before freezing. No other architecture-track proposal was read. No GPU, model/corpus load, protected numerical outcome, graph rebuild, controller/queue change or child agent was used.

## Actual proposal and what survives scrutiny

A new `768→512→512→32` encoder learns source relationships. A 16-way graph-trained gate chooses a persistent chart ID. A shared MLP receives the 32D code and that chart's embedding and returns 2D coordinates. The global overview is a separate, unchanged network. Routing freezes before local-coordinate training in the minimal model. The full proposal expands to a 64D encoder and 3D FiLM/adapted charts and optionally updates the encoder and router in alternating blocks.

This is contract **A plus a retained F overview**. At serving, the required inputs are the canonical source vector, atlas version and optional chart ID. The state is preprocessing, overview weights, encoder weights, router parameters, chart embeddings/adapters, decoder weights, frozen frame transforms and membership/transition policy. The preplaced population additionally needs IDs, root coordinates and per-chart postings/coordinates. There is no hidden source-support search or arrival optimization. Placement itself is independent of other records; loading and searching a chart still scale with its population.

The strongest mechanism is real: a code can retain distinctions lost in the root display, route superposed populations to different named views, and let each view spend its 2D/3D area on a smaller competing population. Chart identity avoids regressing one coordinate to incompatible contextual targets. The proposal correctly refuses to infer a global metric by concatenating chart coordinates or averaging arbitrary frames. This changes the serving contract and local negative distribution relative to the old residual-expert experiment; it is not merely a larger repeat of that recipe.

The qualification is equally important. At top-one membership the charts are a partition, not an overlapping manifold atlas with invertible transitions. They may be disconnected in source space or fragmented on the overview. Persistent chart IDs are sufficient for the stated A contract; they are not evidence of topological charts, semantic names, seamless zoom or a unique detail view for every root pixel. The proposal explicitly recognizes most of this.

## Severity-ranked objections and closure requirements

### R1 — High, architectural attribution: the decoder roster does not isolate chart conditioning

**Location:** proposal §7, especially lines 139–162; math §4.

The retained root scored within each exact window is an excellent filtering control. Comparing the R2 and R3 chart heads with the same frozen learned32 features also usefully removes a changed decoder input. However, a fresh chart head beating the inherited root only identifies a **new local-map recipe**: fresh optimization, local positives/negatives, the code and chart conditioning all change. The proposed new flat head is trained with full eligibility and a different pair population. Evaluating it only with full eligibility does not isolate chart-specific decoding either. The existing experiment remains valid for a local-geometry package, but cannot establish that chart conditioning or shared chart architecture is responsible.

**Repair:** score every available flat geometry inside the *identical* R2/R3 windows; that needs no additional fit. Add one constant-chart-input head trained on exactly the same local pair-event stream, weights, encoder and R3 memberships as the conditioned head. The four-head replacement roster below does this without increasing the proposed number of decoder fits. A superiority-of-sharing claim would still require independent decoders; it need not be a first-screen claim.

**Closure evidence:** a contrast table binding each claim to fixed features, memberships, pair events/weights, head conditioning and eligible references; the matched constant-chart head or explicit withdrawal of chart-conditioning attribution. Future numerical closure requires conditioned-minus-constant improvement within the same view, not merely improvement over root-all.

### R2 — High, objective/implementation: uniform anchor cycling and preserved edge mass are not yet the same sampler

**Location:** proposal lines 64–89 and 143; math lines 61–73.

The text requires cycling all anchor IDs before reuse, samples charts proportional to retained edge mass, samples edges according to original weights, and says the outer weighting preserves total retained edge weights. These requirements need an importance-weight formula or a declared choice of estimand. They are not automatically compatible. The pseudocode also reuses the positive anchor for its negative, whereas the displayed objective permits a separately uniform negative-anchor distribution `A_c`.

For one chart, let retained directed edge weights be `w_ij`, row mass `d_i=Σ_j w_ij`, total mass `W`, and number of positive-degree anchors `n+`. Weighted edge sampling has probability `w_ij/W`. Uniformly cycling anchors and sampling their neighbors proportional to weight instead gives `w_ij/(n+ d_i)`. On the four-node path, the three undirected edges receive masses `(1/3,1/3,1/3)` under weighted-edge sampling but `(3/8,1/4,3/8)` under uniform anchors. Reusing a weighted positive anchor for the negative produces anchor marginal `(1/6,1/3,1/3,1/6)`, rather than `(1/4,1/4,1/4,1/4)`. This changes a gradient, not just bookkeeping. Membership changes between R2 and R3 alter the degree distortion too.

**Repair:** choose and write the complete positive and negative joint distributions. If edge-mass preservation is intended, uniform-anchor draws can use weight `n+ d_i/W`, with the existing chart-mass and overlap factors composed explicitly. If uniform-anchor supervision is intended, keep it but remove the claim of preserving original global edge weights. Sample negative anchors separately when uniform `A_c` is intended, or declare their positive-edge marginal. Bind self/family/positive-negative exclusions, zero-degree handling, kernel `(a,b)`, epsilon and `ρ`; the local objective currently leaves these at the design level.

**Closure evidence:** an exact finite-graph enumeration showing the actual weighted event expectation equals the written objective, including an irregular-degree graph, overlap and zero-retained-degree nodes. No corpus experiment is needed to close this issue. The independent path calculation and correction are in [reviewer_checks.py](reviewer_checks.py).

### R3 — Medium, claim scope: learned32 versus PCA32 is not a dimension-only or equal-supervision comparison

**Location:** proposal lines 139–160 and the conditional deeper trigger.

The proposal honestly calls this a learned32 routing *package*, and correctly identifies a matched learned2 encoder as the missing dimension control. Preserve that qualification in the decision rule. R3 receives approximately 83.9 million code-stage positive-anchor events plus 16 negatives each; PCA receives no corresponding representation fit. R2/R3 share graph-trained router optimization, but not total representation learning or work. A result can demonstrate that supervised nonlinear features are useful beyond PCA, without showing that 32 rather than 2 internal coordinates caused the gain. It also does not establish that a nearest-prototype geometry is special: with free biases this gate is exactly an affine softmax classifier on the code.

**Repair:** make the learned2 comparison mandatory for the claim that higher-dimensional coarse placement is responsible, or record that claim as unresolved and prioritize the matched-width diagnostic over immediately moving to late joint training. Use the same support, source objective, event stream and encoder body; disclose the small output-layer parameter difference and retain equal-time as well as equal-event comparisons. A PCA32-plus-linear projection trained on the same relations is another inexpensive diagnostic of how much nonlinear representation learning matters, but is not an extra required sweep.

**Closure evidence:** a prospective claim ladder: PCA-versus-learned feature package; learned2-versus-learned32 dimension intervention; conditional-versus-constant chart geometry. The initial package test may run without the second comparison, provided its result cannot trigger a dimension-specific conclusion.

### R4 — Medium, mathematical implementation risk: soft balance and temperature calibration do not qualify a hard router

**Location:** proposal line 65; math §3 and §9.

The graph derivative is correct and the proposal already warns that soft agreement differs from hard coverage. The remaining risk needs a concrete qualification endpoint. For every point, set `p_0=1/16+δ` and all other probabilities to `1/16−δ/15`. At `δ=10^-6`, the soft-balance penalty before its coefficient is only `1.07×10^-12`, while every record routes to chart 0. This is a counterexample to soft balance as a hard-load certificate, not a prediction that training will choose it. A graph loss or confidence term can help empirically, but supplies no guarantee.

Moreover, `ℓ_c(z)=2μ_cᵀz/t + b_c−||μ_c||²/t −||z||²/t`; the last term cancels in softmax. Free centers and biases represent arbitrary affine logits. A calibrated fixed `t` does not bound logit slopes once centers can grow, and the centers need not remain representative code locations. Thus margin divided by a genuinely bounded logit Lipschitz constant, not temperature alone, controls perturbation sensitivity.

**Repair:** require training and heldout hard load/C, empty-chart counts, top-one confidence and margin distributions before any decoder stage is interpreted. Declare one training-only calibration/hardening policy and its failure outcome; no adaptive query-batch capacity rule. Record center/logit norms or a bound on their slopes, and reject/clamp an invalid zero temperature from a collapsed distance calibration. Treat top-two membership as another serving policy with its own hard coverage/load, not an inferred result of the top-one surrogate.

**Closure evidence:** add the hardening qualification and a finite synthetic case that fails soft balance while passing its hard-load alarm. Numerical success or failure of the registered router remains empirical. This objection does not justify rejecting learned routing in advance.

### R5 — Medium, late-joint interpretation: freezing router parameters does not freeze eligibility when the encoder moves

**Location:** proposal lines 106 and 166–170.

The full design correctly avoids differentiating through a discrete membership change and freezes membership within blocks. But geometry gradients update the code that the router consumes. With fixed prototypes, those gradients can cross a gate boundary; recomputation then drops or adds pair events. The claim that geometry does not directly reward the router for excluding difficult examples is narrowly true about gate-parameter gradients, not a protection against delayed self-selection of the local objective.

A scalar witness needs no fitted model. Let charts be selected by the sign of `z`, let `D(z)=z`, and let a negative pair start at `z_i=-0.01`, `z_n=-0.10`. For `q=1/(1+r²)`, negative BCE has derivative `−2/[r(1+r²)]≈−22.04` with respect to `z_i`. An algebraic step of size `0.001` moves `z_i` to `+0.0120`; the fixed gate now separates the endpoints. The next membership refresh removes that within-chart negative pair. This is a legitimate possible interaction, but a falling recomputed loss is not improvement on the same objective.

**Repair:** specify which gradient updates reach the encoder in every block. Evaluate fixed original-membership/pair panels alongside each refreshed objective, record gained/lost edge and negative mass, and retain hard C/load plus displayed quality across refreshes. If an attribution to joint representation optimization is desired, use fixed memberships for that comparison; an adaptive-membership joint arm is a separate package. Select this discrimination before the deeper run instead of adding an unbudgeted three-arm sweep.

**Closure evidence:** an explicit block/gradient/event table and a planned fixed-objective audit. No guarantee of convergence is required. The minimal staged test is unaffected.

### R6 — Medium, cost risk: parameter scaling alone does not admit the registered exposure roster

**Location:** proposal §7–8 budget tables and historical timing argument.

The forecast is responsibly labeled and includes failure, projection, preprocessing and companion CPU/storage costs. Nevertheless, the code loss evaluates up to 18 endpoints per positive anchor, not one ordinary MLP example. One full code stage therefore has `1,509,949,440` endpoint evaluations without reuse and approximately `2.03×10^15` dense forward FLOPs, before backward, sampling and memory traffic. Four full decoder stages contain `335,544,320` positive-anchor events. These counts can fit a fast GPU implementation, especially with frozen code caches; they do not follow from “one fifth the parameters.”

If the code plus three trainable routers each receive 81,920 updates inside 0.45 hours, their combined average must exceed 202 updates/s before cache construction and initialization. Four decoders in 0.60 hours require about 152 updates/s in aggregate. These are arithmetic requirements, not measured throughput. Root initialization, fitting PCA32, original-edge partitioning/overlap correction, cached-code construction and exact profile generation need bounded entries in the same admission record.

**Repair:** retain the proposed two-hour cap, but specify the exact per-stage event counts, endpoint-reuse strategy, cache precision, router schedule and cost-only pilot roster. Admit the complete required contrasts, not just the candidate. Use the revised four-head roster below if the chart-conditioning question is primary. If the full roster does not fit, report a routing-only mechanism endpoint or resource limitation; do not convert an underexposed local fit into a family rejection.

**Closure evidence:** a complete arithmetic ledger now and a measured full-pipeline forecast at future admission. There is no request to run that pilot during this research session.

### R7 — Low, contract/reporting: primary top-one charts have no admissible same-point overlap metric

**Location:** inference API, proposal lines 112 and 178, math §7.

With `s=1`, every record is eligible for exactly one chart and `place(x, other_chart)` returns ineligible. Therefore same-point cross-chart disagreement, fitted transitions and overlap-cycle residuals are **not applicable** to the primary contract. Evaluating the decoder outside its declared membership would be an extrapolation diagnostic, not a serving seam measurement. Small seam error also cannot be obtained by silently changing to top-two membership and larger payload.

**Repair:** distinguish top-one cross-boundary exclusion/parent-to-child motion from top-two admissible shared-ID displacement and transition conditioning. Report absent overlap as N/A, never zero. Keep any top-two branch's chart training, membership, payload and fallback costs separate. State whether transitions are only descriptive alignment or part of a navigation operation.

**Closure evidence:** a metric-applicability table for `s=1`, `s=2` and parent fallback. A continuous seam guarantee is not required for the named-view test.

## Independent primary-source audit

I independently opened and read the following primary sections, rather than relying on the proposal's reading record. The proposal is largely careful about their limitations.

| Primary source checked | What the source establishes and what transfers |
|---|---|
| [Chart Auto-Encoders, §3.1 Theorems 2–3; §4, equations (3)–(5)](https://arxiv.org/pdf/1912.10094) | The approximation construction assumes a compact intrinsic-dimensional manifold, reach and sufficiently dense/uniform support; its reconstruction statement is existential. §4 really has an intermediate encoder, chart encoders/decoders and a chart predictor, with special initialization and Lipschitz control. P1 borrows intermediate features and chart identities, but has neither reconstruction supervision nor a demonstrated intrinsic-2D/3D manifold. The paper does not establish P1's source-neighbor preservation, unseen coverage or optimizer success. P1 correctly does not import those guarantees. |
| [Damrich–Hamprecht, §5 Theorem 5.1, equation (13); §6, equations (14)–(18)](https://proceedings.neurips.cc/paper/2021/file/2de5d16682c3c35007e4e92982f1a2ba-Paper.pdf) | The effective parametric loss depends on batch negative construction and degree factors; its negative coefficient differs from the nonparametric formula. This directly supports auditing event distributions, rather than treating shared graph/step counts as matched objectives. P1's independently uniform within-chart negative sampler is a new objective and does not inherit equation (13) automatically. R2 concerns P1's own stated sampler, not a claim that the pinned runtime has the historical bug. |
| [Teh–Roweis, §2, equations (1)–(3) and (7)–(9)](https://papers.nips.cc/paper/2180-automatic-alignment-of-local-representations.pdf) | Local representations and responsibilities form a fixed design matrix; global coordinates are restricted to a responsibility-weighted affine family. A constrained quadratic problem yields a generalized eigenproblem. This supports a post-fit coordination baseline under that family, not an assertion that arbitrary independently distorted chart coordinates have a consistent Euclidean stitch. P1's restriction is appropriate. |
| [Partition of Unity Networks, equations (1)–(5), Theorem 1 and discussion immediately after it](https://ceur-ws.org/Vol-2964/article_180.pdf) | The approximation bound is for a common smooth supervised target and depends on gate-support diameter. Globally supported practical gates are explicitly distinguished from the compact-support motivation. This does not supply a good global 2D target, compact eligible windows or source-neighbor fidelity. P1's conditional blending inequality is sound, and its refusal to average incompatible charts is justified. |
| [Hierarchical POU Networks, §3, equations (14)–(19)](https://proceedings.mlr.press/v190/trask22a/trask22a.pdf) | The expert update is weighted least squares for polynomial regressors; the gate update is a separate optimization. The paper itself reports a problematic variance update and caveats about combining EM jumps with Adam momentum. P1's relational decoder lacks that closed-form expert solve. Alternating stages are an adaptation, without inherited convergence or timing guarantees. |

HyperNetworks, Brand and Parametric UMAP were not independently re-audited in this review; their secondary role does not support a decisive claim here. The local runtime model and relevant kernel/forward/BCE code were read directly. It implements a real residual-bottleneck overview with a final up-projection ReLU. P1's SiLU/linear new path avoids that particular all-zero-ReLU construction but does not repair the retained overview or prove injectivity. Its epsilon-shifted proposed chart kernel also is not byte-identical to the runtime's zero-radius-guarded kernel; freeze it as an explicit new recipe if used.

## Mathematical and synthetic checks

The proposal's coassignment derivative follows from `∂p_a/∂ℓ_c=p_a(1[a=c]−p_c)`. Differentiating the dot product gives `∂C_ij/∂ℓ_ic=p_ic(p_jc−C_ij)`, yielding exactly its negative-log gradient. Independent finite differences agree within `1.82×10^-10`. Both endpoints must contribute when encoder/router parameters are shared. The hard argmax itself has zero derivative almost everywhere and is undefined on ties; the proposal correctly uses a soft surrogate and deterministic serving ties rather than pretending this is exact hard-coverage differentiation.

A useful quantitative bridge is available. Let `a_i=argmax p_i` and `η_i=1−p_i,a_i`. Coupling independently drawn chart labels to their modes gives

`|1[a_i=a_j]−p_iᵀp_j| ≤ η_i+η_j`.

Likewise `|1[a_i=c]−p_ic|≤η_i` for every chart. These bounds do not validate the logarithmic training loss or unseen transfer, but explain why low-confidence routing makes soft load/coverage uninformative. The tiny check verifies the inequality on 1,000 synthetic probability pairs. The explicit soft-balance counterexample is stronger than a random test.

The local overlap accounting is algebraically correct **if** its sampling distribution is implemented: sampling chart `c` with probability `W_c/W_total` and then edge `(i,j)` with probability `w_ij^c/W_c` produces `w_ij^c/W_total`; summing over its containing charts restores the original retained edge weight. R2 identifies the extra factor introduced by cycling anchors and the separate negative-anchor distribution, not an error in this cancellation.

The exact identity `1−R=(1−C)+(C−R)` and the simplex exclusion construction are sound. A perfect hidden code cannot recover neighbors outside a chart. Fixed K also implies average chart population grows with R. The opposite-frame blending example, PoU triangle-inequality bound and PoU Jacobian are correct. A soft mixture can amplify expert disagreement through gate derivatives; hard top-k can jump at switches. None of this rules out named charts.

Identifiability is limited in expected ways. Chart labels can be permuted, code orientation is not intrinsically meaningful, and pairwise chart objectives leave rigid frame freedoms. Versioning and frozen transforms make a particular fit persistent without identifying a unique scientific atlas. Per-coordinate variance regularization is not a rank guarantee: setting all m coordinates to the same scalar divided by `√m` meets the target coordinate variances while having rank one. Effective-rank and collision diagnostics remain necessary; this is an empirical optimization risk, not an impossibility claim.

The independent [check script](reviewer_checks.py) uses only Python's standard library and synthetic scalars/graphs, with a 256 MiB address-space cap, hidden CUDA, all requested numerical thread variables set to one, nice 19 and a ten-second timeout. It completed successfully. The researcher's original tiny script also reproduced its [saved output byte-for-byte](reproduced-track-checks.json). The folded-sheet result proves a possible routing mechanism for its deliberately superposed overview. It does not show that PCA32 loses that distinction, that a network learns it, or that either corpus generalizes that way.

## Serving, state and measured-failure audit

The counts check out: minimal encoder **672,800**, minimal new 2D path **696,626**, full encoder **3,608,896**, full new 3D path **3,742,291** parameters. The proposed totals including the small overview are correct. The minimal decoder sees 48 inputs, not 32 alone. The full decoder's 1,024 FiLM values and 2,048 rank-four adapter values per chart have been included. Multiplying by four gives the claimed FP32 payloads. Dense forward FLOP estimates are reasonable approximations, not latency claims.

The retained overview and MONET preprocessing count at serving. Training code caches are reconstructible state, but their construction and reads count. Direct projection removes the native atlas's expensive source-support searches only if approximation quality is adequate; the existing roughly 106/171 ms singleton measurements are not latency predictions for P1. Exact byte parity across varying batch shapes remains a qualification issue, and the proposed per-record reference kernel is a legitimate fallback only with its measured throughput reported.

The top-two cache arithmetic is correct under its stated format: shared uint64 ID and 2D root take 16 bytes/record, then two `(uint32 row,d float32)` postings add 24 bytes in 2D or 32 in 3D, totaling **40/48 bytes per record**. Top-one 2D would be 28 bytes before extra tables/indexes. At 100M records this is 4.0/4.8 GB of top-two raw state; a balanced top-one chart holds 6.25M records. Low model-state cost does not establish low chart-loading/rendering cost. The proposal explicitly acknowledges this and should retain it.

The old failures are addressed in different degrees:

- **Inconsistent teacher coordinates:** genuinely avoided by conditioning on a frozen named view and fitting source relations; arbitrary coordinate averaging is unnecessary.
- **Window exclusion:** directly targeted, but only hard unseen C at matched loading establishes progress. Root/PCA controls are necessary and present.
- **Crowding within a window:** left unresolved. Thirty-two hidden coordinates do not enlarge the displayed local geometry. The fitted t-SNE dimension result is a warning, not a neural impossibility theorem.
- **Limited positive supervision:** the planned million-ID cycling improves on the old 33,766-recipient problem if R2 is repaired and actual surviving positive-degree exposure is reported.
- **All-zero final ReLU:** removed from the new path, with no guarantee against other collapse or the inherited root failure.
- **Full-density degradation:** not solved by a fixed 16-way split. The proposed 1M result, and optional 4M tier, cannot certify hundred-million utility.

One freshness correction is needed in the revision. The proposal's timestamped earlier snapshot said paired OpenAlex native3D was not yet reported. The [current batch2 report](../../../basemap-universality-capacity/batch2/report.md), updated `2026-10-30T03:22:30.320204+00:00`, now reports OpenAlex full-work B15 **+2.075 pp [1.851,2.318]** and B250 **+6.727 pp [6.149,7.285]**. This does not invalidate the frozen snapshot; preserve it and add the dated update. The separate [window-ceiling study](../../../basemap-universality-capacity/batch2/hierarchy-window-report.md) has A4M neural-overview K=16 coverage of 79.60% on OpenAlex and 91.16% on MONET at 1M references; these are a different root/support/reference condition from the native-atlas 61.55%/73.89% values cited in P1. Do not merge those into one baseline or infer attainable improvement from the weaker condition. R0 must use the actual declared neural parent and its own frozen tree; the contextual A4M scores cannot stand in for an unmeasured A1M parent. The native atlas's support-search latency is likewise a distinct comparator, not an inherited neural-placement cost.

## Minimum discriminating future test within the portfolio

Keep the first screen at **OpenAlex, 1M registered support, clean1M references, K=16, top-one membership, 2D charts and the staged minimal encoder**. Keep the existing family-disjoint development roles and sealed confirmation. The 262,144-reference checkpoint can diagnose feasibility but cannot replace the registered 1M endpoint.

1. **Routing:** retain R0 root balanced tree, R1 graph-trained root2 gate, R2 graph-trained PCA32 gate, and R3 graph-trained learned32 gate. Measure hard full-source C and query-weighted mean/p95/p99 payload first. If there is no matched-payload comparison, report a frontier rather than a mechanism pass. Equalizing nominal K is insufficient. Do not select an inference chart by source truth or select a favorable checkpoint post hoc.
2. **Geometry, four fits:** replace the current decoder roster with the table below. Freeze all listed memberships, inputs and samplers. Always score unchanged root coordinates inside each corresponding window and root-all. Score the constant-chart geometry both inside R3 windows and globally, keeping those outputs separate. If the originally proposed global-objective flat decoder is retained, score its coordinates inside R2/R3 too; treat that as another fit only if the budget admits it.

| Head | Features | Membership and local pair distribution | Chart input | Primary contrast |
|---|---|---|---|---|
| H1 | PCA32 | R2 | Actual chart ID | Simplest PCA atlas package |
| H2 | Learned32, frozen | Exactly the same R2 pairs/weights as H1 | Actual chart ID | Learned decoder features beyond PCA |
| H3 | Learned32, frozen | R3 | Actual chart ID | Routing-package effect relative to H2, with eligibility/target changes disclosed |
| H4 | Same learned32 | Exactly the same R3 pairs/weights as H3 | One constant chart input | Chart conditioning beyond the same local objective/filtering |

H4 uses one global frame with no chart-specific post-transform; otherwise the null would reintroduce chart information after the decoder. Per-chart similarities preserve within-chart ranks, but their effect on global coordinates cannot be ignored. Match the initialization policy and report H4's small reduction in active chart-embedding parameters.

3. **Attribution and exposure:** H1/H2 share event identities and weights, as do H3/H4. Different routers need their own retained-mass/exposure reports. Count unique positive anchors/endpoints/edges, not only 83.9M repeated events. Keep the registered half/full checkpoints and fitted/unseen panels. If routing wins but higher-dimensional attribution matters, spend the one diagnostic allowance on learned2 before the full late-joint model. This is conditional scientific prioritization, not automatic additional allocation.
4. **Decision:** preserve the proposed relative excluded-mass margin and payload bands, and the +0.5 pp local B15 investigation margin with broad-budget harm limits. Bind the complete contrast/checkpoint family before outcomes; three routing contrasts alone do not cover the decoder comparisons. Retain all fixed/fractional budgets, C=0 as undefined conditional recall with its frequency, zero/inverse tails, source-distance excess, collisions, common boundary cohorts and applicability-qualified seam metrics. A local gain below root-all remains a scoped mechanism result.

This tests whether supervised 32D routing beats strong simple routers and whether actual chart conditioning improves geometry beyond local training and filtering. It does not establish robust chart count, seed/draw stability, manifold identifiability, full-density adequacy, shared-decoder superiority over independent heads, or the best output dimension. Those are valid unresolved questions rather than automatic reasons to fail the screen.

The proposed **2 initial GPU-stage hours, at most 6 total if selected**, is an appropriate *conditional request*: 4.17% initially and 12.5% maximum of the entire **48-hour portfolio**. It is not an entitlement and the review authorizes no run. The full two-space staged/joint roster needs its own measured forecast after R5 is resolved; one-space selection must occur before its quality outcomes. Do not fund both joint training and sharing/seam sweeps by reusing the same four-hour number. If the two-hour roster cannot complete with meaningful exposure, its unanswered contrasts remain resource-limited.

## Coordinator handoff

**Strongest insight:** persistent named charts can use higher-dimensional distinctions without inventing an impossible average global frame, and coverage versus within-view distortion is cleanly separable.

**Most serious repair:** the current comparisons identify a local-map package, not chart conditioning; the actual anchor/edge/negative sampling must also be made mathematically consistent before training.

**Minimum future discriminator:** matched-payload learned32 versus PCA/root routing, then the four-head table with a constant-chart head on identical local events. Keep learned2 mandatory only for a higher-dimensional causal claim.

**Budget:** the requested two-hour screen and conditional six-hour track ceiling can compete within 48 total hours, subject to whole-roster cost admission. No current numerical result justifies the deeper architecture yet. Freeze this review and request a preserved researcher revision with an R1–R7 response table.
