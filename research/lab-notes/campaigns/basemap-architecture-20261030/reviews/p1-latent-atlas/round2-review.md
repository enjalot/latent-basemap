# P1 independent adversarial review — round 2

**Disposition: repair the bounded issues below, then test the three-head minimal form.** This is a materially different and falsifiable mechanism from round 1. Its central fixed-tree comparison survives the mathematical and primary-source audit. I found no high-severity invalid comparison or family-wide impossibility. The most useful new finding is an exact serving simplification: the additive control can remove every hidden output factor after fitting, while the composed model can remove terminal hidden states. Training parameter counts therefore need a separate compiled-serving table. The learned-routing follow-up also needs a complete zero-edge failure rule and an unambiguous selection rule. None of these repairs requires another neural fit.

Reviewed: [proposal](../../tracks/p1-latent-atlas/round2-proposal.md), [math](../../tracks/p1-latent-atlas/round2-math.md), [sources](../../tracks/p1-latent-atlas/round2-sources.md), exact fixture and manifest. Proposal SHA256 is **`8a35e095ced4dbd32f3a9130c9412216ed2cde91eeeb804c7fe03f9784372295`**. All five submitted artifact hashes match the frozen manifest; the original receipt reproduces exactly. The [reviewer checks](round2-reviewer-checks.json) record the complete frozen hashes, independent calculations and original manifest hash. No other unpublished round-two proposal was read. Round-one and shared reviews are preserved.

## What the architecture actually does

A frozen training-only PCA64 and axis-split tree assign each canonical source vector a depth-four path. The inherited A4M neural **3D** root supplies a common additive coordinate baseline. A learned 64D stem is updated by four selected low-rank nonlinear residual modules. The model emits a persistent 3D coordinate at every prefix; it does not average incompatible chart teachers. Early modules are shared by related descendants, while later parameters specialize to smaller populations. The plausible gain is a useful allocation and optimization prior, not a guaranteed reduction in excluded source neighbors.

This is an A hierarchy with a separate F overview. Required serving inputs are canonical x, release and optionally a prefix/depth. Persistent state includes the root and its preprocessing, PCA mean/eigenbasis/scale, full tree, head weights, registry and numerical execution policy. Serving one view uses its selected path. Storing all views requires four coordinates/postings per reference; it is not one global Euclidean map or an invisible candidate union. Point-selected child/parent navigation is defined, and arbitrary root-rectangle selection is honestly unsupported.

The three comparisons have useful, distinct interpretations:

- **Hcomp−Hadd:** same tree, source information, parameter shapes, initial outputs, objective, positive/negative events and prefix sharing; the intervention is downstream dependence on transformed hidden state. It can establish a composition benefit for this recipe.
- **Either hierarchy−Hshared:** approximately matched **training parameterization size**, with a different sharing, depth and active-work pattern. This is a package comparison against the registered two-hidden-layer conditioned MLP, not superiority over every dense network or proof that sparsity itself caused the gain.
- **Learned tree−PCA tree:** added graph supervision and changed eligibility/local measures. The follow-up correctly calls this a routing package and compares its two new heads within the same new memberships. It does not re-establish composition necessity on that new tree without Hadd; no additional Hadd fit is required if that claim remains open.

## Severity-ranked findings

### R2-1 — Medium: raw training factors overstate the additive control's required serving capacity

**Evidence:** proposal lines 34–50, math §6. The reported counts are correct for the specified unfused graphs. But Hadd has no nonlinearity between each `U_u` and the shared output matrix B. Set `C_u=B U_u`, a 3×16 matrix. Exactly,

`y_v = r + sum_(u in path(v)) C_u SiLU(V_u[h0;z]+b_u)`.

This retains all nonlinear features and every prefix output while removing every 64×16 U and the 3×64 B from a frozen Hadd release. Its learned function is unchanged in real arithmetic. Hcomp also allows `y_child=y_parent+C_child phi_child`: keep U only where hidden state feeds a descendant. A terminal hidden state is never consumed by any requested view and can be omitted. Hshared can merge its common first-layer bias into its node-bias lookup.

One explicit compilation, excluding the common root/PCA/tree, gives:

| Frozen head | Stored scalar values | Values touched on a leaf path | Dense leaf FLOPs | Dense all-prefix FLOPs |
|---|---:|---:|---:|---:|
| Hadd, folded outputs | 67,520 | 12,608 | 24,960 | 24,960 |
| Hcomp, folded outputs and terminal-state elimination | 81,856 | 15,680 | 31,104 | 31,104 |
| Hshared, merged node/common bias | 96,824 | 89,110 | 177,156 | Four node evaluations; measure shared work |

These are constructive representations, not proofs of globally minimal state. The independent matrix fixture verifies all prefix outputs before/after both tree folds within **2.23×10^-16** in Python double precision. FP32 arithmetic reassociation and rank/tie sensitivity still need actual export checks.

**Repair:** retain the same three training fits and their matched training parameters. Add separate training-state and compiled-serving tables. Forecast/profile these algebraically simplified exports, or explicitly limit any cost claim to the unfused implementation and leave superiority over the folded control unresolved. Include actual lookup/activation/dispatch work and common-root cost. No reallocated-capacity Hadd fit is mandatory. Folding does not make training in the reduced variables equivalent to Adam on the original factors, and it does not invalidate Hcomp−Hadd as the intended parameterization intervention.

**Closure:** equations/counts, a declared export convention and a bounded parity/profile entry inside the existing pilot. No corpus-quality result is needed to close the design issue.

### R2-2 — Medium, follow-up only: balanced learned children can have undefined next-level graph objectives

**Evidence:** proposal lines 132–134 versus math §7. A learned level is explicitly qualified on child record fractions, and rollback is triggered by failing that test. The next level's objective divides by each parent's retained edge mass `W_parent`. The math correctly requires that mass to be nonzero, but the transition algorithm does not say what happens when a balanced child has none. The final leaf-positive-anchor test occurs too late to define that next training stage. A recomputed median fallback can itself fail the stated child-load or positive-support conditions.

For example, use directed positives between 0↔2 and 1↔3, and split `{0,1}|{2,3}`. Both child fractions are 1/2, while both child edge masses are zero. This is a logical witness, not a claim that the soft graph objective will usually choose it. The existing soft objective cannot replace the hard qualification branch.

**Repair:** before training another level, qualify every actual hard parent for finite positive graph mass. Specify one deterministic outcome: stop the follow-up as an unqualified routing recipe, or apply the already-budgeted single training-only rollback using an explicitly expanded qualification rule. Recheck the rollback; if it still fails, stop rather than divide by zero, drop a parent, renormalize parent weights or shorten the tree. Keep all attempted work. No additional retry or graph rebuild is required.

**Closure:** a complete level-transition/failure table and a tiny balanced-zero-edge fixture. This does not block the initial fixed-tree screen, whose full leaf qualification already implies positive parent mass.

### R2-3 — Medium: define the null and follow-up selection outcomes before results

**Evidence:** proposal lines 122–130. The positive composition threshold is clear. “Hcomp matching Hadd” is not operationally defined, however, and must not mean merely failing the superiority test or obtaining an interval containing zero. Also, the initial rule says to prefer Hshared when it matches quality and wins complete cost, while the follow-up rule selects Hcomp whenever its Hcomp−Hadd contrast passes. Those can occur together: Hadd can be weak, Hcomp somewhat better, and Hshared better still. Finally, “substantial excluded neighbor mass” is an unspecified continuation trigger.

**Repair:** add a short prospective decision table. Distinguish established useful composition gain, a confidence bound excluding the declared useful gain, and unresolved gain because of uncertainty or fit/exposure limitations. For example, an upper interval bound below +0.5 pp can exclude the declared worthwhile B15 gain without claiming exact equivalence; retain the harm/fit qualifications. Explicitly resolve the Hshared-dominance case and bind the excluded-mass trigger or the coordinator's bounded selection decision. Choosing Hadd for an economical follow-up can be reasonable while composition remains unresolved; label that choice honestly. No extra seed, control or fit is required.

**Closure:** the same registered contrast family maps to one stated disposition and at most one selected deeper card. This is a decision-rule repair, not a demand that every exploratory result meet deployment standards.

### R2-4 — Low: the negative-sampler receipt covers less than its wording suggests

**Evidence:** `round2_checks.py` has 16 positive incidences across eight records and two levels—every possible record/level incidence in that fixture is positive. Thus it does not exercise a zero-positive-degree negative anchor. It has no family labels and symmetrizes every edge, so it cannot catch missing family exclusions or an implementation that checks only outgoing neighbors. For negatives it checks total nonempty plus empty mass, not a published independent per-event joint measure. Many incorrect anchor distributions also sum to one.

The written objective is sound; this is a verification gap, not evidence of an incorrect future sampler. The round-one fixture covered some of these cases, but it is not a test of this revised multilevel generator.

**Repair:** extend one bounded rational fixture with a zero-retained-degree member, a same-family nonpositive pair and an asymmetric directed edge. Publish/check individual negative event masses and empty draw mass against the written level/node/anchor/endpoint measure. Keep actual runtime parity a future admission check. Add importance-weight extrema/effective sample size to the existing event receipt if inexpensive; that reporting is useful but not an additional fit requirement.

**Closure:** a small exact receipt and precise statement of what it verifies.

## Independent primary-source audit

I opened the primary method sections and implementations below, rather than relying on the proposal's summaries. The claimed transfers are mostly appropriately restricted.

| Source checked | Source result and consequence for P1 |
|---|---|
| [Adaptive Neural Trees, §3.1–3.2, equation (1), §4.1](https://proceedings.mlr.press/v97/tanno19a/tanno19a.pdf) | Edge transformers compose along paths; routers consume transformed features; the predictive model is a path-probability mixture. Greedy single-path inference is an explicit approximation to that mixture. P1's fixed hard routes and prefix outputs are a different, well-defined adaptation, with no inherited source-neighbor or atlas guarantee. Its initial hard training avoids an unmeasured soft-to-hard switch. |
| [Fast Feedforward Networks, Algorithm 1; hardening, fragmentation and complexity sections](https://arxiv.org/html/2308.14711v2) | Training evaluates a mixture across regions, whereas inference follows selected nodes and a leaf. The training-size/inference-size distinction and reduced samples per hard region directly support P1's state/work/exposure ledger. The paper's layer speedups cannot predict complete basemap insertion, and its leaves do not implement P1's nonlinear prefix refinement. |
| [GMRA, Definition 2.1, equation (2.19), Theorem 2.3](https://arxiv.org/pdf/1105.4924) | Nested cells have geometric size/containment assumptions; coarse-plus-detail operators reconstruct ambient geometry. The approximation theorem assumes a compact smooth manifold and an appropriate measure/construction. An axis-median split on arbitrary PCA64 features is not automatically that decomposition. The source motivates an additive competitor, not low-dimensional neighbor fidelity. |
| [Mhaskar–Liao–Poggio, §4.1, Theorems 1–2](https://cdn.aaai.org/ojs/10913/10913-13-14441-1-2-20201228.pdf) | The favorable deep rate assumes a target with matching low-arity compositional structure and regular constituents. A binary partition of the input domain is not that hypothesis. P1 correctly declines to apply the bound to its 128-input edge functions or its optimization trajectory. |

The current official [ANT `Tree` implementation](https://raw.githubusercontent.com/rtanno21609/AdaptiveNeuralTrees/master/models.py) loops over allocated paths/nodes in its visible traversal routines. A hard output gate alone does not remove those operations. The [FFF implementation](https://raw.githubusercontent.com/pbelcak/fastfeedforward/main/fastfeedforward/fff.py) separately implements all-node training mixtures and indexed hard evaluation; its evaluation also has per-example leaf work. These inspections support requiring an actual selected-branch implementation and timing it. They do not supply P1's kernel or numerical parity. Both URLs are moving branches; pin any implementation actually reused. No repository was cloned or executed.

## Mathematical checks beyond the objections

The fixed-route recurrence is correct:

`J_child=(I+U D Vh)J_parent+U D Vz`.

A new small matrix-valued check gives maximum finite-difference discrepancy **1.88×10^-12**. The full derivative must be `J_root,x+B(J_view,z−J_0,z)T`, because the root need not factor through PCA64; the math document makes exactly this distinction. The rank bound on the state-only product follows by telescoping, and it does not bound the injected-input contribution or remove the three-row output bottleneck. The parameter-support argument correctly removes direct private-branch cross-coupling while retaining common-prefix/stem/readout interference. Its qualification about Adam momentum is appropriate.

The multilevel positive sampler also matches its written finite sum:

`(1/A)(w_ij/d_vi)(A omega_l d_vi/W_l)=omega_l w_ij/W_l`.

Each level is a distinct named-view objective, so equal per-level weighting need not divide an edge by its number of shared prefixes. Independent negatives, untouched empty-set denominator and absence of random importance renormalization are correctly specified. These identities concern fixed parameters and exact measures; reshuffling, clipping and Adam do not become an unbiased optimization trajectory by implication.

The learned-router balance estimator is a sound improvement over squaring one noisy minibatch mean. For independent estimates `m_A,m_B`, its expected product is `4(2m−1)^2`; differentiating the finite expectation gives the stated gradient. I independently checked both value and gradient on a three-point probability population: the target/product expectation is **16/225**, and the derivative for a common logit shift is **−392/1125**. Squaring one eight-point sample mean would add **37/225** in this example. The two-group estimator may be negative on a draw and remains a potentially noisy surrogate; it supplies no hard-load guarantee.

The inherited boundary counterexample reproduces. Its outliers force the chosen maximum-variance PCA axis, and the balanced split loses all core top-one neighbors. It would fail the proposed source-positive qualification, as the proposal acknowledges; its proper use is to refute balance as a universal coverage certificate. More generally, nested eligibility gives `C_(l+1)≤C_l`; descendants cannot recover source mass excluded by an ancestor. Use explicit parentheses in the conditional-loss notation, `e_l=1−C_(l+1)/C_l`, with undefined ratios after zero coverage.

## Experiment, navigation and full-cost audit

The experiment now controls the principal alternatives well. The same original source truth, query/reference identities and complete PCA/tree membership function fix C exactly across heads. Unchanged-root coordinates inside those windows expose filtering gains. The root-coordinate tree is a useful zero-fit routing control, but cannot establish the quality of a trained head on that tree. A4M3D is the correct common inherited root for this screen; neither round-one A4M2D coverage nor native-support insertion latency may be borrowed. Known exposure unions and unknown upstream overlaps are separated correctly.

The requested three fits contain **251,658,240 positive items**, **1,258,291,200 negative draws** and at most **3,019,898,880 endpoints**. The **245.1 TFLOP** dense-forward upper bound and **809.3 GB** independent gather upper bound are arithmetically correct for the unfused training graphs. The one-hour fitting slot requires about **68.27 aggregate updates/s**, before unrelated preparation/scoring. A selected branch is sparse per endpoint; a large mixed batch may touch nearly all resident blocks, so dense optimizer state and actual dispatch still matter.

All-level scoring deserves the existing explicit cost cap. At perfectly balanced loads, the four nonroot prefix payloads sum to `R(1/2+1/4+1/8+1/16)=15R/16` per query, **15 times** one leaf's `R/16` candidate volume. This is not a runtime multiplier—distance/cache/prefix work can be reused—but a leaf-only scorer extrapolation would undercount the requested profile. The pilot correctly requires all prefixes, both registered checkpoints, controls, truth construction when incompatible, and 1.25 headroom. The 4 GiB host/GPU and scratch caps must be measured with the real reused graph, streaming inputs and scoring workspaces, not only the 268 MB feature cache. No timing has been established here.

The navigation contract is coherent. Siblings have no legal same-point overlap; parent/child views do. Training-fitted child→parent similarities, destination-normalized heldout residuals, radius/condition reporting and frame-qualified raw motion address the earlier seam objections. This is descriptive alignment and discrete point-selected navigation, not continuous root-screen zoom. Four stored prefix coordinates/postings cost the stated **84 bytes/record** before indexes; at 100M, 8.4 GB is separate from model state. Six-level/64-leaf capacity is an unfunded future option, not a result or hidden arm. Sixteen balanced leaves still expose roughly 6.25M references per leaf at 100M.

## Smallest useful test and round-one versus round-two choice

Keep exactly **Hcomp, Hadd and Hshared on the same qualified PCA64 tree**, with the registered root/window controls. Do not add a deeper dense fit, independent leaves, new code encoder, learned2 control or depth sweep to this first card. The strongest simpler explanation is that additive prefixes or the conditioned MLP already supply the useful local geometry. Hcomp−Hadd is indispensable for composition; Hshared is indispensable for deciding whether this sparse prefix package merits further work. The folding audit adds a fair serving representation, not another training arm.

I would prioritize **round 2's initial card for the conditional-capacity question**. It changes fewer learned components, directly tests nonlinear composition, and leaves improved eligibility out of its primary attribution. Prefer **round 1** when the question is whether learned source geometry can improve coverage beyond root/PCA routing. The two cards use different root dimensions, inputs/objectives and views; their absolute quality scores are not a causal R1-versus-R2 comparison.

The maximum R2 request remains **2+3=5 GPU-stage hours**, within P1's competing six-hour envelope and the portfolio's **48-hour total**. Choosing both two-hour initial cards leaves only two hours and therefore does not admit the unchanged three-hour follow-up. The larger L6 architecture receives no implicit funding. Actual admissibility requires the future complete cost/validity pilot; resource failure, inadequate exposure and uncertain effects remain distinct from rejecting the mechanism.

The strongest surviving idea is nonlinear shared-prefix refinement with explicit private fine parameters. The strongest adverse explanation is that the same geometry is obtained by the folded additive control, while early cuts permanently discard the important neighbors. The repaired three-arm screen can distinguish these possibilities. It cannot establish intrinsic dimension, semantic charts, composition necessity on a changed tree, fit/seed robustness or useful full-density resolution.

All new execution was bounded standard-library synthetic arithmetic: CUDA hidden, one worker, numerical thread variables one, nice 19, 256 MiB address-space cap and ten-second CPU limits. No GPU, corpus, checkpoint, protected outcome, source-graph rebuild, queue/controller/lease change or child agent was used. The [reproduced receipt](round2-reproduced-track-checks.json), [independent script](round2-reviewer-checks.py) and [results](round2-reviewer-checks.json) are preserved for the revision/closure cycle.
