# Tentative plan for ranking and zoom conditioned basemaps

**October 26 planning addendum:** The [new exploration portfolio](plan-basemap-cross-domain-exploration-20261026.md#p1-learned-detail-and-identifiable-scale-conditioning) gives the untested zoom question an independent future route. Two levels with a frozen overview can be equivalent to a switched static residual; testing conditioning benefits requires two learned scales and matched controls. The historical ranking rejection and continuation rule below remain unchanged. No new fit is admitted by this addendum. Use the [exploration evaluation framework](basemap-exploration-evaluation.md) for prospective mechanism and utility decisions.

**October 22 authorized execution:** [Tile contained zoom research over 24 hours](plan-small-scale-zoom-20261022.md) adds the owner's requested stable tile/voxel ownership, discrete rearrangement within cells, and mandatory 2M-support comparisons against up to 8M unseen / 10M mixed references. Small 65K–262K experiments guide the mechanism, with an eight-GPU-hour ceiling. Smooth transitions are deferred. Execution began at 17:41:40 UTC October 22; see the [campaign log](../logs/process/2026-10-22_tile-zoom-campaign.md). The completed study and original design below remain the historical record.

**Opened:** October 19, 2026. **Status, October 22:** the first registered flat-ranking study is complete and rejected on all three tested conditions. The eight-condition common 2M development baseline is available. Conditional two-level quality training was not triggered; the implementation passed structural qualification only. The broader research design below is retained for future, separately registered interventions.

**October 21–22 execution note:** The owner authorized a 24-hour campaign and prioritized repairing OpenAlex's inconsistent native recipe. The common 2M development baseline is frozen across all eight conditions (24 cells, 144 public panels). All three registered 512K ranking/control pairs passed numerical qualification in 23.9 elapsed minutes. The three matched 2M pairs took 77.7 elapsed minutes after prepared inputs; B250 fell by 7.20 pp on FineWeb, 7.70 pp on DINO PCA and 5.85 pp on OpenAlex. All fail benefit and retention, so the continuation rule does not trigger zoom quality training with this intervention. The two-level implementation passed structural checks only. Corrected OpenAlex 3D/4M baselines, public scores, geometry, matched density and growth/stability comparisons are complete. No new sealed test was opened. See the [campaign log](../logs/process/2026-10-21_ranking-zoom-campaign.md) for results, costs and the frozen decision; historical native OpenAlex results do not serve as the shared neural baseline.

The objective is one learned map f(x,z), taking an original embedding and an explicit zoom level, that improves local neighborhood fidelity as density grows while preserving a useful overview. Fixed zoom levels are acceptable. The initial deployed computation is a deterministic network forward pass; source-neighbor search, coordinate fitting, and local teachers may support training and diagnosis.

The [benchmark plan](plan-basemap-benchmark.md) supplies the common data, roles, baselines, and evaluation sizes. Its [metric review](../research/reviews/2026-10-19-basemap-benchmark-metric-review.md) identifies the additional coverage, ranking, density, and transition measurements this work needs. The [literature review](../research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md) supplies the mathematical proposals and primary sources. Earlier hierarchy results motivate hypotheses; their mixed sizes and pipelines do not select a winner for the new benchmark.

## 1. Questions the benchmark must answer first

Use the development baseline results to distinguish these cases. They are diagnoses to investigate, not mutually exclusive explanations.

| Benchmark pattern | First investigation | What the pattern alone cannot establish |
| --- | --- | --- |
| Neural fitted-row quality is substantially below a flexible coordinate map on the same training population | Learning objective, optimization, and network representation; then a controlled teacher/student comparison | A neural-versus-UMAP gap alone is not a capacity estimate. |
| Fitted points rank well but unseen queries or unseen references do poorly | Generalization, support coverage, and consistency of projection | More zoom levels may reproduce the same out-of-sample failure. |
| Fixed-model recovery falls sharply as unseen reference density increases | Which true neighbors are displaced, local collision severity, and scale-specific detail | Density sensitivity does not prove that more MLP depth is the remedy. |
| Restricted views have low coverage but good conditional recovery | Eligibility policy and cross-boundary context | Improving coverage may introduce competitors and lower tight-budget recall. |
| Coverage is high but true neighbors have poor map ranks | Relative-order training and expressive local detail | Smooth seams alone may leave these ranks unchanged. |
| Coarse and fine objectives trade off on the same rows | A shared model conditioned on scale | Endpoint gains do not guarantee good intermediate zoom. |

The benchmark's fixed 1M held-out panel is the main training-size comparison. Its frozen-model density ladder provides the scale diagnostic. The mixed `train ∪ proj` panel remains the deployment-density check. Keep their source truth and interpretations separate.

## 2. Readiness and shared experimental contract

Start research comparisons once the benchmark owner has frozen the relevant 2M development baseline table, role manifests, exact truth, scorer, and method configurations for all eight conditions. The 4M extension is the scale confirmation stage when those baselines are ready. The 512K stage is for numerical qualification, timing, and debugging; it supports no comparative quality claim under the benchmark rules.

Before a study, declare its candidate/control pair, primary population and metric, other retention requirements, dataset conditions, seeds, compute limits, and stop rule. Architecture exploration uses dev queries. Sealed test evaluation follows the benchmark's frozen candidate-family policy; do not use test baseline results to select architecture or margins.

Use the same training IDs, source metric, graph where applicable, query/reference identities, and inference contract in a causal comparison. Report training work, wall time, model parameters, and inference time separately. A larger model and an additional training pass need corresponding controls; equal epoch counts do not ensure equal computation. Where exact matching is impractical, report the quality/cost frontier instead of claiming an isolated architectural gain.

All learned candidates retain access to source embedding information. A residual function addressed only by an already-collapsed 2D/3D coordinate cannot distinguish points with identical addresses. Start with 2D across all eight conditions; use the benchmark's matched 2M 3D cells as a dimension diagnostic. Extend 3D to 4M only when its controls exist.

## 3. First stage Measure the learning and generalization gaps

Use saved benchmark outputs before training a new architecture. Compare fitted queries, held-out queries against fitted references, and held-out queries against unseen references. Plot true-neighbor rank distributions against source-space density, distance to training support, and output-collapse cohorts. Source and language labels identify affected populations rather than semantic correctness.

If a teacher/student investigation is warranted, fit teacher coordinates only on allowed training rows and train a student to reproduce them or their neighborhood relations. Score held-out queries through the student's forward pass and the teacher's frozen insertion procedure. Teacher coordinate error and neighbor recovery are separate outcomes. Different inference procedures keep the unseen comparison from being a pure representation-capacity test; the matched fitted-row comparison is the cleaner starting point.

**Decision:** prioritize generalization/support work when the fitted-to-unseen degradation dominates. Prioritize objective or capacity work when the network cannot match a useful training geometry. If both flexible coordinates and the network rank poorly, investigate objectives and geometric constraints before expanding the network. None of these observations proves an irreducible dimensionality limit.

## 4. Second stage Improve relative ordering in a flat network

The first intervention should be interpretable without a hierarchy. Compare the frozen neural baseline with a variant that emphasizes source-supported neighbors against points that are close in the current map but clearly farther away in source space.

A provisional term is

$$
\mathcal L_{\mathrm{rank}}=
\mathbb E_{q,p,n}\left[
\operatorname{softplus}\left(
\frac{\widetilde d_y(q,p)-\widetilde d_y(q,n)+m}{\tau}
\right)\right],
$$

where p is a source neighbor, n is a verified competitor, and the map-distance normalization, margin m, and temperature τ are frozen parts of the recipe. Normalize or constrain the map scale so an apparent improvement in the surrogate cannot be obtained merely by expanding all coordinates. Evaluate actual ranks, which are invariant to uniform magnification.

Mine competitors from training rows only. Mix local competitors with global negatives so that focusing on collisions does not remove broad context. Use source-distance separation and tie-aware weights; being just outside the source top-15 is insufficient reason for strong repulsion. Freeze the mining-refresh schedule and account for search/mining cost. A source graph and a changing map-space neighbor index serve different purposes.

Changing the sampler can change the objective. Choose explicitly between importance-corrected sampling of an existing objective and an intentionally reweighted ranking objective; record which one is tested. This distinction is motivated by [Damrich and Hamprecht's analysis of UMAP](https://arxiv.org/abs/2103.14608), whose particular effective-loss formula should not be assumed to describe our implementation without checking it.

Use a matched-budget flat control. If the diagnosed gap suggests capacity, add a flat capacity control before crediting zoom for gains that additional parameters alone could explain. Avoid a broad loss × sampler × architecture sweep at this stage.

**Continue when:** the intervention improves registered tight-neighbor recovery on held-out development queries, including unseen references, with acceptable broader/cohort changes and measured costs. Improvement only in the training loss or fitted points is insufficient. If this solves most of the observed deficit, keep it as a simpler candidate and reduce the subsequent zoom study accordingly.

## 5. Third stage Learn two fixed zoom levels in one network

Begin with an overview and one detail level. A candidate parameterization is

$$
f_\theta(x,z)=b(x)+\sum_{\ell=1}^{L-1}a_\ell(z)s_\ell
D_\theta(E_\theta(x),e_\ell).
$$

Here b is the benchmark's coarse map, E and D are shared learned functions, e_l encodes scale, s_l sets residual units, and a_l activates detail bands. L counts zoom levels, including the overview. It is separate from MLP depth, the number of spatial batches, and retrieval budget B.

Initially freeze b and require a_l(z_0)=0, making the overview exactly reproducible. Train the detail branch with original embedding information, the selected neighbor objective, and an explicit penalty or constraint on unwanted coarse distortion. Keep every point eligible in the primary global evaluation at every level, so C=1 and fine-level gains must come from geometry. Training partitions may organize computation without defining candidate membership.

Define z_l through declared log world-footprint values h_l, with z_l=log2(h_0/h_l). Freeze coordinate units, per-level objective weights, and the mapping from scale to neighborhood context. More camera magnification alone preserves map ranks. Scale must change the learned relative geometry or the task; any later viewport restriction is scored separately with its coverage loss.

Compare the two-level model with the flat baseline, an appropriate flat capacity/compute control, and a static residual model of comparable capacity trained for one target scale. The static residual control tests whether conditioning helps reconcile overview and detail objectives. Report all levels against the same B values; do not define zoom by switching between B15 and B2000.

Measure fine-level B15/B250 gains, broader recovery at every level, cohort tails, inference latency, and displacement in the fixed coarse frame. Preserving the overview exactly does not excuse undisclosed degradation at the detail level. If continuous interpolation is part of the claim, score intermediate z values and neighbor turnover before proposing a continuous interface; otherwise deliver explicitly discrete levels.

**Continue when:** the shared model retains useful overview behavior and provides a defensible quality/cost advantage at detail, including wholly unseen references. If only independently fitted local coordinates work, record the remaining learning/generalization gap rather than adding per-query placement to the deployment contract.

## 6. Fourth stage Preserve cross-cell interactions during training

Investigate this branch when batching or spatial context restrictions appear to discard useful interactions. With a shared network, every occurrence of a record evaluates the same f(x,z); a halo does not receive a second independently fitted coordinate. Cross-boundary losses backpropagate through both endpoints into the same parameters.

For a core batch, include source-graph neighbors outside the core as context, and include map-space competitors that cross its boundary. Assign each interaction one owner or overlapping weights that sum to one. Measure retained source-edge mass, duplicate weighting, context cost, and boundary-cohort rank changes. Where graph halos must be truncated, report omitted weight and keep memory limits explicit. The owned/ghost distinction in [LAMMPS neighbor lists](https://docs.lammps.org/Developer_par_neigh.html) motivates this computational arrangement; it does not establish an embedding-quality guarantee.

Compare geometry-based and source-graph context under matched context budgets, and retain the whole-graph sampling control when feasible. Keep the network, inference, view eligibility, and loss normalization fixed to isolate training-context effects. Correctly weighted overlapping batches may mostly change stochastic optimization and computation; they need not create a different target objective.

Existing graph-halo, reduced-cut partition, and coordinated-sweep experiments already failed their tested screens. The new hypothesis is shared end-to-end learning with preserved interactions, not that halos have never been tried. Do not add a broad seam-smoothing term solely to make trajectories look smoother; it may remove useful separation. Consider smooth overlapping bases or coarse-consistency penalties only when the failure analysis identifies an appropriate discontinuity or drift.

**Continue when:** boundary cohorts improve in exact source-neighbor recovery without an unacceptable interior or whole-population loss, and gains persist at fixed eligibility. Better edge retention or smoother coordinates alone is an implementation/geometry result, not a fidelity result.

## 7. Fifth stage Estimate the level count and scale spacing

Only add more levels after the two-level comparison demonstrates useful scale-dependent detail. Estimate resolution requirements using both occupancy and observed error.

For a declared family of regions with roughly balanced occupancy reduction b per refinement, an initial estimate is

$$
L_{\mathrm{occupancy}}=1+\max\left(0,
\left\lceil\log_b(N/m_*)\right\rceil\right).
$$

N is the projected reference population, not the training support size. The acceptable occupancy m_* must be calibrated from development density/rank curves under a declared view footprint and fidelity target. For nonuniform populations, use upper occupancy quantiles and uncertainty rather than a single mean. In a model with no ownership cells, these regions are measurement footprints; the formula does not create a reason to introduce hard routing.

This estimate assumes region mass actually falls by the stated factor. It is not a theorem about the number of network layers or the ability of a global f(x,z) to recover neighbors. Uniformly spreading points reduces visual crowding without improving their ranks. The measured ranking/transition error decides whether another learned level is useful.

Start with fixed geometric scale spacing. Compare a bounded alternative with levels concentrated where the development recall-versus-density curve changes most sharply. Keep one shared decoder and a declared parameter/compute budget as levels are added. Treat a data-dependent training allocation as different from a point-dependent inference placement rule; the initial delivered level set is global and fixed.

**Output:** the smallest tested level set meeting the registered quality, transition, and cost requirements over a stated density range, with uncertainty and failure cases. Extrapolation to full-corpus density remains a hypothesis until scored against exact truth at an admitted population.

## 8. Selection and confirmation

Use the benchmark to choose the numerical values of a minimum useful tight-recall gain, acceptable broader/cohort losses, transition limits, and latency/storage limits. Establish them from the development baseline and intended browsing task before evaluating research candidates. The literature does not supply universal values, and an attractive observed improvement is not a reason to relax a failed requirement afterward.

For each study, report four separate outcomes: targeted benefit, retention, confirmation, and computational feasibility. Paired query intervals are conditional on the trained heads; seed repeats provide a distinct source of evidence. Retention requires the chosen uncertainty criterion relative to a prespecified loss margin, not merely a nonsignificant difference.

Use a small diagnostic development subset of conditions only if selection is documented from baseline characteristics before candidate results. Any claim across the benchmark then requires scoring all eight conditions at 2M. Advance promising frozen method/control pairs to 4M and seed replication when those controls exist. Keep MONET/DINO condition dependence visible, and do not select a separate winning recipe for each dataset while claiming one general recipe.

The deliverables are a frozen experiment specification, versioned scorer outputs with per-query and cohort data, level/density curves, comparison costs, and a decision to retain, revise, or stop each direction. Benchmark construction stays with its current owner. The next decision is which branch the consistent development baselines justify; implementation and experiment launch follow that decision.
