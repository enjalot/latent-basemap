# Basemap cross domain research plan

**October 26, 2026. Planning only.** This portfolio uses existing embeddings, graphs, coordinates and development roles. It does not launch work, amend the active Scale Explained campaign, or open protected evaluation roles. The GraphMAE/new-relationships proposal is excluded: no new corpora, citation collections, encoders or annotation datasets are required.

The first priorities are a useful learned detail map, an independently identified scale-conditioning comparison, and neighborhood-aware supervision. Diffusion targets, local charts, progressive codes and incremental growth provide separate investigations of the remaining assumptions. Evaluate them with the [exploration framework](basemap-exploration-evaluation.md); the [retrospective and campaign review](../research/reviews/2026-10-26-basemap-exploration-review.md) supplies the existing evidence and stopping decisions.

## Coverage of the requested directions

| Original recommendation or table question | Experiment card | Distinct question |
| --- | --- | --- |
| Recommendation 1, two-level learned map | P1 | Can useful detail be learned; does sharing across multiple learned scales help? |
| Recommendation 2, JEM-inspired neighborhoods | P2A and P2B | Can a useful teacher be distilled; does context-dependent supervision add information? |
| Recommendation 3, alternative coarse structure | P3 | Does propagation-defined structure improve the overview/detail tradeoff? |
| Consistency under context changes | P2B | Same records, different source-neighborhood contexts |
| Meaning of scale | P3, measured through P1 outputs | Relationship scale separated from camera zoom and candidate budget |
| Expensive construction to reusable function | P2A | Teacher quality separated from student approximation and generalization |
| One global chart | P4 | Shared local experts and overlap constraints at fixed eligibility |
| Limited representational capacity | P5 | Progressive hidden codes with separate display/retrieval readouts |
| Growth and familiar locations | P6 | Old-map stability versus new-record fidelity under incremental updates |
| New semantic relationships through GraphMAE | Excluded | Would change data/target scope beyond the user's current request |

## Shared experimental substrate

Use the corrected October common-recipe OpenAlex 2M head and its matching training/graph identities as the primary starting point. Bind exact artifact hashes at future admission; a moving label such as champion is insufficient. The active campaign's support/work results may change the preferred work schedule, but not retrospectively redefine an earlier baseline.

The main quality panel is the existing OpenAlex development4096 against heldout1M, with source-top-15 truth and the original six budgets. Use existing fitted and training-reference panels to distinguish learning from insertion. Transfer shortlisted contrasts to the existing Jina FineWeb and DINO PCA benchmark conditions. These are existing datasets; do not pool their recalls or claim that related MONET encoders are independent datasets.

For mechanism work, propose 262,144 training-only rows, a family-separated 16,384-row internal validation subset drawn only from the allowed training role, and 1,024 fixed exposed development queries. Bind actual counts after checking family closure; do not cut a duplicate family to hit a target count. Small panels support mechanism/feasibility decisions only, not benchmark superiority. The 2M stage uses all existing 4,096 development queries. No active fresh-confirmation result or unopened reserve is a tuning panel.

All neural students take the original embedding and a declared discrete scale, plus only metadata computed by their frozen pointwise path. Teacher neighborhood search is a training dependency. Any candidate needing a source index at inference is a separately costed serving variant. Never regress residuals from already collapsed screen coordinates alone.

Planning defaults for new residual students are an 8D scale embedding and two 512-unit SiLU hidden layers, with a 2D output; dataset-specific input width stays unchanged. Start from the same saved parent and zero-output residual initialization. Use AdamW with the retained matched-continuation settings, a proposed learning rate of 1e−4 and a common 32,768-successful-update cosine horizon, saving the 16,384 prefix. Bind every remaining optimizer/precision setting in the future specification. Teacher and auxiliary losses are calibrated on training-only batches before query scoring; no broad coefficient sweep is implied.

For the 32/256-record contexts, traverse only the existing training graph, at most four hops and 1,024 candidate IDs per anchor, then rank candidates by the declared source metric. Freeze stable-ID tie handling and traversal order. These are bounded source contexts, not exact global top-256 neighbors; record short contexts and disconnected components. Internal student-validation rows must be excluded from student fitting; whether a teacher saw them is separately recorded. Only the unchanged external development/heldout roles test fully unseen transfer.

For tile-contained variants, derive ownership from the same frozen coarse path in every arm, constrain outputs to those bounds, and report boundary saturation. Keep global reference eligibility for the primary geometry score. A second tile-loading score can measure deployment coverage separately. Auxiliary overlapping training contexts do not grant records new serving owners.

Report the six-budget recovery vector, source-distance excess, zero-recovery and inverse-budget tails, frozen boundary/source/density cohorts, density, coordinate drift and actual work/cost for every arm. Freeze intended level use before seeing outcomes. A fine view may trade broader recovery for detail; that remains visible even when the overview is unchanged.

## P1 Learned detail and identifiable scale conditioning

**Hypothesis.** A source-conditioned residual can expose useful detail while retaining a frozen overview. A separate hypothesis is that a shared decoder can represent two different detail scales more efficiently than independent heads.

**Important identifiability correction.** With only z=0 and z=1, a frozen overview and one learned detail map can be represented exactly by a static residual switched on at z=1. Therefore two-level improvement cannot establish a benefit from conditioning. The previous [two-level structural qualification](../logs/process/2026-10-21_ranking-zoom-campaign.md) already checks this equivalence. Two learned detail levels, in addition to the overview, are the minimum comparison here that can test useful sharing across scales.

**Stage A, useful detail.** Freeze b(x). Compare the parent, matched additional flat training, and a bounded residual y(x,1)=P_owner[b(x)+r(x)] with y(x,0)=b(x). P_owner is the same owner constraint in every applicable arm. Use the established native pair objective first; train the residual on the training graph with identical positive/negative draws and record any objective's scale normalization. A separately labeled teacher-supervised arm may follow P2A. The failed October ranking term is not a prerequisite.

Use 16,384 and 32,768 successful-update checkpoints for the additional-training screen, with common-horizon scheduling. Count total positive/negative pair events, not epochs. Static residual and switched two-level implementations must agree under matched weights before their scores are treated as separate models. If they are equivalent, execute one and retain the identity proof rather than claim a second independent experiment.

**Stage B, sharing across scales.** Use z=0,1,2: frozen overview, medium detail, fine detail. Fix two target contexts from training data, initially source neighborhoods of 256 and 32 records, with their construction cost recorded. Train the same relational objective against each context; its teacher/target definition comes from P2A, or from P3 in a separately identified target comparison.

| Arm | Model | What the contrast identifies |
| --- | --- | --- |
| P1-static | One residual used at both learned levels | Cost/quality of a scale-independent compromise |
| P1-independent | Two separately trained residual heads | Attainable quality without sharing |
| P1-shared | One decoder receiving x and a learned scale embedding | Whether sharing improves the joint quality/cost profile |
| P1-width | Scale-independent residual with matched total parameters | Whether extra capacity alone explains the effect |

Keep total sampled pair events and measured compute comparable; distribute shared-model batches equally across the two learned levels. Report both a matched-total-parameter independent control and its actual per-query cost. Equal update counts are not equal FLOPs for different architectures.

**Readout and decision.** Stage A asks whether detail gains at least the planning 0.5 pp B15 margin on unseen references while the overview remains exactly unchanged. Broad/fine losses and transitions determine use, not an automatic all-level rejection. Stage B evaluates all levels at all six budgets and compares the joint frontier against static and independent controls. A shared head that merely matches an equivalent static function provides no conditioning evidence. If only free-coordinate teachers improve, preserve the unresolved learning problem for P2A. Continuous interpolation is deferred; endpoints do not establish intermediate quality.

## P2A Distill a useful neighborhood teacher

**Hypothesis.** Selected relations from a good local teacher are more transferable to a reusable student than direct coordinate regression. The [relational distillation note](../research/markdowns/0245-relational-knowledge-distillation.md) and [existing negative regression evidence](../research/markdowns/0233-auxiliary-coordinates-parametric-embedding.md) motivate this comparison without promising a gain.

**Teacher construction.** Start with retained OpenAlex local-layout machinery, but fit targets only on allowed training rows. A previous reference-fitted teacher that saw heldout1M cannot serve as a clean teacher for that panel. Where an existing teacher's support does not match the common roles, build a future matched training-only teacher and charge its entire construction cost. Score teacher fitted rows and its independent insertion procedure separately from the student's forward pass. Teacher superiority on a different population is not a ceiling for this test.

For each training anchor, construct bounded 32- and 256-record source contexts. Normalize local teacher distances by a fixed training-derived context scale. Draw the same pairs in every arm. Align absolute coordinates to the frozen overview only for the coordinate-regression control and serving frame; pairwise relations alone do not fix translation/rotation.

**Frozen roster:** direct native objective; coordinate-MSE student; normalized-distance Huber student; relative-distance/angle student. Keep architecture, initialization, sampled rows, successful-update checkpoints and work budgets matched. Use the same small anchor penalty in all students that require an absolute frame, and report it separately. Do not add an entropy penalty or multiple teacher types in this first comparison.

**Measurements.** Score the teacher, each student's fitted rows and each student's unseen rows. Measure coordinate error, relational error, map recall and inference cost separately. Record which context relationships are mutually inconsistent; exact preservation of a general high-dimensional Gram matrix in 2D is not the target.

**Decision.** A useful teacher with poor students prioritizes learning/generalization; poor teachers prioritize target/construction. A 10% relational-error reduction with worse retrieval is surrogate mismatch, not success. A student with useful map quality and materially lower serving cost can advance despite remaining below the teacher. Confirm on the common 2M/1M panel before claiming a reusable improvement.

## P2B Consistency across overlapping contexts

**Hypothesis.** Context-varying supervision can reduce arbitrary neighborhood dependence while preserving local distinctions. [JEM](../research/markdowns/0290-jem-patch-self-supervision.md) and [VICRegL](../research/markdowns/0291-vicregl-local-features.md) motivate the separation of consistency and retained structure; this is a new adaptation, not a reproduction.

**Views.** From each allowed training source neighborhood, keep the anchor and 50% of the other IDs shared; sample the remaining records independently from a larger training-only neighborhood. Freeze context sizes 32 and 256 and two deterministic view seeds. Hold out a third context seed for validation. Never infer correspondence from screen proximity: shared IDs provide it. Keep boundary/bridge points in the roster rather than selecting only coherent interiors.

**First diagnostic.** Compute context-dependent teacher relation distributions for the shared IDs, before adding a new student architecture. If the two views produce identical targets, consistency contributes no signal. If targets strongly disagree, report that ambiguity; do not force every context to an averaged coordinate without testing the consequence.

**Arms.** Use P2A's simplest valid relational student as the control. Add two-context supervision; then add a structure-preservation term; finally add a small collapse-control term on an auxiliary 32D representation. Use a fixed frozen teacher in this first study. The student still receives x and scale; it predicts teacher relations from embedding information rather than comparing its identical output with itself. Include a matched single consensus-target control: averaging two teacher cross-entropies can be exactly equivalent to training on their averaged target. If so, report target aggregation rather than a novel consistency effect. An optional context encoder may be tested later but its runtime/deployment contract would differ.

For shared-ID relation distributions p_A and p_B, fit the student's q with KL(p_A || q)+KL(p_B || q); measure teacher disagreement and student residuals on heldout contexts separately. This has nontrivial supervision only when the teacher targets carry information beyond the pointwise baseline; a student-versus-itself agreement loss would be identically zero. Use direct normalized map-distance relations for the structural loss, so a flexible auxiliary head cannot hide damage to the displayed map. For collapse control, test variance/covariance in the auxiliary representation; do not force uniform 2D occupancy. Freeze coefficients after training-only gradient-scale calibration, before exposed query outcomes. An EMA teacher is a separate future ablation.

**Decision.** Require context-disagreement reduction without loss of source distinction on the heldout context seed; measure actual map fidelity on unseen rows next. Improved auxiliary entropy with unchanged or worse map quality is not a map gain. A helpful effect confined to boundary contexts is a scoped result, requiring a later prespecified boundary test. Stop unchanged variants if the context signal is absent or the intervention merely suppresses useful distinctions at both checkpoints.

## P3 Define coarse targets through propagation

**Hypothesis.** Propagation on the existing source graph supplies a useful coarse relationship target that immediate-neighbor objectives miss. This is different from the earlier diffusion-window/routing experiments and from averaging multiple perplexities into one flat target. See [diffusion maps](../research/markdowns/0035-diffusion-maps.md), [diffusion wavelets](../research/markdowns/0292-diffusion-wavelets.md) and [spectral graph wavelets](../research/markdowns/0096-graph-wavelets.md).

**Operator.** Freeze the training-only symmetric weighted graph W, its degree matrix D and lazy transition P=(I+D^-1 W)/2. Handle isolated nodes as self-transitions; retain component IDs. Use t=1,4,16 as the first fixed times. They represent propagation scale, not world-space camera zoom. Fix one orientation, normalization and approximation tolerance in the future specification.

**Bounded target producer.** On the pilot support, construct 128 deterministic training-only landmark groups and estimate each node's probability mass reaching each group after t steps using sparse propagation. These are coarse transition signatures, not exact diffusion distances. Validate signatures against exact small induced-graph calculations and use a second fixed landmark grouping as an approximation sensitivity. At 2M, estimate storage/work before admission; never form an N×N transition matrix. If later using diffusion-distance targets, apply the stationary weighting in note0035 rather than unweighted row distance.

**Arms.** Hold P1's student architecture fixed and retain its frozen overview. Compare t=1 targets at both learned levels; a fixed average of t=1,4,16 targets at both levels; and distinct targets t=16 for medium detail and t=1 for fine detail. The t=4 relations provide an additional diagnostic, not a claim of a trained intermediate view. Keep a direct source-kNN objective control. Equalize sampled pair count and record target-construction cost. Use pair similarities from normalized signatures with fixed temperature, and label their approximation precisely.

**Readout.** Measure agreement with heldout teacher relations and original source-neighbor recovery separately. Track stationary-mode dominance, effective target rank, component/rare-node behavior, bridge losses and all map budgets. Better agreement with a newly defined target is not independently established semantic quality. Existing source metadata and readable records can explain failures without collecting new labels.

**Decision.** Continue if multiple scales offer a meaningful, reproducible utility frontier or explain the observed coarse/fine conflict. If long-time targets erase distinctions before learning, stop that operator/time choice. A failed window-coverage proxy does not close this target-learning question. Transfer the frozen contrast to existing FineWeb before making a cross-corpus claim.

## P4 Shared local charts with explicit overlap

**Hypothesis.** A jointly trained set of source-conditioned experts preserves local detail better than one global decoder at the same capacity, while overlap constraints reduce seam artifacts. [AtlasNet](../research/markdowns/0293-atlasnet-local-charts.md) motivates a collection of local parameterizations, not a guarantee that semantic space is a surface.

Begin with 16 fixed training-derived charts. Derive deterministic soft assignments from x through frozen training prototypes; fix the top two assignments per point. Use a shared encoder and bounded local residuals in the common parent frame. Soft blending yields one final point, with the original owner constraint applied consistently. Do not fit new chart memberships from the query/reference population.

Compare one residual; hard-routed experts; soft-overlap experts; and soft-overlap experts with shared-ID agreement on overlap records. Match total parameters and account for the two experts evaluated per query. A width-matched global residual distinguishes localization from capacity. Keep the graph, targets, eligibility and optimization work common.

Measure boundary/interior recovery, overlap disagreement, expert load, native-frame motion and averaging-induced collisions. Cross-chart source edges remain in the objective. Better local recall from filtering references is a separate routing result. One bounded 16-to-64 chart sensitivity is justified only if expert overload, rather than a general learning failure, is observed.

The prior halo/overlap failures remain counterevidence for their recipes. The new contrast is shared end-to-end learning with one serving coordinate. Keep a measured boundary/detail tradeoff even if it cannot replace a flat global display.

## P5 Progressive codes and separate display capacity

**Hypothesis.** A compact learned code can allocate information to retrieval and display detail more efficiently than either one low-dimensional map or a fixed-width code. Use [Matryoshka training](../research/markdowns/0061-matryoshka.md) and [learned rate-distortion design](../research/markdowns/0294-learned-rate-distortion-compression.md) as distinct sources of ideas.

Start with the existing MONET stored-embedding contract and its qualified PCA/learned-code controls. Train an optional 96D code with prefixes 16,32,96 and separate small display decoders at declared levels. Preserve the existing 2D/3D overview as a control. No requirement makes the first two code coordinates camera coordinates.

Compare PCA prefixes fitted only on allowed training rows; independently learned widths; shared nested widths; and the same nested widths with FP16 or training-calibrated int8 quantization. Fix the retrieval relation objective and a display objective separately; initially alternate their batches with a fixed ratio rather than tune many joint weights. Use paired identities across widths and keep source truth in the original embedding space.

Report exact code-space retrieval and display-space recall independently, plus complete code/model/decoder/index bytes and decode time. FP16 widths occupy 32,64,192 coordinate bytes per record; int8 values require 16,32,96 bytes plus scales/metadata. Those are accounting formulas, not measured payloads. Entropy coding and a learned hyperprior are conditional follow-ups only after a useful fixed-width code exists.

A 20% byte/work saving at comparable declared quality, or an improved quality/byte frontier, warrants continuation. Failure to improve display does not erase a retrieval gain. Conversely, stronger retrieval does not validate the display. Existing 96D/192D/384D results are controls with separate populations, not transferable headline scores.

## P6 Incremental growth with constrained movement

**Hypothesis.** Sparse local updates with anchored shared records can improve newly admitted support while preserving familiar locations more efficiently than global retraining. [iSAM2](../research/markdowns/0295-isam2-incremental-mapping.md) motivates selective update propagation; its physical uncertainty model and solver guarantees do not transfer automatically.

The small mechanism study uses nested 131,072/262,144 training-only prefixes, subject to family closure. The main follow-up uses the existing nested OpenAlex training2M and training4M supports as a simulated arrival experiment under its separate allocation. Neither fixed heldout references nor development queries become training data. Freeze the initial map, its old-record audit cohort and a training-only anchor set; the additional training prefix is the arrival batch. Arrival order is controlled, not historical time.

Compare frozen-model insertion; matched-work global continuation with old-record replay; local chart updates with hard anchor coordinates; and local chart updates with a fixed soft anchor penalty. Use existing source edges to define affected charts and cross-chart constraints. Start with a coordinate/chart-level mechanism study; distill to a reusable projector only if it works. Charge source lookup, affected-set selection, teacher updates and distillation.

Measure old/new recall separately, native-frame p50/p95/p99 drift, anchor drift, edge residuals, neighborhood turnover and total work. Show rigidly aligned drift only as an additional diagnostic. Existing source-density cohorts identify whether improvements are concentrated in previously sparse regions.

A useful frontier has better new-record fidelity at a declared old-record drift/quality allowance or materially less work for the same profile. Exact old-point immobility is mandatory only in the hard-anchor arm. If freezing all old points prevents improvement, that is a measured constraint tradeoff rather than proof that incremental mapping fails. One arrival-order sensitivity uses the same identities; no new dataset is needed.

## Suggested order and resource envelope

These are future planning ceilings, not admissions or measured forecasts. The active campaign finishes under its own contract.

1. Reconcile completed active-campaign results and bind the common baselines, data roles and source snapshots. Reuse accepted diagnostics where identities match.
2. P1 Stage A and P2A teacher audit establish whether usable detail and transferable targets exist. P2B's target-disagreement diagnostic can proceed independently of a successful student. P3's operator diagnostic is independent of the failed ranking recipe.
3. Test P1 Stage B when two distinct useful targets exist. Compare the same architecture under P3 targets without combining other interventions.
4. Screen P4, P5 and P6 as separate questions. Do not require them to beat a single B15/global-retention conjunction to preserve their findings.

| Stage | Proposed ceiling | Deliverable |
| --- | --- | --- |
| Small mechanism study, per card | 2 GPU-stage hours, 12 CPU-core hours, 5 GiB | Controls, two exposure checkpoints, mechanism/utility profile and narrow disposition |
| Shared initial portfolio | 14 GPU-stage hours, 84 CPU-core hours, 35 GiB including diagnostic reserve | Seven completed or explicitly incomplete cards; shared artifacts counted once |
| Common 2M follow-up | Separate future allocation after cost forecast | One primary contrast per shortlisted family, fixed1M references, all4096 dev queries |
| Replication and confirmation | Separate future allocation | New fit seeds/conditions and a frozen confirmation roster; no active reserve reuse |

Preflight estimates that exceed a ceiling close as resource limited or require a new scoped proposal before execution. Within the 14-hour total, reserve 2.1 hours for diagnostics, leaving at most 11.9 for initial studies; per-card limits do not add extra hours. Caps do not require spending the full allocation. All arms share a time/work cutoff; a fast but undertrained arm does not win by default. Reuse models only with exact identity, objective and exposure matches.

Each card exports a compact report, per-query/common metrics, mechanism measurements, learning curves, cost ledger, original promotion result, exploration disposition and one recommended next discrimination. No card can be summarized solely as pass/fail. The first retrospective priority is to unblock the untested scale-conditioning question; the strongest guard against another broad search with narrow conclusions is to preserve the question each experiment actually answers.
