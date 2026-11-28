# Basemap Universality and Capacity research plan

**Prepared October 27, 2026. Status: proposed follow-on research, not admitted.** Begin only after the current [Basemap Design Space round 2](../research/campaigns/basemap-design-space/round2/README.md) closes. Its first-phase closure does not satisfy that dependency. This plan changes no running experiment, queue, protected evaluation role or resource allocation. The [handoff](handoff-basemap-universality-capacity-20261027.md) supplies the future execution prompt.

The question is: **for a model of a given size, how much of an existing embedding space can we learn, at what resolution, for which downstream uses, and where does that generalization fail?** The result should be a measured capacity and coverage table, with uncertainty and failure examples. It should explain when more training examples help, when a larger model helps, when optimization or sampling prevents either from helping, and when the requested output cannot retain the relevant relationships.

This is a many-day investigation of those alternatives. It uses existing embeddings and corpora. It adds no external datasets, semantic graph collections or new embedding-model training. A projection trained for one encoder is not assumed to accept another encoder's vectors. “Universal” always names a population, encoder, output, task and operating range.

## 1. Evidence the campaign must inherit

| Existing finding | What it establishes | Question still open |
| --- | --- | --- |
| Three disjoint 2M draws in MiniLM and SISAP CLIP had shared-evaluation FFR ranges of 0.367 and 0.486 percentage points | Average quality was similar across those draws under the old 0.1%-budget metric | Whether the same points, neighborhoods and regions are represented well; dependence on fit seed, model size and training size |
| The old Procrustes disparities imply aligned RMS residuals of 68–89% of map RMS radius in MiniLM and 62–65% in CLIP | The historical “tiny geometric difference” interpretation is unsupported | Actual neighborhood agreement and useful coordinate stability |
| Historical fitted-minus-cross-draw FFR gaps were about 5–7 percentage points | A fitted advantage remained at 2M | How it changes with more independent examples, model capacity and optimization |
| Scale Explained found a 4M neural B15 advantage at the longer update budget, with window-sensitive results | The apparent 2M-to-4M plateau is conditional on training work and sampling | Whether this repeats across draws, widths, spaces and density |
| Frozen 3D maps fell from roughly 76% to 8% B250 when references grew from 250K to 103.8M | Small-reference performance does not certify full-corpus neighborhood browsing | How much additional support, capacity, dimension or a different representation mitigates the decline |
| Design Space phase 1 used 33,766 distinct supervised records in its sharing study | Large reference populations and repeated pair events can conceal small training coverage | Whether a direction still fails after adequate distinct supervision and optimization |

Sources: [draw-study reassessment and retained evidence](../research/reviews/2026-10-27-basemap-draw-universality-reassessment.md), [completed Scale Explained](../../latent-basemap/experiments/scale_explained_20261026/README.md), [full-density closeout](../logs/process/2026-09-13_autonomous-research-closeout/public-research-summary.md), and [Design Space depth review](../research/campaigns/basemap-design-space/depth-review.md). Read the round 2 closure before final registration; its current results are still developing.

The theoretical motivation is modest. A large corpus can contain many redundant examples of common structures and few examples of important rare structures. A small random sample may estimate the common distribution well without supporting fine resolution everywhere. Learning an already pretrained encoder's distribution also differs from learning semantics from raw input. Conversely, millions of examples cannot repair insufficient output dimension, a mismatched target or inadequate optimization by themselves.

For illustration, a region containing 100 of 100M records has about a 36.6% chance of being absent from a uniform 1M sample, 13.3% from 2M and 1.69% from 4M, under sampling without replacement. Seeing one example does not establish that a region's geometry was learned. These are sampling calculations, not measured corpus statistics or a model of every rare region.

## 2. Define universality through downstream questions

| Property | Concrete question | Necessary evidence |
| --- | --- | --- |
| Population generalization | Does a frozen map work on records excluded from training? | Fitted and unseen queries against identical reference identities; whole-family exclusions |
| Draw interchangeability | Can another disjoint training sample replace the first without material quality loss? | Crossed support-draw and fit-seed comparisons, with equivalence margins |
| Geometric reproducibility | Do those fits put the same records in similar places and preserve the same neighborhoods? | Heldout alignment residuals, neighbor agreement and per-query error overlap |
| Coverage | Which rare, sparse, boundary or distant regions work poorly? | Natural-population and region-balanced results, coverage counts and source-defined cohorts |
| Distribution transfer | Does the map handle an existing source/group deliberately absent from training? | Fixed-size replacement controls and separate known/withheld-group outcomes |
| Density robustness | Does useful resolution survive many more competing reference points? | Fixed-candidate and corpus-fraction curves up to the available full corpus |
| Capacity efficiency | What quality can a model of P parameters deliver at useful cost? | Training-size × parameter-count × work comparison, parameter/byte/latency frontiers |
| Operational reliability | Can downstream software recognize failures and choose another path? | Heldout risk–coverage curves and measured fallback costs, if a fallback is tested |

There are three primary application contracts. **Global overview and stable placement** value reproducible coordinates, broad relationships, useful density and inexpensive insertion. **Neighborhood browsing** requires acceptable retrieval and false-neighbor severity at fixed inspection budgets and the actual reference density. **Compact retrieval** may use a higher-dimensional code and an index; its quality and total bytes are reported separately from the 2D display. Existing-label grouping/routing readouts are secondary task proxies, not proof of semantic meaning.

An outcome can support one contract and fail another. A pointwise network that places new records without a source index has a different serving contract from UMAP transform, source-neighbor interpolation, a local atlas or retrieval followed by source reranking. Record all required resident artifacts and query-time dependencies.

## 3. Keep the experimental axes separate

Write the empirical result as `Q(n, P, W, d, R, population, task)`, rather than one “scale” curve.

| Axis | Definition and required accounting |
| --- | --- |
| n, training support | Distinct eligible records and distinct families actually used, plus separate counts for anchors, positive endpoints, negative endpoints and teacher-target recipients |
| P, model size | Trainable and total resident parameters, architecture, weight bytes at stated precision, active parameters per query and any auxiliary models |
| W, training work | Successful optimizer updates, attempted/skipped updates, positive/negative pair events, unique exposure, measured stage time and estimated FLOPs |
| d, output dimension | 2D display versus 3/8/16D representations; report retrieval in native dimensions and any display projection separately |
| R, reference population | Actual eligible reference identities/count, density, training-membership fraction, source truth and candidate budgets |
| Random variation | Support assignment, fit/initialization seed, graph construction and approximation, teacher/partition variation where applicable |
| Upstream representation | Encoder and preprocessing fingerprints, normalization, PCA basis and its fit population |

A million-reference evaluation does not make a 33K-target student a million-example training experiment. Likewise, `updates × batch size` counts repeated events, not independent observations. Publish exposure histograms and the fraction of each cohort that actually receives positive supervision.

## 4. Populations and role construction

### Primary spaces and existing-data transfer

Use **OpenAlex DenseOn 768** and **MONET DINO PCA-768** for the core matrix. Equal input width makes the proposed parameter counts directly comparable, while text and images offer different distributions. Quality comparisons remain within each space; do not average their raw recalls into one ranking. MONET has an existing 103.8M corpus for density tests. The OpenAlex benchmark documents a 24.26M local pool within a larger 125.1M collection; verify what is currently available before claiming a full-corpus sample.

For MONET, freeze the existing PCA basis. Record that it was fitted on a larger historical population: disjoint basemap training roles do not make the entire upstream pipeline unseen. Report quality against PCA-space truth and, on a bounded predeclared panel, original DINO-1536 truth to expose preprocessing loss. Include PCA bytes and projection cost in serving measurements.

Use the existing MiniLM mixed-text and SISAP CLIP records to reconnect to the historical study. Use existing Jina/Fineweb or MiniLM source groups for a third-space transfer of a selected conclusion. Existing source metadata, language labels and duplicate families are sufficient; do not acquire new labels or corpora. A metadata gap limits the interpretation instead of being silently replaced with a semantic claim.

### Disjoint draws with nested sizes

After auditing all inherited protected families, construct three mutually disjoint training streams A/B/C. Within each stream, use nested sizes **524,288; 1,000,000; 2,000,000; 4,000,000**. The whole three-stream construction is one reproducible finite-population partition; publish its sampling design. Choose an independent role-assignment seed, for example 271027, and preserve explicit manifests rather than relying on a seed alone.

Assign document/duplicate families atomically and enforce exact-vector exclusions across roles. If atomic families prevent exact row counts, use the nearest valid prefix under a preregistered rule, publish actual counts and use those counts in dose calculations. Preserve the intended source mixture in the primary draws and report deviations caused by family sizes. Natural record-weighted and family-weighted estimands are different and must be named.

Three disjoint 4M streams require about 12M eligible records, before references and queries. This is plausible within the documented local OpenAlex pool, subject to exclusions. Three disjoint 8M streams plus heldouts would exceed that local inventory. An 8M extension is conditional on an eligible inventory audit; a single extended draw must be labeled as such. Never relax disjointness to fill an advertised size.

For U8, reserve an **8M extension of MONET stream A** outside B/C and all heldout roles. This supplies a larger-support check beyond the four-size matrix without requiring three new 8M streams. Reserve any conditional additional 1M draws separately. All possible training-family unions are fixed before selecting the clean unseen-reference ladder.

The earlier benchmark's 2M minimum remains binding for its promotion/comparative benchmark claims. The 524K/1M conditions here answer the owner's new sample-size and draw-variation questions under their own scoped registration. They cannot promote a replacement on the strength of a small pilot.

### Fixed evaluation roles

Freeze before fitting:

1. A training-only validation/calibration role, initially 16,384 records per core space, excluded from gradient updates. It governs optimizer diagnostics, source-defined cohort construction and uncertainty predictors.
2. A common development query panel, normally 4,096 records, and a common heldout reference pool with nested 1M and 4M prefixes. Reuse existing roles only when their identity/exposure contracts match. Otherwise select new roles from the same existing corpus.
3. Separate alignment-fit and alignment-check panels, initially 16,384 records each, outside all training streams. Estimate a coordinate alignment on the first and measure residuals on the second.
4. A future confirmation panel, normally 4,096 queries per core space, selected and sealed by metadata before adaptive work. It must exclude protected predecessor roles and all training/calibration families. Allocate it under this campaign's registration; do not consume predecessor reserves.
5. Source-defined rare/sparse/boundary and support-distance cohorts, with additional development query strata where the ordinary panel has too few examples. Preserve inclusion probabilities so population means can be recovered; separately report equal-region means.

A clean unseen-reference ladder excludes the **union of all proposed training streams**, plus all query families, so every model faces the same references. A second, serving-population ladder can include fitted records, as the actual full catalog will. Keep those two estimands separate and report membership fractions. The largest all-unseen MONET tier will be smaller than the full 103.8M after exclusions. “Full corpus” serving results must state their actual eligible count.

Rotate fixed query subsets from A/B/C through all heads to measure fitted advantage while retaining the same common reference pool. Compare the same query IDs under a head that trained on their family and heads that did not. Repeat the historical own-sample reference readout only as a separately labeled bridge; its changing reference population is not the primary generalization contrast.

## 5. Common measurements and uncertainty

Use the [exploration evaluation framework](basemap-exploration-evaluation.md) and [benchmark metric review](../research/reviews/2026-10-19-basemap-benchmark-metric-review.md). Every scored endpoint retains B15, B250, B2000, 0.01%, 0.1% and 1% recovery, with actual integer budgets and complete source/map boundary-tie rules. At small R some budgets coincide; do not count them as independent successes.

Also retain zero-recovery rate, inverse budget required for specified recovery, source-distance excess, false-neighbor severity, density agreement and collision statistics. Restricted serving pipelines must expose eligible coverage C, unconditional recovery R and excluded versus eligible-but-missed mass. Small-panel RNX/trustworthiness/continuity remain useful diagnostics with their panel size attached.

For draw comparisons add:

- Per-query quality correlations and distributions of paired differences; overlap of the worst decile and zero-recovery sets; source-neighbor agreement between maps at fixed budgets. Equal means can hide complementary failures.
- Native-coordinate drift, then similarity-aligned drift normalized by the reference RMS radius; p50/p90/p99 and cohort values. Alignment parameters come from the alignment-fit role. Reflections are allowed for structural comparison but separately flagged if the viewer cannot use them as a seamless update.
- Pairwise-distance and neighborhood agreement after alignment, plus a bounded multiscale view. Procrustes residual alone is not a neighborhood test. Nonlinear warping cannot be used to claim stable geometry.
- Source distance to training support, occupied source-defined regions, supervised examples per region and local intrinsic-dimension diagnostics on fixed sampled panels. Intrinsic-dimension estimates depend on scale and estimator; treat them as explanatory covariates, not proof of a universal data requirement.

Separate uncertainty over queries, training draws and fits. Use paired family resampling for fixed-model contrasts. Show every draw/seed cell; a hierarchical or crossed-effects summary can describe variation but three draws and three seeds do not support precise variance-component claims. Pairing on a fixed seed reduces one source of noise without proving data-dependent training randomness has disappeared. A deterministic replay is not a new scientific replicate.

Planning margins, frozen before outcomes: 0.5 percentage point for a useful B15 change or average-quality equivalence band; 10% for a mechanism-error reduction; 20% for a useful cost reduction. Set task-specific harm margins and tail constraints at registration. A confidence interval crossing zero is not evidence of equivalence. Coordinate stability has no universal numeric threshold here: register a viewer-relevant displacement allowance using control geometry, and report the full normalized curve regardless.

Keep mechanism, utility and promotion decisions separate. Confirmatory claims use a prespecified contrast family and multiplicity procedure; discovery plots may show clearly labeled descriptive intervals. Choosing a favorable cohort or checkpoint creates a new hypothesis, not a retrospective pass.

## 6. Experiment U0 — Establish what population and measurement we have

**Question.** Are the old conclusions reproducible in interpretable units, and can the new contrasts be constructed without leakage or hidden changes of population?

Audit retained August score/proof files and current benchmark manifests. The [dated reassessment](../research/reviews/2026-10-27-basemap-draw-universality-reassessment.md) already corrects the Procrustes interpretation; do not treat that arithmetic as a projection rerun. If old models and projections can be read cheaply after admission, add modern heldout neighbor-agreement and per-query error-overlap measurements. If inputs were retired, retain the historical scope and restoration cost instead of rebuilding everything automatically.

Build the source inventory, exclusions, draw manifests, role hashes and cohort registry. Test the scorer with known transformations: translation/rotation/uniform scaling should have zero aligned residual up to numerical tolerance; identical maps have perfect inter-map neighbor agreement; random or permuted outputs should not. Varying panel size should not make the normalized residual spuriously vanish. Include exact collision and boundary-tie fixtures.

Run a bounded cost calibration on existing development data and each proposed width. It measures effective batch behavior, memory, updates/sec, projection and source-truth cost. Freeze recipes and the scientific contrast ledger before large fits. Calibration cannot silently replace full learning curves.

**Deliverable:** population/role manifest, measurement qualification, historical bridge table and a cost forecast with a feasible scratch-storage layout. Failure blocks only the affected data or measurement path. It does not reject universality.

## 7. Experiment U1 — Repeat the one-million-point map across disjoint samples

**Question.** Do separate 1M samples learn the same useful map, and is apparent sameness about scores, geometry or the identities of successful queries?

For each core space, fit the medium neural 2D model on A/B/C at 1M with fit seeds **42/43/44**: nine fits per space. Each seed has identical initialization tensors across draws, verified by hashes. Graph construction is frozen per support with measured quality; record its seed separately. This estimates draw effects conditional on the graph-building procedure, not an independent graph-seed variance component.

Fit pinned **UMAP 0.6dev** on those same three 1M supports with seeds 42/43: six fits per space. Pin its commit, graph, initialization and transform/insertion settings. A seed change that leaves the actual initialization and execution identical does not count as a replicate; diagnose that before admitting the replication roster. UMAP transform uses stored support/index state and must carry that cost.

Evaluate identical unseen queries/references, rotated fitted/unseen queries, geometry panels and cohorts. Show the complete draw-by-seed matrix, pairwise map agreement and error-set overlap. For UMAP separate fitted embeddings from inserted-query/reference behavior so a good fitted layout is not mistaken for a good reusable projector.

**Primary contrasts:** same seed/different draw; same draw/different seed; fitted versus unseen for the same query/reference identities. Report average-quality equivalence against the frozen margin and geometry/neighbor reproducibility separately.

**Interpretation:** low score variation with high neighbor turnover supports task-level interchangeability only. Low overall variation with consistently poor rare-region quality supports stable incompleteness. A large draw effect motivates coverage analysis even if every mean is similar. The result applies at 1M; U8 tests whether it survives a different size/capacity setting.

**Base roster:** 18 neural and 12 UMAP fits across two spaces. These are scientific fits, not counts of scoring jobs.

Three draws are a starting variance study, not a survey of every possible million-point sample. Also partition the eligible source inventory into disjoint approximately 1M blocks and compare their source-mixture/region histograms and fixed sampled source probes. This inexpensive population survey can identify unusual blocks without fitting a model to every block; it does not measure map quality. If draw equivalence is unresolved or a source block exposes a coverage discrepancy, the registered continuation can extend the medium neural seed-42 row from three to **ten disjoint 1M draws on MONET**, at most seven additional fits. Reserve their eligible identities before reference roles are frozen, and register the expansion trigger before outcomes. Preserve the original crossed nine-fit analysis and label this extension as broader sampling at one fit seed. Any targeted unusual-block fits are separate from the random-draw variance estimate.

## 8. Experiment U2 — Cross training size with parameter count and training work

**Question.** For fixed output dimension, does a plateau come from too little diverse data, too little model capacity, or insufficient training?

Use stream A, seed 42, native 2D, four training sizes and three widths of the current three-layer residual-bottleneck MLP, with neck fraction 0.75. For input width 768, the current implementation gives:

| Width | Trainable parameters | FP32 weight payload | Role |
| ---: | ---: | ---: | --- |
| 1,024 | 3,545,346 | 13.52 MiB | Small |
| 2,048 | 12,595,714 | 48.05 MiB | Medium/common-recipe anchor |
| 4,096 | 47,211,522 | 180.10 MiB | Large |

Counts derive from the [current model definition](../../latent-basemap/basemap/pumap/parametric_umap/models/mlp.py); assert them against instantiated models at admission. Payload excludes preprocessing, optimizer state, runtime activations, codes and indexes. Across widths, parameter count is a capacity intervention within this architecture family, not a universal measure of expressivity.

The matrix has 12 endpoints per space, 24 total. Its 1M/medium/A/42 cell is already in U1, giving **22 additional neural fits and 40 unique neural fits for U1+U2**. Add UMAP A/42 at 2M and 4M in each space: four additional fits, **16 UMAP fits for U1+U2**. The size ladder for UMAP does not have fixed model capacity; its fitted coordinates and transform state grow with n.

Use the common recipe as the fixed-recipe anchor, with a registered successful-update clock for any schedule/window refresh and a primary fractional negative window of 25% of support. Bind that choice explicitly rather than mixing old epoch-clock runs into a new contrast. Track graph k, edge weighting, positive sampling and actual negative ranks.

Save common-horizon checkpoints at **Wshort = 323,102** and **Wlong = 650,874** successful updates. All primary cells use the same declared schedule over Wlong. If each successful step retains 1,638 positive pairs, these are 529,241,076 and 1,066,131,612 repeated pair events. Record actual events if the valid implementation differs. At fixed P, this matches update/batch work across n; across P, it does not match FLOPs or wall time.

Also save a size-proportional exposure checkpoint at `round(Wshort × actual_n / 2,000,000)`, where it lies within the horizon. This compares similar event dose per support row; it changes total work and schedule position and is labeled accordingly. Use measured checkpoint cost to show equal-compute frontiers without claiming that equal updates are equal compute.

For each fit retain training-only and heldout-learning curves, distinct-row exposure, gradient/skip diagnostics and all final metrics. If the largest width needs gradient accumulation, verify that effective positive/negative sampling and batch-dependent losses are preserved; otherwise it is a separate recipe. Do not reduce its batch silently.

Record inexpensive validation measurements at 10%, 25%, 50%, 75% and 100% of Wlong, in addition to the two common work checkpoints and the applicable dose checkpoint. Use the same training-validation identities and source-relational diagnostic across fits. Retain scalar/per-query curve evidence without keeping every large optimizer snapshot. As an operational trigger, a last-quarter improvement exceeding 1% in the registered validation relation error or 0.1 percentage point in its B15 readout marks optimization as potentially unfinished. These are continuation triggers, not evidence of a global optimum when they fail to fire. Publish training and validation behavior separately so overfitting is not mistaken for convergence.

**Optimization adequacy:** use the training-validation role and the same small calibration allowance per width to identify infeasible or clearly unstable settings. The primary matrix retains the common recipe's learning-rate parameters. If a width is clearly optimization-limited, allow at most three preregistered learning-rate candidates on that role and one bounded longer continuation of a scientifically selected matched pair. A width-specific tuned recipe is a separately labeled optimization-aware comparison; it does not replace the fixed-recipe curve. Publish both. Development retrieval scores cannot quietly select the best schedule for each point.

The continuation is selected by the learning-curve trigger and the n/P contrast it would resolve, with a maximum of one matched pair per core space and a ceiling of twice Wlong. Register its schedule before extending either arm. If it cannot fit the resource forecast, preserve “optimization unresolved” in the capacity table. A run's completion flag is never substituted for that assessment.

**Primary contrasts:** n at fixed P/W; P at fixed n/W; longer work at fixed n/P; the n-by-P interaction. A data-capacity interaction is more informative than either marginal mean. Learning curves that still improve materially at the end support “optimization unresolved,” not saturation. Low training error with poor unseen quality suggests a different limit from high error on both populations.

**Required output:** one heatmap per space and metric, learning curves, quality-versus-parameter/byte/compute frontiers, and explicit fitted–unseen gaps. The core matrix cannot be replaced by a collection of short proxy fits.

## 9. Experiment U3 — Check whether changing n changes the learning problem

**Question.** Does adding data fail because the graph, neighborhood scale, negative sampler or target changes with it?

Select the medium model at 2M/4M in both core spaces. Reuse U2's controls exactly where compatible. Audit source k-neighbor radii, graph recall, connectedness, pair-weight distributions, negative distance/rank distributions and effective exposure by region. At fixed k, more data generally changes the physical scale of local neighborhoods; that is part of the observed n intervention.

Run two bounded controls, with at most eight additional neural fits across the two spaces:

1. **Negative window:** compare a fixed absolute 500K window with the primary 25%-of-n window under the same successful-update clock, initialization and horizon. At 2M they coincide; do not train a duplicate. A matched 4M alternative isolates this sampler choice. Audit actual rank distribution and refresh events, not just the configuration number.
2. **Neighborhood target:** retain fixed k=15 as primary and add a training-only calibrated source-radius/variable-k target at 2M/4M. Use a fixed source-anchor probe and a reference radius chosen before candidate outcomes; publish degree distributions and bounded k limits. This changes the objective and cannot be called a pure data-size contrast. It tests whether a moving locality scale hides the benefit sought by the downstream task.

If round 2 yields a useful teacher or propagation target, test its consistency before assigning it to these supports. Hold target/query identities and evaluation references fixed. Use the existing fitted-versus-inserted split to determine whether failure is in geometry, target extension or student approximation. Teacher exposure and preprocessing remain part of the training-information budget.

**Discriminating result:** a size gain that appears only after changing the sampler or locality target is recipe-conditional scaling. If the controls preserve the plateau with adequate work, that strengthens the case for examining capacity and output constraints. The campaign must not attribute a unique percentage of the original effect to these interacting mechanisms.

## 10. Experiment U4 — Separate network capacity from output dimension and target learnability

**Question.** Can a larger network approximate the desired map, or is the desired task poorly represented by the output/target itself?

Keep the medium trunk, source roles and training work fixed. At 4M in each core space, compare native **2D, 3D, 8D and 16D** outputs; 2D comes from U2. Add a 16D endpoint at 1M in each space to test whether the dimension effect depends on support. This is **eight additional fits**, before any conditional diagnostics. Output heads slightly change parameter counts; report exact totals rather than claiming perfect parameter matching.

Use native-dimensional distances for retrieval. A 2D camera/projection of a higher-dimensional result is a separate display experiment. The existing broad-budget failure of a 3D candidate remains a real promotion result, but cannot by itself reject 3D as a capacity diagnostic or a task-specific tradeoff.

On one fixed, adequately sampled target problem per space, compare the three network sizes against identical teacher relations/coordinates and a no-learning source-neighbor interpolation control. Select the teacher only after round 2 closes. Measure teacher fitted quality, teacher unseen insertion quality, student approximation and student downstream quality separately. A bounded free-coordinate layout of the same small panel is an attainable comparator, not an upper bound on every 2D map. Low coordinate MSE is insufficient when tight-neighbor quality does not improve.

If width appears decisive, one matched-parameter depth/width alternative on the same target can test whether the result is specific to this parameterization. If the teacher does not generalize, do not spend larger student fits to “prove” its universality; diagnose its extension or use the direct source-neighborhood task independently.

**Interpretation:** a larger 2D network that closes teacher error but leaves retrieval unchanged points toward a target/task mismatch. A useful 8/16D code with an unchanged 2D plateau supports an output bottleneck for the tested task. Neither observation proves that every possible 2D objective fails. A teacher with excellent fitted geometry and poor insertion does not establish a learnable reusable map.

## 11. Experiment U5 — Determine what random sampling misses

**Question.** Is “one million is enough” true only for common regions, and can the same-size sample represent difficult regions better?

At fixed 2M support, medium model and matched work, compare the primary composition-matched random sample with two training-only alternatives: **minimum coverage of rare/source-defined regions** and **diversity/distance-based selection within the same eligible candidate pool**. Freeze the source partition from upstream vectors and existing metadata before candidate scores. Report selection construction cost and accessible-pool size; a policy that examines 100M vectors has used more preprocessing information even if it trains on 2M.

Preserve both population-weighted and equal-region outcomes. Balanced sampling changes the training distribution, so improvement on a balanced evaluation is not automatically an improvement for typical users. Record how weighting in the loss interacts with the selection policy. Natural rare groups and deliberately undersampled groups answer different questions and remain separate.

Add two preregistered leave-group-out conditions per core space where existing metadata permits. Hold total training size fixed by replacing withheld-group examples with eligible seen-group examples. Compare with the mixed baseline on the same known-group and withheld-group queries. Track nearest-support distance and existing encoder/PCA exposure. If the core image metadata cannot support an interpretable group, use an explicitly source-geometric region and limit the claim; use existing MiniLM/Jina source groups for the semantic/domain check.

The base allowance is **four coverage-policy fits and four withheld-group fits** across the core spaces; any third-space transfer uses the reserved diagnostic allocation, not an unbounded new grid. Anchor all selections to the same eligible source inventory. A failure of one policy does not reject rare-region coverage as a concern.

**Required result:** quality and uncertainty versus training prevalence, support distance and source density; coverage gained/lost by each policy; at least one representative failure example from every sufficiently populated adverse cohort. A population plateau with improving rare-region performance is a meaningful scale benefit.

## 12. Experiment U6 — Test density all the way to the available corpus

**Question.** What can the learned map resolve when millions more plausible neighbors compete for a fixed inspection budget?

Select at most four neural endpoints per space before viewing their dense-panel outcomes: the 1M/4M by small/large model corners, or a preregistered replacement if a corner is invalid. Include the medium anchor and one higher-dimensional/UMAP control only when their added information and cost fit the allocation. A selection based on U2 development outcomes is exploratory; U8 supplies confirmation for the chosen claim.

Use common query identities and nested reference tiers **1M, 4M, 16M and the largest eligible existing population**. Use the union-of-training-excluded ladder for clean generalization and the serving-population ladder for actual catalog performance. OpenAlex's local inventory may stop well before 125M; MONET supplies the approximately 100M stress test. Reusing a smaller local pool does not become a full-corpus test through extrapolation.

Recompute exact source-top-15 truth at every tier. In parallel, retain the 1M tier's true targets while adding references: their map-rank deterioration measures competition for fixed targets. The primary tier-local truth changes the targets as well. This paired diagnostic separates two mechanisms without replacing the application task.

Full-density truth is expensive. Calibrate on a fixed 256-query subset, then target a preselected 1,024-query panel for all tiers and selected models; expand toward 4,096 only if the cost forecast and scientific precision justify it. Extra rare-cohort strata need their own weights and intervals. A small panel cannot support precise claims about very rare failures.

Use blocked exact searches and streaming rank/count calculations; do not build an all-pairs 100M graph or retain a million candidates per query merely to score a 1% budget. For true-neighbor recovery, exact counts relative to map-distance thresholds can avoid materializing every candidate. Source-distance severity for actual top candidates may require a separate bounded retrieval pass. Approximate engineering checks are labeled and cannot silently substitute for exact scientific truth.

Report fixed B15/B250/B2000, fractional budgets, inverse-budget tails and source-distance regret. Where an index is evaluated, charge build time, resident bytes and query cost, including source reranking. Plot both quality versus R and candidates/latency required for a specified quality. Good 0.1% recovery at 100M may still require roughly 100K inspected candidates.

**Required result:** the density range over which each model/task remains useful, with uncertainty and known reference-membership composition. If no tested 2D head supports tight neighborhood browsing at full density, state that directly while retaining its separately measured overview utility.

## 13. Experiment U7 — Translate the measurements into downstream reliability

**Question.** Can applications know when a pretrained basemap is adequate for their input and task?

Construct quality-versus-cost tables for frozen insertion, stable overview, local browsing and compact retrieval. Reuse round 2's serving implementations only after its closure audit; preserve native display and retrieval-code roles. Time realistic batches and individual queries, with warm/cold state, preprocessing and required indexes disclosed. Forward-pass time alone is not an application response measurement.

On the training-calibration role, test simple indicators available at inference: source distance to training support, source-region occupancy and disagreement among already trained heads. Evaluate their ability to flag low-recovery/high-distortion queries on untouched query roles. Ensemble and source-index costs count; a pointwise head without those dependencies cannot claim their reliability signal for free.

Show risk–coverage curves and calibration by region. If an existing fallback is available, measure retained-query quality and fallback frequency/cost under a frozen policy. A useful warning signal without a tested fallback is still useful, but does not establish an improved end-to-end system. Distribution shift can break calibration; assess the withheld-group conditions separately.

**Deliverable:** an application-facing statement such as “this P-parameter head is supported for these populations, reference densities, inspection budgets and error ranges; these input regions need a different path.” Avoid “learned the whole embedding space.”

Since application acceptance thresholds are not yet fixed, publish requirement curves for **10%, 25%, 50%, 75% and 90% source-neighbor recovery**, together with zero-recovery rates and distance severity. Show the model size, candidate budget and latency needed for each level, or “not reached.” These levels are a diagnostic grid, not newly imposed product requirements or promotion gates. A downstream owner can read a different threshold from the full curves without rerunning a study designed around one narrow pass/fail criterion.

## 14. Experiment U8 — Replicate the boundary and test a scaling explanation

**Question.** Which conclusions survive new fits and untouched queries, and how far can we predict beyond measured cells?

Reserve complete draw-by-seed replication for at least one additional n/P setting per core space, chosen by a frozen rule from U2: the setting most informative about the claimed plateau or capacity interaction, with a preference for 4M. Complete its A/B/C × 42/43/44 block. Its A/42 cell normally already exists, so this requires up to **eight additional fits per space**, sixteen total. If the large-width setting cannot fit the reserved compute allowance, report the capacity claim as less replicated; do not relabel query intervals as fit robustness.

Freeze a small family of primary contrasts and any reliability policy before opening this campaign's confirmation panel. Report confirmation failures alongside development successes. A fresh query panel confirms generalization conditional on the chosen fits; the new draw/seed block answers a different uncertainty question. Neither opens a predecessor reserve.

Fit descriptive scaling surfaces only after obtaining the n/P/W grid. Compare a saturating/data-capacity model with simpler monotone or piecewise alternatives; include n-by-P interactions and uncertainty. Assess predictive value by withholding an observed size or width. Four n values and three P values are a small grid: do not force a power law, treat one best-fit exponent as universal, or extrapolate 4M-trained performance to 100M training examples without a test.

**Larger-support check:** before seeing its outcomes, predict 8M performance from the smaller-support results, then train the medium and large models on the reserved MONET A extension. This adds two fits beyond the core roster. First use the same Wlong horizon and schedule as U2, giving a directly matched 4M/8M fixed-work comparison. Then, where feasible, continue both sizes for both widths under the same preregistered continuation schedule to `round(Wshort × actual_8M_count / 2,000,000)`; at exactly 8M this is 1,292,408 successful updates. These are four continuation jobs, not four independent initializations. Retain matched-size comparisons at both work budgets. The per-record-dose comparison changes work and schedule history and remains separately labeled. Forecast these continuations before admitting the extension, so an underexposed 8M endpoint is not treated as a clean saturation result.

This check is required before concluding that sample sufficiency extends beyond 4M. If it cannot fit the available resources, mark that conclusion untested; the measured 524K–4M frontier still stands. A 16M support extension or intermediate width is optional when it distinguishes competing explanations and eligible identities/storage permit it. A bad predictive fit is a result: provide empirical brackets instead of a false minimum-parameter formula.

**Required output:** a table whose rows specify encoder, P/bytes, training n/exposure, output d, reference range R, task, quality/tails, draw/fit uncertainty, latency and limitations. For a chosen quality target, report the smallest **tested** model that meets it, or that no tested model does. An unmeasured interval remains unknown.

## 15. How to decide what the results mean

| Observation under valid controls | Supported explanation | What it does not establish |
| --- | --- | --- |
| More n helps only with longer work | The fixed-work experiment undertrained the larger support, or work interacts with sample diversity | Every model needs a fixed number of epochs |
| More n helps primarily at larger P | Data and capacity interact in the tested architecture/range | A universal parameter-to-corpus-size ratio |
| More P helps training quality but widens the unseen gap | Approximation improved without matching generalization | More parameters are intrinsically harmful |
| Fixed-n coverage policies help rare cohorts | Random sampling underrepresented task-relevant regions | Average population quality necessarily improves |
| Mean quality is stable but locations/error sets differ | Quality interchangeability is weaker than geometric or per-query universality | Every draw is interchangeable for a stable user map |
| Source-radius/window controls restore a scale gain | The previous learning problem changed with n in a consequential way | One isolated cause explains the whole historical plateau |
| Higher d helps where larger 2D P does not | Output dimension matters for the tested target/task | A theorem that no 2D method can do better |
| Quality collapses only as R grows | Reference density/task resolution is a practical bottleneck | Training-sample sufficiency has been disproved in every use case |
| Common regions work but withheld groups fail | Generalization is population-specific | The encoder itself cannot represent the withheld groups |
| Every measured axis plateaus after adequate diagnostics | The tested method has a measured plateau over this range | One million examples span the entire encoder input space |

## 16. Depth, resource limits and completion

The proposed execution envelope is **21 elapsed days, 420 GPU-stage hours, 6,000 CPU-core hours and 20 GiB of new allocated storage across the data volumes**, with **at least 60 GiB free on each**. These are planning ceilings for a future handoff, not a new allocation or an instruction to spend the whole amount. Stage time includes preparation and failed attempts while holding the resource; inherited work is separately credited.

| Allocation | GPU-stage hours | CPU-core hours | Main purpose |
| --- | ---: | ---: | --- |
| U0 and calibration | 12 | 180 | Roles, scorer, memory/work forecast |
| U1 and U2 | 200 | 3,000 | Crossed draws and full size/capacity/work matrix |
| U3 and U4 | 50 | 650 | Sampling/target controls, dimension and learnability |
| U5 | 30 | 300 | Coverage and withheld groups |
| U6 | 32 | 1,000 | Dense truth, projection and scoring |
| U7 and U8 | 96 | 870 | Reliability, replication, confirmation and synthesis |
| **Total** | **420** | **6,000** | Allocation includes diagnostics and failures |

These are forecasts, not measured runtimes for the new architectures. The completed long 2M medium neural fit took about 2.94 fit hours in Scale Explained; width, memory, graph preparation, throughput and source differ. U0 must update the forecast before admission. For one GPU, 420 occupied hours alone is 17.5 days. Do not promise a five-hour answer to this study by substituting seconds-long students.

At planning time the data volumes had approximately 77/74 GiB free, leaving only about 17/14 GiB above their floors while round 2 is active. Recheck at handoff. Place artifacts with an explicit per-volume peak forecast; avoid copying canonical source embeddings into new full arrays. Use selector-backed reads and validated reusable graphs. Retain final weights, selected diagnostic checkpoints, manifests, per-query metrics and compact figures. Full-corpus coordinate caches should be streamed or retained only for selected endpoints. Delete only this future campaign's verified reconstructible scratch under its own contract; current-campaign cleanup is outside this plan.

Within a fixed overall ceiling, a documented prospective reallocation can trade optional breadth for unresolved core contrasts. It must preserve the audit trail and cannot change old gates. If mandatory work cannot fit, report exactly which scientific questions remain resource-limited and the estimated missing cost. A deadline or exhausted budget is an operational close, not scientific completion.

**Scientific completion requires:**

1. A valid two-space population/role audit and a corrected historical bridge.
2. The 1M crossed draw/seed study, full n/P core matrix and meaningful learning curves, or explicit invalid/resource-limited cells that narrow every conclusion.
3. A sampling/target diagnosis and a separate network-versus-output-dimension diagnosis.
4. Rare/withheld-region results and a density test reaching the available approximately 100M MONET population, with its actual exclusions.
5. Replication/confirmation of the central claimed boundary and the 8M support check for any claim extending beyond 4M, or a clear statement of the remaining exploratory/untested scope.
6. The application capacity table, failed approaches, failure examples and reconciled resource/evidence record.

Do not close the scientific question merely because every admitted screen has a status. A valid negative needs adequate exposure, a falsifying control and uncertainty appropriate to its claim. Follow the framework's separate dispositions: mechanism supported, useful tradeoff, inconclusive, surrogate mismatch, negative within tested scope, not tested, engineering blocked or resource limited.

## 17. Durable learnings and execution handoff

After authorization and predecessor closure, create `research/campaigns/basemap-universality-capacity/` with a stable README and report organized by the eight universality questions in section 2. Keep the present plan as its dated design; put execution changes in the new register and journal. Runtime work belongs in `latent-basemap`, large artifacts on the data volumes. Do not create a live campaign controller from this planning document alone.

Maintain:

- `register.md`: U0–U8 hypotheses, exact contrasts, prerequisites, work/exposure requirements, frozen margins and disposition. Record the link from each conclusion to its evidence.
- `journal.md` and dated digests: what changed our understanding, which alternative was ruled out, what remains uncertain, the next discriminating comparison and its cost. Update after a scientific result and at least daily while executing.
- `capacity-table.csv` and a readable report: one row per supported model/population/task operating range, plus unsupported ranges. Include exact parameters and actual distinct supervision.
- `evidence/manifest.json`: immutable source/model/role/code hashes, receipts, per-query tables, uncertainty definitions, inherited-versus-new costs and rejected runs.
- Figures: draw/seed agreement matrices, error-overlap views, n-by-P surfaces, learning curves, fitted/unseen gaps, rare-region curves, density/candidate-cost curves and the model/latency frontier. Use identical fixed query examples across models; mark examples as illustrative rather than prevalence estimates.
- `open-questions.md`: every untested direction, resource-limited comparison and scoped negative. A future agent must be able to distinguish “did not work here” from “never tested adequately.”

The final report starts with what a given model can reliably support and the conditions where it fails. It then explains the evidence for sample sufficiency, capacity limits and density limits. The operational summary includes actual fit counts, distinct records, learning-curve coverage and resource costs; job count is not a proxy for scientific depth.

## 18. Relevant methods from other domains

These sources motivate measurements and hypotheses, not assumed scaling exponents or guarantees for basemaps:

- [Hestness et al., Deep Learning Scaling is Predictable, Empirically](https://arxiv.org/abs/1712.00409): motivates measuring data/model learning curves together and checking predictive scaling empirically across tasks. This plan applies that measurement discipline without importing its exponents.
- [Bahri et al., Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701): distinguishes data- and parameter-related variance/resolution regimes. U1/U2/U8 use those as competing explanations to test, not labels inferred from a flat two-point curve.
- [UMAP, section 5.3](https://arxiv.org/html/1802.03426v3#S5.SS3): uses subsampling and Procrustes comparisons to investigate stability. U1 adds heldout normalization, neighbor agreement, draw/fit separation and downstream costs.
- [Parametric UMAP](https://arxiv.org/abs/2009.12981): supplies the distinction between a learned reusable embedding function and a fitted layout. Here both fitted geometry and out-of-sample behavior are measured.
- [On UMAP's True Loss Function](https://proceedings.neurips.cc/paper/2021/hash/2de5d16682c3c35007e4e92982f1a2ba-Abstract.html): motivates auditing the effective sampled objective as population size changes. Its historical analysis is not evidence that the currently pinned UMAP implementation has the same uncorrected behavior.
- [SciPy Procrustes definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.procrustes.html): fixes the units of alignment error used in the historical correction and future geometry comparison.

The wider design-space literature and all earlier audit follow-ups remain in the [cross-domain portfolio](plan-basemap-cross-domain-exploration-20261026.md). This campaign tests universality and capacity of useful candidates emerging from that portfolio; it does not restart every architecture branch or require a new dataset before making progress.
