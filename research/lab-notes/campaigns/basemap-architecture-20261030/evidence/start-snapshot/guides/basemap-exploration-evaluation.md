# Basemap exploration evaluation

**Established October 26, 2026.** This framework distinguishes an informative experiment from a deployable replacement. It applies prospectively to future basemap explorations. Existing registrations, thresholds, protected roles and campaign budgets remain authoritative; this document does not amend them.

The [research portfolio](plan-basemap-cross-domain-exploration-20261026.md) uses this framework. The [retrospective and active campaign review](../research/reviews/2026-10-26-basemap-exploration-review.md) explains the evidence behind it. Preserve the [benchmark metric definitions](../research/reviews/2026-10-19-basemap-benchmark-metric-review.md), including source and map ties, stable identities and coverage accounting.

## Four separate decisions

| Decision | Question | Evidence required |
| --- | --- | --- |
| Validity | Did the intended intervention run on the declared population? | Identity and exclusion checks, correct arithmetic, finite outputs, reproducible inference, actual work and cost. |
| Mechanism | Did the intervention change the relationship or behavior it was designed to change? | A matched control, a mechanism-specific measurement, and a control that could disconfirm the proposed explanation. |
| Utility | Where is the resulting quality and cost profile useful? | All common metrics and tails, the intended task/scale, uncertainty, and comparison with the appropriate controls. |
| Promotion | Does the frozen candidate meet the intended deployment requirements? | Original retention and resource limits, independent confirmation when required, and a valid serving implementation. |

A valid mechanism result can fail promotion. A useful tradeoff can justify a different use case without replacing the incumbent. Neither licenses changing an old gate or hiding a loss. Conversely, a lower training loss alone establishes only that the optimizer fit its surrogate.

Validity failures stop interpretation until repaired. Record a repaired attempt under a new identity, retaining the original cost. Resource limits remain binding even when an idea is promising.

## Define the hypothesis before selecting the score

Each experiment declares one primary scientific question, its tested parameter range, its serving contract, and a falsifying observation. Distinguish these hypothesis classes:

- **Representation:** scale conditioning, local charts, hidden codes or additional coordinates change what can be expressed.
- **Target:** different relationships, weights or scales change what is preserved.
- **Learning:** supervision, initialization or optimization improves approximation of the same target.
- **Generalization:** a fitted result transfers to records or supports excluded from fitting.
- **Systems:** the same answers can be obtained with less computation, storage or communication.

An upstream branch is a prerequisite only if its output is technically necessary. A failed ranking loss is not a prerequisite failure for every scale-conditioned architecture. A failed interpolation path is not evidence against a teacher's geometry. State those dependency boundaries in the experiment graph.

## Common populations and outputs

Use existing registered embeddings, source graphs and development identities. Keep training support, query population, reference population, model, zoom level and candidate budget as separate axes. Do not introduce external corpora or annotation collections for the October portfolio.

Report fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference measurements separately when available. A reinserted fitted query remains exposed to training. For direct comparisons, keep query and reference identities fixed. The primary portfolio comparison uses the existing 2M training support and 1M heldout references; smaller studies establish mechanism and feasibility only under the existing benchmark policy.

Every valid comparative run retains:

1. Exact source-top-15 recovery at B15, B250, B2000 and 0.01%, 0.1%, 1% of the full reference population. Record actual integer budgets and clipping. Preserve complete fractional source/map boundary ties.
2. Per-query contributions and family identifiers; zero-recovery fraction, inverse-budget tails, source-distance excess and supported cohort results. Freeze boundary, density, support-distance and source/language cohorts from controls or training data before candidate outcomes.
3. Reference eligibility coverage C, unconditional recovery R, excluded mass 1−C and eligible-but-missed mass C−R. Conditional recovery R/C is undefined when C=0. Never replace full-reference truth with within-window truth.
4. Native-frame movement, exact collisions between distinct source vectors, density agreement and occupancy. Density spreading alone is not improved neighbor ranking. Small-panel RNX/trustworthiness/continuity retain their actual panel size.
5. Work and cost by stage: graph/target construction, teacher fits, student updates, projection, source search, routing, index construction, payload and rendering if measured. Include failed attempts and inherited dependencies. Coordinate bytes alone are not system bytes.
6. The scientific contrast, original promotion result, and a separate exploration disposition with the next discriminating question.

For geometry experiments, keep every reference eligible in the primary comparison. If a serving design restricts eligibility, report that as a separate pipeline result. Ranking fusion keys, a retrieval code and display distances are distinct outputs.

## Measurements for each hypothesis class

| Hypothesis | Additional measurements | A misleading shortcut to avoid |
| --- | --- | --- |
| Two-level mapping | Same B at both levels; detail gain, broad retention, transition displacement/neighbor turnover; static residual and independent-head controls | Calling B15 one zoom and B2000 another, or treating camera magnification as better geometry |
| Context consistency | Agreement of shared-ID teacher relations across sampled contexts; context-dependent target variance; actual map quality | Matching two identical evaluations of a pointwise head |
| Distillation | Teacher quality, student quality, teacher–student relational error, fitted/unseen gaps and full inference cost | Declaring a useful teacher from low student regression error |
| Diffusion targets | Operator/approximation error, target agreement across times, stationary-mode dominance, rare/bridge cohorts | Treating random-walk smoothing as intrinsically semantic |
| Local charts | Seam/overlap disagreement, cross-boundary recall, interior recall, expert utilization and total eligibility | Claiming gains from silently removing competing references |
| Progressive codes | Actual encoded bytes plus decoder/model/index bytes, distortion at each prefix, display and retrieval quality separately | Assuming a 2D prefix is useful because a 96D code retrieves well |
| Growth | Old-record drift and fidelity, new-record fidelity, upstream-anchor movement, update work, frozen-model insertion control | Aligning away all visible movement or calling a synthetic arrival order temporal evidence |

## Exploration outcomes and stopping rules

Use one of these dispositions in addition to the unchanged promotion decision:

| Disposition | Meaning | Permitted next recommendation |
| --- | --- | --- |
| Mechanism supported | The intended effect appears under matched controls, with its limitations recorded | One bounded replication or downstream transfer test |
| Useful tradeoff | A declared benefit is accompanied by a real cost or loss elsewhere | Retain on a task-specific quality/cost frontier; test the proposed use case prospectively |
| Inconclusive | Uncertainty or insufficient exposure prevents resolving the relevant effect | A precision/cost calculation before proposing more work |
| Surrogate mismatch | The optimized quantity improves while the intended outcome worsens | Change the surrogate or sampling mechanism, with a new control |
| Negative within tested scope | Valid controls show the mechanism or useful gain absent in the tested range | Stop the unchanged recipe; state exactly which broader claims remain untested |
| Not tested | A dependency, deadline or scheduling choice prevented a quality experiment | Preserve the unanswered hypothesis; do not record a scientific rejection |
| Engineering blocked | Inference or implementation validity failed | A bounded repair only if the scientific comparison remains worthwhile |
| Resource limited | The comparison could not finish inside its allocation | Retain partial evidence and estimate missing cost; no automatic extension |

Scientific continuation is a bounded allocation decision, not a reward for finding any favorable metric. Before outcomes, name the primary mechanism contrast and the useful-effect margin. Keep all secondary metrics visible. A tradeoff discovered afterwards can motivate a new question, but remains exploratory and does not retrospectively pass a primary gate.

For the proposed portfolio, use these **planning defaults**, to be finalized in a future registration before candidate scores: a useful tight-recall change is 0.005 absolute (0.5 percentage point); a useful relative mechanism-error reduction is 10%; a useful work/byte reduction is 20%. These are investigation thresholds, not universal quality standards. A precise smaller effect can still explain a failure mode; an uncertain larger effect is not confirmed. Task-specific harm and serving limits must be declared separately.

At the first stopping checkpoint, allow exactly one bounded diagnostic continuation when the mechanism moves as intended but utility does not, or when a potential tradeoff is unresolved. Specify the uncertainty or causal alternative that the continuation will resolve. After that, stop unchanged variants unless new evidence changes the question. Reserve a proposed 15% of an exploration allocation for these diagnostics; it is a ceiling within the allocation, not additional authorization.

Stop immediately for violated identity/exclusion rules, nonfinite outputs or incompatible inference. Stop an unchanged valid recipe when it fails its primary mechanism measurement at both planned exposure checkpoints and its uncertainty excludes the declared useful effect, or is convincingly dominated on the declared utility/cost axes. An interval spanning zero alone is not such evidence. Approximate or uncalibrated cheap proxies cannot reject an entire family; mark only the screened proposal as stopped.

## Uncertainty and adaptation

Use paired family resampling for common queries, with the complete contrast family defined in advance. Exploratory plots may show unadjusted descriptive intervals if labeled; confirmatory claims require the registered simultaneous or multiplicity-adjusted procedure. Never combine adaptive selections into an unqualified overall 95% claim.

Query intervals condition on fixed teachers, graphs, references and fitted models. Report training-seed, teacher-seed, partition, support-draw and query uncertainty as separate axes. A repeated deterministic run is an implementation replay. Initialization perturbations are sensitivity analyses conditional on the stages kept fixed.

Keep the active campaign's fresh outcomes and sealed reserve out of future tuning. Build future method choices on already exposed development panels, freeze the candidate family, and use a separately authorized confirmation role. Existing corpora can supply new roles later without adding datasets; role allocation and family exclusions still need an explicit contract.

For a frontier comparison, hold population, source truth, precision and inference scope fixed. Retain candidates that trade a declared benefit for a measured cost; show uncertainty instead of claiming certain Pareto dominance from noisy point estimates. A model helping one source is a source-specific finding until tested elsewhere. Do not average away a failed source or cohort.

## Reusable experiment record

This is a documentation template, not an executable registration:

```yaml
status: proposed_not_admitted
question: "One falsifiable scientific question"
hypothesis_class: representation
parent_evidence: []
changed_assumption: ""
technical_prerequisites: []
independent_branches: []
data: {existing_contract: "", support: "", queries: "", references: ""}
inference_contract: "embedding and declared scale only"
arms: []
matched_controls: []
primary_mechanism: {metric: "", useful_effect: "", falsifier: ""}
utility_axes: []
promotion_contract: {source: "", unchanged: true}
cohorts_and_ties: ""
uncertainty: {query_family: "", fit_seed: "", teacher_partition: ""}
checkpoints: []
diagnostic_continuation: {question: "", maximum: ""}
resource_cap: {gpu_hours: null, cpu_core_hours: null, disk_gib: null}
outputs: [per_query_scores, work_costs, learning_curves, original_gate, exploration_disposition]
```

The final experiment record must include both “promotion: pass/fail/not assessed” and “exploration: disposition.” Keep previous decisions immutable. A later retrospective interpretation links to them and states its narrower or broader question explicitly.
