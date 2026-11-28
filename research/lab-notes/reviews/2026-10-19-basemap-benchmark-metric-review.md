# Basemap benchmark metric review

**October 19, 2026. Status: plan review; scorer implementation and benchmark outputs are pending.**

The [eight-condition benchmark plan](../../guides/plan-basemap-benchmark.md) has the right foundation for comparing flat maps: shared roles, exact source-neighbor truth, held-out queries and references, several candidate budgets, cohorts, and cost accounting. **It can measure whether a method improves retrieval, but it does not yet specify everything needed to distinguish exclusion, within-view ranking, density sensitivity, and zoom-transition failures.** The additions below make those questions answerable without changing the dataset program.

Baseline fitting can proceed while these reporting details are incorporated. Coverage defaults to one for a flat map; zoom-specific measurements become required when the first multiscale method is compared. Persisting coordinates and identities, as already planned, allows versioned rescoring without refitting.

This review refers to the October 19 plan with SHA256 `0f61fcc20f4e0a525bc300f0c012b24736eda5928848618a71edbe02b3ffd894`. It is a separate handoff for the benchmark owner; it does not amend that agent's working plan. The [tentative research plan](../../guides/plan-zoom-conditioned-basemap.md) depends on these measurements and the completed development baselines.

## 1. Scope and what is already covered

The plan's seven datasets produce eight benchmark conditions: OpenAlex DenseOn; MONET CLIP; MONET DINO full; MONET DINO PCA-768; Jina multilingual; Jina FineWeb-edu English; MiniLM mix; and MiniLM Wikipedia English. DINO's two representations are related conditions, and MONET encoders share an underlying image corpus. Eight rows are not eight independent corpus replications.

| Question | Current provision | Assessment |
| --- | --- | --- |
| Are original-space neighbors recovered? | Exact source top-15, fractional ties, B15/B250/B2000 | Covered in the plan; specify low-dimensional ties as well. |
| Does additional training support help? | Nested 512K/2M/4M training sets, common queries, fixed 1M held-out references | Well supported by the fixed-reference comparison. The 512K stage remains a pilot. |
| Do unseen points land well? | Query-to-training, query-to-unseen, and query-to-training-plus-projection panels | Strong design; report these separately because they test different reference populations. |
| What happens as the reference population grows? | Fixed-count and fixed-fraction budgets; training plus 2× held-out projection | Measures realistic scaling, with a partial fixed-model comparison. Add an unseen-only density ladder to separate density from fitted/projected reference composition. |
| Are neighbors excluded or badly ordered? | No explicit eligibility decomposition | Add coverage and eligible-but-missed mass. Flat baselines have coverage one. |
| Are misses close to the cutoff or far away? | Three fixed budgets | Add true-neighbor rank distributions and a log-spaced recovery curve. |
| Are introduced neighbors mildly or severely wrong? | No explicit false-neighbor severity metric | Add source-distance excess and a bounded rank-quality panel. This also follows the existing measurement policy. |
| Are some populations harmed? | Cohorts and worst eligible cohort | Add per-query tails, minimum cohort support, uncertainty, and fixed cohort definitions. |
| Are maps stable? | Procrustes movement and pairwise-distance Spearman between sizes | Useful for growth. Also retain native-frame movement; zoom transitions require a separate comparison. |
| Is the method practical? | Fit time, projection throughput, RAM/VRAM, stored bytes | Covered in outline; include graph construction, neighbor search, mining, and all inference dependencies. |

The [September measurement policy](../../logs/process/2026-09-13_metrics-and-explorations/METRICS-POLICY-V2.md) already calls for complementary false-neighbor and multiscale measures, lower tails, collapse counts, and uncertainty. These should carry into the new benchmark rather than disappearing when the panels are standardized.

## 2. Required ranking and coverage outputs

For query q, let w(q,j) be fractional source-top-15 membership normalized to sum to one over the declared reference population. Let V(q,z) be the eligible references at level z, and p_B(q,j,z) the probability that j falls inside the map's top-B under the declared tie policy. Then

$$
C(q,z)=\sum_{j\in V(q,z)}w(q,j),\qquad
R_B(q,z)=\sum_{j\in V(q,z)}w(q,j)p_B(q,j,z),
$$

$$
1-R_B=(1-C)+(C-R_B).
$$

Save per query and level: **C, R_B, excluded mass 1−C, eligible-but-missed mass C−R_B, eligible reference count, and conditional recovery R_B/C when C>0.** Leave conditional recovery undefined when C=0 and report the frequency of those queries. Report both the query-mean conditional score and the mass-weighted ratio sum(R_B)/sum(C), with distinct labels; they generally differ.

Always retain the full-reference truth denominator when scoring a restricted view. Recomputing truth only within the chosen cell would erase the exclusion penalty. Conditional recovery must appear with coverage and unconditional recall, since a view can improve its conditional score by excluding difficult neighbors. For a global map V is the whole reference population, so C=1 and the ranking loss is simply 1−R_B.

For eligible true neighbors, save counts of map candidates strictly closer and equally distant, or equivalent exact rank intervals. This supports expected fractional recovery at any B, including ties at the cutoff. If g candidates are strictly closer and t are tied with a point, its inclusion probability is clip((B−g)/t, 0, 1). Use the established independent source/map tie-resolution convention; never threshold an average tied rank as though it were an exact rank.

Display a recovery curve and five interpretable categories: recovered by 15, newly recovered by 250, newly recovered by 2,000, eligible beyond 2,000, and excluded. Include weighted rank quantiles and per-query recall tails. The first three values are cumulative differences of R; all five masses sum to one. Fractional source ties may involve more than 15 stored IDs, so the artifact must preserve all truth weights.

Exact rank counts can be accumulated while streaming map distances against the references. This does not require a reference-by-reference distance matrix. A small exact scalar implementation should check ties, duplicate coordinates, row permutations, empty views, and the invariants R_B≤C, monotonic recovery in B for a fixed view, and the loss identity above. This is a proposed scorer acceptance check, not a claim that the new scorer has passed it.

Primary map rankings must also be exact, using chunked distances or a qualified exact index. If an approximate index is evaluated for deployment, report its extra retrieval loss separately against exact map rankings. Exact source truth alone cannot distinguish map distortion from an approximate map-search miss.

## 3. Density and training size need separate comparisons

Use three views of scaling, with their different meanings visible:

1. **Training-size comparison:** evaluate every trained model on the same queries and the existing fixed 1M `ref-heldout`. Reference identities and source truth stay fixed. This is already in the plan.
2. **Reference-density comparison:** hold one model, its training support, and its query coordinates fixed; score nested prefixes of its held-out `proj` coordinates. For example, the 2M model can use 1M, 2M, and 4M unseen references from the already planned 4M projection. Keep common reference coordinates unchanged. Recompute exact source truth for every population. The scores measure performance on successively denser retrieval tasks, not recovery of one unchanging neighbor list.
3. **Deployment-density comparison:** retain the planned `train ∪ proj` panel. It represents fitted points mixed with new arrivals. Changes across training sizes include model, support, reference population, and fitted/projected composition effects; they should not be attributed solely to density.

For a direct competition diagnostic, additionally hold a prefix's source-top-15 identities fixed while adding reference candidates. Label this **recovery of the original prefix neighbors**. It measures displacement of existing neighbors and is not exact-neighbor recall for the enlarged population.

Fixed B and fixed B/N answer different cost questions. For restricted views, additionally record B/|V|, the actual clipped budget, and view size. Use a declared rounding rule for percentage budgets. Do not choose zoom separately for each B after seeing the score; level, population, and budget must be separate report axes.

## 4. Complementary geometry and uncertainty

For the map's top-15 candidates, report the distribution of positive source-distance excess above the query's exact source 15th-neighbor distance. This distinguishes near misses from distant intrusions. Use the declared source metric, retain zero-radius/tied cases, and avoid treating raw values from different encoders as commensurate. Add output-collapse counts for distinct source vectors and coordinates saved before display rounding.

On one fixed, representative development subset of roughly 1,800–5,000 records, add Trustworthiness, Continuity, and a Q_NX/R_NX neighborhood-scale curve. These rank measures characterize introduced and lost neighbors at several neighborhood sizes. Their K-neighbor-versus-K-neighbor comparison differs from recovering source top-15 within B map candidates. A small-panel score must retain its panel size and must not be presented as million-reference quality. [Lee and Verleysen](https://proceedings.mlr.press/v4/lee08a.html), [Kraemer et al.](https://journal.r-project.org/articles/RJ-2018-039/).

Save per-query scores and report paired method differences with query-bootstrap intervals conditional on the fixed reference population and trained models. Use a shared resampling index across compared methods; where queries retain family dependence, resample families. Query uncertainty does not include training-seed variation. Record seeds now; repeat the shortlisted method/control pairs over multiple seeds before claiming robustness.

Freeze cohort membership, minimum eligible count, primary comparisons, and any practical gain/retention margins before candidate results. Report unsupported cohorts as missing. Keep separate dataset-condition results; any macro-average is descriptive and must preserve the paired DINO/MONET structure. A confidence interval spanning zero establishes neither equivalence nor retention within a chosen margin.

## 5. Add these fields before comparing a zoom method

The flat benchmark does not need a hierarchy to start. Its artifact schema should nevertheless accommodate a level identifier, explicit scale value and units, eligibility membership or reproducible membership rule, and query/reference coordinates at that level. Global eligibility and one level are valid defaults.

For the first hierarchy or f(x,z) comparison, add:

- **Separate training and display diagnostics:** retained/omitted source-edge weight across batching boundaries, duplicate-edge weighting, reference eligibility C, and final map ranks. A training graph statistic cannot replace exact evaluation truth.
- **Boundary cohorts:** define them from a common frozen coarse map or partition; compare with interior queries of similar source density and support coverage. Keep the same cohorts across methods, and report whole-population results too.
- **Transition diagnostics:** per-query recall change, fraction losing more than the registered margin, neighbor-set turnover, and native coordinate displacement normalized by a fixed coarse-map radius. Give p50/p95/p99 and boundary/interior breakdowns. Handle zero radii explicitly.
- **Intermediate zoom:** if interpolation is claimed, evaluate coordinates and recall between trained levels as well as at endpoints. A smooth trajectory or small motion does not guarantee stable neighbors. For discrete-only delivery, label the endpoint jump and avoid claiming continuous quality.
- **Growth versus zoom:** align between separately trained maps only under the declared growth-stability protocol. Independently aligning every zoom frame would hide motion users actually see. If Procrustes permits scaling, publish that scale and the unaligned movement too.

These measurements can be attached to stored outputs; they should be specified before inspecting a candidate's transition results.

## 6. Resolve these ambiguities before freezing the benchmark

| Plan detail | Needed clarification |
| --- | --- |
| `ref-heldout` versus `ref-dense` | Use one manifest identity. Section 5 still uses the older name, and its truth work list omits `train ∪ proj` even though Sections 1 and 3 require it. |
| 512K and projection counts | 512K is explicitly 524,288. Exact 2× projection is 1,048,576, so write integer counts for every role rather than relying on K/M labels. |
| Fitted versus unseen gap | Register a representative fitted-query panel, remove self by stable ID, and use the same reference population and truth contract. Different query populations make this a descriptive gap, not a paired causal estimate of generalization. |
| Neural champion reuse | Matching training IDs is necessary but also audit graph, preprocessing, tuning history, auxiliary support, and earlier holdout exposure. Freeze the actual recipe/configuration rather than a moving champion label. |
| DINO PCA-768 | Record the PCA fit identities and normalization. A 6M-fit transform needs a declared external-preprocessing role and exclusion audit, or refitting within the allowed training protocol. Keep paired source IDs when comparing full/PCA and state whether truth is in each representation or the original full representation. |
| Source metric and UMAP name | Freeze distance conversion, normalization, graph weights, self handling, and code commit. The proposed n_neighbors=16 with 15 nonself neighbors is an explicit matched-graph configuration. The held-out baseline is UMAP fit plus the specified frozen-reference insertion pipeline. |
| Insertion and inference cost | Freeze insertion steps, initialization, search accuracy, reference immutability, and per-ID randomization/batching behavior. Include its source index and storage in inference costs. A neural-versus-UMAP difference does not isolate network capacity because the objectives and out-of-sample procedures differ. |
| 2D/3D coverage | The work list promises 3D at 2M, while 2D spans the full ladder. Publish the exact method × dimension × size matrix; a missing 4M 3D baseline remains missing. |
| Ratio to UMAP | Show absolute recalls and percentage-point differences alongside ratios; a ratio is undefined when the denominator is zero. Pair only identical queries, references, dimensions, and budgets. |
| Sealed test lifecycle | Develop on dev results. Freeze a bounded candidate family before test access. Repeated adaptive use of published test results requires fresh confirmation; opening once per recipe alone does not prevent adaptive reuse. |

No full refit is required merely to add the coverage/rank reporting for stored coordinates. New density truth passes and the bounded geometry panel do require scoring work and should receive measured memory/time budgets. Readiness means that the specified scorer reproduces these quantities from saved artifacts; this review confirms the measurement design with the additions above, not an uninspected implementation.
