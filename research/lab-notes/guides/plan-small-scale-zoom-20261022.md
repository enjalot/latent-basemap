# Tile contained zoom research over 24 hours

**Date:** October 22, 2026. **Status:** completed October 22 at 21:40 UTC, ahead of the October 23 17:41:40 UTC deadline. All required 2M panels and bounded small diagnostics are complete; the queue is stopped. [Final report](/data2/latent-basemap-research/tile-zoom-20261022/delivery/README.md) and [execution notebook](../logs/process/2026-10-22_tile-zoom-campaign.md) record results, failures, costs and the next research direction. Frozen registration: `gsv:/data2/latent-basemap-research/tile-zoom-20261022/campaign.json`. The owner added mandatory 2M experiments at larger reference populations and specified tiled/voxeled experiences with rearrangement confined to the owning cell. The reviewed plan is frozen in the campaign registration, with fits ending at hour 21.

Test whether points can rearrange usefully inside stable tiles or voxels while retaining source relationships across boundaries. Use 65,536 and 262,144 training rows to screen mechanisms, and reserve time for **2M-support candidate/control experiments on OpenAlex and DINO PCA**, evaluated against **1M, 2M, 4M and 8M unseen references** and a **10M mixed reference population**. Reuse the accepted 2M parents. Replace the optional 512K/allocation work with this required scale check, keeping the proposed eight local GPU-job-hour ceiling, including preparation and failures.

This is a new exploratory study. Small results guide mechanism selection; the 2M arm checks whether the result changes under serious crowding. A small-scale negative does not automatically cancel that arm. Existing benchmark rows and the completed ranking decision remain unchanged. Discrete levels are the initial interface; smooth movement between levels is not an advancement requirement.

## Evidence available at the start

The [October 21–22 campaign](../logs/process/2026-10-21_ranking-zoom-campaign.md) closed scientific work and delivery by 03:49 UTC on October 22. Its final manifest reports complete, all 238 scheduler jobs are terminal, and the resource audit records 7.6264 GPU-job hours, 14.4794 CPU core-hours and about 7.10 GiB of outputs. The workstation check at 16:58 UTC found the RTX 5090 idle, about 118 GiB available RAM, 135 GiB free on `/data2`, and 31 GiB free on `/`.

The historical 2M 2D benchmark completed 24 method cells across eight conditions. OpenAlex subsequently needed a common-recipe correction: its earlier neural model used a different optimizer, sampler, dose and inference path. The corrected development snapshot contains eight conditions, 24 method cells and 144 public panels. The seven other neural conditions and all 2D UMAP controls retain their accepted identities. Corrected OpenAlex 512K 2D, 2M 2D, 2M 3D and 4M 2D have completed public scores and geometry reviews. Corrected sealed-test evaluation was not run; historical exposed test results remain separate.

B15/B250/B2000 measure recovery of the 15 nearest source-space neighbors among 15/250/2,000 map candidates. On the fixed 1M unseen-reference development panel:

| Corrected OpenAlex model | B15 | B250 | B2000 | Full GPU job |
| --- | ---: | ---: | ---: | ---: |
| 2M support, 2D | 2.85% | 28.31% | 61.05% | 86.89 min |
| 2M support, 3D | 4.76% | 33.32% | 61.69% | 86.88 min |
| 4M support, 2D | 3.45% | 30.24% | 62.49% | 174.77 min |

The 3D B250 difference is +5.01 pp [4.42, 5.58]; the 4M difference is +1.93 pp [1.40, 2.47]. These are one-condition, single-seed development comparisons. The 4M change increases both support and graph-scaled training dose. Three dimensions are a useful diagnostic control, not evidence that a 3D browsing interface solves the problem.

In the separate nested unseen-reference density ladder, the corrected 2M 2D model's B250 falls **28.12% → 20.28% → 13.18%** at 1M → 2M → 4M references. Zero-recovery queries increase from 19.36% to 38.62%. At a budget proportional to population, recovery instead rises. This supports investigating competition and local detail; it does not establish a universal capacity law. Camera magnification alone leaves nearest-neighbor ranks unchanged.

The tested relative-ranking loss is closed: B250 fell **7.20 pp on FineWeb, 7.70 pp on DINO PCA, and 5.85 pp on OpenAlex** versus matched additional-training controls at 2M. The conditional zoom quality study therefore never ran. The existing two-level adapter passed structural tests only, including exact equivalence between its fine endpoint and a static residual model. A different zoom experiment should not depend on this rejected loss succeeding.

The full 3D/4M benchmark matrix remains incomplete. Historical OpenAlex UMAP 3D has fit/cost evidence but no accepted public quality panels; its score-staging repair is separate work. Wikipedia's registered 4M comparison also lacks sufficient family-disjoint projection rows. Neither blocks this small-scale study.

## Which earlier ideas remain worth testing

The [hierarchy transfer readout](plan-hierarchy-transfer.md) and [adaptive-grid review](../research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md) motivate the following order.

| Idea | Existing evidence | Proposed treatment |
| --- | --- | --- |
| Give fine views smaller local contexts | Moving from 16 to 64 fitted regions improved B15 by 1.27–3.21 pp in all eight million-reference cases. Restriction alone did not reproduce it. | First isolate geometry from eligibility on small supports. |
| Keep overview, middle and detail views | The prior middle level improved million-reference B250 by 2.96–6.96 pp, but useful levels changed with population. | Test discrete levels with immutable cell ownership; smooth morphs are deferred. |
| One source-conditioned network `f(x,z)` | Proposed before benchmarking; no quality-trained shared zoom model has been established. | Supply original embeddings and local cell coordinates, and bound outputs inside each owner. |
| Spend detail capacity where error is concentrated | An occupancy/error proposal, without a validated allocation rule. | Measure occupancy and error now; defer adaptive allocation to preserve time for 2M. |
| Cross-boundary interaction support | Old graph halos improved retained affinity but failed their tested map-quality screens. | Test shared, tile-contained outputs with owned/ghost interactions against a matched tile-only control. |
| Lower-cut partitions, blanket seam repair, fixed blends | Tested versions failed important fidelity or broad/cohort guards. | Retain as prior evidence; no repeat sweep or general smoothing pass. |

The old routed OpenAlex view had only 66.90% source-neighbor coverage at 1M references, with B15 at 8.26%. More room inside that view could improve ranking, but could never recover the excluded 33.10%. Use the exact accounting identity **1 − recall = excluded truth + eligible truth missed by ranking** throughout.

When reusing an unconstrained local teacher as a diagnostic, retain the earlier insertion correction: place unseen points in its raw fitted coordinates, then align them. A new tile-constrained teacher needs its own insertion qualification in the constrained frame. Preserve uniform training support. Neither farthest-point sampling nor whitening earned a general promotion in the earlier work.

## Tile ownership and the simulation literature

The [October 19 review](../research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md) covered LAMMPS neighbor exchange, adaptive meshes, TreePM/FMM, overlapping domain decomposition, GIMP/APIC transfer and shared neural fields. Its strongest applicable lesson is to separate **ownership, interaction support and display eligibility**.

- **LAMMPS:** an owned particle interacts with owned and ghost particles; communication refreshes ghost state and returns contributions to owners. We can keep one tile owner and one output per record while training with source neighbors and map competitors from other cells. LAMMPS permits particle migration, so permanent containment is our product constraint, not a simulation guarantee. [Neighbor lists](https://docs.lammps.org/Developer_par_neigh.html), [communication](https://docs.lammps.org/Developer_par_comm.html).
- **Adaptive mesh refinement:** nested cells allow extra resolution in selected regions. RAMSES is a concrete tree-based example. For basemaps, freeze parent/child identities and the coordinate frame, and measure where extra detail helps. Physical conservation/flux rules do not transfer automatically to a neighbor-ranking objective. [RAMSES](https://arxiv.org/abs/astro-ph/0111367).
- **Multilevel domain decomposition and TreePM:** retain coarse or global communication alongside local work. The proposed training analogue combines source edges crossing cell boundaries with broad negative samples; it does not isolate every tile's objective. The review documents the primary sources and limits of this analogy.
- **GIMP/APIC and smooth interpolation:** useful when moving through grids or transferring fields, but less urgent for discrete tile replacement. Defer derivative continuity, smooth camera trajectories and continuous-scale losses.

Use a fixed dyadic spatial grid with a quadtree interpretation in 2D, and an octree interpretation in 3D. Derive its origin and initial cell widths from training-only overview coordinates before candidate scoring. Unlike the earlier balanced partitions, these are actual rectangular/square tiles or cubical voxels; their occupancies need not be balanced. Freeze the grid for every candidate/control comparison and retain overflow cells for unseen points outside the training extent.

For a frozen overview `b(x)`, compute an immutable owner path `T_z(x)` from `b(x)` and the tree. At a given level, point identity determines one owner and one output. Finer owner cells are children of that same parent; moving coordinates never recompute ownership. A coarse tile can be replaced by its children, with the same stable IDs and every child output contained in that parent. Membership of a future child is defined by the fixed path, not by a transient coarse-level position.

The detail output has the form `f(x,z) = origin(T_z) + width(T_z) * u(x,z)`, with each component of `u` in `[0,1)`. Qualify an identity-initialized bounded residual and an exact overview branch. Half-open faces, floating-point rounding, serialized coordinate precision and overflow routing need deterministic rules. Check containment after reload/export as well as during training. Do not create the candidate by clipping a completed unconstrained layout onto cell walls.

This supersedes the literature review's earlier preference for a soft movement penalty. Hard containment is now a requirement; its possible cost in attainable fidelity is something to measure. Record wall accumulation, collisions, within-cell ranking, source edges crossing owners, and whether losses concentrate near faces or corners.

Ghost context is for training. A ghost record keeps its own cell's coordinate and contributes through the same shared network; it is not a second point exported into another tile. Count an interaction once or normalize duplicate weights, and measure any omitted source-edge mass. Source neighbors can occupy nonadjacent map cells, so an adjacent-tile stencil alone is not enough. Training losses use a shared world frame rather than independently scaled tile coordinates.

Keep all references eligible in the primary geometric evaluation. Separately score own-tile and a declared neighboring-tile/viewport policy, with coverage reported. Containment itself does not exclude references; restricting which tiles are searched or loaded does. A training halo does not make an unloaded point visible to the user.

## Data and scope

Use **OpenAlex DenseOn and MONET DINO PCA-768** for discovery and replication. They provide a density-sensitive text case and a strong neural image baseline. Use **Jina FineWeb** as the prespecified transfer case because its neural map has a substantial tight-budget deficit against UMAP. Keep one recipe across conditions.

Use nested 65,536 and 262,144 prefixes of the existing allowed training ordering for the small studies, with a parent fitted on that exact support. For the mandatory large studies, reuse the reviewed common **2M parent, training rows and graph**, and train the detail/control branches over the allowed full 2M support. This is explicitly adaptation of a 2M-trained map, with parent cost and additional training work reported separately. Do not call a small-support residual applied to a 2M parent a matched 2M adaptation experiment.

For early screening, take 1,024 query families from the existing development role by a frozen hash rule. Replication uses all 4,096 existing development queries. They are exposed development data, including the queries omitted from the early screen; call the result development replication, not fresh confirmation. All existing test and protected roles stay sealed.

The small studies use fixed nested 65,536/262,144 subsets of the existing 1,000,000 unseen-reference panel. The large studies retain that fixed 1M panel for comparison to the benchmark and add a separate density ladder drawn from `proj_8m`: exact **1,000,000 / 2,000,000 / 4,000,000 / 8,000,000** prefixes. The legacy role named `proj_1m` has 1,048,576 rows; do not silently substitute it for the 1,000,000 prefix. The deployment-density panel is **2M training + 8M projection = 10M references**, clearly labeled mixed rather than wholly unseen.

Both OpenAlex and DINO PCA have verified-role manifests and present 2M/4M/8M row and ID arrays with the expected counts. OpenAlex's source store is local; DINO PCA's completed selected-source cache contains 13,008,192 rows. These are reusable source/role assets, not already-completed 8M/10M quality scores. Admit only allowed development/reference rows from the cache, which also contains previously gated test rows; no test evaluation is part of this study.

Compute exact source truth separately for each population; filtering a larger top-15 list is invalid. A streamed search can accumulate results for nested prefixes and the mixed panel in one pass if independently qualified. Existing 12M-union truth is not truth for the new 10M union. Hold the model and query coordinates fixed across density populations. Score fitted queries separately, excluding self/family according to the registered role rules. Small-scale graphs must be built or qualified on their actual support; an induced subset of the larger k15 graph is not a substitute.

The large primary endpoint is **4,096 development queries against 8M unseen references**. All accepted candidate/control pairs also receive the fixed-1M and 10M-mixed checks. Numerical canaries may use 1,024 queries, but do not silently reduce the final primary query count to save time. Required large comparisons take priority over optional architectures, FineWeb expansion and extra seed repetitions.

At every learned level report B15, B250, B2000 and proportional budgets on the same reference identities. For any restricted view, additionally report eligible population, coverage, conditional recall and query-level coverage tails against the unrestricted source truth. Do not combine the best B15 from one level and best B2000 from another into a single-map result.

## The 24 hour sequence

The GPU allocations below are ceilings, not predicted durations. CPU scoring runs independently when resources allow. Each phase may finish early; time saved goes to the listed replication or diagnosis work, not an unbounded parameter search.

| Hours after start | Work | Required result before advancing | GPU-job allocation |
| --- | --- | --- | ---: |
| 0–3 | Freeze tile contracts, roles, seeds and controls; qualify containment and the 8M/10M truth/scoring path. Start the reused 2M-parent density diagnosis. | Reproducible identities and measured fit/scoring costs, with large-population work admitted early. | 0.75 h |
| 3–7 | At 65K, compare unconstrained geometry, tile-contained geometry, and tile-contained geometry with cross-boundary context on OpenAlex and DINO. | Separate containment cost, local benefit and boundary losses. | 1.25 h |
| 7–11 | Test static detail versus shared discrete levels. Select and freeze one mechanism for the large comparison. Begin 262K repeats as independent capacity allows. | A bounded candidate/control pair; a negative small result is retained rather than suppressing the scale test. | 1.5 h |
| 11–16 | Run the mandatory matched **2M-support** experiments on OpenAlex and DINO from their accepted parents. Score fixed heads across 1M/2M/4M/8M unseen and 10M mixed references. | Direct evidence of quality and containment under large-population crowding. | 2.5 h |
| 16–21 | Finish 262K paired-seed replication and large-panel scoring. Test a small 3D voxel version; extend the same frozen recipe to the existing OpenAlex 2M 3D parent only if budget remains. FineWeb is next priority. | Boundary/interior and occupancy results, stable tile exports, and 3D contract qualification. | 1.0 h |
| 21–24 | Close outstanding CPU scores, independently replay numerical witnesses, produce figures and the research decision. | A complete result and cost ledger, models, coordinates and a next-step recommendation. | No new fits |

One additional GPU-job hour is reserved for qualification failures or a prespecified repeat, giving an eight-hour hard total. Reserve the large-study allocation before optional work. If all small candidates fail, still run one prespecified tile-only versus ghost-supported pair at 2M, provided it is numerically valid, to check whether density changes the conclusion. If technical/resource limits prevent that required comparison, report the missing scale result explicitly; do not declare the study complete from small results alone. Unused reserve stays unused.

## Experiments and their controls

**1. Measure the cost of containment and the value of boundary context.** At 65K, use one frozen spatial grid and two successive refinement levels. Compare a frozen parent, an unconstrained residual at matched capacity/work, a tile-contained residual using within-tile training context, and the same contained model with source-graph ghost context plus broad negative samples. The unconstrained arm measures the cost of hard bounds; it is not a deployable candidate under the tile contract. Keep global reference eligibility fixed across all four.

Start from the qualified common UMAP objective, not the rejected auxiliary ranking loss. Define the level-dependent local candidate context, global-negative allocation and cross-cell edge weighting before candidate scoring. Cross-cell positives and negatives are evaluated in the common world frame. The tile-only versus ghost-supported comparison intentionally changes interaction support; report retained/omitted source affinity and effective edge weights instead of claiming identical objectives. Match pair evaluations and report actual work.

Use flexible local-coordinate fits only as a bounded diagnostic of geometric headroom. A constrained teacher must optimize through its containment rule, with frozen-reference insertion qualified in that same frame. An unconstrained teacher followed by alignment/clipping is not the constrained optimizer. Record fit versus insertion losses, and keep teacher inference cost separate from the network's forward pass. A failed teacher does not by itself rule out direct shared-network training with cross-cell interactions.

**2. Learn discrete detail inside a stable address.** The shared network receives the original source embedding, the frozen overview's local coordinates within the owner cell, and the level. The final bounded decoder implements the ownership contract above. The overview branch remains frozen and bitwise reproducible. A network given only a coarse coordinate could not separate identical addresses with distinct source embeddings.

The main small-scale architecture comparison is a dedicated static detail residual, a shared residual with level conditioning, and an unconditioned residual exposed to the same per-level training tasks and output bounds. Match residual capacity, initialization policy and total work. Since the owner bounds themselves vary with level, the last control still receives level information through its output transform; it isolates explicit decoder conditioning, not all possible scale dependence. A frozen parent and a matched-work flat continuation remain reference controls.

One detail endpoint can be identical to a static residual. Credit it as a useful tile detail view if that is what works. A claim for the shared multilevel decoder needs two distinct useful detail levels and the corresponding control comparison. Additional independently trained experts or continuous interpolated levels are not required in this window.

Freeze the grid, network widths, objective weights, negative sampling, update schedules and comparison seeds before opening candidate quality scores. Use one initial architecture and at most one diagnosed repair. The 2M registration freezes a single candidate/control pair after the small diagnosis. The default fallback is the same tile-contained network with tile-only versus ghost-supported training, with the frozen parent scored alongside both. Both branches use the complete allowed 2M training/graph support and matched additional work. A 32,768-update continuation per arm is the initial cost envelope, subject to the measured canary and a frozen final specification before either large outcome is seen.

**3. Expose the density failure directly.** Use the 2M models unchanged across the 1M/2M/4M/8M unseen-reference ladder. Plot absolute-budget recall, proportional-budget recall, tile occupancy, within-tile ranks, cross-tile source-edge recovery and boundary/interior differences. Then score the same heads on the 10M mixed population. Reuse cached coordinates and exact per-population truth across levels and methods when identities match.

Do not count a 2M parent scored on a large population as completion of the 2M intervention: the new matched candidate/control fits and their large-reference scores are required. Report seed uncertainty separately; the mandatory large arm starts with one paired seed per condition, while 262K provides paired-seed replication if resources permit. A small-scale improvement that vanishes at 8M does not earn a scale claim; a large-scale improvement after a small-scale negative is reported as a density-dependent result.

The tile-oriented output includes stable row IDs, owner paths, per-level bounds, local coordinates, counts and conservative viewport bounds. Check loading a parent and replacing it with its children for lost/duplicated IDs, escaping points and pan-dependent coordinates. Permit discrete rearrangement inside the parent. Do not spend the window optimizing smooth zoom paths, crossfade quality, derivative continuity or intermediate-level movement limits.

A small 3D voxel qualification uses the same rules in three coordinates. The accepted OpenAlex 2M 3D parent is available for an optional matched voxel experiment without a new baseline fit. Adaptive allocation and the previously optional 512K stage are deferred behind the required large-population comparisons.

## Advance and stop rules for review

These are proposed decisions to freeze before execution. They distinguish a useful explicit detail view from replacing a flat map.

At 65K, prioritize a branch when its **global, unseen-reference** screen gains at least 0.5 pp B15 or 1 pp B250 over the appropriate parent/control, with a positive paired-family 95% lower bound for that chosen benefit, and no more than 3 pp mean B2000 loss. This is a development screening rule; report both tight metrics and all failures. A routed-only gain is labeled separately. These quality screens determine optional follow-ups, not whether the required 2M density check runs.

At 262K, seek at least **1 pp B15 at the fine level** and, if retaining a middle level, **2 pp B250 at that level**, each with a positive paired-family interval on the primary 262K unseen-reference panel. Require the same effect direction in both paired seeds for a seed-replication claim, and report any unfinished repeats. At **2M support / 8M unseen references**, the proposed useful-gain thresholds are **0.5 pp B15 for detail** and **2 pp B250 for an additional middle level**, each against the matched control with a positive paired-family interval. Report parent comparisons as well. Gain only on fitted points fails the unseen-point objective.

The overview must remain bitwise unchanged. Require **zero ownership/containment violations and no lost or duplicated exported IDs** on all scored rows, with analytical bounds and adversarial face/corner tests supporting the implementation. These are correctness gates. Smooth inter-level movement is not a gate.

For an **explicit detail-view candidate**, propose a maximum 3 pp B2000 loss and 3 pp supported-cohort B250 loss, judged by the paired 95% lower bounds, plus at most a 0.02 increase in zero-B250-query fraction by its upper bound. Apply these to the primary large panel and the 10M mixed check, with a fixed-1M regression report too. Cohorts need at least 30 query families; smaller cohorts stay descriptive. Add a prespecified boundary cohort from the frozen owner geometry and retain its losses. Detail losses remain visible even though the overview is preserved. These guards concern neighbor quality, not animation smoothness.

A **flat-map replacement** retains the earlier stricter B2000 margin of 1 pp. Failure of that guard must not be presented as overall superiority. Conditional intervals over queries do not replace seed replication, and exploratory screening over several arms is not fresh statistical confirmation.

For a scale-conditioning claim, the shared model must preserve its useful middle/fine outcomes at similar parameters and measured work to the unconditioned mixture control. Compare the fine endpoint to the dedicated static residual too. A family of views may be useful without winning this architectural comparison. Proposed inference ceiling: twice the frozen parent latency at matched batch size, with exact latency, parameters and coordinate-storage costs reported.

Stop optional scaling when gains come only from reference restriction, disappear on unseen points, fail at the larger reference panel, or exceed retention/resource margins. Complete the required bounded 2M diagnostic unless correctness or resources block it. Keep a lower-cost passing result if the next size adds no benefit. One condition passing is a condition-specific lead; two large conditions do not establish transfer across the eight-condition benchmark.

## Execution limits and deliverables

Use GSV only, one GPU job at a time, at most 24 CPU threads and 88 GiB reserved host memory in aggregate, and the existing GPU leases. Retain at least 20 GiB available RAM, 100 GiB free on `/data2` and 20 GiB free on `/`. Cap new outputs at 15 GiB, GPU jobs at eight hours total and CPU work at 120 core-hours. Reuse embeddings, role IDs and qualified scorers; store derived small subsets and new coordinates without duplicating full corpora. Existing models and evidence remain intact.

Measured anchors: the previous six 512K continuation fits used 19.69 GPU-job minutes, and its six 2M continuation fits used 65.07 minutes. These reused parents/graphs/truth and do not price new teachers or student architectures. The hour-zero canary must replace estimates with measured costs. Reduce optional work if the forecast exceeds the caps; do not change quality thresholds after results.

Keep one immutable registration and source manifest per experiment family, with batched numerical jobs, saved per-query outputs, model reload checks, independent scalar rank witnesses and family-bootstrap arithmetic replay. Adapt the qualified scheduler in a new campaign configuration, preserving historical code and receipts. Maintain separate fitting and scoring queues and checkpoint after each phase. No sub-agent delegation is assumed by this proposal.

Expected delivery is a research notebook, comparison/cost tables, retained models/coordinates, tile/voxel manifests and figures showing the 8M/10M results, coverage versus ranking loss, containment cost, ghost-context effects, occupancy and boundary/cohort tradeoffs. The decision should say whether to pursue shared tile-contained zoom, keep a simpler overview/detail pair, revise the fixed ownership layout in a later study, or stop the tested mechanism. It must include the required 2M comparisons or identify exactly why they remain incomplete.

## Evidence and implementation entry points

- Corrected baseline: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/common-2m-development-baseline-v1.json`.
- Completed delivery and cost audit: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/campaign-final-delivery-v1.json` and `campaign-closeout-audit-v1.json`.
- Ranking decision: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/flat-ranking-research-decision-v1.json`.
- Dimension and growth: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N3-common-v3-versus-oa-2000000-N2-common-v3.json` and `oa-4000000-N2-common-v3-versus-oa-2000000-N2-common-v3.json`.
- Density: `gsv:/data2/latent-basemap-research/ranking-zoom-20261021/reports/oa-2000000-N2-common-v3-density-curve-v1.json`.
- Hierarchy evidence: [transfer plan and source links](plan-hierarchy-transfer.md), [earlier hierarchy plan](plan-hierarchical-relayout.md), and [original zoom proposal](plan-zoom-conditioned-basemap.md).
- Simulation review: [adaptive grids and zoom-conditioned basemaps](../research/reviews/2026-10-19-adaptive-grids-and-zoom-conditioned-basemaps.md), especially sections 3.1–3.5; original [source audit](../research/reviews/2026-10-19-adaptive-grids-source-audit.json).
- OpenAlex 2M/8M roles: `gsv:/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/roles-rowwise-v1/manifest.json`.
- DINO PCA 2M/8M roles and cache: `gsv:/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json` and `gsv:/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-pca768/selected-source-cache-assignment-v3/cache-manifest.json`.
- Existing residual adapter: `gsv:/home/enjalot/code/latent-basemap/experiments/ranking_zoom_20261021/two_level.py`; this needs quality-training integration and a new three-level implementation.
- Reusable local fitting/insertion/evaluation: `gsv:/home/enjalot/code/latent-basemap/experiments/hierarchy_transfer/`; role adapters must use the current benchmark identities.

The initial planning check rehashed the final delivery's referenced audit, common baseline, ranking decision and structural qualification successfully. The revision checked both datasets' role manifests and 2M/4M/8M array headers, plus the completed DINO cache metadata, and revisited the original simulation sources. It did not rerun experiments or open sealed query arrays. Revalidation of source bindings, prefix identities and exclusions belongs to execution preflight.
