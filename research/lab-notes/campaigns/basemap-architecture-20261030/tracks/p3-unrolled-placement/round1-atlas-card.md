# P3 conditional atlas card A1: one shared root, fixed eligibility, two chart heads

**2026-10-30. Deferred unless separately admitted.** This card repairs R6 without expanding the initial six-fit screen. It is an alternative use of the conditional 5.75 GPU-stage-hour allocation, not additional work. The original r64/J128/K8 root is a **new fit**, not inherited from the minimal r32/J64/K4 screen. Its training and all downstream work are charged below. The first card omits the optional diagonal preconditioner and overlap loss; those would be new interventions.

The scientific question is whether a four-step conditional chart head improves **within-identical-eligibility** display ranking over a nonlinear static chart head, after accounting separately for router exclusion and filtering. This is an A map with a frozen named-chart contract. It does not imply a single Euclidean metric across charts or a continuously good interpolation between them.

## Root, roles and work

Both OpenAlex DenseOn768 and MONET DINO PCA768 use the exact train_A_1000000 and exposed development/reference roles in [round1-bindings.json](round1-bindings.json). No new graph or numerical role is requested. Fit one new root per space, shared by both chart arms: the small trunk with output 64,128 frozen training-standardized source probes,128 input gates `w=sigmoid(Hh0+b_w)`, state67 and **eight** gradient-tied correction steps. The same energy has fixed μ=τ=1,0<w<1,`||V||₂≤2`, and step sizes in[.25,.5]. Gates are held fixed across state iterations and fully differentiated through their input/parameters during training. Root loss is the revised graph/negative recipe, with hidden radius² `(3/64)||h_i−h_j||²` and λ_h=.1.

Each root receives 163,840 successful updates on the same 650,874-step cosine horizon; retain81,920 and 163,840 weights, choose the latter by rule. Root shape changes initialization and arithmetic, so it is not an exposure-matched continuation of the initial root. It may still be underoptimized. Both chart arms use the same final frozen root bytes, not separately fitted roots. Training-source projection and cached h64 construction are new charged work.

The root has 3,626,507 trainables after omitting the 67-scalar preconditioner from the original count. The corrected chart adds4,487 per chart; root plus sixteen heads has 3,698,299 trainables. With98,432 frozen probe values,1,024 prototype values and 208 stored similarity-transform scalars, its FP32 model/router/frame payload is 15,191,852 bytes, before preprocessing, metadata and indexes. Dense root arithmetic remains about 7.70M FLOPs/point; removing elementwise P does not remove the matrix products. These are counts, not latency.

## Frozen router and eligibility

On the first 16,384 rows of the training support, compute the frozen root h64. Choose16 prototypes by deterministic farthest-first traversal in raw hidden Euclidean distance: first row is the smallest stable ID; each next row maximizes its minimum squared distance to already chosen prototypes, ties by smallest stable ID. Freeze the actual vectors and IDs. This is bounded training-only prototype construction, with no query-time neighbor search or source-space index. Its16 passes and calibration projection count as preparation.

For any x, exhaustive distances to the 16 prototypes yield a primary and secondary chart ID, sorted by distance then chart ID. Every training/reference record belongs to its **two** closest charts. In a local view selected by a query's primary chart j, eligibility is precisely all references having j among their two memberships. Compute the query coordinate in named frame j. It can be evaluated pointwise even when the point is not a member; membership controls eligibility, not the mathematical head.

The selected-view pipeline is frozen before quality: use the primary chart unless `(d2−d1)/(d2+10⁻¹²)≤.10`, in which case use the unchanged global root and all references. d1,d2 are squared hidden distances. No source truth, output budget or candidate outcome selects a chart or fallback. Scientific local-geometry comparisons always retain the same no-fallback primary-chart view; selected-view fallback results are separate. Report root-fallback frequency and all payload tails.

Sixteen charts are a mechanism test at clean1M, not a100M resolution promise. Chart count, mean/p95 payload and examples per chart stay separate. Before claiming improved routing, compare with the retained **neural H0 parent**, not only H1's weaker contextual source tree. On training-only router calibration, choose among the registered H0 neural16/64/256 leaf and registered-overlap policies the one with mean loaded rows closest to the proposed A1 policy; freeze that choice and its role/hash before development scores. Call the comparison payload-matched only if both mean and p95 differ by at most10%; otherwise publish the mismatch and make no matched-payload superiority claim. No extra neural fit is required. This contextual comparison is not the within-eligibility head contrast.

## Two chart arms and their identical information

For each chart j, derive from the shared frozen h64:

`y0_j=L_j h+b_j^0` (3×64 plus 3),

`q_j=sigmoid(Q_j h+b_j^q)`, `w_j=sigmoid(W_j h+b_j^w)` (each 32×64 plus 32).

These shared-shape projections are learned separately per chart arm with identical initial tensors. They provide all conditioning information to either head. The frozen root has no chart-training gradients.

- **CG, corrected:** B_j:32×3,b_j:32,four bounded step logits; four steps `y←y−α[(y−y0)+B_jᵀ(w_j*(sigmoid(B_j y+b_j)−q_j))]`. Constrain `||B_j||₂≤2` using the revised certified projection. Total4,487 trainables/chart.
- **CS, nonlinear static:** `y=y0+D2 sigmoid(D1[y0;q_j;w_j]+d1)+d2`, D1:3×67,d1:3,D2:3×3,d2:3. The216-scalar residual replaces CG's132-scalar correction; total 4,571/chart,84 more (1.87%). Three hidden units allow a full-rank3D residual. Both see exactly y0,q,w; CG has no hidden information unavailable to CS. Retain the small count difference and measure time.

Initialize y0/q/w identically across arms; CG correction matrices use the common seeded recipe, while CS residual starts at zero. There is no common-function claim. No hidden auxiliary chart objective is added: the root's hidden loss is already frozen, and chart outputs have only 3D pair loss. No overlap agreement loss, coordinate-teacher regression or chart-specific post-hoc tuning is included.

## Training targets, duplication and exposure

Build top-two memberships on the training support using the fixed router. For each original directed graph edge e=(a,b,μ_e), form shared-chart set S_e. Edges with no shared chart are omitted from local fitting and their count/μ mass, endpoints, components and cohorts are reported; they were still available during root training. Build a frozen eligible-edge-row list in original edge order. This is a restriction of the existing graph, not a rebuilt graph.

A chart-positive event first draws uniformly from that eligible list, then uniformly among S_e. Its fuzzy target remains μ_e. Thus each graph edge contributes total expected weight1 across its eligible charts, with **1/|S_e|** per chart; duplicated memberships do not multiply edge weight. Both arms replay identical edge/chart choices. Use revised Philox stream0 for the eligible-edge index and stream4 for the uniform index into S_e sorted by chart ID; use stream1 for the anchor bit and stream5 for the nonself chart-member index. The same successful-update/event/rejection counters and dataset keys apply. Root streams and chart streams are distinct experiment identities even where their numeric keys agree. Within that chart, choose the negative anchor from the positive endpoints as in the revised recipe and its partner uniformly from the chart's frozen training-member list excluding self. No conditional source-neighbor rejection. Store each member list's stable-ID order/hash; these lists are training inputs, not inference dependencies. Use the same P=1,638,N=14,746,γ,ε and display kernel/reduction as the minimal recipe.

Each arm receives 163,840 global successful updates, with 81,920 checkpoint; all 16 heads are trained by the corresponding events within each update. Log per-chart positive/negative event counts, unique incident endpoints/families, distinct edges, omitted source-edge mass and weighted duplicate mass. Zero-event chart gradients remain absent, not synthesized. AdamW decay policy applies only to heads with an event in that update, identically for both arms; retain per-head optimizer-step counts. Do not pretend that163,840 global updates means163,840 equally informative updates per chart.

Require≥95% incident eligible endpoint coverage and≥95% eligible weighted edge mass per chart before interpreting its negative quality result. An underexposed chart remains in the service/profile and is labeled underexposed; do not drop it because its score is poor. If an aggregate balanced chart sampler is desired later, that is a new target-weight intervention with new controls, not an unreported repair here.

## Frames, metrics and seams

Rank **inside each raw local coordinate system** by Euclidean distance. Do not concatenate chart coordinates or use arbitrary affine transforms for ranking. Fit a similarity `T_j(y)=a_j R_j y+t_j` solely for display/transition reporting, with a_j>0 and R_j orthogonal, reflection allowed and reported. Such a transform preserves within-chart Euclidean order. Use shared training calibration identities and the shared root's 3D coordinates as targets. Each arm fits its own transform under the **same fixed policy**; identical numerical T_j across differently learned gauges is neither promised nor required.

Fit unweighted least-squares Procrustes on all calibration points belonging to chart j, using deterministic FP64 SVD/sign conventions. If there are fewer than 32 points, source/target centered rank<3 or an unidentifiable zero scale, mark the chart frame unsupported; do not use an arbitrary affine rescue. The chart's raw ranking remains measurable, but a complete framed-serving claim fails for that chart. Freeze transforms and bytes before heldout movement. Publish the scale/reflection, raw movement, transformed same-point displacement, sibling disagreement and root RMS normalization. No independently refitted development alignment is allowed. There is no overlap penalty to hide seam distortion.

On fixed clean1M query/reference identities compare: root-all; root coordinates filtered by the fixed local eligibility; CS on that exact eligibility; CG on that exact eligibility. These isolate exclusion, filtering and geometry. Use all original full-source 15 weights and the exact formula `1−R=(1−C)+(C−R)`. The covered mass is identical between CS/CG/root-filtered; verify it byte-for-byte. Use the first 128 bound calibration queries for implementation/diagnostics, then all 4,096 existing dev queries for heldout chart utility, with all 1M clean references and existing exact truth. The fallback pipeline is an additional fixed policy with the same rule in both arms, not an oracle. Retain all six budgets, inverse/unreachable tails, zero rates, severity, boundary/interior cohorts and density. Useful local margin is CG−CS B15≥.005; apply the minimal broad/zero/tail harm flags and descriptive paired family intervals with two endpoint contrasts per space explicitly declared. Query uncertainty remains conditional on this root/router/fit; no partition or fit robustness follows.

Root plus two stored local3D coordinates costs36 bytes/reference, plus two uint8 chart IDs (38 bytes before alignment/padding), indexes and UI payload. All16 chart weights/prototypes/frames are resident. Cached training h64 costs256 MB per million rows, plus IDs/router arrays. Two-space caches are about .5 GiB new scratch, not free inherited input. Any service that instead recomputes charts must count availability and transfer of source embeddings and full root projection. No source-support search is required for point placement; map-neighbor ranking is a separate service cost.

## Complete conditional budget and admission

| Stage | Maximum planning share of 5.75 GPU-stage h |
|---|---:|
| Actual-path root/chart/constraint/export cost qualification | .25 |
| Two new r64/J128/K8 roots through 163,840 updates | 1.70 |
| Training-code preparation, router inputs and shared root reference projection | .30 |
| Four chart fits: two heads × two spaces, each through 163,840 updates | 2.20 |
| Canonical chart projection, bounded serving/diagnostic work and evaluation handoff | .80 |
| Failure/repair allowance | .50 |
| **Total** | **5.75** |

This is an admission envelope, not a measured forecast. Reserve24 CPU-core hours for routing/member-list construction, exact scoring, matching the parent payload, frames/movement and intervals; reserve1 GiB retained and 3 GiB new scratch as planning ceilings, including cached training h64, active optimizer state, local coordinates and counters. Record all inherited graph/preprocessing/model dependencies separately. Stage identities include the complete root cost even if roots fail to help. Freeze measured1.25× guarded full-roster forecasts before root fitting; if they do not fit, defer this card or prospectively reduce its declared scope without interpreting missing cells as negatives. Neither this card nor the minimal comparison authorizes execution during the research session.
