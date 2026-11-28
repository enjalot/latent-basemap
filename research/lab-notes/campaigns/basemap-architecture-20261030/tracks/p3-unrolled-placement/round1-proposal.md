# P3: a finite learned correction field inside the map

**Round 1, 2026-10-30. Independent proposal; no GPU execution authorized or performed.**

The proposal is a small pointwise network that retains a 32-dimensional geometric state while making exactly four learned, bounded corrections to that state and its 2D/3D display coordinates. Each correction follows the gradient of one frozen conditional energy. Its inputs are the point's embedding and a small fixed matrix of source-space probes. It performs no record lookup, obtains no neighbors at inference, and does not arrange an arrival batch.

The narrow hypothesis is that **a learned initialization plus a structured correction field can use coarse source information more effectively than a one-shot decoder at nearly the same parameter and arithmetic budget**. This is not a claim that repeated computation or hidden dimension removes crowding. The same energy has a constructive collision counterexample, and an exact solver can converge to poor geometry. Those limitations determine the controls.

Recommend a **2.25 GPU-stage-hour initial comparison**, conditional on measured admission, followed by **at most 5.75 hours** only if the initial mechanism comparison is informative. This track requests at most 8 of the portfolio's 48 hours, not 48 hours for itself. A reusable-chart extension is an alternative use of the conditional allocation, not an additional automatic request.

Supporting files: [derivations and counterexamples](math.md), [primary literature and evidence record](sources.md), [tiny CPU sketch](cpu_sketch.py), [synthetic results](cpu-sketch-results.json).

## What the current evidence requires us to change

The current model is already a residual bottleneck MLP, not a shallow linear projector. Its bottleneck blocks add `block(x)` to x, then a separate up-projection ReLU feeds the final linear output. Merely increasing depth would not change the important assumptions. The proposed intervention adds an explicitly supervised hidden geometry, persistent input injection and a common conditional energy whose finite solver has an auditable meaning.

The evidence snapshot read for this proposal is the shared brief plus the batch2 report rechecked at its **2026-10-30T03:15:59 UTC** update and its linked reports. Later dated completed outcomes should supersede this snapshot.

| Observed failure or useful result | What P3 changes | What remains unresolved |
|---|---|---|
| The 47.21M MONET model has a 307-record exact collision group from distinct inputs; its final up-projection ReLU is all zero, including in FP64. Width still helped some metrics. | The comparison uses a smooth final up activation and a direct frozen-probe input path through every correction; one all-zero trunk activation cannot automatically remove all input dependence. All controls get the same activation and probe skip. | This is not evidence that recurrence fixes the training cause. Different inputs can still have identical probe moments and outputs. The simple activation/skip control may explain the entire gain. |
| Round2 students nearly attain incompatible coordinate-target floors while remaining poor maps. The frame+anchor coordinate errors were only 1.04–1.30% above their constrained floors. | Use direct source-pair supervision and a single shared field; no averaging of separately aligned local teacher coordinates. | Direct pair losses can still be mismatched to useful full-population geometry. Lower internal energy is not a new fidelity certificate. |
| Native 4M small-body 3D improves clean1M B15 by +3.237 pp on MONET and +2.075 pp on OpenAlex at 650,874 updates. OpenAlex's full-work B250/B2000 gains are +6.727/+1.659 pp. The current density report has MONET clean69,722,800 B250 5.833%→9.681% (+3.848 pp), with +1.146 pp on original1M targets. | Test new models in native 3D first, with the same dimension for every architecture control. Hidden dimensions stay internal. | The live snapshot has no completed OpenAlex 3D density rows. MONET's positive dense gain still leaves poor tight recovery; no universal adequate-density range has been established. |
| The older 4M **medium** MONET 2D model falls from 62.819% B250 at clean1M to 6.725% at clean69,722,800. | Measure fixed-map density degradation and original-target competition explicitly. | Those medium-model numbers must not be substituted for the small-model 2D/3D density pair above. P3 has no mechanism for reacting to unseen arrivals while holding coordinates fixed. |
| CPU fitted OpenAlex windows: d−1 t-SNE makes much better use of 32D than the tested UMAP; standard t-SNE and UMAP show different dimension behavior. | Measure whether the hidden 32D state actually preserves useful source relations before claiming that it helps display. Keep objective variants separate from architecture. | These are bounded transductive fitted panels, not neural unseen evidence or a 2D impossibility theorem. A hidden auxiliary UMAP loss may itself waste the extra dimensions. |
| Atlas filtering, restricted anchors and local geometry have different effects. Source15 coverage can be only about half in the original 16 source windows. Overview routing helps coverage but pays root insertion cost. | The ambitious atlas routes from a frozen learned hidden state and uses only small chart networks. All routing, chart membership and frame rules freeze. | Learned routing can still exclude true neighbors. Any benefit from filtering must be separated from new geometry, and root+chart state and payload count. |

The current atlas's measured warm full placement requests were about 106 ms for a singleton OpenAlex query and 171 ms for MONET, with 192 MiB of FP32 source support, plus first-request costs. Those are exhaustive-anchor prototype measurements, not our model's latency. They motivate an amortized alternative; they do not establish that P3 will match atlas quality.

## Minimal architecture: lifted convex recurrent projector

The name describes the implementation, not a new scientific guarantee. Use x in R^768 after the **existing frozen canonical preprocessing**: OpenAlex DenseOn768 or MONET DINO PCA768. Preserve and report inherited encoder and PCA exposure. No raw documents/images or newly learned encoder are involved.

| Tensor/state | Shape per batch B | Learned/frozen rule |
|---|---|---|
| Small trunk | 768→1024→768→two residual 768 blocks→1024→32 | Existing small bottleneck dimensions; final up ReLU becomes SiLU in every new arm. No batchnorm or dropout. Train normally on permitted support. |
| Coarse source probes | `q=sigmoid(x A.T+a)`; B×64 | A:64×768 and a:64 freeze before map fitting. Initial recipe: deterministic orthonormal source directions, training-only scale calibration. A centroid-pair recipe is a later distinct intervention. |
| Warm display prediction | `y0=h0 W_y.T+q C.T+b_y`; B×d | W_y:d×32, C:d×64, b_y:d learned. Every control gets q. |
| Lifted state | `s=[h;y]`; B×(32+d) | Start at `[h0;y0]`; keep both portions through all four corrections. |
| Shared field | V:64×(32+d), b:64 | Learned, with `||V||₂≤2`; no new field per query or step. |
| Step sizes | Four scalars | Learned within [1/4,1/2]; mu=tau=1 fixed. |
| Output | B×2 or B×3 | Last d components only; h is an internal diagnostic unless a named atlas is enabled. |

Let `p=sigmoid((s V.T+b)/tau)` and `c=[h0;y0]`. Each of exactly K=4 steps is

```text
s <- s - alpha[t] * (mu*(s-c) + (p-q) V)
```

This is the gradient step for the quadratic-plus-logistic energy in `math.md`, not an unspecified recurrent block. q describes coarse source-space directional preferences. The lifted state predicts those preferences. Their mismatch adjusts hidden and visible coordinates together. The hidden state directly affects the display correction through the mixed blocks of V.

Training uses the registered source graph and negative sampler. The primary outer loss is the pinned d-dimensional source-pair loss plus **lambda_h=0.1** times the same graph-pair objective in the hidden space, with any normalization constants frozen from training calibration. The same hidden loss applies in every architecture arm. Report its positive and negative components separately; do not let an easy negative class hide failed neighbor attraction. Do not add an internal-energy minimization loss merely to make solver residual look good. Internal descent is already a property of the architecture.

The higher-dimensional state matters only if it has measurable source geometry and if its coupling changes final display or routing usefully. Report `h0`, `hK`, `y0`, `yK`, their source profiles and the norm/rank of V_y. A code that retrieves well while y stays poor is a decoder/output finding, not success for this task. V_y≈0 or an unchanged display with lower internal energy falsifies the intended correction mechanism.

The finite map API is:

```python
project(embedding_768, model_version) -> coordinate_d
# Optional inspection only; not a different placement dependency:
diagnose(embedding_768, model_version) -> hidden_32, per_step_energy, residual
```

The model version fixes preprocessing, probes, every weight, K, d, precision and the coordinate frame. `project(x)` cannot read a source index, a reference matrix, another request's state, or a current viewport. Calling it on an arbitrary query batch does not mathematically change any point. Production byte parity still requires the qualified canonical arithmetic path; a fixed operation graph does not prevent a BLAS kernel from changing rounding with batch shape.

### Minimal cost

Counts are algebraic, checked by `cpu_sketch.py`; one multiply-add counts as two FLOPs. Bytes below are FP32 payload, not allocator peak or deployment bundle size.

| Model | Trainable scalars | Frozen probe scalars | Model+probe bytes | Dense forward FLOPs/point |
|---|---:|---:|---:|---:|
| Minimal d=2 | 3,578,534 | 49,216 | 14,511,000 (13.84 MiB) | 7,276,928 |
| Minimal d=3 | 3,578,695 | 49,216 | 14,511,644 (13.84 MiB) | 7,278,144 |

The current small 2D model has 3,545,346 trainable parameters, so this is a small parameter increase, not perfect equality. Exact counts for each control must be registered. The main trunk costs O(768*1024+1024*768+2*768²+768*1024+1024*r); probes cost O(768*J); recurrence adds O(K*J*(r+d)). The dense FLOP count excludes SiLU/sigmoid, biases, elementwise operations, parameter normalization during training, and preprocessing. Those exclusions matter for wall time: four small sequential kernels may cost disproportionately more than their arithmetic count.

Training keeps O(B*K*(D+J)) additional recurrent activations plus the trunk's activations; ordinary unrolling has no DEQ constant-memory claim. Streaming inference can reuse O(B*(D+J)) scratch. Adam-like training adds gradients and two moment arrays, roughly another three trainable-weight payloads before activation and optimizer overhead. Full training-memory admission needs an actual pilot.

Only d FP32 coordinates are stored per mapped point: 8 or 12 bytes/record, or 8/12 MB per million, excluding IDs and map indexes. Hidden states need not be persisted for the global map. Preprocessing/PCA, model metadata, coordinate index and viewer payload remain separately counted. No source-support vectors or source search index are required for placement.

## More ambitious architecture: shared hidden correction plus frozen named charts

The root uses r=64, J=128 and K=8, with input-conditioned weights `w=sigmoid(H h0+b_w)` in the same convex energy. They are computed once from x and held fixed across steps. A learned diagonal preconditioner in [0.5,2] is optional and must use its proven conservative step bound; its purpose is to reduce finite-step error, not expand the number of hidden optimization steps invisibly.

After training the root, freeze it. Build **16 named chart prototypes** in its hidden space from training-only state. Select the two closest prototypes by an exhaustive 16-way distance computation, with fixed ID tie rules. Each reference belongs to those two charts. A named chart has one permanently defined membership rule, and its coordinates are a pointwise function of x and the chart ID. Choosing a chart never computes source neighbors. Partition construction work and prototype training identities count as training information.

For chart j:

```text
h = frozen_root_hidden(x)                      # 64 dimensions
y0_j = linear_64_to_d[j](h)
q_j = sigmoid(linear_64_to_32_q[j](h))
w_j = sigmoid(linear_64_to_32_w[j](h))
y = four convex correction steps using B_j:32xd, b_j:32
return y, fixed frame transform T_j
```

The chart energy is (1) in `math.md` with state y only, c=y0_j, J=32 and input-fixed q_j,w_j. Norm constraints and step bounds are the same construction. These learned chart probes are not asserted to be source distances; the outer source-pair objective must teach useful relationships. Chart outputs are trained on the **same eligible source graph edges and reference population as the matched direct-chart baseline**, with per-chart exposure disclosed. Edges whose endpoints never share a chart are excluded from local training and counted; the root still receives them. There are no freshly fitted query-context teachers.

Each T_j is a frozen training-support frame transform with its reflection/scale convention declared. An overlap penalty can compare the same training point after these transforms, but it must be a separately controlled addition because agreement can erase useful detail. The first atlas comparison should use identical T_j and overlap-loss policy in energy and direct-chart arms. No blending of unrelated chart coordinates is presented as a new global metric.

```python
project(x, version) -> root_coordinate_3
route(x, version) -> two_chart_ids, frozen_boundary_flag
project_chart(x, chart_id, version) -> chart_coordinate_3, frame_id
```

Automatic view selection takes the primary nearest prototype, with a predeclared root fallback for near-tied routing scores. The boundary threshold is fitted only on training calibration before candidate outcomes. For scientific geometry controls, keep each named chart's membership identical and compare root-coordinate filtering, a direct chart head and the recurrent chart head. Report root fallback as a separate selected-view policy. A point may have several coordinates **in named frames**; each one is persistent. Arbitrary camera rectangles do not create new charts.

At d=3, the ambitious root has **3,626,574** trainable scalars; each of 16 chart heads has **4,487**, for **3,698,366** trainable scalars total. Frozen probes, 16 hidden prototypes and 16 affine frame transforms add **99,648** scalars. Total FP32 state is **15,192,056 bytes (14.49 MiB)** before preprocessing and metadata. This includes a 67-scalar diagonal root preconditioner. Route scoring costs about 2*16*64 FLOPs; a chart costs approximately 10,112 dense FLOPs plus sigmoid/scalar work; two active charts add about 20,224 dense FLOPs. Root dense arithmetic is **7,697,536 FLOPs**, calculated from the same formulas, not a latency measurement. All chart parameters remain resident even when only two heads run.

Saving root and both default local coordinates costs 36 bytes/point in 3D, before chart IDs and indexes. A renderer could recompute local coordinates from available embeddings, but then embedding availability, transfer and projection are serving dependencies; it cannot claim that both embeddings and local coordinates are free. Up to two copies per reference also change loading/payload and map-search state. Arbitrary named-chart projections are O(number requested), with no unbounded all-chart fallback.

The atlas addresses a different obstruction from extra root depth: it allows different persistent local frames and routes from a richer internal state. It must earn that extra serving contract through full-source coverage and seam measurements. It does not rescue a failed root solver merely by filtering hard neighbors.

## What the literature supports—and does not

[LISTA](https://icml.cc/2010/papers/449.pdf) supplies the relevant idea: a fixed learned computation can approximate a structured inference process. [Unfolded-ISTA theory](https://papers.nips.cc/paper_files/paper/2018/file/cf8c9be2a4508a24ae92c9d3d379131d-Paper.pdf) warns that convergence depends on structure and assumptions. P3 accordingly learns a warm start, field and bounded steps, while retaining an explicit energy-gradient relation.

[Input-convex networks](https://proceedings.mlr.press/v70/amos17b/amos17b.pdf), [OptNet](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf), [DEQ](https://arxiv.org/html/1909.01377) and [monDEQ](https://papers.nips.cc/paper/2020/file/798d1c2813cbdf8bcdb388db0e32d496-Paper.pdf) motivate conditional solves and implicit derivatives. They do not show that useful layout targets exist or generalize. The finite four-step map uses ordinary unrolled differentiation. A later converged diagnostic may compare its derivative with an implicit Hessian solve, but that is a different numerical approximation and all its iterations count.

[Jacobian regularization](https://proceedings.mlr.press/v139/bai21b.html) and [learned-optimizer stability analysis](https://arxiv.org/html/2209.11208) argue against an unconstrained learned update field with undocumented stopping. In the inspected official DEQ and monDEQ examples, aggregate batch norms can control termination. P3 cannot reuse that behavior: even fixed weights would then permit batch-dependent approximate coordinates. See the reading record for exact files and functions.

## What the mathematics buys

For the minimal field, `mu I <= Hessian E <= (mu+||V||₂²/(4*tau)) I`. With mu=tau=1 and `||V||₂<=2`, the upper bound is L=2. Steps in [1/4,1/2] decrease E and contract distance to its unique minimizer. Four alpha=.5 steps bound the remaining state error by 1/16 of initialization error; learned bounded steps have a weaker uniform bound. These are global statements for the conditional energy, not evidence of good recall.

The restrictions have real costs. Strong convexity allows one solution per point, can suppress branching geometry and may turn the correction into a nearly linear smooth adjustment. A nonconvex repulsive energy can make richer layouts but loses these guarantees; a double-well example in `math.md` shows why it is not a harmless substitution. Monotone skew dynamics give another counterexample: a unique equilibrium can coexist with a divergent unit-step recurrence.

There is an especially strong objection to our minimal design. With constant w, source probes enter the correction only through V.T*q. Distinct probe vectors with the same moment and same warm start induce identical trajectories. Even with the direct skip Cq, a nonzero difference can lie in the nullspace of both maps. Input-conditioned gates make the moment richer but do not eliminate possible collisions. This is a reason to compare against a simple static decoder of the exact same [h0,q] information, not a reason to promise uniqueness of placement.

Finally, a source star with seven orthogonal leaves cannot retain every leaf's unique nearest-center relation in 2D; an elementary packing argument supplies a 28-leaf obstruction in 3D. The full construction is in `math.md`. This is a small B1 impossibility example, not a numerical explanation of observed B15. Hidden width, attention and equilibrium accuracy cannot remove an obstruction in the final display space.

## Tiny CPU result, with its limited scope

Only `cpu_sketch.py` was run. It used an existing NumPy environment, `CUDA_VISIBLE_DEVICES=''`, all four BLAS/OpenMP thread caps set to 1, nice 19, a 30-second timeout and a 512 MiB address-space limit. No corpus, trained head or Torch model was loaded. Two initial invocations failed because generic `python` was unavailable and system `python3` lacked NumPy; no package was installed.

The successful synthetic run used 35 state dimensions and 64 probes. It completed in about **0.007 seconds** with **35.5 MiB peak RSS**. Finite-difference gradient error was about **1.45e−9**. Energy fell at each of four steps; distance to a 128-step reference fell from 1.279 to 0.0212, inside the 0.0799 contraction bound. Its distinct-probe null-moment example, including the direct Cq skip constraint, produced trajectories agreeing to about 1.1e−16. Row reorder/singleton tests were exact under the sketch's explicit per-row arithmetic. These results check the derivation and demonstrate a failure case; they say nothing about corpus quality or production GPU parity.

## Future experiment card: first 2.25 hours

**Status: proposed, not admitted. Primary question:** Does structured finite correction improve unseen native3D placement beyond the same source information, activation change, auxiliary hidden geometry and similar recurrent computation?

Use both existing core spaces, the same family-audited 1M training support, frozen qualified source graph, same preprocessing, existing exposed development queries and clean1M references. Keep confirmation sealed. Support below the primary benchmark minimum is a scoped architecture screen, not promotion. Every arm must log actual distinct positive endpoints, negative endpoints, families and probe-calibration exposure. Require at least 95% positive-endpoint coverage of the declared eligible support by the final checkpoint, or label the screen exposure-limited and refrain from a family-level rejection. This threshold is an admission/interpretation plan to freeze before outcomes, not a reported accomplishment.

| Arm, in each space | Changes and causal purpose |
|---|---|
| C0: direct lifted decoder | Same trunk/SiLU, 32D hidden auxiliary loss, same q and Cq skip; no correction field. This is the simplest explanation for any apparent gain over the incumbent. |
| C1: four-step convex correction | Minimal model above; same source pairs, support, hidden-loss coefficient and initialization of all shared tensors. Tests the structured finite map against C0. |
| C2: four-step ordinary recurrent control | Same state width, q access, number of passes and sigmoid calls; update `s <- s-alpha[t]*(mu*(s-c)+R*(sigmoid(U*s+b)-q))`, with independent U:64×D and R:D×64, both norm-bounded by 2. All steps share U,R,b. The gradient model instead requires R=U.T. This tests extra recurrent computation without the energy-gradient constraint. |

C2 has exactly the same dense recurrence FLOPs as C1 and 2,240 additional weights in 3D (about 0.063% of the total model). Trainable counts are C0=3,576,387, C1=3,578,695 and C2=3,580,935; all retain the same 49,216 frozen probe scalars. Publish these differences and a measured equal-time comparison rather than calling them perfectly parameter-matched. The fixed four-step output remains defined even if C2 lacks asymptotic convergence; report its state norms and finite-depth stability independently.

Train all six new fits to **163,840 successful updates**, retaining **81,920** and final checkpoints under the same frozen schedule. Use the same counter-seeded positive-event stream from the qualified graph and a model-independent uniform nonself negative-event stream at the pinned recipe's per-positive rate. This deliberately freezes supervision identities across architectures; any change from the incumbent's adaptive rank-window recipe is disclosed. Generate events reproducibly instead of storing hundreds of millions of pairs. Keep the inherited native3D incumbent in every utility report as contextual evidence, with its different sampler/work/support history named. A gain over a degraded C0 is not an incumbent improvement. At 1,638 positives/update the final horizon is 268,369,920 repeated positive events, not that many unique samples.

Mechanism measurements:

1. Heldout **direct source-pair error** of yK versus C0, with a prospective 10% useful relative reduction. Internal E/residual is reported separately and cannot pass this gate.
2. Frozen-model `t=0,1,2,4` display source error, update alignment with the direct source gradient on calibration pairs, h0/hK source quality and the size/rank of V_y. Intermediate outputs are diagnostics of the K=4-trained model, not separately trained K=1 controls.
3. On calibration only, a 64-step same-energy endpoint separates insufficient iterations from a poor energy. It is not the production map and cannot be used to replace an unfavorable K=4 result. A large residual with helpful extra-step source correction motivates a solver investigation; a small residual with bad source utility motivates a target/representation investigation.

Utility measurements retain **B15/B250/B2000 and 0.01%/0.1%/1% budgets**, complete fractional source/map ties, zero recovery, inverse-budget tails including unreachable targets, source-distance excess, collisions, density/occupancy, registered support/region cohorts and the existing 16,384-point multiscale geometry panel. Primary utility planning margin: **+0.5 pp B15**, with **−0.5 pp harm margins at B250/B2000** and a prospective **10% p95 inverse-budget harm allowance**; freeze the precise unreachable-target convention before scores. These are exploration margins, not an adequacy claim for a universal map. Report the whole profile even when a margin fails.

Use paired family intervals conditional on the fixed fits and reference population. The six fits are not independent support/seed replications. Retain fitted-query/fitted-reference, unseen-query/fitted-reference and unseen-query/unseen-reference scopes separately where existing roles permit them. No hidden claim of encoder/PCA nonexposure is made.

Qualification covers finite outputs, parameter norm/step bounds, derivative checks on tiny training-calibration rows, byte-identical canonical singleton/mixed/reordered/reloaded inference, no stale state and no source-index dependency. The present NumPy sketch does not satisfy those future runtime gates.

### Cost basis and stopping

The existing small full 4M fits cost about 67 minutes for 650,874 updates. Scaling to 163,840 updates and allowing a **forecast** 15% overhead gives about 19.5 minutes/fit. Six fits cost about 1.95 GPU-stage hours. Reserve **0.10 hours** for numerical/throughput qualification and **0.20 hours** for projection and failed-attempt allowance: **2.25 hours total**. This is a forecast; sequential small kernels or spectral normalization may invalidate it. A cost-only pilot must use the full planned stage accounting, not forward FLOPs alone.

Existing exact source truth can be reused only after identity/population/arithmetic binding checks. Forecast up to **12 separately charged CPU-core hours** for scoring and reporting, with measured admission and no new truth rebuild hidden in that number. New artifacts target **0.35 GiB** by retaining final models, selected checkpoints, manifests and compact scores; stream reconstructible coordinate arrays where authorized. Disk floors and active campaign restrictions remain binding.

Stop immediately on validity failures. If either checkpoint has useful motion in a mechanism metric but unresolved source utility, allow one bounded diagnostic within the allocation. A precise failure of the proposed useful mechanism at both checkpoints rejects this four-step recipe at its tested exposure. It does not reject learned optimization, longer useful training, all charts or every conditional energy. If continued learning, inadequate unique exposure or an exceeded cost forecast prevents the discriminating comparison, record inconclusive/resource-limited instead of declaring a negative.

## Conditional deeper card: at most 5.75 further hours

If C1 is competitive with both the direct and recurrent controls, compare it with the **strongest predeclared eligible control** on the existing **4M support**, both spaces, to **650,874 successful updates**, retaining the matched 323,102 prefix. This is four full new fits and a different support-size experiment; it does not treat continued exposure on 1M as 4M supervision. Reuse only the exact qualified 4M graph/roles; inherited graph work and every new stage cost remain visible.

At the same approximately 67-minute basis plus 15% overhead, four fits reserve about **5.16 hours**. The remaining **0.59 hours** covers qualification, projection, failure allowance and a bounded mechanism diagnostic. Total conditional cap: **5.75 GPU-stage hours**, with a separate provisional **24 CPU-core-hour** and **0.6 GiB** envelope subject to measured admission. If the complete pair in both spaces cannot fit, reduce the admitted scientific roster explicitly and preserve the missing cross-space conclusion as unresolved; do not quietly truncate all fits and call them full comparisons.

Evaluate clean1M first, then a clean4M density tier using fixed model coordinates and the original1M-target diagnostic, with direct source truth and identical identities. Higher tiers, including MONET's full clean population, require a fresh union-of-required-rows projection forecast and are not promised inside this card. The two-space full-density claim remains open if that work does not fit. Full-source quality is not replaced by hidden-code retrieval.

For an informative atlas result in the independent initial geometry measurements, the coordinator may instead allocate this same deeper envelope to the **16-chart ambitious variant versus a matched direct-chart baseline**, using a common frozen root/router and all full-source coverage/seam controls. Count root preparation if not already available under identical roles. Initial chart support should cover the complete admitted 1M/4M stream through its actual membership, not a few selected contexts. Preserve root-all, root-filtered, direct-chart and corrected-chart views; chart coordinate quality must be compared at fixed candidate eligibility. Routing C, excluded mass 1−C, within-window missed mass C−R, boundary/interior profiles, fallback rate, payload tails and same-point transition movement are mandatory. A trained overlap penalty must beat a matched no-penalty comparison on both movement and useful source quality before claiming seam repair.

No seed robustness, confirmation, production deployment, arbitrary-window support, unseen-domain universality or full-catalog adequacy follows from this 8-hour exploratory track. A good fitted state with poor unseen geometry remains an unresolved support/generalization problem. A high-dimensional code with poor display remains a failed display outcome. The ambitious version is not automatically selected just because it has more components.

## Strongest adversarial case and the next discriminator

The simplest explanation for any gain is that the final SiLU, direct source-probe skip and auxiliary hidden loss fix a brittle parameterization; recurrence contributes nothing. The next explanation is ordinary additional nonlinear computation. C0 and C2 are essential because the proposed energy can be viewed as a constrained tied neural network. Its optimization interpretation provides diagnostics and bounds, not privileged access to a better layout.

Worse, convexity may enforce exactly the wrong bias. The low-dimensional task may need discontinuous chart choices or several plausible placement basins. The hidden state can satisfy the probe constraints while display geometry stays poor. Solving E more accurately might then amplify a bad compromise. The null-moment and source-star constructions make these objections concrete. There is no theorem here that better internal convergence improves an unseen neighbor score.

The most useful discriminator is therefore **C1 versus C0 and C2 on the same full source-pair target, with h/y diagnostics and actual fixed-step cost**, followed by the calibrated 64-step endpoint only to identify truncation error. If a static decoder matches the useful effect, take the simpler decoder forward. If all variants improve only energy or hidden retrieval, redirect the next allocation toward a compatible output objective or a properly costed named-chart contract. If C1 improves unseen display and preserves broad/tail quality at comparable cost in both spaces, it earns the bounded 4M comparison; it still does not earn a universal-map claim.
