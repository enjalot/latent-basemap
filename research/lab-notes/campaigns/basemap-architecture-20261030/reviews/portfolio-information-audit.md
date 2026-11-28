# Portfolio information and reuse audit

**Independent bounded audit, 2026-10-30.** Scope: the frozen R1/R2 designs and the common [comparison contract](../comparison-contract.md), [implementation map](../implementation-map.md) and [48-hour program](../program-48h.md). This is a compatibility audit, not another architecture ranking or execution authorization. It adds no fit. The accompanying [manifest](portfolio-information-audit-manifest.json) freezes the exact input hashes and version boundary.

**Finding:** there are useful shared producers, but no portfolio-wide interchangeable learned code or training event stream. Share an identified artifact and its declared operation; do not infer compatibility from “A4M,” “32D,” “same graph,” “prototype,” or a common method name. A saved dependency can lower marginal work while retaining all its information exposure and serving state in each consumer.

The inspected scope includes all eight revised R1 and R2 designs, with original proposals retained where a revision is an addendum. M3's exact training recipe and the final P1/M1 revisions were incorporated after their freezes were confirmed. All R3 proposals are outside this audit. Referenced corpus arrays, parent weights, role contents and runtime caches were not opened. “Compatible” below means the design permits reuse **if the actual asset passes its identity checks**; it does not certify an asset exists or has been qualified.

## Producer/consumer map

| Producer or asset | Plausible consumers | What can be reused; limiting condition |
| --- | --- | --- |
| Space-specific canonical source rows and role identities | All tracks in that same space | Read-only rows/IDs and source preprocessing. OpenAlex DenseOn768 and MONET DINO/PCA768 are different sources despite equal width. Preserve each consumer's neural-boundary rounding as an explicit downstream operation. |
| Exact small A4M **2D** neural parent | P1 R1; M2 R1/R2; M4 R1/R2 | Same checkpoint's root forward results on identical rows under identical arithmetic. M2 explicitly binds `A4000000-w1024-d2-s42`, endpoint650874. P1/M4 must resolve to that same artifact before claiming cross-track savings. A shared root does **not** imply a shared tree: M2 reuses saved H0 cuts; M4 R2 builds cuts on its geometry support. |
| Exact small A4M **native3D** neural parent and its specified neck tap | P4 R1/R2 in MONET; P1 R2 in OpenAlex; a separately admitted M2 3D alternative | Within a space, root/neck caches only when checkpoint, tap location, normalization and numerical path match. OpenAlex and MONET cannot share these weights. Native3D is a separately fitted model, not the 2D model with an extra output column. Conditional M2 work is not already funded reuse. |
| Exact A4M **g16** network, plus training-fit standardization | M2 R1/R2 | Strong within-track candidate: same `A4000000-w1024-d16-s42` endpoint650874, canonical rows and feature statistics. This is a separate trained network from f0, not its neck and not a 16-coordinate slice of another code. Root+g16 requires both forward dependencies. |
| Exact R1 **E32-scale** checkpoint including beta and cap convention | M1 R2's three operator arms and common routing | Strong cross-round candidate if that producer is admitted and completed. Root uses `[e,v]`; hidden code is `[e,beta*v]`; R2 applies an additional radial cap. Those are distinct outputs, not aliases. A generic Euclidean32 checkpoint is insufficient. If the R1 producer is absent, R2 must fund it. |
| Newly trained codes, private token banks and fields | Their own matched consumers | P1's ranking-trained32, P2 R1's relation stem32, P2 R2's raw/source and learned token banks, P3's learned states, P4's warm latent32, M1's metric codes, and M4's h32/h64 are **not substitutable producers**. Equal widths do not establish equal information or objectives. See INFO-1/3/5. |
| Existing A1M fuzzy graph | P1/P2/P3/P4/M1/M2/M3 where exact support/source hashes match | Base edge data can be shared read-only. Directed-edge sampling, an undirected i<j table, a Markov normalization, filtered chart edges and adaptive negatives are separate products. M4's G-only262,144 graph needs its own compatible binding; truncating the A1M graph does not recreate a G-neighbor graph. |
| Frozen warm producer or initialized branch state | P4 J/C warmup; M4 R2 I/D mean-loss warmup; designated continuations | Build once and clone as specified. P4 resets optimizer state after its shared warmup; M4 I/D copy full optimizer/scheduler/tape state. Later changing encoder outputs cannot be treated as frozen caches. These are future planned assets, not present savings. |
| Frozen teacher/probe/label products | M3 R1 S/C1 probe preparation; M2 R1 router teachers/student; M4 R2 selectors/W refinement | Reuse only the particular transform, target rows and target semantics. M3's heat bands, M2's transport probabilities and M4's population-and-view-dependent recall labels are different supervision. Source truth for M4 S→R_s can be shared across banks; each bank's utility labels must be computed from its own coordinates. |
| Exact source truth and evaluator inputs | Any consumer with identical query/reference/source/tie contracts | Reuse complete source boundary masses and model-independent source quantities. Map coordinates, map ranks, eligibility, indices, utility labels and confidence procedures remain keyed to their own model/view/population. A density change is a new truth task unless the old target cohort is explicitly the estimand. |

The map identifies candidate savings, not a requirement to run both rounds. The program selects at most one initial card per track. Building an otherwise unselected producer solely to enable another card is a newly priced dependency, not free overlap between hypothetical forecasts.

## Stable findings and minimal repairs

### INFO-1 — High: a producer's output interface is part of its information identity

**Risk.** A common `encode()->h32` adapter would change several scientific interventions. [P2 R2](../tracks/p2-anchor-attention/round2-revised.md) retains raw `T0` and learned `Z`, each16×64, plus p32; its attention and full-value gated chart controls receive that full interface. A p-only cache cannot implement those arms. Its raw-bank access is independent of whether a trained p32 has good empirical geometry. [M3 R2](../tracks/m3-spectral-operator/round2-revised.md) instead produces F32×16, q32 and a raw-input bypass64 from a fresh trunk; its private slots do not implement P2's bank. [P4](../tracks/p4-multiscale-decoder/round1-revised.md) requires the inherited neck H768 **and** canonical x768; supplying only its learned Z32 would weaken R_HX. P3's reuse of the small trunk architecture is fresh initialization, not inheritance of an A4M checkpoint.

The same issue occurs upstream. M2's f0 and g16 are separately fitted networks. P1 R1/M4 retain an A4M2D overview, while P1 R2/P4 retain native3D parents in different spaces. Equal architecture or overlapping support does not make the fitted functions identical. Conversely, using a qualified incumbent overview later with a promising new hidden/local model can be valid, but adds an explicit producer, state, forward work and information dependency; it does not retroactively repair the new model's original root claim.

**Minimal repair.** Give every reusable output an identity `(producer checkpoint, module/tap, transform, shape/layout, numerical path, gradient contract)`. Let the common API return a typed bundle; do not force it through a common dimension. Admit cross-track adapters only after stating what information is discarded or added and preserving the chosen control's access. This is an interface/registration repair, not a request for another fit.

**Status.** The common implementation map already states this principle. Integration must enforce it. No cross-track code substitution is justified by the inspected designs.

### INFO-2 — High: a shared graph does not define a shared objective or event tape

The frozen recipes deliberately differ:

| Design | Material event/objective distinction |
| --- | --- |
| P1 R1 / R2 | R1 code: uniform positive-degree anchors, row-weighted neighbors, sampled ranking loss, excluded self/family/known-neighbor negatives. R2: prefix-conditioned graph objectives and their own within-node negative distribution. Neither is the generic BCE recipe. |
| P2 R1/R2 | Weighted-edge positive sampling with binary targets, uniform ordered nonself negatives, ordinary batch-mean clamped `1/(1+s)` BCE and .25 latent term. Chart eligibility and induced chart mass add their own event identity. |
| P3 R1/R2 | Uniform directed-edge rows with **fuzzy weights as targets**, smooth `Q=(1-epsilon)/(1+s)`, separate positive/negative means, .1 hidden objective and a registered hidden-distance scale. No adaptive rank negatives. |
| P4 R1 / R2 | R1 uniform-anchor/neighbor binary events, plain clamped UMAP-kernel BCE and .1 latent term; R2 removes that auxiliary term and warmup and uses a different event namespace/horizon. Both differ from their inherited parent's capped, weighted rank-negative recipe. |
| M1 R1/R2 | Weighted positive sampling/binary labels, signed-softplus UMAP-shaped loss in FP64, different latent/root/operator terms and frozen code transforms. Local negatives use population-pair chart mass; this is not P2's positive-induced chart mass. |
| M2 R1/R2 | Undirected weighted edges, random orientation, nine within-window negatives per positive, gamma-weighted BCE normalization and movement penalty. R2 also cycles prefix levels. |
| M3 R1 / R2 | R1 adds a specified field-label objective to its bound source-map recipe. R2's newly explicit recipe uses uniform directed-edge permutations/binary labels, output-dependent rank negatives, capped negative BCE and output-dependent fog weighting. Its adaptive realized events need not match between arms. |
| M4 R1 / R2 | Fuzzy values are targets; excluded-family/neighbor negatives. R1 averages original events across chart incidences; R2 uses complete eligible anchor bundles, then a diversification objective. Selector/refinement supervision is a separate phase. |

**Concrete witness.** For probability logit a, `d BCE(sigmoid(a),p)/da=q-p`. At q=.5 and fuzzy weight p=.2, a soft-target positive has derivative +.3, while a weight-.2 binary positive has derivative `.2*(q-1)=-.1`. They push in opposite directions. Positive rescaling or common batch size cannot make these objectives the same. Likewise, `kNN_G(i)` generally differs from `kNN_A1M(i) intersect G`: if all A1M nearest neighbors lie outside G, the latter can be empty while the former is nonempty.

**Minimal repair.** Share base adjacency only after row/source/edge hashes agree. Separately hash each graph transformation and event law: orientation, target versus sampling weight, exclusions, chart/level selection, original-event versus incidence normalization, kernel/clamp, auxiliary terms, successful-update namespace and adaptive state. Event digests must include requested chart/level and effective weights. A reusable event generator needs a parameterized scientific recipe, not a global default. Across these different recipes, use descriptive utility comparisons; within each registered contrast retain its own matching law. No harmonizing fit is mandatory.

**Status.** Conditional graph reuse is defensible. A portfolio-wide common event tape or equal-objective continuation is not. M3 R2's adaptive ranks in particular cannot be replaced by another arm's rank state merely to advertise event equality.

### INFO-3 — High: freezing, detachment, cloning and continuation are different reuse operations

**Risk.** [P4 R1 C](../tracks/p4-multiscale-decoder/round1-revised.md) stops display gradients at the code boundary but continues latent training. Reusing one fixed Z cache would implement a different control. P1's optional jointly trained geometry encoder likewise cannot alias its frozen routing copy after updates. P2 A/G and M3 O6/A2/M256 start with matched common tensors but train separate producers; they cannot share post-update features merely because their initial weights matched.

There is legitimate reuse inside a forward/update: evaluate each unique endpoint once, then gather back **all** repeated loss incidences. This preserves the objective when the pointwise function has no cross-record normalization or dropout. Dropping repeated events after deduplication does not preserve it. P3's final ordinary, clamped-hidden and64-step diagnostics can share frozen c/source features, but require their own evolving states and both transformed queries and references.

Warm starts also have different semantics. P4 J/C share their1,024-update latent producer and then reset Adam/scheduler as specified; R_HX has a separately charged producer. [M4 R2](../tracks/m4-covering-atlas/round2-revised.md) shares8,192 mean-loss bank updates and clones complete optimizer/scheduler/tape state into I/D. M3's O6 continuation requires scaler, current rank arrays, loader cursor and its unchanged650,874-update clock. An inference export cannot substitute for these resumable checkpoints.

**Minimal repair.** Every reuse edge declares one operation: immutable read, within-update common computation, weight clone with reset, complete-state branch, or exact continuation. Bind the step and state hash at the edge, and name which parameters keep updating and which gradients cross it. Cache keys include producer step and arithmetic identity. Preserve event multiplicity after gathers. Qualify the specified operation with ordinary parity fixtures in the already required implementation work; do not add a scientific arm.

**Status.** Planned shared warm producers and exact M1 E32-scale inheritance are valid design opportunities. They are not implemented savings yet. Dynamic training caches and weights-only “continuations” are invalid substitutions.

### INFO-4 — High: inherited rows, derived labels and evaluation reuse need separate ledgers

For known row/family identities, total exposure is a **set union** over parents, graph endpoints, fit/PCA/router panels, teacher inputs/recipients and new fit rows. It is not the sum of nominal sizes. Two A4M parents may share every training row while supplying different learned information and costing two forwards. A new A1M support may lie inside A4M; neither containment nor disjointness is certified here. Unknown encoder overlap remains unknown. A deterministic teacher derived from already exposed rows adds a supervision product and construction work, not another million distinct people/records.

[M4 R2](../tracks/m4-covering-atlas/round2-revised.md) makes the distinction concrete: G262,144, S16,384 and R_s65,536 yield344,064 distinct **new-role** rows only after the stated disjointness checks. Parent exposure remains inherited. S→R_s exact truth is training supervision, not a free reuse of clean evaluation labels. W refinement receives that information as a stronger control; D versus W is consequently a package comparison with unequal extra optimization. D versus I is the matched diversification contrast. Utility labels also depend on each frozen bank, owner, reference population and tie contract; changing any of these requires new utility labels even when source truth remains reusable.

M2's saved H0 tree has alignment-fit exposure separate from its f0/g16 fitting. M3 R1's graph fields use the training graph and probes; its outgoing query attachment is a diagnostic with different dependencies, not an identical unseen spectral target or a serving asset. P3's source-distance diagnostics must use the bound metric and complete boundary ties. An arbitrary list of fifteen tied IDs is not the complete source mass table required by the common scores or M4's labels.

**Minimal repair.** Keep (a) exact known row/family union, (b) derived target/graph products and their consumers, (c) fitting/calibration/evaluation decisions, and (d) unknown upstream overlap separate. Reuse source truth only with identity-matched query/reference IDs, source pipeline/metric/arithmetic, eligibility/self/family rules and complete boundary-tie law. Selecting exact query rows from a larger compatible truth cache is valid when the reference population stays identical; record that selection and order. A changed reference panel generally cannot reuse the old top15 list by simply filtering IDs. Growing references needs current truth plus an explicitly named fixed-original target view where required. Keep source truth, model coordinates, membership, map ranks and utility labels as separately keyed objects.

**Status.** No new corpus inspection is needed for this research audit. Future admission must resolve the already requested role/asset manifests. Until then, exact lifetime union counts and availability of compatible truth are conditional; existing count labels alone cannot close them.

### INFO-5 — Medium: prototypes and numerical paths are typed assets, not generic banks

Several superficially similar objects have incompatible meanings:

- P2 R1's learned anchors act in its learned32D stem; P2 R2's raw16×64 view bank is a deterministic per-input expansion followed by frozen mixing plus arm-learned parameters. Neither is a source-neighbor lookup table.
- P3 R2 retains128 actual canonical768D source prototypes selected from a training panel, then separately learns35D field locations. Those locations need not equal the model's outputs on the prototypes. Raw source prototypes and learned field locations require separate hashes.
- M1 selects16 source IDs but encodes their e/v separately per fitted producer; v is stored in FP64 tangent coordinates. M1 R2 additionally caps u; its revised U-native baseline deliberately retains the original metric before that new cap, using FP64 u prototypes. Rounded Lorentz coordinates, the producer's tangent code and the newly capped Euclidean features are not interchangeable.
- M2's standardized g16 codebooks, transport prototypes/duals and chart-context embeddings have different functions. Reusing codebook centers as context embeddings would be a changed model.
- M3 R1's fixed QR probes and graph bands are external preparation products. M3 R2's32 private slots are learned parameter-indexed features, with no extra source-example memory. Its stated numerical boundary includes a deterministic FP16 roundtrip; P2's FP32 canonical path does not.

**Minimal repair.** Record raw source identities where present; selection/calibration roles; transforms; shapes, ordering and units; stored versus computation dtype; reduction/rounding rules; and whether the object is learned, frozen-derived, a per-input activation or a stored example. Save generated QR/mixing/prototype bytes: the same seed across libraries is insufficient. Treat folding, quantization and alternate reductions as new numerical exports with their own qualification, even when real-arithmetic equations agree. P1's revised compiled `C=BU` outputs illustrate this: export work may shrink serving state, but primary coordinates and cost must come from that same qualified export. M1's revised post-frame FP32 collision witness similarly prevents borrowing pre-frame ranks on the strength of mathematical similarity invariance.

**Status.** These are viable distinct mechanisms. No cross-track prototype/bank reuse is established. Reusing the same source IDs can save selection work while still requiring each producer's feature evaluation and its own stored representation.

### INFO-6 — Medium: producer savings do not erase serving state, payload or branch-specific work

The work ledger should charge an actually executed producer once and attribute that dependency to every consumer. Historical parent work is inherited attributed cost, not a newly executed48-hour charge. A newly required producer belongs to one selected bucket; absent execution/compatibility evidence, two forecasts cannot both subtract it. Loading, cache conversion, missing-row projection, dispatch, gradients, teacher generation, scoring, failed pilots and validation remain marginal work.

Concrete limits matter. M2's frozen root2+g16 cache is72MB per1M rows before IDs; it represents two learned models. P4's optional H768 cache is3.072GB per1M before IDs, and its R_HX path still needs x. P2 R2's raw+learned2048 FP32 token values would be8.192GB per1M before p/IDs and are explicitly recomputed in its design. M4's three-view references have three coordinate sets even though a query selects one; an equal-B candidate union still loads/scans all three. P3's diagnostic branches and P4's distinct scale states do not inherit the endpoint's coordinate index for free.

The same root coordinates also do not buy the same eligible set. A saved H0 tree, newly fitted IQR tree, source-centroid router and learned-prefix router can all have K=16 and different C/loading. A richer hidden state or smaller loaded set cannot be credited as a displayed-coordinate gain without the prescribed restricted-root and matched-membership controls. Native65K-support anchor-insertion costs and coverage cannot be assigned to the A4M neural parent.

**Minimal repair.** Before deducting savings, assign an immutable producer/task ID, consumer list, exact operation, owner bucket, paid historical/new work, available qualified asset and residual consumer costs. Report resident state, active computation, reference materialization and one-view loading separately. Store a cache/index identity per output/frame/population. Keep incompatible controls descriptive rather than creating extra mandatory fits to force a portfolio leaderboard.

**Status.** The program already requires this accounting. No net hour saving is certified by this audit. The smallest useful follow-up is a metadata compatibility join at roster freeze, followed by the selected cards' existing numerical/cost qualification.

## Minimum reuse record

Each proposed producer→consumer edge needs the following exact metadata before it can justify a saved task or an equal-information claim. Unknown values are explicit and prevent only the corresponding claim.

| Field group | Minimum contents |
| --- | --- |
| Producer | Asset/checkpoint bytes hash; source/build/library identity; architecture/constructor; stage and committed step; output module/tap and transform; existing versus future producer; owning ledger task. |
| Information | Space/encoder/PCA/canonical-normalization IDs; ordered row and family-role hashes; graph/teacher/calibration ancestry; exact known union or verified subset relations; upstream unknown-overlap flag. |
| Output type | Shape/layout, semantic role, metric/units, normalization/cap, stored/computation dtype, rounding/reduction/batch policy; whether raw source access or earlier activations remain required. |
| Training operation | Frozen/trainable modules and gradient paths; immutable-read/clone/reset/resume operation; objective/sampler/target/weight/reduction hashes; RNG/event namespace and adaptive state; optimizer/scaler/scheduler/loader continuation state where needed. |
| Cache/evaluation | Row order and IDs, producer step/path hash, selected transform/chart/frame, query/reference/truth/tie/eligibility identities, population revision; whether cached data serve fitting, diagnostics or production. |
| Service | F/A contract, complete input dependencies, root/owner/default-view/extra-membership rules, release/frame IDs, reference materialization and index dependencies. |
| Cost | Actual or forecast distinction; original attributed cost and incremental charge; CPU/GPU-stage/I/O/bytes; producer/consumer ownership; pilot/failure charges; measured availability/qualification status. |

A valid record permits reuse of the specific artifact or task. It does not by itself establish an architecture effect, source fidelity, a useful latent dimension, numerical parity, or a feasible serving workload. Those remain the already declared future implementation and empirical qualifications.

**Disposition:** retain the common contracts; use this map to admit only exact, paid-for reuse edges. Preserve every track's strongest matched control and label the remaining cross-track comparisons as descriptive. No additional fit, source graph or protected-data access is requested.
