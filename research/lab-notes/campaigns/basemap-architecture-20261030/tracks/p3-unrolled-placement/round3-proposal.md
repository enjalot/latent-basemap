# P3 round three: keep the learned features, replace the six-step placement head

**Research proposal, 2026-10-30. Conditional, not admitted.** A useful finite landmark field may be valuable as a way to learn a function even when its six iterations are unnecessary at deployment. Test that possibility by freezing a successful R2 teacher's entire feature function and training a static head on exactly those features. Compare two identical heads: one trained on source pairs, the other on the same pairs plus the teacher's 35D outputs. Teacher production, feature/output caching, both consumers and all evaluation are charged.

This is **not a new breadth card**. It can replace R2's fine-only conditional follow-up after a useful, qualified R2 field exists and a cost-only check makes a material whole-projector saving plausible. The maximum incremental request is **1.25 GPU-stage hours for four consumer fits across two qualifying spaces**, inside P3's existing conditional envelope and the 48-hour portfolio. With the complete R2 producer screen included, the standalone request is 3.50 hours and eight fits. No teacher is currently trained by this research session, and no empirical compression claim is made.

[Derivations and failures](round3-math.md), [primary reading record](round3-sources.md), [tiny synthetic checks](round3-check.py), [receipt](round3-check-results.json). Prior rounds and their reviews remain frozen.

## The main question and why this is a different stage

Can a static replacement retain a qualified teacher's displayed source-neighbor utility while reducing **whole-projector** serving latency? The D-versus-P contrast asks whether teacher-output supervision helps that replacement beyond the teacher's already learned features and another matched source-pair training stage. Success would demonstrate that the registered retrieval behavior can be served without this teacher's six-step head. It would not show that an equally good model could have been learned from scratch without the field, or that iteration is unnecessary for every placement problem.

The inspected literature supports taking both outcomes seriously. [Ba and Caruana 2014](https://papers.nips.cc/paper/5484-do-deep-nets-really-need-to-be-deep.pdf) trained shallow students on teacher logits, distinguishing the architecture useful for learning from the function eventually represented. [Urban et al.2017](https://arxiv.org/pdf/1603.05691) found substantial architecture-dependent compression gaps despite distillation and extensive tuning. Neither supplies a width 64 or basemap theorem. [Relational KD](https://arxiv.org/pdf/1904.05068) and [Sobolev Training](https://proceedings.neurips.cc/paper_files/paper/2017/file/758a06618c69880a6cee5314ee42d52f-Paper.pdf) show other teacher targets, but their extra relations/derivatives are extra supervision and producer work. They are deliberately not added to this first comparison.

Existing local counterevidence matters. The [corrected DINO pilot](../../../../markdowns/0233-auxiliary-coordinates-parametric-embedding.md) recorded B2000 .5825 for its fixed-teacher regression recipe versus .8596 for direct training; other recorded regression fits also failed. Those settings do not establish a general capacity ceiling. They do rule out treating decreasing coordinate MSE as sufficient justification to spend more. This proposal first requires an independently scored useful pointwise teacher, keeps its complete input features, avoids mixing multiple coordinate frames, and scores the compiled maps directly.

I also read M3's frozen [finite memory-operator proposal](../m3-spectral-operator/round2-proposal.md) and [review](../../reviews/m3-spectral-operator/round2-review.md). It reinforces the distinction between fixed affine mixing that folds and nonlinear mixing that merely might admit a cheap approximation. M3 is not silently another teacher in this card: its 512D field,1,008-value operator input, target memory and producer controls require a separately costed adaptation.

## Producer contract and admission prerequisites

T must be the **final 163,840-update six-step L release** from the fully qualified [R2 screen and revision](round2-revised.md), in the same source space. Do not choose a64-step continuation, a favorable intermediate state, another seed, a locally optimized layout or a best checkpoint after inspecting compiler results. The teacher's source roles, canonical preprocessing, graph/sampler/loss, prototype identities, temperatures, β, trunk, locations, steps, numerical implementation, output frame and checkpoint hash are frozen. Upstream encoder/PCA exposure remains inherited and may exceed the basemap support; unknown upstream exposure stays unknown.

Reuse is allowed only when the producer was actually admitted and charged, passed its required input/numerical/exposure checks, and has the exact compatible role/truth/query/scorer identities. Existing A4M native 3D heads or free-coordinate layouts are not substitute producers. The original R2 static S0 remains a historical matched producer-stage comparator; it is not a matched consumer control because it lacks the copied T feature weights and extra training stage.

For a space to enter this card, T must meet R2's prospective useful-display rule against S0: adjusted B15 lower bound above+.005 and no registered harm flag. A useful hidden result without displayed utility is preserved for a different readout/window experiment; it is not rejected as a representation failure. But compiling that teacher's poor displayed endpoint is not the question of this card.

The second prerequisite is economic. Profile the **qualified fused/tiled T implementation**, not avoidable Python-loop overhead, against the identical frozen feature function plus a dense static 64 head. The static cost pilot uses a nonzero, fixed head so zero initialization cannot cause constant-folding savings that disappear after fitting. It examines only training/calibration inputs and timing/identity, not quality. No consumer is fit unless the measured forecast makes the registered 20% warm singleton p95 reduction plausible while fitting the complete experiment. If common work alone already exceeds 80% of T's cost, removing the field cannot reach that reduction. Report the cost-limited result and retain the R2 model; do not widen the student or add a cheaper backbone after seeing the outcome.

Prerequisites can hold in one space only. Then fit exactly the two consumers there, with an incremental ceiling of.75h; do not fill the unused allocation with a nonqualifying-space teacher or new architecture. If neither space qualifies, R3 remains a deferred card. The maximum two-space 1.25h card substitutes for, rather than accompanies, the R2 fine-only follow-up.

## Exact student model and information control

For any canonical x∈R^768, the frozen T feature function returns

`z_T(x)=[c35;δ128;ω16;ω64;ω128] ∈ R^371`.

These are exactly the warm state, smoothed source ranges and three affinity vectors consumed by the teacher's six-step field; the full feature and target equations appear in [round3-math.md](round3-math.md). Both students copy **the same complete T trunk, β, source prototypes and temperatures**. They do not use the independently trained S0 backbone. All those values are frozen throughout consumer training.

For P and D, use

`s_θ(x)=Π_ball8[c+B2 SiLU(B1 z_T(x)+b1)+b2]`,

with B1:64×371, B2:35×64 and output `[ζ32;y3]`. Train only B1,b1,B2,b2:26,083 parameters. Common initial B1 is Xavier uniform with gain 1, B2 is Xavier uniform with gain .1, and biases are 0. Initialization uses NumPy PCG64 seeded with 43: draw B1 then B2 in row-major order from `uniform(-gain*sqrt(6/(fan_in+fan_out)), +gain*sqrt(6/(fan_in+fan_out)))` as FP64 and cast once to FP32; save the resulting tensors and hashes before training. Copy those tensors to both consumers in each space. The nonzero residual gives the pair-only head access to varying source features immediately: a zero residual over a constant c would create an avoidable zero-distance pair-gradient trap. This is a declared consumer initialization, not reuse of S0's weights or an initial teacher-output fit. The teacher's c is the identical residual path in both. Every input available to the teacher field is available to the student; locations/steps are fixed teacher-function parameters, not unobserved per-query input. A c-only head would be a weaker information control and is not used.

P is the **pair-only replacement**: it learns the static head from the registered source-pair objective after inheriting T's features. D is the **distilled replacement**: it adds the declared teacher-output target. P therefore controls feature inheritance, initialization, extra source exposure, frozen-backbone optimization and inference architecture. D has additional output supervision, explicitly the experimental treatment. A D gain is not attributed to a better inference architecture; P and D have the same one. Neither consumer is teacher-free.

The student's ζ and y outputs share a 64-unit hidden layer; ζ is an auxiliary coordinate output, not a state that subsequently drives y. The compiler removes the teacher's iterative hidden-state interaction at inference. Its possible benefit during teacher feature learning remains in both consumers.

The model remains global F:

`project(canonical_embedding_768, student_release) -> coordinate_3`.

The release stores the inherited feature function, student head, preprocessing/arithmetic/frame identity and provenance. It needs no teacher field locations, six-step state, source corpus, teacher-label cache or arrival-batch statistics at inference. It still scans 128 frozen source prototypes and runs the complete learned trunk. Eligible view is only `global`; region-to-detail selection remains unsupported. No internal feature group is a named window.

A student has a new release identity. Approximate teacher coordinates are not byte-identical old coordinates; a deployment replacing T must regenerate placed coordinates and indexes rather than mixing T references with student queries. This card prices clean 1M evaluation, not a free 100M migration. Point-selected charts, spatial zoom and cross-chart transitions remain outside scope. In a future chart study, retaining a frozen router could preserve eligibility, but this global-head experiment establishes no such capability.

## Target generation, exact losses and consumer clock

Use the same `train_A_1000000` rows and existing directed fuzzy graph as the bound R2 teacher; [round1-bindings.json](round1-bindings.json) identifies the underlying exposed metadata. On those 1M rows only, generate canonical FP32 z_T and final 35D s_T once with T. Write an ID-ordered, hashed cache and record producer time. No development, calibration or clean-reference teacher output enters consumer training. No fresh source graph, contextual layout, Jacobian target, pseudo-label mining, augmentation or new source embedding is introduced.

The cache is one 371D feature vector plus one 35D target per training row: **1,624,000,000 FP32 bytes per space**, before IDs/metadata. It is temporary scratch. P reads feature columns only; D also uses target columns. The producer may compute both in one forward, but their costs remain explicit. Validate a fixed first 128 training-row cache sample against direct canonical recomputation before fitting. All retained target/cache hashes and source ID order are immutable.

Both consumers use R2's exact native loss. At squared distance r²,

`ell(p,r²)=log1p(r²)-p log(1-1e-6)-(1-p)log(r²+1e-6)`.

Each successful update has 1,638 directed graph rows sampled uniformly with replacement, with saved fuzzy weights as soft targets, and 14,746 nonself uniform negatives attached to sampled positive endpoints. Negative event k takes positive event `k mod 1638`, chooses either endpoint with a fair bit, and draws a uniform support-row partner excluding only that anchor. Graph-neighbor negatives are not rejected. There is no second fuzzy-weight multiplier or inherited rank-window factor. The coordinate objective is `L_z=mean_pos ell+.5^.75 mean_neg ell`, and `L_native=L_y+.1L_ζ`; ζ is already normalized, so its radius is `||ζ_i-ζ_j||²`.

For D only, with M=16,384 pair events and target t_i=s_T(x_i), add coefficient 1 times

`L_dist=(1/(2M)) Σ_e[d(s_(i_e),t_(i_e))+d(s_(j_e),t_(j_e))]`,

`d(s,t)=||y-y_T||²/3+.1||ζ-ζ_T||²/32`.

All repeated events retain their full endpoint multiplicity. Forward each unique endpoint once and gather; never replace this mean by a mean over unique rows. Log display/hidden native positive/negative components and both teacher-error components separately. There is no per-batch target whitening, per-query alignment, output temperature or teacher-energy loss. P sets the teacher coefficient to 0 and does not receive gradient from teacher outputs. D's targets and the inherited feature function have stop-gradient semantics because they are frozen.

Use Philox4x32-10 with the same dataset key `(271030,0/1)`, counter `(successful_update,event_index,stream,rejection_index)` and streams 0/1/2 as R2. Accept a bounded word iff `word < 2^32-(2^32 mod n)`; reject equality and larger words. The existing scalar fixture and event-hash identity are normative. The new consumer update clock starts at 0; it replays the same event prefixes for both consumers. Inherited teacher exposure is additional prior work, not counted as new independent observations.

AdamW lr.001, betas(.9,.999), eps 1e−8, decay.01; fixed cosine horizon 650,874, multiplier `.5*(1+cos(pi*u/650874))`. Both consumers stop at 163,840 successful updates and retain 81,920 as a descriptive trajectory checkpoint. Fresh optimizer moments; no teacher optimizer continuation. Head training and pair/teacher losses are FP32 with TF32 disabled. No AMP skip is expected in this small frozen-feature stage; any attempted failure is logged and does not advance the successful clock. A future implementation adding AMP requires prior requalification, not a silent recipe change.

Each consumer receives 268,369,920 positive and 2,415,984,640 negative repeated pair events. Four consumers therefore add 10,737,418,240 repeated pair events after the producer's own exposure. Count unique graph rows/weight mass/endpoints/families/cohorts and teacher-target endpoint visits separately. Counter artifacts can be reused only if actual ordered event hashes agree; mathematical intent to replay is insufficient. Producer source-role union remains 1M per space, while visits, label production, inherited weights and supervised stages multiply. No uniqueness claim follows from the billions of repeats.

## Outcomes: source utility, teacher agreement and cost are separate

All maps are scored against their **own transformed references**. The exact source truth, complete-family exclusions, fractional source/map ties, fixed reference population and scalar definitions are the frozen R2 contract. Use 4,096 dev queries and clean 1M references. For every endpoint report B15/B250/B2000 and 0.01%/0.1%/1% budgets, inverse 10/25/50/75/90% mass, zero fractions, source-distance excess, collisions and frozen regional/density/support-distance/language cohorts. Global C=1; no source reranking or hidden retrieval replaces a displayed score. Retain the fixed near/far pair diagnostic with its different labels and actual native radius scales.

The final endpoint has six registered B15 contrasts across two spaces: D−T, P−T and D−P. Report paired complete-family 95% descriptive intervals and 99.1667% Bonferroni marginal intervals for this six-contrast interpretation, using 10,000 bootstrap resamples, seed 271033. Resample whole families and recompute query means; do not average family means or pool spaces. Early 81,920 contrasts are descriptive only. For one qualifying space, retain the same conservative 99.1667% level rather than relaxing it after teacher selection. These intervals condition on selected fits/teacher and reused exposed dev queries; they are not an independent confirmation or seed/support-draw interval.

**Useful replacement:** the final adjusted lower bound of student−T B15 exceeds−.002, no registered harm flag is present versus T, and the whole-projector cost rule below passes. The harm thresholds remain >.005 broader-budget loss, >.01 zero-B15 or unreachable 90%-mass increase, and >10% p95 severity or reachable inverse 90% increase, with the [fractional-tie/zero-control convention](round1-registration-clarification.md). Evaluate flags on point estimates and report their intervals; absence of a flag is not proof of no harm. Native coordinate errors are reported independently.

**Output-supervision effect:** D−P's adjusted lower bound above+.002 B15 supports a useful benefit of these extra teacher labels at this exposure. An adjusted upper bound below+.002 is a scoped negative for that useful margin; an interval crossing it is inconclusive. This is a target/training-stage finding, not an inference-architecture result. Smaller teacher MSE without displayed retrieval preservation is approximation progress or surrogate mismatch, not successful compilation.

For retention, a student−T adjusted upper bound below −.002 is a resolved failure of the allowed-loss margin; an interval reaching across −.002 is inconclusive, even if the recipe stops. For D−P, an interval wholly inside [−.002,+.002] supports practical equivalence at that tolerance; failing to resolve a positive gain alone does not establish equivalence. Exact threshold equality remains inconclusive under the strict advancement inequalities. The same distinction applies to the .80 cost ratio: a wide interval is unresolved cost qualification, not evidence of an intrinsic speed ceiling.

If P already meets the replacement rule and D provides no resolved useful gain, prefer P: it shows that the inherited features plus another static source-pair stage suffice, without requiring output labels in that production training recipe. If only D meets the rule, the label-assisted replacement is supported. If neither meets it, stop this fixed 64-unit/frozen-feature recipe; failure does not prove that inference iteration is inherently necessary. A sharp negative at this horizon is still scoped, and incomplete exposure/qualification or wide intervals remain distinct limits. No automatic wider head, teacher selection, Sobolev objective or another seed follows.

### Diagnostic roster and the rank-gap bridge

| Quantity, per qualifying space | Query/point role | Reference/map pairing | Extra work treatment |
|---|---|---|---|
| P,D displayed source profiles at both checkpoints |4,096 dev|same endpoint P or D on all clean 1M R|4 full primary profiles|
| T final displayed profile |4,096 dev|T on all clean 1M R|1 full profile; reuse only by exact release/coordinate/scorer/query/truth hash, otherwise recompute|
| Final hidden ζ source profiles for T,P,D |first 128 calibration queries|matching final ζ map on all clean 1M R|3 exact 32D profiles; no display-score substitution|
| Native y/ζ teacher errors for final P,D |all 1M training rows, all 1M clean references,4,096 dev,128 calibration, reported separately|same-record canonical T/P/D|cached training targets and scored reference outputs; separate fitting/unseen errors|
| Teacher B15 margin and finite-panel sufficient condition |4,096 dev|T's B15/B16 distances; each student's error on q and **all**R|exact map boundary queries plus O(R) max-error scan, not source search|
| Fixed near/far pair diagnostic |same dev/calibration queries as scored profiles|same map on both endpoints|reuse bound IDs/weights and computed coordinates|

The two-space forecast therefore includes **ten primary profiles and six hidden profiles** before possible validated teacher-score reuse. Each hidden profile uses 128×1M reference distance opportunities; all six total 768 million 32D opportunities. Those exact passes, family intervals, source-severity gathers and rank-gap arithmetic belong in the 12-core-hour incremental forecast.

The derived sufficient condition is `teacher_gap_B > 2(error_query+max_reference_error)`, or `>4ε` for a uniform endpoint error ε. It preserves the teacher's top-B set, not correctness of that set. Report the fraction of dev queries satisfying it at B15, by frozen cohort, using the conservative arithmetic qualification in [round3-math.md](round3-math.md). A vacuous max-error bound is an informative diagnostic, not a veto; actual ranks still determine utility. No quantile-error substitution or exclusion of a troublesome reference is allowed. The certificate covers this finite query/reference panel only, not future arbitrary inputs or denser populations.

Record p50/p95/p99/max native-frame errors and the teacher gap distribution; do not reduce the finding to global MSE. An orthogonal frame change can preserve ranks with large MSE, whereas the synthetic source-valid construction replaces all 15 neighbors while MSE tends to zero. Coordinate/derivative agreement on fitted rows also supplies no unseen guarantee. No similarity alignment is fitted or applied in this first card, so P's possible frame difference remains visible.

## Serving cost, accounting and implementation qualification

Use a pinned machine/software path and model-resident, warmed execution. The primary latency endpoint is **host canonical FP32 input to host 3D output for singleton requests**, including transfers, field/static head and allocations, excluding the already upstream encoder/PCA because the API accepts canonical input. Disable result caching. After 200 untimed warmup requests per model/space, run ten predetermined permutations of the 128 calibration inputs, rotating T/P/D request order by cycle, for 1,280 timed requests per model/space. Generate the input permutations with PCG64 seed 271035 and retain their IDs. Log raw synchronized timings and process conditions. Estimate each p95 by the left empirical quantile; use 10,000 paired whole-cycle bootstrap resamples, PCG64 seed 271034. Require the 95% upper bound on the student's p95/T p95 ratio to be below .80. Ten cycles supply limited precision; timing resamples describe that machine/run, not general deployment uncertainty.

Also measure warmed batch throughput at B=4,096 using the fixed 1,024 calibration IDs repeated four times, with no result memoization. Use the same row list/order for all models and count duplicates honestly. After 20 warmup batches per model, record 100 timed batches per model, rotating T/P/D order each cycle. Require no more than 5% regression in the point estimate of mean amortized per-row time; report paired cycle-bootstrap 95% intervals using 10,000 resamples and PCG64 seed 271036. Do not select whichever cost endpoint happens to favor a model. The qualified static and teacher arithmetic must be the actual deployable implementations. Kernel fusion of T is a baseline optimization, not evidence for learned replacement.

| Item | Teacher T | Either student |
|---|---:|---:|
| Resident neural scalars |3,583,658|3,605,255|
| Newly trainable in consumer stage |0|26,083|
| Common frozen source/temperature FP32 values |98,307|98,307|
| FP32 neural/source bytes |14,727,860|14,814,248|
| Shared dense trunk/source-dot work |7,346,176|7,346,176|
| Extra counted head work |101,504 scalar-vector operations +416 square roots/divisions|51,968 dense FLOPs +64 SiLUs/projection|
| Sequential field updates at serving |6|0|

The leading arithmetic falls only about.665%; the student is not a smaller resident model. Latency may still improve if the sequential field dominates actual time, but this is unmeasured. Report C_shared/C_field/C_static consistently with the full timing path and the Amdahl bound. Quantify workload-specific break-even placements from the **mean** amortized saving, with both standalone producer-plus-consumer and genuinely incremental reuse costs. Do not use p95 differences as additive throughput savings. Count any deployment population reprojection/index rebuild separately.

The producer feature cache is generated once per training row; each consumer trains from immutable cached features without re-running T per repeated pair event. At the maximum 18,022 unique endpoints/update, reading 371 FP32 features represents about 26.7 MB/update before target/gather/activation overhead—terabytes of logical repeated feature traffic over a full fit. Charge actual memory movement and endpoint gathering; frozen-backbone training is not free because only 26K parameters receive gradients.

After both consumers are fit, compute their final training errors from the cache, then release that **owned temporary cache** before reference scoring. For each reference/query row, one frozen-feature/T pass can feed all four student head checkpoints. The reference cache can retain T's35D final state, P/D's35D final states and the two early 3D states: **444,000,000 bytes per space**. Process one space at a time. Source features for references are tile-local, not another 1M×371 permanent cache. Outputs are scratch; retain hashes, compact per-query results and declared error summaries.

| Incremental two-space stage | GPU-stage planning allowance |
|---|---:|
| Cost-only and cached/direct/forward-backward/export qualification |.15h|
| Training feature/teacher-target production and transfer |.15h|
| Four 163,840-update consumer fits with 81,920 exports |.60h forecast|
| Canonical reference/query projection and scoring handoff |.20h forecast|
| Bounded teacher-error/rank-gap/precision diagnostics |.05h|
| Failure reserve |.10h|
| **Incremental ceiling** |**1.25h**|

Independent incremental requests:12 CPU-core hours,≤4 GiB new host working memory with inherited resident input memory separately counted,≤8 GiB GPU peak,2 GiB scratch and.35 GiB retained. Eight self-contained student exports are about 118.5 MB; compact metrics/error receipts fit only subject to a measured storage forecast. Teacher checkpoints/counters already retained by R2 are counted once in physical storage and remain part of the scientific dependency. Temporary training caches are not promised retained artifacts; regenerating them later is new charged producer work. No inherited artifact is deleted to make the card fit.

Admission requires the **whole roster** with 1.25× measured steady-state paths plus observed fixed costs, all ten primary/six hidden profiles, timing and target-production work. Teacher inference on training 1M and clean 1M is two separate population passes per space; dev/calibration and final training-head error passes are extra and counted. Canonical cache generation/replay must match T's release bytes. Unique-endpoint gathers must preserve native and teacher event multiplicity; scalar/JVP checks must cover the static head, projection endpoints and loss weights. No gradients may update frozen feature tensors. Exported students must pass singleton/mixed/reordered/repeated/reloaded byte tests. The inherited T qualification does not automatically qualify a copied student implementation.

If all future measured costs cannot fit, stop or prospectively revise the card before consumer outcomes; do not omit P, shorten just D or describe missing scoring as a successful compiler. The new primary contrast is a selected conditional study, not a relabeled diagnostic extension. Its.05h diagnostic reserve and any later continuation remain subject to the common cumulative 15% rule; diagnostic money never expands 1.25h or the 48-hour portfolio. Failed R2/R3 work stays on the cumulative ledger before any fallback.

## Recommendation across the three rounds

An ambitious alternative would replace the common feature function as well: a canonical-input `768→512→256→35` SiLU MLP with the same final ball projection, 534,051 parameters and 1,066,496 leading dense FLOPs. That could reduce the dominant trunk cost, but would also remove inherited learned features and change the experiment into representation compression. Its strongest control is the identical randomly initialized MLP with native source pairs only, alongside a teacher-labeled consumer; both require fresh full training and teacher production. Neither is an initial or automatic follow-up fit here. No defensible runtime forecast for that complete comparison exists yet. It must replace a separately selected card within the remaining 48-hour ledger and receive a prospective whole-roster forecast. Failure of our frozen-feature head would not identify its outcome, and success of this more ambitious model would not establish that teacher learning was unnecessary.

Allocate the first scarce P3 breadth work to **R2's four-fit landmark-field versus strong static-head screen**, if complete cost/numerical admission succeeds. It directly tests a different placement computation without assuming a useful teacher exists. R1 remains the reviewed contractive/proximal alternative: stronger state-convergence structure, but a fixed sufficient-statistic limitation and six initial fits. Do not spend both initial screens automatically or reset the budget after a failed qualification.

Choose R3 over R2's fine-only follow-up only after R2 supplies a useful teacher **and** a plausible material serving saving. A successful replacement then separates a useful training construction from necessary inference iteration. If a static R2 head already wins, the teacher is poor, or common trunk cost prevents the latency margin, archive this compilation card and retain that negative/prerequisite result. Useful hidden geometry with a poor displayed target should instead motivate a separately selected window/readout study.

A lower-cost teacher-dependent static map would change the serving recommendation, not erase teacher production from the research bill. A failed 64-unit compiler would change only this recipe's ranking. Evidence that would reopen it includes a materially more expensive yet useful operator, a new measured workload where field cost dominates, or a separately justified teacher target/compact-backbone study with complete controls. None is an automatic continuation here.
