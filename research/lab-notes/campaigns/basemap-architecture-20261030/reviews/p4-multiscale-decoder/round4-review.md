# P4 R4 independent adversarial review

Reviewed October 30, 2026. Frozen inputs and verification receipts are recorded in [the review manifest](round4-review-manifest.json). This review preserves R1–R3 and the submitted R4 files. It does not admit a numerical run.

**Recommendation: defer pending prerequisite; archive R4 as the researcher recommends, retain R1 first.** The specified fixed-budget allocation experiment is coherent. I found no new mathematical blocker or concealed weak comparator. The documentary clarification below is low severity and does not block the design. Its scientific uncertainty and unmeasured complete cost are reasons for conditional selection, not evidence that the architecture cannot work.

## Actual mechanism and surviving claim

A frozen native3D parent supplies root P and neck H; every learned arm directly receives standardized [H,x] of width1536. The coordinate-only tree chooses one of16 immutable charts. Eight projected address planes place each chart's coefficients. A allocates512/1536/3072 fine vertices at grid widths32/64/128 by squared interpolation occupancy; U uses complete32/64 grids. Both retain complete8/16 grids and exactly1,392,640 field scalars. A/U share a1712→256→3 full-input decoder. D uses the same full inputs and allocation features, a shared1712→256 trunk and local1968→44→3 heads with a direct [H,x] bypass.

The useful mechanism is a different localized coefficient/gradient allocation at fixed weight count. A−U tests the combined change in occupied locations **and** resolution quotas. It cannot isolate within-level occupancy selection. A/U zero fine values, identical coarse values/head/mask features and raw feature handling yield equal initial functions. That removes a consequential warm-start difference without suppressing coefficient derivatives: for nonzero downstream J, dY/dtheta=J*alpha even at theta=0. D's initial function and depth differ openly; it is a strong complete package control, not a nested equivalence theorem.

Serving retains parent, preprocessing, tree, Q, moments/frames, A bitmap registry, fitted weights and kernel identity. U and D pay for and use that same registry through the96 moment features. Missing A slots return zero; arrivals neither fit nor change allocation. Root-only record predicates, strict tree intersections and index/release checks remain inherited from the repaired R3 contract. There is no guaranteed sibling continuity, automatic union, smooth zoom or shared local metric. No training support rows are queried at serving.

## Independent primary-paper checks

1. **Instant-NGP**, §3 Equations2–4: geometrically spaced grids use bounded tables; Eq4 hashes integer coordinates with XOR and collisions share stored values. Interpolated levels and auxiliary inputs are concatenated. R4 instead uses injective rank lookup and summed fine levels. Thus its collision-free lookup is valid, but the paper supplies neither this occupancy rule nor a basemap throughput result. [Primary paper](https://arxiv.org/html/2201.05989v2).
2. **NGLOD**, §3.2 Eq2: interpolated features from octree levels are summed, then decoded with a level-specific MLP. Surface-intersecting voxels are allocated using known geometry. §3.2 Eq3 blends predicted signed distances; §3.3 Eq4 supervises all levels with SDF targets. R4 correctly keeps only the local-feature precedent and disclaims inherited transition guarantees. Its ledger lists the correct equation ranges; an explicit role-to-equation mapping would improve auditability (R4-1). [Primary paper](https://arxiv.org/html/2101.10994v1).
3. **Plenoxels**, §§3.2–3.5: sparse values are trilinearly interpolated, coarse-to-fine pruning uses rendering contribution/density, and dilation retains neighbors needed by interpolation. Eq3 combines image reconstruction and total variation. R4's initially absent residual coefficients are not a fidelity-preserving pruning of an existing fit. That distinction is made correctly. [Primary paper](https://arxiv.org/html/2112.05131v1).

These checks used the actual primary texts during this review. No paper's published speed is substituted for a cost-only pilot. No unverified secondary result is needed for the conclusion.

## Derivation and strongest constructive challenge

Write A_iv=alpha_v(u_i). For omitted vertices O, the oracle residual is e_i=sum_(v in O) A_iv Z_v. Independence, zero mean and common variance tau² give

`E sum_i e_i² = tau² sum_(v in O) sum_i A_iv²`.

The top-K exchange argument is correct under fixed quotas. With general second moments, the expression is instead `sum_i sum_(v,w in O) A_iv A_iw E[Z_v Z_w]`; marginal squared scores no longer suffice. The premise also grants exact recovery of selected values and does not include a learned decoder, graph loss or pair-ranking margins. The proposal explicitly makes those limits.

The rare-target counterexample can be made arbitrarily severe: two disjoint basis locations have masses1−epsilon and epsilon, targets0 and M, and one slot. For epsilon<1/2 occupancy chooses the frequent location and incurs epsilon*M² error; choosing the rare location incurs zero. For any fixed epsilon the former is unbounded as M grows. This is a failure of the density surrogate for target utility, not a contradiction of the stated prior theorem. Neither more visits nor repeated source events identify an unseen cross-plane combination: training (-.5,-.5),(.5,.5) cannot distinguish .4a from .4b at (.5,-.5).

The field tangent kernel has precisely the proposed selected-basis factors alpha_v(u)alpha_v(u') times downstream Jacobians. A changes those factors while shared head parameters still couple charts. Fine-scale summation creates a gauge: a globally bilinear function added to a complete32 grid and subtracted from64 changes no summed feature. The existing attribution limits correctly prohibit scale-specific geometry claims or inferring useful fields from package noninferiority. The full-input path can ignore fields, and nonzero fields can contribute only a chart translation.

The four mask moments invert to weighted selected corners in real arithmetic using the stated cell-area denominator. At n=128 its reciprocal is4032.25; the coefficients of the four-term numerator can further amplify rounding. Thus the dense control has the same support-derived feature producer and source inputs, but neither stable numerical inversion nor equal computational ease is established. The proposal already says this. Future summaries should retain that qualification rather than abbreviating it to a FP32 information-equivalence theorem. A new fit or an inverse reconstruction requirement for D is unnecessary.

Sparse lookup is injective because exclusive population counts strictly order selected vertices; uint16 is sufficient for maximum3072 selected vertices per group. Zero expansion produces a continuous mathematical piecewise-bilinear field and continuous mask moments within a fixed chart. Actual FP32 kernels still need boundary/parity qualification. Bounded addresses/moments do not bound learned values, source inputs, decoder output or slopes. The stated rejection and observed-finiteness gates are appropriate; they are not uniform future-input guarantees.

## Counts, scientific events and full bill

Independent integer arithmetic reconciles the main counts:

| Quantity | Recomputed result |
|---|---:|
| A/U field coefficients |1,392,640|
| A/U complete fitted parameters |1,831,939|
| D complete fitted parameters |1,826,864|
| D shortfall |5,075, or0.277029%|
| Full / one-chart registry |432,388 /27,028 B|
| Candidate / fine candidate vertices |2,793,472 /2,752,512|
| Observer/allocation/calibration allowance |310,467,028 B|
| Six weight+two-moment checkpoints |131,777,808 B|
| Listed retained components |416,289,652 B|
| Remaining below512MiB before unspecified receipts |120,581,260 B|

A has no fitted-weight saving over U: each uses7,327,756 weight bytes plus parent14,185,484 bytes, Q98,304 bytes, registry, preprocessing and metadata. Pointwise field reads can increase from256 to320. Every arm also computes96 mask-corner contributions/384 weighted moment terms. One-chart paging saves resident fitted state only if measured, and does not erase full parent or shared decoder. Dense optimizer state and updates remain paid even for unused coefficients.

All three are fresh80K fits with80K minimum, the identical committed event stream, a650874-step cosine schedule and no shortened ladder. Positive weighting gives expected edge mass w_ij/W under uniform positive-anchor cycling; independent negatives and empty-set zeros define the stated source objective. Three fits attempt1,474,560,000 pairs. Each can require983,040,000 endpoint appearances and3,019,898,880,000 logical source-input bytes before reuse. These quantities are not measured traffic or throughput.

The roster includes nine calibration passes, two shared event-support rebuilds,960M worst-case rebuild bank additions,1.06496B event-counter increments, the new occupancy producer, six resume checkpoints and ten final scoring profiles. Initial counting visits at most160M vertex incidences, and fine squared scoring96M. Retention counts reconcile; source/graph/index state, optimizer cursors/RNG metadata, transaction copies, activations, source buffers, device copies and evaluator state still require the admission liveness manifest. The remaining120.6MB is headroom, not proof those remaining receipts fit. Reconstructing calibration scratch or dropping validated projection arrays must be reflected in actual lifetimes and charged reconstruction costs.

The2.50h cap does not demonstrate feasibility. In particular each .45h fit ceiling means the complete80K path must fit1620 seconds; no estimate from MAC counts establishes that. The headroom inequality further limits nominal nonreserve work to1.84h. The proposal correctly requires measured full-path cost, preserves all controls/exposure/scorers and defers the entire card if it fails. The .15h reuse credit is conditional on exact common producers; R3 trained weights or superficially similar statistics earn none. Root48h ceilings, finite pilots, CPU/host/device/scratch/retention limits and actual destination floors remain binding. No new budget allocation is recommended by this review.

## Stable objection and closure evidence

**R4-1 — low; explicit primary-source mapping requested, not a factual error.** `round4-sources.md` lists §3.2 Equations2–3, §3.3 Equation4 and §3.4 correctly, then discusses feature decoding, training and blending in prose. Explicitly mapping each role to its equation would make the subtle interpolation-versus-trained-level distinction easier to audit: §3.2 Eq2 decoding, §3.2 Eq3 distance blending, §3.3 Eq4 all-level supervision; §3.4 rendering. **Minimal clarification:** a preserved revision/addendum giving those mappings. **Closure:** inspect those words against the primary paper; no code or fit is needed. Before freezing this review the researcher correctly rebutted my preliminary message's stronger claim that the original explicitly assigned blending to Eq4. It does not; that alleged citation error is withdrawn. This is not a reason to withhold design acceptance.

There is no high- or medium-severity design objection to manufacture from unmeasured success. Runtime-only gates remain open: exact FP32 producer/kernel identity; A/U forward parity; moment/rank boundary and serialization parity; full-input and optimizer-gradient paths; insertion/batch/permutation/reload/paging invariance; sampler exclusions and exposure receipts; full scorer truth/liveness/interval binding; and complete measured cost with actual destination floors. Existing requirements already cover these, so they are not requests for extra first-screen fits.

## Smallest discriminating future experiment and handoff

If the prerequisite and cost-only admission are met, retain the specified **three80K A/U/D fits**, filtered-parent and global-parent evaluations,4096 queries and both clean65,536/262,144 reference tiers. A−U tests the allocation package; A−D tests whether it beats a strong ordinary full-input implementation; A−filtered-parent tests actual local utility. The simultaneous interval margins and harms guards are necessary. Identical memberships require identical C/payload; differences there indicate implementation error. The rare-support cohort and never-visited mass are useful diagnostics, but cannot certify joint support or robustness to unseen families.

A−U alone is the minimum algebraic allocation contrast, but removing D or parent would not answer the stated selection question. A fourth quantile/target-aware allocation fit, extra seed, field clamp or occupancy-only isolation is optional later work, not a review condition. If allocation benefit fails, the exact collision-free representation, input-matched controls, proxy theorem and failure examples remain useful. If costs fail, record resource-limited; if effects are imprecise, record that separately. The strongest insight is that fixed coefficient placement can be tested without concealing occupancy information in the candidate. The strongest limitation is that density contains no target importance guarantee. Preserve R1 first and R4 conditional archive status.

Only primary literature, frozen text and a bounded scalar/integer reference check were used. No GPU, corpus, model/checkpoint, protected outcomes, runtime, queues or child agents were used.
