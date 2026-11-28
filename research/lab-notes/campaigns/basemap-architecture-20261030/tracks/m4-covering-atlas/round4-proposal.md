# M4 round 4: select one complete view, or explain why selection is withheld

October 30, 2026. Research only. Earlier rounds and reviews remain frozen. This proposal adds no automatic budget commitment and reports no trained or corpus result.

**Recommendation:** test an explicit, population-specific qualification table before fitting a learned uncertainty head. It can distinguish “every available view fails the declared tolerance” from “there is too little evidence to qualify a view.” The expensive part is obtaining valid per-query utility labels for the exact serving population, not looking up a decision. Calibration does not remove within-region disagreement, and a list of named alternatives is not a displayed union.

The new question is whether a useful fraction of registered regions can receive a defensible one-view decision, with honest overview fallback and loading cost. R1 concerned compatible chart transitions; R2 learned complementary coordinate views plus an input-only point selector; R3 proposed a learned consumer of population summaries. R4 freezes the R2 geometry, replaces the region consumer by a small offline-qualified registry, and deliberately spends **zero additional neural fits**. It requires more explicit population-specific supervision than R3. That changed information contract must be admitted before work.

## The criterion and the strongest limitation

For each query q and complete owner view j, use the inherited utility `a_qj=.5 R(15)+.3 R(250)+.2 R(2000)`. A view incurs a bad-selection event when its utility is more than **.02** below that query's best of the three bank views. A region is adequate for view j if such events occur for at most **10%** of its declared query distribution. These are prospective research tolerances, not an adopted user-perception standard.

The exact mean identity remains `point oracle − selected view = within-region preference heterogeneity + regret to the best fixed region view`. The qualification criterion is a separate tail statement. It does not claim that its chosen view is the region mean optimum, that source fidelity is high, or that B15 improves. If all three maps are poor in the same way, their relative deficits are zero and qualification can pass. The released wide map and overview remain indispensable quality controls.

Two regions can have identical three mean utilities but different disagreement. Utilities `(.5,.5,0)` for every query admit either first view; equal mixtures of `(1,0,0)` and `(0,1,0)` admit neither under the 10% criterion, despite the same means. No perfectly trained mean selector distinguishes these cases from its three means alone. A learned confidence head would need additional joint-loss information, adequate labels and a tested transfer assumption. The [math note](round4-math.md) proves this and the risk statement.

The evidence at [06:45](../../evidence/context-update-0645.md) separates insertion access from geometry. It does not validate this proposal, but reinforces why new supervision and full reference access must be charged separately from a small policy table.

## Frozen geometry, finite regions and exact qualification

Reuse the complete admitted R2 **D** release, fixed independently of R4 outcomes: frozen 2D overview, 16-owner tree, h in R^64, three 3D heads per owner and their exact source/map tie contracts. Every reference belongs to all three named views of one owner. One selected head places **every** displayed owner record. No coordinate averaging, per-record switching, online source search or geometry fit occurs.

Construct the same 8×8 per-owner grid as R3 from G=262,144 training overview positions: seven finite strictly increasing order-statistic quantiles per axis, index `ceil(j*n/8)−1`, right-closed cells and frozen owner intersections. Failure of strict quantiles fails qualification; do not change grid resolution after evaluation. Existing exact grid artifacts can be reused by hash, but R3's learned fits are not prerequisites.

The qualified menu contains only **160 regions**: full 8×8 owner and nine 4×4 regions with lower cell indices in {0,2,4}² for each owner. This covers 160/20,736 possible grid rectangles, about **0.77%** of region identities. Arbitrary viewports do not inherit a certificate. The outward snap from a finite, valid single-owner rectangle is exactly R3's rule; only a resulting menu identity can be automatically qualified. Root/detail persistence and camera transitions remain the R2 canonical snap, with no transport claim.

For a fixed reference roster P, score the 4,096 S_cal query families against P in all three own-owner views. Use one already registered canonical query per family. For each menu region and view, count n calibration families and k bad-selection events. Source eligibility, full-source top-15 boundary mass, projected-distance ties and six budget rules stay exactly R2's. The bad-event label uses canonical FP64 utilities and strict `max(a)−a_j > FP64(.02)`; all teacher artifacts retain their arithmetic identity. Near-threshold labels cannot be reconstructed from rounded FP32 utilities without checking their exact canonical provenance.

There are 480 region/view pairs. Allocate .05 error probability across two directions per pair: s=1/19200. At alpha=.1, compute both binomial tails exactly in integer arithmetic. Mark GOOD if the lower tail at the observed k is ≤s, and BAD if the upper tail is <s. This tests respectively whether the true bad-event probability is above or at most .1. Keep both masks. No-families rows mark neither. The same labels form the strongest simple empirical-mean table.

Decision for a nonempty owner with a qualified menu row:

1. If any views are GOOD, choose the highest empirical mean utility among GOOD views; ties choose the smallest view ID. This is one complete view. **Do not apply the old m0 margin afterward**, since that could substitute an unqualified view.
2. If every view is BAD, abstain with `NO_ADEQUATE_SINGLE_VIEW`.
3. Otherwise abstain with `INSUFFICIENT_EVIDENCE`.

The simultaneous statement assumes calibration families are iid conditional on fixed regions, a bank/grid/P fixed independently of those families, and a serving query law matching calibration within each region. Overlapping regions need not be independent. Opaque family IDs, unknown inherited exposure, a changed query mixture or post-selection conditioning do not establish these assumptions. Record an `assurance` field: `CONDITIONAL_BINOMIAL` only under the prospectively registered sampling/provenance assumptions; otherwise `EMPIRICAL_ONLY`. The current proposal establishes neither status on actual data. An admitted development experiment can evaluate the empirical algorithm, but it must not promote that result to a production risk certificate when the assumption audit fails.

Using a fixed bank and regions makes this a small instance of the testing approach in [Learn then Test](https://arxiv.org/html/2110.01052v4). [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html) supplies a learned alternative, but fitting a reject head is not itself a calibration guarantee. We decline that extra fit here. The distinction from marginal expected-loss guarantees in [Conformal Risk Control](https://arxiv.org/html/2208.02814v4) matters: this proposal seeks finite-region simultaneous risk qualification under its stronger assumptions. Full bibliographic and theorem scope is in [sources](round4-sources.md).

## Serving: population-specific authority and actual fallback

`select_region(rect, coordinate_release, certificate_release, payload_population_revision)` consumes registry metadata and a population identity, **not a query source vector or a live feature summary**. The certificate was produced using source-supervised calibration queries against that exact population. Thus this is registry lookup at request time but population-aware supervision offline. It is not R2's input-only generalization contract.

The response contains the original/effective region, coordinate and certificate hashes, certificate population revision, current payload revision, owner/focus populations, n, GOOD/BAD masks, selected view or abstention reason, assurance status and at most three suggested named view IDs. Suggestions may be ordered by empirical mean, but carry no per-query oracle guarantee. They are metadata only; they never load or search a union automatically.

| Condition, in precedence order | Actual behavior |
|---|---|
| Invalid release, nonfinite/reversed/overflow input or corrupt certificate | Error; no partial scene commit |
| Point rectangle, line or positive-area cross-owner request | `POINT_NOT_QUALIFIED`, `LINE_UNSUPPORTED` or `CROSS_OWNER_UNSUPPORTED`; keep overview; no fabricated query vector |
| Missing certificate, unsupported snapped menu row or retired population | `NO_CERTIFICATE`, `UNCALIBRATED_REGION` or `CALIBRATION_STALE`; keep overview |
| NO_FIT_OWNER or empty actual owner | `NO_FIT_OWNER` or `EMPTY_OWNER`; keep overview, even if relative-loss labels would otherwise be trivially GOOD |
| Valid exact population and some GOOD views | Return/load one selected whole view |
| Valid exact population and no GOOD views | The two abstention reasons above; keep overview |

Empty focus reference count alone is **not** an additional guard: the focus specifies a query region, while candidate eligibility is the whole owner. Its count is reported, and the n calibration families still determine evidence. Missing reference counts are not interpreted as zero; a missing compatible population-count index makes the certificate service unavailable.

The benchmark begins with the persistent overview already loaded for the fixed P. Abstention retains it and transfers zero incremental detail-scene bytes. Cold overview cost is separately charged. `choose_view(view_id)` is an explicit manual operation, always labeled `MANUAL_UNQUALIFIED`; it loads one named owner scene. Scripted manual control can choose the empirical table's suggestion and reproduce that map's utility with one extra interaction. No assumed human oracle benefit is assigned.

A certificate cannot be reused after an append merely because coordinates persist. A selection token binds P. At load time the loader checks its current membership revision under the bounded read lease described in the [R3 revision](round3-revised.md). If it differs, return `CALIBRATION_STALE` and retain the current committed overview; do not automatically load the newly populated detail under the old qualification. If it matches, stream one complete owner snapshot under the at-most-30-second lease, reporting actual payload revision/counts. Timeout discards the partial scene. The overview's own visible population revision is always reported; if an append also made that overview stale, return `ROOT_POPULATION_STALE` and refresh only through an explicit overview operation. No historical membership copy or unlimited certificate history is required. The certificate release may retain two tiny policy/count snapshots; an old certificate has no authority to load a current changed population. Manual loading can use current P with its unqualified flag.

## State, loading and information costs

There is no new neural tensor. Each 40-byte registry row contains three FP32 mean utilities (12), three uint32 bad counts (12), uint32 n (4), selected-ID/GOOD-mask/BAD-mask/status bytes (4), uint32 region ID (4), and four reserved bytes. Decisions are computed before means are serialized; serving uses the stored selected ID, not a newly rounded argmax. The immutable artifact retains canonical FP64 means for audit and binds that choice. The exact integer counts and fixed test recipe reproduce masks. A row checksum resides in the header's table digest.

| Quantity | Added or inherited cost |
|---|---:|
| 160 policy rows | 6,400 bytes |
| Grid thresholds | 896 bytes |
| Population cell counts, 16×64 uint64 | 8,192 bytes |
| Header/schema/revision allowance | ≤4,096 bytes |
| Total new deployed state per current population | **≤19,584 bytes** |
| Current/previous small certificate transaction | ≤39,168 bytes |
| One request's row, owner counts, owner thresholds and header | ≤4,704 bytes read; response framing ≤2 KiB |
| Inherited complete R2 D weights | 30,310,228 FP32 bytes |
| Inherited overview/three-view/ID/owner cache | ≥56*N_R bytes, plus indexes/framing |
| One automatic or manual detail load | ≥20*N_c bytes |
| Cold complete overview | ≥16*N_R bytes |

At 100 million references, a balanced owner has 6.25 million records: one minimum detail payload is **125 MB**. Reading a 40-byte row does not make that scene cheap. Loading three named alternatives sequentially costs three scene transfers unless an explicitly priced client cache reuses bytes; it is not credited as one view. The membership index, root placement, all inherited support, actual wire encoding and coexistence of old/new client scenes remain in the serving receipt.

The grid/count producer must read current overview addresses once. Building the certificate additionally requires full-source truth and all three map utilities for S_cal against P. A changed P requires that calibration work again; there is no source-neighbor operation at request time and no claim that recurrent 100-million-reference calibration is cheap. R3's richer projected-moment index is not required.

## One complete future card, competing inside the same 48 hours

Register a new primary question ID **M4-R4-FINITE-REGION-QUALIFICATION-v1** before outcomes. This is an alternative to the R3 consumer, not its diagnostic continuation. Use OpenAlex only, the complete admitted R2 D/W producer, one fixed P=262,144 reference panel and the fixed 160-region menu. Do not bundle R1, R3 neural fits, a learned uncertainty model, another calibration population or a second-domain branch.

**Information change:** the formerly clean P is now explicitly exposed as a **policy-calibration reference population**, through 4,096 S_cal-to-P full-source neighbor labels. Its coordinate functions remain frozen. E's 4,096 query families remain unused in fitting, but their previous use in R2 admission makes reused evaluation sequentially exposed development evidence. P can no longer be called policy-unseen. S_cal-to-R_s utilities cannot substitute for S_cal-to-P; exact population identity matters. This introduces no new distinct records but does introduce new source-supervised query/reference events. If those role changes are not admitted, defer the card rather than quietly borrow clean-reference supervision.

The theorem requires the D bank, grid and calibration queries to satisfy the stated independence conditions. D is fixed, not selected between I and D by this study. Prior selection of W or branch admission using S_cal does not automatically preserve a conditional guarantee. Record all such decisions and unknown inherited A4M/encoder exposure. The empirical screen may still be informative when formal certification is unqualified, but promotion must say so.

The complete sequence is:

1. Validate exact producer/role/tie/arithmetic hashes, existing E per-view/W metrics and inverse-budget tables, root/reference positions and calibration canonical queries. Build the fixed grid and S_cal region counts. Before new source labels, stop as **underpowered** if fewer than 10% of the full 160 menu regions have n≥94, the optimistic zero-error qualification requirement. Do not redefine the denominator or collect additional families automatically.
2. Run the bounded cost-only probe and complete cost forecast. Reuse compatible geometry/query coordinates; price missing G root positions and S_cal coordinates. Obtain S_cal-to-P full-source truth by the inherited exact streamed scorer, preserving all source-top-15 boundary IDs/mass. Compute all three own-owner view recalls at all six registered budgets and canonical U. Candidate counts remain the complete owner; P is the full-source truth universe. No query-dependent candidate union occurs.
3. Construct the exact qualification masks and decisions, and every mandatory no-fit control below. Freeze the certificate before reading E outcomes. Keep n=0 and otherwise unsupported rows; their abstentions count.
4. Evaluate the selected policy and all controls on the same E family/region incidences. Existing E view/W utility and inverse-rank exports are exact dependencies. Score E in the **full overview** if those root records were not exported; this cost is in the card. No new E source-truth build is hidden. Missing required producer truth/inverse exports defers or explicitly reprices the complete card.

Mandatory controls, all without a new neural fit:

| Control | Matched information and interpretation |
|---|---|
| **T_P, same-label empirical mean table** | Same S_cal-to-P per-query scores, plain argmax of canonical empirical means, ties lowest ID; n=0 uses m0. Always chooses one scene for valid nonempty owner. Strongest simple comparator. |
| **M_P, empirical-margin rule** | T_P choice only when its best/second-best mean gap is strictly >.02; otherwise overview. Uncalibrated same-label alternative; no claim its gap is a probability. |
| R3-style T_Rs and inherited owner m0 | Fixed tables built from S_fit-to-R_s; preserve their strict .01 m0 margin, support/no-fit rules. Show the value of new reference-specific supervision separately from qualification. T_Rs can be constructed without the R3 fits. |
| **Always overview** | Actual zero-detail-load fallback and its full-P recall; never treat abstention as free correctness. |
| **Manual T_P** | Show the same one-view coordinates as T_P after one explicit click; report added interaction, no human-oracle gain. |
| Released R2 W | One whole owner scene from the simpler wide-map model, with inherited cost and identical source truth. |

For n=0, both T_P and manual T_P use m0 with `NO_CALIBRATION_MEAN`; M_P abstains. All controls share release/input/no-fit/empty-owner validity masks and actual root fallback for unavailable scenes. A stale-certificate service test is synthetic/version-only and does not create another population calibration run. R3 S, S_static and FNN are not mandatory producers or comparisons; if their exact frozen tables already exist, any display of them is labeled secondary and fits the same budget, with no quality-selected refit.

**Primary reports and gates.** Keep all 160 region IDs in service coverage. Automatic-request coverage is the accepted fraction of that fixed menu, uniform by region ID. Utility scoring requires at least 32 distinct E families in every region entering the inferential panel; choose that support mask from coordinates/families before utility access and report excluded regions/counts. Require at least eight owners and 32 regions in this panel, otherwise quality precision is unresolved. Separately report all-region service coverage and inferential-panel coverage; neither substitutes for the other. Family counts do not create independent region observations.

Define actual end-to-end U and every recall budget with the selected scene on acceptance and full overview on abstention. Conditional automatic bad-event risk is the macro mean across accepted inferential regions; if none are accepted it is N/A. Qualification is operationally useful only if full-menu automatic coverage is at least **.10**, at least one inferential region is accepted, and **every accepted inferential region** passes the fixed-view E binomial lower-tail test at alpha=.10 and allowance **.05/160=1/3200**. Use the same exact integer comparison with multiplier 3200. This is conservative for macro risk, but avoids declaring zero true risk from an all-zero bootstrap sample. Even zero observed E errors require 77 E families in an accepted region. If decisions were fixed independently of iid E, simultaneous validity would bound every accepted regional risk and hence their macro average; the reused, sequentially exposed E cohort makes this a development consistency gate, not fresh confirmation. Report all accepted regions failing this test, rather than dropping them. The current sampling/provenance assumptions determine whether a separate formal assurance claim is available.

For **application utility over doing nothing**, require simultaneous lower bounds for end-to-end U−overview ≥0, B15−overview ≥−.005, and an upper bound for zero-B15-rate increase ≤.01. These guards prevent a relative-to-bank certificate from selling a worse fallback system. Report T_P and M_P automatic coverage, conditional tail risk and actual end-to-end utility on both their own acceptance sets and the proposed policy's fixed acceptance set. A risk change achieved only by selecting fewer/easier regions is visible as such. Report complete W comparisons and payload/interaction costs; a quality loss versus W requires an explicitly valued loading/interaction tradeoff before product promotion. No quality/cost weight is invented to force one scalar winner.

Use 2,000 paired E-family bootstrap replicates, seed 2026103045, moving all views/root/densities already present and all region incidences together. Freeze decisions and support masks. The three oriented application gates (U, B15, zero-B15) use the same max-studentized 95% multiplier as R3 and the margins above. The exact finite-family automatic-risk test is separate; no combined 95% guarantee across these two development checks is asserted. Zero-SE utility intervals are degenerate, with direct checks; a replicate emptying any included region makes the corresponding interval unresolved, never dropped. An all-zero empirical automatic error is reported as an observed rate, never a proven zero population risk. Full-menu coverage is a deterministic property of the frozen policy table, not a bootstrap estimate of real-world viewport demand. No claim of exact family-bootstrap coverage or seed robustness is made.

Mandatory diagnostics retain each of the six budgets, source coverage C/excluded mass/recall divided by C when defined, zero-B15, query and owner tails, paired inverse-budget attainability, both mean oracle gaps, empirical minimum per-view bad-event rate, n/k distributions, all reason flags, exact source boundaries, loads and bytes. Root and owner scenes have different actual candidate eligibility; do not normalize that difference away. Suggested alternatives have no union score. The full-source and projected tie rules and inverse-target jointly attainable cohort remain inherited from R2/R1 clarification. Calibration source-positive exports and queried utility labels are separately counted; overlaps across 160 regions do not multiply unique supervision. The research-only T_Rs comparator adds its 331,776-byte table to retained control state, not to the proposed deployment's 19,584 bytes.

**A positive** can establish that this finite menu supports some reliable empirical choices and transparent abstention for the exact calibrated P. If T_P or M_P offers the same quality/cost without useful qualification distinctions, the table remains the simpler navigation policy; there is no case for a new uncertainty network. **A negative** may mean sparse calibration, unknown query law, inadequate bank diversity, many intrinsically conflicting regions, expensive population renewal, or no product gain. It does not reject learned selective prediction or all region selectors. Passing R4 cannot rescue a failed R2 geometry gate.

## Bounded cost and qualification

The compatible-reuse ceiling is **1.50 incremental GPU-stage hours**; a complete new R2 producer plus this card is **4.50=3.00+1.50 hours**. It replaces the R3 alternative or the older R2 follow-up within a selected depth slot, never accompanies them automatically. Producer work is charged once; costs already incurred remain charged. No source teacher or lookup table is called free because it has no gradients.

| Incremental stage | Planning cap |
|---|---:|
| Exact compatibility and first bounded cost probe | .10 h |
| Grid/counts, coordinate reuse or required placement, count-only power gate | .15 h |
| New S_cal-to-P source truth and all three map-score profiles | .55 h |
| Exact risk decisions and all fixed/manual controls | .15 h |
| E root if needed, policy evaluation, uncertainty and required exports | .30 h |
| IO/failure contingency | .25 h |
| **Total** | **1.50 h** |

These are forecasts requiring measurement. First probe: ≤.10 GPU-stage h, ≤8 wall minutes, ≤.15 CPU-core h, ≤1 GiB total host RSS, ≤512 MiB device state, ≤128 MiB own scratch and ≤32 MiB receipts. At most one worker/thread. Exercise canonical loss/tie/threshold arithmetic, exact binomial counts, current/stale certificate dispatch and simultaneous scorer liveness, including a ≤64-query calibration batch against the intended 262,144 reference count in streamed blocks. Use permitted calibration/training or registered synthetic stress records only; no E quality guides qualification. A cap hit leaves qualification incomplete; a named later cost-only tranche must fit the existing allocation and be registered before it starts.

Full incremental limits: **2 GiB host RSS**, **1 GiB device**, **256 MiB own physical scratch including retained bytes**, **128 MiB added final retention**, **1 CPU-core hour**, **12 wall hours** from first admitted task. Canonical source blocks are at most 2,048×768 FP32 (6,291,456 bytes), at most two resident host blocks; distance tiles are at most 64×2,048 FP32 plus the exact scorer's bounded boundary state. Include mapped producer pages, coordinate buffers, full reference index, checkpoint load copies, score tiles and client/load qualification in measured liveness. There are no training optimizer states and no retained per-reference h cache.

Cap newly retained S_cal source-positive entries at **1,048,576**, with 16 bytes per source-positive identity/mass record and 24 bytes for three view rank/tie pairs, at most **40 MiB** before bounded query headers. Strict top-15 events would need at most 61,440 entries before boundary expansion. Complete source boundary overflow stops the card as unqualified; never truncate ties. Exact per-query recalls/utilities, five-target inverse-budget exports, certificate counts/masks/choices, FP64 mean audit, grid/count hashes and resource receipts fit the remaining retention forecast. Required producer E truth/inverse exports remain read-only shared assets and count in the cumulative ledger, not copied into this cap.

Forecast the complete mandatory comparison with at least 1.25× variable-work headroom and ≤80% of memory/storage caps. Missing scorer throughput or a large tie case is not assumed affordable. Both `/data` and `/data2` must retain **60 GiB** free after commitments; the common aggregate 48 GPU-stage h, 240 CPU-core h, 6 GiB physical peak and 4 GiB retention ceilings still apply. No numerical cache belongs in the KB. If complete qualification fails, defer; do not remove the same-label table, actual fallback or full scene costs to manufacture a fit.

## Decision across the four rounds

Preserve the prior ordering exactly: **prefer this round 2 screen if the immediate allocation asks for better displayed neighbor fidelity. Prefer the repaired round 1 screen if compatible switches are the primary question. Do not combine their objectives or run both automatically. Native 3D and the wide-head control may make either extra mechanism unnecessary; the portfolio should retain that possibility.**

After a useful R2 bank, first aggregate existing utilities to separate the mean heterogeneity gap from regional selection regret. Prefer fixed/manual named views when either leaves little headroom. R3 remains the candidate when current population composition predicts a better one-view decision beyond its strong fixed controls. R4 is the narrower alternative when the question is whether a finite, population-specific menu can honestly qualify automatic decisions and explain abstention. Its counts-only power audit and changed reference-supervision role come before source labeling. Frequent arrivals, small regions or unclear query sampling favor retaining simple/manual decisions and archiving R4; no confidence network fixes those contractual limitations by itself.

What we learned: mean utility prediction and knowing whether a single scene is adequate are different tasks, and a small exact table can expose that distinction. What remains unestablished: useful calibration coverage, corpus fidelity, justified sampling assumptions and end-to-end cost. The next agent should choose one complete conditional card only after R2 and the common admission ledger justify its question and information contract.
