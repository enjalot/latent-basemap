# P1 round 2 response to independent review

All four objections are accepted. The [revised proposal](round2-revised.md) is the authoritative recipe; it retains exactly three initial fits and at most one selected deeper comparison. The original proposal, math, sources, script, receipt and manifest remain frozen. The review being answered is [round2-review.md](../../reviews/p1-latent-atlas/round2-review.md), SHA256 `ed526c0a1dfeaaead383aabe0fcdf2c1298013afeaf397c86b78b4ddad3804cb`.

## R2-1 — Accepted: compile the controls before claiming serving efficiency

The original counts were correct for the chosen training parameterization, but did not represent its required serving state. Hadd can fold `Cᵤ=B Uᵤ` and omit every U and B. Hcomp can use the same output increments, keep U only at nonterminal nodes, and omit its final hidden state. Hshared can merge its first-layer common bias into the node lookup and share the input projection when producing all prefix outputs.

| Compiled head | Stored values | Leaf values touched | Leaf dense FLOPs | All-four-prefix dense FLOPs |
| --- | ---: | ---: | ---: | ---: |
| Hadd | 67,520 | 12,608 | 24,960 | 24,960 |
| Hcomp | 81,856 | 15,680 | 31,104 | 31,104 |
| Hshared | 96,824 | 89,110 | 177,156 | 606,480 with common first projection |

The revised proposal shows both tables and the general/full-model compiled counts. It replaces “matched resident capacity” with **approximately matched training parameterization size**. Function degrees of freedom, optimization geometry, active arithmetic and compiled state are not all matched. Folding does not invalidate the same-block Hcomp−Hadd intervention, and training reduced C variables directly would be a different fit that is not added here.

The new [script](round2-revision-checks.py) checks112 composed/additive tree prefix outputs and a dense bias merge, with maximum double-precision discrepancy1.1102230246251565×10⁻¹⁶ for each model. The [receipt](round2-revision-checks.json) independently records the counts and complete weight bytes. These finite checks establish the specified algebra, not actual FP32 parity, globally minimal storage or measured throughput.

Compilation/parity/profiling are mandatory parts of the existing pilot and0.50h profile slot. Products are calculated in FP64 and stored FP32; actual export checks include all prefixes, numerical errors, routing, batch/reload behavior and rank/tie sensitivity. The compiled release supplies both primary quality and cost coordinates. A failed export leaves its cost comparison unresolved; there is no win against an artificially unfused additive control. A geometry-only fallback uses original graphs for all three heads. Complete decision latency includes the root, PCA, routing, all four coordinates and transfers, with explicit cold/warm and memory profiles. Leaf-only arithmetic savings remain about2% after the common root; all-prefix savings still require measurement.

**Remaining uncertainty:** floating-point reassociation, real dispatch/cache behavior, tie sensitivity and whether composition gains enough quality to justify its larger compiled head. No real export or runtime pilot ran.

## R2-2 — Accepted: qualify every actual hard parent and recheck the one rollback

The learned-tree transition is now total: before any next-level division, every actual parent must have finite positive retained edge mass. After each level, every candidate child must satisfy the record-fraction threshold and finite positive mass; final children must also have at least2,048 distinct retained-positive anchors. A failing parent gets exactly one training-only median-axis rollback fitted inside its actual current members. The fallback must pass the **same** checks. If it cannot split or still fails, the whole follow-up stops as `routing-unqualified`; it does not remove a parent, renormalize uniform parent weights, shorten depth, rebuild a graph or try another split. All failed work stays charged. Both decoder fits wait until the entire new tree qualifies.

The new fixture uses original positives0↔2 and1↔3. Candidate children`{0,1}` and`{2,3}` have equal record loads but masses0,0. The finite policy test accepts a valid fallback`{0,2}|{1,3}` and stops on a repeated invalid fallback. The purpose is to verify the complete branch policy, not predict a typical learned split. The initial fixed-tree screen remains unchanged: its full leaf-positive qualification already implies positive ancestor mass.

**Remaining uncertainty:** a qualified training tree can still lose unseen neighbors, have adverse payload tails, or rely heavily on fallback. Rollbacks must not be presented as evidence that gradient routing succeeded. No new fit or retry is introduced.

## R2-3 — Accepted: useful gain, excluded gain and uncertainty are different outcomes

The original “matching” language was too loose. The revised decision table uses the existing contrast/checkpoint family and separates:

- A useful composition gain: final leaf B15 estimate≥0.5pp, positive family-adjusted lower bound, upper bound not excluding0.5pp, and the registered B250/B2000 harm tests.
- Exclusion of the declared worthwhile B15 gain: upper bound below0.5pp. This is not exact equivalence and does not assert composition is universally unnecessary.
- Unresolved benefit, failed/uncertain retention, underexposure, active optimization or implementation/resource limits, each labeled explicitly.

The dense-head comparison is indispensable for continuation. A hierarchy is eligible only if it independently passes its quality-package comparison against Hshared, or the named geometry noninferiority tests plus at least20% complete compiled-placement latency benefit. A shared head that passes noninferiority and wins complete latency excludes the corresponding hierarchy from the follow-up. Hcomp beating a weak Hadd therefore cannot bypass a better Hshared.

If both hierarchies qualify, choose Hcomp only with the registered useful composition gain; otherwise choose Hadd as the prospective economical option while preserving an unresolved-composition label where appropriate. If only one qualifies, choose it without claiming composition necessity. If neither qualifies, do not run the deeper routing card. For the routing trigger, the family-adjusted lower bound on mean excluded source-neighbor mass must reach **0.10** on the registered primary leaf panel. This replaces the undefined “substantial” condition.

The final-versus-half checkpoint rule now flags an active B15 learning curve when its estimate is at least0.5pp with a positive lower bound in an indispensable arm. Horizon-specific estimates are still reportable, but no learned-routing continuation is selected until the adequacy issue is resolved within the existing scope. A bounded saved-checkpoint diagnostic is permitted; another fit or extra horizon is not added. The complete three-hour cost forecast and remaining track allocation remain prerequisites.

**Remaining uncertainty:** conditional fit/seed intervals, outcome-dependent selection exposure and untested optimization sufficiency. The new tree has only the selected hierarchy and Hshared; it cannot establish composition necessity on changed memberships without another control, which is expressly unfunded.

## R2-4 — Accepted: verify the individual negative measure and its difficult cases

The old fixture only established positive coefficients and total negative/empty mass. It did not exercise zero-degree negative anchors, family exclusion or incoming-only positive exclusions. The new fixture retains the two-level structure while adding all three and comparing the generated measure to a **manually enumerated independent atom table**.

Its original directed graph includes2→3 and5→6 without reverse edges, a cross-node edge3→4, and a same-family nonpositive pair0/2. Within level1 node0, record3 has zero retained positive degree but its negative events3→0 and3→1 each have probability1/30. Event3→2 has probability zero because of incoming2→3; event0→2 has probability zero because of family membership. The full receipt lists all ten nonempty event atoms and nine empty-draw atoms. Their exact masses are13/30 and17/30. Every positive coefficient also matches the objective exactly, with W1=15,W2=9,A=14.

Three intentionally incorrect samplers—degree-weighted anchors, no family check, outgoing-only positive exclusion—each fail the table. This is stronger than confirming total probability one. The fixture also records weight range7/15…7/3, mean1, second moment511/405, ESS fraction405/511 and complete-incidence-cycle ESS810/73. The actual runtime receipt must report extrema, cumulative ESS, per-node exposure and empty mass without changing the loss denominator. These are cheap diagnostics, not new fits.

**Remaining uncertainty:** this is one exact finite fixture. Real event generation, families, exclusions, endpoint reuse and empty paths still require implementation parity against it during the future bounded pilot. It does not establish corpus map quality or unbiased Adam trajectories.

## Scope, cost and frozen-artifact accounting

The initial screen remains Hcomp/Hadd/Hshared on identical fixed PCA64 memberships and events, with unchanged root/window controls and the inherited A4M3D root. It asks about **conditional computation and parameterization**. Round1 asks whether a **learned source representation** improves routing coverage, with its separate dimension claim ladder. R2's optional affine routing on frozen PCA64 does not answer that question. Absolute R1/R2 scores across their differing root dimensions and objectives are not a controlled comparison.

The2h initial plus single3h follow-up still totals at most5h inside the competing6h P1 envelope and48h aggregate portfolio. Choosing both2h initial cards leaves2h and cannot admit the unchanged3h follow-up. Full L6 capacity remains unfunded. No new arm, seed, encoder, graph, fit or horizon is requested by this revision. All runtime pilots, compiled deployments and corpus checks remain future admission prerequisites.

This revision used only a single-worker standard-library synthetic process, CUDA hidden, numerical thread counts one, nice19,256MiB address-space and10s CPU/wall caps. No GPU, corpus, checkpoint, source-graph rebuild, queue/lease or protected result was accessed. The revision manifest records original and new hashes for independent closure.
