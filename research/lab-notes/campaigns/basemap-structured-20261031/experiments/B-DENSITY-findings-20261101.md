# Density: added competitors erode fixed-budget access

Updated 2026-11-01T18:46:50.091501+00:00. Frozen OpenAlex native-2D H3 (conditioned) and H4 (unconditioned) maps at 81,920 updates, the same learned R3 memberships and 2,048 exposed development families. Clean references grow from 1M to a nested 4M; no map is retrained. The original 1M source targets and the current 4M neighbors are evaluated separately. [Independent scientific review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/mandatory-density-profile-uncertainty-review-v1.md).

The B250 advantage of conditioning shrinks by 1.068 percentage points at 4M, supported in both target definitions. Tight-budget recovery falls sharply for both maps as competitors are added. With fixed original targets, quadrupling proportional search budgets largely retains recovery. This is a demonstrated density/cost tradeoff for these fixed maps.

**What did we test?** The first completed family selected by the frozen preference, with the same source bytes, queries, maps, memberships and exact ranking procedure at both densities. Eight logical cells share six unique profiles. All shared 1M coordinates and memberships are bit-identical. Exact 4M truth, full fractional source/map ties, all six budgets, 29 source-frozen cohorts, inverse budgets and source-distance severity are retained. The current-target analysis changes the target neighbors; the fixed-target analysis measures competition against the original targets.

Recovery and coverage percentages; f0.01/f0.1/f1 use fractions of the complete declared population and therefore allow four times as many inspections at 4M:

| Map | Reference/target scope | Coverage | B15 | B250 | B2000 | f0.01% | f0.1% | f1% | Mean legal payload |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3 | 1M | 75.059 | 0.840 | 10.329 | 39.248 | 4.867 | 27.246 | 64.847 | 62,779 |
| H3 | 4M current targets | 77.943 | 0.277 | 4.121 | 21.374 | 6.309 | 32.406 | 69.323 | 251,134 |
| H3 | 4M original targets | 75.059 | 0.202 | 3.158 | 17.598 | 4.834 | 27.246 | 64.886 | 251,134 |
| H4 | 1M | 75.059 | 0.716 | 8.701 | 35.003 | 3.906 | 23.529 | 62.096 | 62,779 |
| H4 | 4M current targets | 77.943 | 0.299 | 3.561 | 17.982 | 5.280 | 28.190 | 67.191 | 251,134 |
| H4 | 4M original targets | 75.059 | 0.189 | 2.598 | 14.635 | 3.887 | 23.535 | 62.119 | 251,134 |

**Mechanism evidence and uncertainty.** H3−H4 at B250 is +1.628 points at 1M and +0.560 at 4M. The change is −1.067708 points, with simultaneous interval [−1.959635,−0.175781] for current targets and [−1.869761,−0.265656] for fixed targets. B15 interactions are unresolved: current −0.1465 [−0.4179,+0.1249], fixed −0.1107 [−0.3400,+0.1186] points. The analysis uses the exact original 65,536 paired family draws and nine simultaneous blocks covering all 143 endpoints, with total alpha 0.025. It conditions on this one support, fit, seed and previously exposed panel.

All three within-tier useful-conditioning gates miss the B15 requirement; all corresponding B250/B2000 retention guards pass. The new density intervals use their own registered allocation and do not replace the original P1 intervals. Failure to clear a gate is narrower than a claim about a whole architecture family.

**Competition versus coverage.** Holding old targets fixed leaves coverage exactly unchanged, makes each query's B15/B250/B2000 recovery nonincreasing, and makes minimum inverse budgets nondecreasing. All these deterministic invariants passed. H3's old-target B2000 recovery drops from 39.248% to 17.598%. At the 0.1% policy budget, inspections increase from 1,000 to 4,000 and recovery is 27.246% at both densities. The latter is a policy/cost comparison, not equal-work preservation.

Current 4M neighbors raise coverage from 75.059% to 77.943%, yet H3 B15 zero recovery rises from 89.502% to 96.289%. Larger eligible payloads do not make target recovery cheap. Mean legal payload grows from 62,779 to 251,134; p95 grows from 68,143 to 273,708.

**Inverse-budget tails.** H3 needs median 3,813 inspections for 50% recovery at 1M and 15,163 for the old targets amid 4M competitors. In both cells 402/2,048 queries can never reach 50% within their eligible view; 1,152 cannot reach 90%, so the population 90%-recovery median is infinite. For current 4M targets, 364 cannot reach 50% and 1,019 cannot reach 90%; the respective medians are 10,838 and 202,736. Finite-only summaries are explicitly conditional and do not replace these population quantities. Paired joint-finite inverse/severity and reachable-transition summaries remain to be completed.

**Validity, utility and promotion.** The frozen-placement and exact-profile computations pass the scoped review. The result supports competition as an explanation of worsening fixed-budget access in this tested view system. It does not establish coordinate collapse or a universal 2D limitation. Complete source-distinct collisions and 4M deployment/index/load/search costs are separate consumers, currently open. No confirmation, new training on 4M, continuous-zoom utility or production promotion is claimed.

**What would distinguish the remaining explanations?** Collision counts distinguish exact coordinate collapse from dense but distinct outputs. Paired rank and severity tails distinguish local displacement of old neighbors from exclusion. The full index/payload costs show whether paying the roughly fourfold inspection budget is usable. A separately registered future geometry comparison could test whether larger chart capacity or different routing reduces this density penalty; these data do not select a new recipe.

[Scientific registration](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/registrations/mandatory-density-scientific-v2.json) · [Frozen projections and prefix parity](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-density/projection-full-v1/result.json) · [Exact 4M truth](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-density/truth4m-v1/result.json) · [Profiles, cohorts and tails](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-density/profiles-v1/result.json) · [Nine-block uncertainty](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-density/uncertainty-v1/result.json) · [Resources](../resources.md).
