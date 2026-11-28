# Can one function preserve two useful learned levels?

**Completed and independently reviewed, November 6.** Genuine conditioning on two learned levels compresses two coordinate functions, but the resulting students preserve very few teacher neighbors. That distinction changes the next investment: improve and understand useful geometry before treating lower coordinate loss as progress toward a universal map.

The complete corrected F5R comparison has five arms in each source: a static width-128 bank, two independent width-128 banks, a shared width-128 bank with learned level embeddings, a larger static control and a narrower independent pair. Every arm retains sixteen inherited parent banks. All ten fits completed 32,768 total updates, split evenly between the two levels, with the same sampled events and full 2M student-input exposure. Both checkpoints, learned levels, 2M/4M reference populations and owned/global views were analyzed. Shared backbone updates, active work and optimizer coupling differ from the independent controls even where resident parameter counts are matched.

The [independent interpretation](../reviews/F5R-scientific-claims-review-v1.md) contains the full quality, fidelity, coverage, density, movement, serving and cost profile. The [separate manager adoption](../reviews/F5R-manager-scientific-adoption-v1.json) checked 476 selected source scalars and all 242 completed receipts. The complete uncertainty roster includes the originally registered checkpoint and density comparisons; an earlier reviewer concern that these were missing was corrected. Redundant consolidation is retained and charged, not treated as independent evidence.

## What useful detail did the teachers supply?

At 2M, moving from sixteen to sixty-four windows reduces owned source-neighbor coverage from 66.37% to 45.77% on OpenAlex and from 76.70% to 65.70% on MONET. Broad B2000 recovery declines by roughly 8.3–10.5 percentage points across the owned/global views, with paired intervals below zero. Tight B15 changes are much smaller: OpenAlex's changes are unresolved; MONET loses about .41–.42 points at 2M but its 4M differences are unresolved. The covered subset can improve while whole-population recovery worsens. Some global inverse-recovery tail quantiles improve, so this is not a claim that every finer-map outcome worsens.

The fine/coarse comparison changes partitions, layouts, graph/negative allocation and eligibility together. It does not isolate leaf count. Global minus owned quality combines newly eligible neighbors with foreign competitors; it is not gross cross-window recovery. Owned inverse90 p95 remains unreachable because too much target mass is excluded.

## What changed when the model learned both levels?

SHARED reduces normalized mean coordinate error substantially against both static controls and the resident-matched narrow independent pair. Against the full independent pair, OpenAlex is slightly worse at the coarse level and better at the fine level; MONET differences are unresolved. SHARED model files are about 7.45 MB versus 14.77 MB for the full independent pair. This is a conditional coordinate-compression result.

Neighborhood utility is much weaker:

| Source | Level | Teacher B15 | SHARED B15 | SHARED B2000 | SHARED zero B15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAlex | 16 | 5.031% | 1.048% | 38.792% | 87.500% |
| OpenAlex | 64 | 5.171% | .809% | 28.527% | 90.625% |
| MONET | 16 | 10.895% | 3.092% | 63.924% | 71.533% |
| MONET | 64 | 10.471% | 2.788% | 53.970% | 75.830% |

These are final global 2M development profiles. Owned teacher-top15 set retention is only about 1.09–1.19% on OpenAlex and 2.55–2.74% on MONET. Fine-level retention is lower than the static width-128 control despite lower coordinate error. Relative to that static control, SHARED improves coarse B2000 by about 4.7–4.9 points but loses about 5.3 points at the fine level. Relative to the narrow independent pair, B2000 improves by about .73–1.57 points across the four source/level cells. The full independent comparison is mixed.

Later training lowers coordinate error at both levels and sources without a resolved fine teacher-neighbor-retention gain. OpenAlex fine B2000 and MONET fine B15 can decline while error improves. Training-row error is also nonzero; this is not solely failure on unseen inputs. All reporting windows recorded zero clipping fraction, so active clipping is not an evidenced explanation here.

![Teacher fidelity versus source utility](../figures/f5r-teacher-fidelity.png)

The full [global](../figures/f5r-two-learned-levels-global.png) and [owned](../figures/f5r-two-learned-levels-owned.png) curves retain both population sizes and all controls.

## Persistence, movement and cost

Fixed-coordinate SHARED global B2000 falls by about 6.6–8.4 points from 2M to 4M; proportional-budget recovery can rise. Current truth identities and nominal proportional budgets change, so this is distinct from the fixed-target competition analysis. Final original neural-router path brackets contain no actual native-route changes for these maps. Their tiny gaps do not establish native seam continuity.

Loaded single-point requests take about 15.56–22.16 ms; bulk64 averages .245–.348 ms per point in this implementation. Setup takes roughly 3.93–5.46 seconds. These measurements include root lookup, routing, bank evaluation and display, but exclude upstream embeddings/PCA and a network service. The complete research dependency union is about 6.23–6.24 GB, and loaded RSS about 21.75 GB. Model-file savings do not imply the same whole-pipeline memory saving.

Corrected execution receipts cost 20,441.473 CPU seconds and 1,788.656 GPU-stage seconds; metadata/reviews are separately charged. Original F5 cost 27,285.426 CPU and 1,664.611 GPU-stage seconds, including interrupted scoring. Its inherited display-frame composition was wrong, affecting both targets and common normalization. The full repair rebuilt both targets and retrained every arm; original outcomes remain implementation-invalid for the intended fine contract, with no architecture-family rejection. [Defect and repair](../reviews/F5-frame-contract-independent-review-v1.md).

## What remains unanswered?

Implementation validity is supported for the corrected full finite identity. Mechanism evidence supports conditional coordinate-function compression. Application utility is weak and level-dependent; promotion is unassessed. All intervals are pointwise and conditional on fixed fits and exposed query families. These are separately fitted datasets, not one model transferred between domains.

Two million interpolated labels are not two million native relational training points: teachers use 262,144 native rows and an inherited 65,536-row root. The model has two discrete levels, fixed parent routing and no child-level routing token; it does not learn a hierarchy, share across parents or establish continuous zoom. The next discriminators are error relative to actual local-neighbor spacing, native-support growth, useful 2D geometry, and genuine native-boundary behavior. A better teacher and better student approximation remain separate questions.

[Corrected artifacts](/data2/latent-basemap-research/seams-20261105/multiscale-repaired/) · [Original retained artifacts](/data2/latent-basemap-research/seams-20261105/multiscale/) · [Full accounting](/data2/latent-basemap-research/seams-20261105/reports/resource-accounting.json).
