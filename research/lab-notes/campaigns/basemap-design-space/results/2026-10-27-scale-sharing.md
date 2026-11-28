# Two learned scales: identifiable sharing, poor transfer

October 27, 2026. This comparison tests genuine sharing across two learned levels. It is separate from the earlier one-residual native-objective screen. [Original contract](/data2/latent-basemap-research/basemap-design-space-20261027/registrations/scale-sharing-screen-v1.json), [completed report](/data2/latent-basemap-research/basemap-design-space-20261027/reports/scale-sharing-screen-v2.json), [bounded failure diagnostic](/data2/latent-basemap-research/basemap-design-space-20261027/reports/scale-failure-diagnostic-v1.json).

## What did we test?

We compared one static residual, two independent residuals, one shared residual with a learned scale embedding, a wider static residual, and two smaller independent residuals with matched total parameters. The shared, width and matched-independent models differ in parameter count by less than 0.04%. The full independent model has about twice the total residual parameters but runs only one head per endpoint.

Both learned levels preserve the same exact frozen overview. Medium and fine targets come from the original 256- and 32-record fitting contexts, respectively. All models see the same 8,388,608 sampled pairs, split equally between levels, with the same 16,384-update horizon and midpoint checkpoint. Targets, feature standardization, fixed context scales and anchor penalty are identical across arms. The actual supervised/anchor support is 33,766 training records. Collapsed teacher contexts remain included.

The residual's training-only feature standardization and relational objective differ from native P1-A. This experiment isolates architecture **within this roster**; it cannot attribute a difference from P1-A to sharing alone.

## What changed?

The shared model learns distinct endpoints: mean reference displacement between its medium and fine maps is **0.515 map units**, versus exact identity for both static controls. Thus this is not a switched copy of one learned function. Exact overview and fixed-batch inference/restart checks pass.

However, none of the six registered shared-versus-static/capacity/matched-independent comparisons reaches the useful +0.5 pp B15 margin. All six adjusted intervals exclude it. More seriously, every relational student loses substantial global source-neighbor recovery relative to the parent.

| Map, final checkpoint | B15 | B250 | B2000 | Zero B15 recovery |
| --- | ---: | ---: | ---: | ---: |
| Frozen parent | 2.637% | 27.695% | 61.530% | 75.00% |
| Shared medium | 0.247% | 2.786% | 12.904% | 96.48% |
| Shared fine | 0.195% | 2.734% | 12.936% | 97.07% |
| Static compromise | 0.182% | 2.552% | 13.092% | 97.36% |
| Full independent medium | 0.313% | 3.379% | 13.424% | 95.80% |
| Full independent fine | 0.130% | 2.025% | 10.618% | 98.24% |

These use the frozen 1,024 exposed queries and all one million references. Shared-minus-static B15 is +0.065 pp [−0.059, +0.202] at medium scale and +0.013 pp [−0.111, +0.137] at fine scale. The intervals are 99.1667% paired family intervals for the six primary comparisons, giving Bonferroni 95% family coverage. Broad-budget losses, tails, density, native motion, source excess, turnover and cohorts remain in the full report; the table is not a substitute for that profile.

## What did we learn from the failure diagnostic?

The same trained objective can succeed as a surrogate and fail as a map metric. On the original fitting contexts, the shared medium model reduces normalized pair Huber error by **58.63% [56.03%, 61.18%]** relative to the parent, yet its fitted B15 falls by **12.07 pp [−13.30, −10.84]**. The teacher itself has 53.41% fitted B15, versus the parent's 29.12% and student's 17.05%. Failure already occurs on supervised rows, so poor external generalization cannot be its sole explanation.

The smaller context has a different result. Fitted pair Huber error falls by **75.56% [71.70%, 79.48%]**, and fitted B15 rises from 67.97% to 75.50%, a gain of **7.53 pp [6.04, 8.93]**. The teacher reaches 80.82%. But on the held-out context view around validation anchors, fitted-context B15 is 7.50 pp below the parent and independent-anchor B15 is 9.64 pp below it. Only 3.91% of that fitted-query roster belongs to the supervised support; validation anchors themselves have no training membership. The fine-scale result therefore has a useful fitted approximation and a substantial transfer gap.

The residual now deforms strongly, unlike native P1-A. At medium and fine scales, 39.92% and 33.48% of the million reference rows have at least one output component above 95% of its bound. This identifies a constraint being used heavily, not evidence that widening it would help. CPU recomputation of the diagnostic agrees with saved GPU coordinates within 8.4e−6; the original external scores are unchanged.

Sharing changes the endpoints, but has not solved either failure. Relative to the static control, held-out validation-context Huber changes are small and unresolved at both matched scales: medium −0.20% reduction [−0.62%, +0.17%], fine +0.63% [−0.06%, +1.33%]. The original 10% mechanism margin is not supported. The full independent model fits the training surrogate slightly better and has mixed external tradeoffs; extra capacity does not establish a useful map here.

## How certain are we, and what comes next?

All intervals condition on one training seed and the fixed target/source populations. The fitting-context diagnostic resamples 128 anchors per size. It is a post-result mechanism investigation, not independent confirmation. The local teacher, supervised contexts, held-out context view, validation anchors and external million-reference panel answer different questions and remain separate.

This unchanged normalized-distance recipe is stopped within its tested scope. The evidence supports **surrogate mismatch at medium scale** and **a transfer gap at fine scale**. It does not reject learned scales or sharing as technique families. Uniform pair supervision gives near-neighbor relations a much smaller fraction of the objective in 256-record contexts than in 32-record contexts; this is a plausible explanation to test, not an established cause.

The next discriminating comparison holds architecture and data fixed while comparing direct source affinities, aligned coordinate MSE, normalized-distance Huber and relative-distance/angle supervision. It can test whether the problem follows the surrogate or the representation. Independent MONET code learning, propagation targets and old-only anchored growth continue separately.

Each fit took about 14–15.5 GPU seconds; projecting both checkpoints and levels took about 18–19 seconds per arm. Scheduler receipts additionally charge preparation, initialization, evaluation and failures. A report failed because the local metric call returned three budgets while teacher records had six. The separately registered profile repair reused all fits and global scores and completed the missing local fractional budgets; no scientific gate changed. No confirmation or promotion was assessed.
