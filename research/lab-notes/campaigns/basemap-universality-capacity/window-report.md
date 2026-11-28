# Does the negative window change utility at fixed support?

Updated 2026-10-29T13:03:21.748474+00:00. [Campaign](README.md) · [Register](register.md) · [Plan coverage](plan-coverage.md)

**0/2 changed-window fits, 0/2 endpoint profiles and 0/2 paired contrasts complete.** Not admitted: The complete serial fit/archive pair no longer fits the fit cutoff.

This is a prospectively registered, resource-contingent adaptation of U3: double the absolute rank window from250,000 to500,000 at fixed A1M support, width1024,2D output and seed42 in both spaces. Both maps stop at323,102 successful updates on the unchanged650,874-update cosine schedule. The initial weights must exactly match the original baseline. The source graph, batch, positive policy, optimizer, repulsion coefficient and refresh clock remain fixed. Learned rank order and negative partners can diverge as consequences of the changed window.

**The original medium2M/4M full-horizon control is still unrun.** This smaller prefix experiment can establish sensitivity to the sampler policy; it cannot identify a unique fraction of the original support effect, a convergence plateau or behavior across all support sizes. Existing development results were exposed before this new hypothesis was registered. No confirmation is opened.

| Space | Candidate window / successful updates | Same initialization | Actual refresh windows | Sampled actual rank offsets: median of sample medians (candidate / matched-prefix baseline) | Fit / total stage-body seconds |
|---|---|---|---|---|---|
| No admitted/completed fit result yet | — | — | — | — | — |

Actual rank offsets are128 observed training negatives every4096 successful updates; the table summarizes those fixed samples, without a population interval. Complete refresh directions, all sampled quantiles, exposure counts, AMP skips and learning curves remain in each fit artifact. The existing baseline’s total fit cost covers the full long horizon and is not silently presented as a matched-prefix timing.

| Space | Window500k minus250k: B15 change (pp) [95% CI] | B250 (pp) [95% CI] | B2000 (pp) [95% CI] |
|---|---|---|---|
| No paired outcome yet | — | — | — |

The paired intervals use2000 family resamples on4096 development queries and identical clean1M truth. Calibration, fitted A/B/C and density-dev roles remain separate. They condition on these fixed fits and populations, with no draw/fit or simultaneous coverage.

| Space | Window500k minus250k: zero B15 change (pp) [95% CI] | Mean candidates for90% recovery: change [95% CI] | Mean source-distance excess: change [95% CI] |
|---|---|---|---|

Every endpoint retains all six recovery budgets, tails, full source coverage, inverse-budget quantiles, distance severity, map density/collisions and source-region profiles. A positive mean effect does not establish uniform or population-wide utility; a failed margin does not reject a sampler family. Promotion is not assessed.

The complete pair reserves at most7580 GPU-stage seconds including controller allowance,19 CPU-core hours,0.85GiB peak per active fit and a1.25GiB forecast across retained-first/active-second stages. Admission preserves another0.5GiB and12 CPU-core hours for closeout. The one-shot gate waits for the original core GPU portfolio, checks complete-pair clock/budget/storage feasibility, and enqueues both fixed recipes together only if those checks pass. The second fit waits for the first checkpoint archive and projection; its inclusion does not depend on quality. Ordinary per-stage admission remains authoritative.

Validity: existing graph/truth/observer/projection controls are reused with exact source/weight identities and actual sampler audits. Mechanism: a fixed-support window-policy intervention. Utility: full matched-prefix profiles and actual costs. Unanswered: full-horizon behavior, the original medium2M/4M comparison, radius/degree targets, and interactions with output dimension. A separately scheduled matched full-horizon/control pair would distinguish a transient schedule effect from a persistent recipe effect.

[Frozen hypothesis and forecast](/data2/latent-basemap-research/universality-capacity-20261028/registrations/U3-window1M-prefix-v1.json) (gsv).

[One-shot admission decision](/data2/latent-basemap-research/universality-capacity-20261028/reports/window1M-prefix-admission-v1.json) (gsv). Resource refusal is an unexecuted comparison, not a scientific rejection.
