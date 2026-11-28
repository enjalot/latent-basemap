# Compact2 — capacity, training length and neighborhood objectives

Completed: 28 full fits, including the 3×3 parameter/update ladder, the selected teacher-pair comparison, and adaptive 64× students at 1×/4×/8× updates. Capacity and training length help, especially on MONET, but most of the dense-teacher B15 gap remains. The tested pair objective does not resolve a joint B15/teacher-retention gain.

Start with the [morning summary](morning-summary.md) for point estimates, intervals, request costs, measured resources and limitations. The [final claims review](reviews/final-claims-review-v1.md) passed; [root adoption](reviews/final-claims-adoption.json) records its scope and bindings.

- [All nine scaling cells and six budgets](experiments/scaling-learning.md), with [interpretation](experiments/scaling-interpretation.md).
- [Teacher-pair comparison](experiments/pair-learning.md), with [interpretation](experiments/pair-interpretation.md).
- [64× at 1× updates](experiments/wide-probe-learning.md), [4× updates](experiments/wide-u4-learning.md), and [8× updates](experiments/wide-u8-learning.md), with [final interpretation](experiments/wide-u8-interpretation.md).
- [All-cell teacher gaps](experiments/final-gap-learning.md) and [head reconstruction/request costs](experiments/final-reconstruction-learning.md).
- [Original registration](registrations/ladder-v1.md), [completion forecast](decisions/09-complete-within-target.md), and [prior batch](../basemap-compact-20261107/morning-summary.md).
- [Standalone scaling figure](</data2/latent-basemap-research/compact2-20261108/reports/final/quality-vs-updates.png>), [SVG](</data2/latent-basemap-research/compact2-20261108/reports/final/quality-vs-updates.svg>), and [completion manifest](</data2/latent-basemap-research/compact2-20261108/completion.json>).

Records: `gsv:/home/enjalot/code/latent-labs/research/campaigns/basemap-compact2-20261108/`. Artifacts: `gsv:/data2/latent-basemap-research/compact2-20261108/`. The directory date is the requested campaign label; execution was November 7, 2026, EST. Models use the frozen C2 learned router with no source-neighbor lookup at request time. Dense native layouts are training targets.

Measured 6.805383 useful fitting GPU-stage hours, 7.088603 total GPU-stage hours and 9.508824 numerical CPU-core hours. All 456 numerical tasks succeeded; zero failures. Both sources retain 2M support, 2M/4M references, the same panels and six budgets. Protected evaluation stayed closed. Models, heads, coordinates and request packages are saved. The queue is closed and the service inactive. No commits or pushes.
