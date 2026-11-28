# Coarse basemap campaign

Complete. The unchanged 14.19 MB global 3D package is strongest by exposed common coarse utility. The CPU measurement selected the larger global 3D target; no new recipe beats it on all primary metrics across both sources and reference tiers. Measured use: 6.431774 fitting hours, 7.146493 total GPU-stage hours and 11.013777 CPU-core hours.

[Morning summary](morning-summary.md) contains point estimates and intervals, request bytes/latency, measured EST times, failures and local commit hashes. [Request packages](/data2/latent-basemap-research/coarse-20261109/reports/request-packages.json) binds the selected artifacts. [Execution ledger](experiments/execution-ledger.csv) records every numerical task.

- [M1: existing maps and target selection](experiments/measurement-interpretation.md).
- [P1: short size/loss probes](experiments/probes-interpretation.md) and [P2: longer fits](experiments/main-interpretation.md).
- [R1: hard routing, blending and global](experiments/routing-interpretation.md).
- [E1: unchanged global export and repair](experiments/existing-interpretation.md).
- [D1: coordinate generalization](experiments/coordinate-diagnostic-learning.md) and [D2: source-pair generalization](experiments/relations-interpretation.md).
- [A1: residual architecture](experiments/architecture-probes-interpretation.md), [A2: residual length/loss](experiments/residual-followup-interpretation.md), [A3: full pair bank](experiments/pair-bank-probes-interpretation.md), [A4: full-bank horizon](experiments/pair-bank-horizon-interpretation.md).
- [W0: training-only alignment](experiments/warm-alignment-learning.md), [W1: warm loss/dose](experiments/warm-probes-interpretation.md), [W2: coordinate anchors](experiments/warm-anchor-interpretation.md), [W3: positive scale](experiments/pair-scale-interpretation.md).
- [C0: persistence, figures and CPU requests](experiments/closure-learning.md).
- [Fitting completion and measured remaining-budget forecast](decisions/21-fit-budget-closure.md).

Reusable modules and their request API are in [latent-basemap](/home/enjalot/code/latent-basemap/basemap/coarse/README.md), branch `basemap-coarse-20261109`. Campaign runtime contains only the thin driver. Artifacts are in `/data2/latent-basemap-research/coarse-20261109/`.

Both sources, at least 2M direct support, 2M/4M references and the original panels/six budgets were retained. All 42 new fits preserve models, heads and coordinates. Independent review covers registrations and scalar claims; numerical checks remain root-owned. Sealed rows 255000+, confirmation sets and predecessor reserves stayed closed. Local own-file commits only; no push.
