# Handoff for Basemap Universality and Capacity

**Prepared October 27, 2026. Planning only.** Use this after the current Basemap Design Space **round 2** has closed. Phase 1's October 27 closure is not sufficient. The [research plan](plan-basemap-universality-capacity-20261027.md) is the scientific specification; this document makes its execution and reporting expectations explicit.

The intended outcome is a measured answer to: **given a model's parameter count, training support and compute, which parts of an existing embedding space can it represent well enough for our downstream applications, at what corpus density, and with what limitations?** A collection of completed pilots does not answer that question.

## Prompt to give the agent after the current round

```text
Run the Basemap Universality and Capacity campaign described in:
/home/enjalot/code/latent-labs/guides/plan-basemap-universality-capacity-20261027.md

First verify that Basemap Design Space round 2 has closed, including its
workers, resource reservations and final evidence. Read its final report,
depth review and outstanding questions. Do not treat phase 1 closure as
round 2 closure. If round 2 remains active, keep this work at documentation
and read-only reconciliation until that dependency is satisfied.

Investigate sample sufficiency, draw/seed variation, model capacity,
optimization, output dimension, rare/domain coverage and reference density
as separate questions. Use existing datasets only. Preserve predecessor
protected query roles and reserves. Do not change previous gates or scores.

Use the plan's proposed resource envelope as the execution ceiling:
21 elapsed days, 420 GPU-stage hours, 6,000 CPU-core hours, and 20 GiB of
new allocated storage across the data volumes, with at least 60 GiB free
on each. Include failures and preparation in costs. The clock begins at
actual admission after predecessor closure. Calibrate runtimes and peak
storage before admitting the main roster; the allocation is a ceiling,
not a spending target. Do not launch work that cannot finish safely within
the remaining allocation. Document prospective reallocations within the
ceiling and the scientific work they preserve.

Create a stable research/campaigns/basemap-universality-capacity/ entry in
latent-labs. Keep runtime code in latent-basemap and heavy artifacts on
the data volumes. Build an immutable experiment/role registry, cost ledger
and evidence manifest. Reuse existing fits only when support, code,
initialization, work, schedule and evaluation identities actually match.

Complete U0–U8 with the depth and controls in the plan. The core includes
crossed disjoint 1M draws and fit seeds, a four-size by three-width neural
matrix on two spaces, and pinned UMAP comparisons. Keep unique supervised
records distinct from pair events and reference counts. Preserve adequate
learning curves and separate larger networks from higher-dimensional
outputs. Include the reserved 8M MONET support check before making a
sample-sufficiency claim beyond 4M. Test the rare/withheld cohorts and the
approximately 100M MONET reference population. A failure of one target or
insertion path must not block scientifically independent branches.

Judge validity, mechanism, utility and promotion separately using the
exploration evaluation framework. A flat average, a failed broad guard,
a query-only confidence interval or a short proxy fit cannot establish
universal saturation or reject an entire direction. Retain tradeoffs,
per-query tails, negative results and resource-limited questions.

Update the stable report after each meaningful result and produce a daily
learning digest with what changed our understanding, what remains uncertain
and the next discriminating comparison. I want to review the accumulated
learnings later without reconstructing them from chat or job logs.

Finish with a capacity/coverage table per model and task, draw/seed and
learning-curve figures, rare-region and full-density results, confidence
and serving costs, failed approaches and the smallest tested model meeting
each stated requirement. Replicate and confirm the central boundary where
the allocation permits. If a required comparison remains unfinished,
close operationally with a clear incomplete/resource-limited status and
its missing-cost estimate; do not call the scientific question solved.

Proceed autonomously within this scope. Do not deploy or promote a new
production map as part of this research campaign.
```

Sending that prompt later authorizes the stated execution; this planning document does not start it. The resource values are a concrete proposal and can be changed in the prompt before handoff. They are independent of the current campaign's smaller allocation.

## Required reconciliation before admission

| Item | What the receiving agent must establish |
| --- | --- |
| Predecessor | Round 2 actually closed; final targets, failures, contracts, costs and retained artifacts reconciled |
| Evidence | Historical draw geometry correction read; completed Scale Explained work/window findings incorporated |
| Scientific scope | U0–U8 cards map to questions, primary contrasts, controls and required exposure, with independent branches identified |
| Population | Existing eligible inventory supports the disjoint streams and heldout roles; full versus local pool claims are explicit |
| Measurement | Modern truth/tie/identity rules, normalized alignment and uncertainty axes are qualified |
| Capacity | Actual parameter counts, effective batches and work/latency forecasts verified before main fits |
| Resources | Current disk/compute capacity supports the next tranche; no old cache deletion or old protected-role consumption is assumed |
| Reporting | Stable report, daily journal, machine-readable capacity table and evidence manifest exist before numerical work |

## Reading order

1. [Universality and Capacity plan](plan-basemap-universality-capacity-20261027.md).
2. [Draw-study reassessment](../research/reviews/2026-10-27-basemap-draw-universality-reassessment.md) and its [source record](../research/reviews/2026-10-27-basemap-universality-source-record.json).
3. [Current Design Space entry](../research/campaigns/basemap-design-space/README.md), [round 2](../research/campaigns/basemap-design-space/round2/README.md), and [depth review](../research/campaigns/basemap-design-space/depth-review.md).
4. [Scale Explained closeout](../../latent-basemap/experiments/scale_explained_20261026/README.md) and [September full-density evidence](../logs/process/2026-09-13_autonomous-research-closeout/public-research-summary.md).
5. [Exploration evaluation framework](basemap-exploration-evaluation.md), [benchmark contract](plan-basemap-benchmark.md) and [metric review](../research/reviews/2026-10-19-basemap-benchmark-metric-review.md).

## What the owner should be able to review

The stable report should answer these questions without requiring the execution logs: How interchangeable are disjoint samples? What does increasing model size buy? What data and work are needed to realize that benefit? Which regions are missed? What changes at full density? Which application contracts are supported? Which conclusions survived replication and which remain uncertain?

Each answer links to a compact figure, the actual populations and models, and an evidence row. The journal records changes in understanding. The final capacity table names the smallest tested adequate model and the unsupported ranges; it does not extrapolate an unmeasured universal model size.
