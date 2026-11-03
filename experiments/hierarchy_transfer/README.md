# Hierarchy transfer campaign

**Research complete — October 19, 2026.** All experiments and report audits
finished at 11:46 UTC; final figure review and execution closure followed by
11:49 UTC, ahead of the original 13:58:40 UTC (**9:58:40 a.m. EDT**) deadline.

The campaign tests corpus-level 2D/3D basemaps trained from subsets, with seam
repair, explicit zoom policies, cross-dataset transfer and full recipe costs.
Eight representations from five corpus families are covered. The stronger-parent
experiment's main, retained and million-reference comparisons are audited and
reviewed. All owned workers and the admission queue have exited.

[Measured recipe and current plan](../../../latent-labs/guides/plan-hierarchy-transfer.md) ·
[Complete research notebook](../../../latent-labs/logs/process/2026-10-18_hierarchy-transfer.md) ·
[Contract](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/contract.json) ·
[Latest checkpoint](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/progress.json).

## Findings that matter for construction

B15/B250/B2000 measure how many of the 15 nearest source neighbors are recovered
among 15/250/2,000 map candidates. Differences below are percentage points (pp).
These candidate budgets approximate different levels of detail; continuous
camera zoom has not been evaluated.

- **Place new points in raw local fit coordinates, then align.** Changing the
  insertion frame can undo local fidelity. The frame factorial identifies
  pre-insertion scaling as consistently harmful across the tested representations.
- **Uniform support remains the default.** Larger support improves tight-neighbor
  recall; longer fitting at fixed support primarily helps broader neighborhoods.
  Better farthest-point coverage does not imply better map recall.
- **Local views help detail, but exclude true neighbors.** At 1M references,
  64 regions beat 16 regions at B15 in all eight core cases (+1.27–3.21 pp).
  Routing alone does not reproduce that gain. Broad local recall is bounded by
  the source neighbors admitted to each view.
- **Zoom policy depends on reference population.** A 64→16→parent policy gains
  B250 recall over flat563 in all eight million-reference cases (+2.96–6.96 pp),
  whereas seven main-panel intervals are negative and one crosses zero. The
  later switch still loses recall for 3.66–9.96% of wide-panel queries.
- **Overlap recovers coverage but adds competition.** Targeted secondary views
  hurt B15 in all eight cases and improve B250 over exclusive 64-region views
  in all eight. Targeting beats count-matched shuffling at broader budgets. A
  fixed policy that adds context at B250 still loses to the parent at B250 in
  every case, and the later transition loses recall for up to 16.4% of queries.
- **More parent training gives selective gains.** On the main panel, all eight
  B15 intervals cross zero versus the previous hierarchy. The new policy gains
  B15 over flat563 by +4.40–7.17 pp, while DINO 3D still loses B250/B2000.
  At 1M references, all eight B15 intervals again cross zero versus the previous
  hierarchy. Gains over flat563 are +3.86–5.58 pp, with all broader intervals
  crossing zero. This does not establish broad equivalence or noninferiority.
- **Retained OpenAlex remains the relevant challenge.** On 217,782 common
  references, the latest policy is −2.52/+0.36 pp at B15 in 2D/3D (the 3D interval
  crosses zero) and −5.20/−3.60 pp at B2000 (both intervals negative). The longer
  parent improves 2D B2000 by +1.23 pp over our previous hierarchy, leaving a
  substantial retained-map gap. Historical retained work is incompletely known.

The retained baseline is our earlier selected recipe, with 2M-trained neural
heads and 4M refined support; its 2D version includes the confirmed local blend.
The final hierarchy uses 262K training points. This is a practical quality
comparison with different training histories. The [earlier report](../hierarchy/README.md)
separately compares our selected recipe with the supplied 2D atlas. The previously
selected OpenAlex recipe remains the build candidate.

**Fresh confirmation promoted no recipe.** All 536 specified comparisons and 76
candidate decisions are audited: 70 fail at least one guard, six remain unresolved.
Resource ceilings and the fresh study's transition guards pass. Fidelity losses,
cohort losses and broad-budget uncertainty remain. Later experiments using exposed
queries do not replace this outcome.
The complete plan gives effect sizes, geometry profiles and practical steps.

## Evidence index

| Study | Complete evidence | Scope |
| --- | --- | --- |
| Original intervention matrix | [6,888 original comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/mechanism-evidence-matrix-v11/summary.json) | All original families; support, seam, frame, blending, geometry and transfer controls. |
| Fresh confirmation | [536 comparisons and 76 decisions](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/final-fresh-findings-v2.json) | Separate fresh families, full lifecycle costs, all eight figures reviewed. |
| Confidence-gated blend | [624 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/confidence-blend-findings-v1.json) | Exposed queries; paired weighting controls. |
| Matched model responses | [128 interactions](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/paired-response-findings-v1.json) | Same item identities; representation bundle, not architecture causality. |
| Main 16→64 depth | [256 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-resolution-findings-v1.json) | 262K references; matched local work and flat controls. |
| Wide 16→64 depth | [320 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-findings-v1.json) | 1M references; same fits and query positions. |
| Secondary views | [192 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-findings-v1.json) | Fixed positions; matched copies/counts; competition accounting. |
| Retained OpenAlex depth | [64 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-retained-findings-v1.json) | Common reference identity; recomputed source truth. |
| Dense budget curves | [1,152 means / 1,536 differences / 576 fraction responses](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-zoom-curve-findings-v1.json) | Descriptive only; no new intervals, chosen threshold or continuous zoom. |
| Context at B250 | [16 new comparisons; 64 display cells](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-context-zoom-findings-v1.json) | Other cells inherit original families or are exact identities. |
| Stronger parent, main panel | [192 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-main-findings-v1.json) | Whole audit and four figures reviewed; 563N hierarchy versus flat563. |
| Stronger parent, retained OpenAlex | [24 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-retained-findings-v1.json) | Whole audit and three figures reviewed; historical retained work unknown. |
| Stronger parent, million references | [240 comparisons](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-wide-findings-v1.json) | Whole audit and four figures reviewed; original 30-comparison case families. |

All completed late studies have whole independent audits, complete source-row
checks and original-resolution figure review. The counts above are provenance,
not pooled statistical power. Figures and original CSVs live beside each
study's audit/report summaries.
[Complete bound evidence index](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-final-evidence-index-v1.json):
13 evidence groups, 9,480 original comparison records and 54 reviewed figures.
Descriptive curves and construction identities retain their stated scope.

Start by comparing the same depth policy on the
[262K reference panel](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-resolution-report-v1/depth-policy.png)
and the [1M reference panel](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-report-v1/depth-wide-policy.png).
Then inspect the [latest retained-OpenAlex comparison](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-retained-report-v3/depth-backbone-retained-retained.png)
and [individual wide-panel transition losses](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-wide-report-v1/depth-wide-transitions.png).
Each figure retains its original study's comparison family. The population
comparison and retained baseline are necessary to interpret the local gains.

## Execution and recovery

Code releases are frozen with filename→SHA256 manifests. Immutable tasks are
admitted through `campaign-queue-v3` and `task-registry-v1`; current queue state is
`campaign-queue-v3/progress.json`. Backbone fitting and placement use `code-v137`;
evaluation and reporting use the qualified lossless-storage successor, `code-v138`.
The retained coverage caption is corrected in `code-v139`; its other figures and
source rows are unchanged hardlinks to the original report.

The production DAG is main fit/placement→main evaluation/audit/report, plus
wide placement/evaluation/audit/report and common-retained evaluation/audit/report.
The whole main audit is required before the wide and retained audits close.
Source accuracy, full fit replay, raw placement replay, geometric witnesses,
cohort statistics and cost ancestry are checked independently. Quality is
interpreted only after all cases in a population pass their audit. All final fits
finished at 10:42 UTC. Million-reference placement completed at 11:41 UTC,
followed by all 240 comparisons, the whole audit and report. Independent final
inspection rehashed 9,202 bindings and verified every original figure row.

The completed curve report originally stopped at its 0.03 GiB artifact guard.
Its successor preserves the exact figures via hardlinks and revalidates all rows
under an explicit 0.035 GiB allowance. The failure remains preserved. Backbone
qualification also caught post-fit alignment differences around 1e−16 between
package stacks. Its explicit amendment preserves bit-exact raw fit and placement
checks, and bounds alignment metadata/coordinates at 1e−13/1e−12 absolute error.
The observed maximum aligned-coordinate error is 3.55e−15.
[Resource amendment](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-closeout-resource-amendment-v1.json) ·
[Alignment amendment](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-alignment-amendment-v1.json).

Before evaluation, measured placement sizes showed that uncompressed bootstrap
arrays would leave too little room for audits and figures. The original pending
evaluation tasks were preserved and replaced by successors that save every draw
as lossless gzip-compressed NPY. Qualification round-tripped 8.64 million float64
values and matched the full original inference record exactly, with about 47 MiB
saved on representative completed arrays. This changes storage only.
[Storage amendment](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-amendment-v1.json) ·
[Qualification](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/depth-backbone-storage-qualification-inspection-v1.json).

Campaign limits: 26 CPUs / 96 GiB reserved RAM, at least 16 GiB available RAM,
GPU memory below 30 GB and both leases held, 80 GiB campaign artifacts, and
150 GiB free on each data volume. The backbone study has 0.28 GiB allocated;
100 MiB was reserved for closure. The [execution audit](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-execution-closeout-v1.json)
checks all 342 immutable task registrations, 118 releases and 17,084 source-file
hashes. All 327 launched studies are terminal; no owned worker or GPU lease remains.
Physical campaign artifacts occupy 79.87 GiB, with about 254.59/313.91 GiB free
on the data volumes. Historical failed/superseded tasks remain explicitly
[dispositioned](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/campaign-task-dispositions-v1.json).
The idle queue's generic interruption label records a deliberate
[administrative shutdown](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/queue-shutdown-v1/summary.json)
after all scientific work completed.

Full 125M projection, continuous camera-zoom quality, title-only metadata exports,
representative cluster labels and external search integration remain outside
what this campaign has validated.
[Coordinate payload budget](/data/latent-basemap/sandbox/hierarchy-transfer-20261018/corpus-coordinate-storage-budget-v1.json).
