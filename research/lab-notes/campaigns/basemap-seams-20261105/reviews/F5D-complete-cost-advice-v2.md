F5D cost advice v2 — narrow scope update

The revised price is internally consistent: **7,529 task CPU / 1,332 GPU-stage seconds**, plus **900 CPU / 300 GPU reserve**, giving **8,429 CPU / 1,632 GPU-stage seconds**. This fits the proposed 9,000 CPU / 1,800 GPU study ceilings, with 571 CPU / 168 GPU slack inside them. This is a prospective forecast, not admission or a new numerical measurement.

The exact proposal is [F5D-proposal-v1.json](../registrations/F5D-proposal-v1.json), SHA f3a3c754e4bc7d654e771bcbfc67bc7a4411697a2a629edb277486bb56ccd2e1. The [prior advice](F5D-complete-cost-advice-v1.json) remains the basis for native-fit, projection and uncached rank-cost transfer; only the following prices and scope details change.

| Work | Task CPU seconds | GPU-stage seconds |
| --- | ---: | ---: |
| Two combined native-fit/frame jobs | 480 | 0 |
| Teacher projections | 1,092 | 1,092 |
| Sixteen new 2D profiles | 4,157 | 0 |
| Two source quality jobs | 960 | 0 |
| Geometry summaries | 360 | 0 |
| Four source×dimension fresh-serving jobs | 240 | 240 |
| Complete summary and figures | 240 | 0 |
| Task total | 7,529 | 1,332 |
| Reserve | 900 | 300 |
| Complete forecast | 8,429 | 1,632 |

The quality jobs remain 960 CPU seconds in total. Each now includes 28 contrasts: the earlier 20 plus eight 4M−2M density contrasts. Both sources give **56 contrasts**, using the same 32 logical profiles and paired family draws. No additional ranking is introduced. These density differences combine changed current truth sets, competition and proportional budgets; they do not isolate competitor pressure or show movement of an existing point function.

The four fresh-serving jobs now mean **source×dimension**, with both levels returned per request, at 60 seconds each. This explicitly covers 2D and corrected 3D. Native fits and frames combine into two 240-second jobs. Relative to v1, the task CPU rises by 140 seconds, the CPU reserve by 300, task GPU by 120 and GPU reserve by 120. Expanded consumer/serving bounds remain forecasts; the source review is separate and no implementation is pre-certified here.

At **2026-11-06T07:31:51.014337+00:00**, 51 F5R tasks were complete and 191 retained their full bounds: **33,403 CPU / 864 GPU-stage seconds**. Global paid resources were **170763.600628 CPU / 25528.469508 GPU-stage seconds**. After those full remaining bounds, F5R's 2,000 CPU reserve and the original 1,800 CPU / 300 GPU closeout, available headroom was **8,033.399372 CPU / 12,907.530492 GPU-stage seconds**.

Thus the revised 8,429 CPU forecast was still short **395.600628 seconds**; reserving the full 9,000 ceiling was short **966.600628 seconds**. GPU capacity was sufficient. No future savings or credit for partially executed active jobs is assumed. The dated status bytes were unchanged during the scan, and completed receipts after the cutoff were not credited.

The manager's fresh admission check should use paid actuals plus **all unfinished F5R full bounds**, its reserve, the complete chosen F5D allocation and closeout. F5D's 900/300 reserve is already inside both its forecast and proposed ceilings. The initial F5R 46,000 study limit must not be added again to already charged completed work; it remains a limit, and any later repricing still needs global capacity. This record does not perform or authorize admission.

All original deadlines remain unchanged. No student fits, new ranks, new measurements or roster reductions were introduced. Actual incremental review/publication CPU—including a status-schema error and a truncated metadata return—is charged once in accounting/F5D-complete-cost-advice-v2.json. Prior reviews are excluded. Tool/model overhead, pre-meter startup and the final accounting-write tail remain unmetered, not zero.
