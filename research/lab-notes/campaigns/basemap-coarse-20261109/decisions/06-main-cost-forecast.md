# P2 measured-cost forecast

November 08, 2026, 08:18 PM EST. Cost-only decision; scientific admission is still pending.

All eight complete 32,768-update probes are retained. Their final 8,192-update rates and measured fixed overhead select **294,912 updates**, the largest admissible common multiple of 32,768. The full eight-fit prediction is **2.849045 GPU-stage hours**, including the registered 20% multiplier. The next multiple fails the 3-hour main-fit allowance. Already paid GPU-stage time at the forecast snapshot was 0.315766 hours; consumer and routing/adaptive reserves are 0.5 and 1.5 hours. Their planning total is 5.164811 hours, below 7.5.

| Dataset / recipe | Probe GPU stage (s) | Steady ms/update | Main prediction (s) | Main maximum (s) |
| --- | ---: | ---: | ---: | ---: |
| openalex/S8_MSE_PB | 52.125 | 1.346332 | 482.478 | 603 |
| monet/S8_MSE_PB | 50.131 | 1.373969 | 492.330 | 613 |
| openalex/S8_RANK_PB | 70.189 | 2.197203 | 782.562 | 903 |
| monet/S8_RANK_PB | 72.197 | 2.216559 | 791.398 | 912 |
| openalex/S34_MSE_PB | 134.333 | 3.920702 | 1393.896 | 1514 |
| monet/S34_MSE_PB | 134.344 | 3.926032 | 1394.727 | 1515 |
| openalex/S34_RANK_PB | 208.504 | 6.934571 | 2460.282 | 2581 |
| monet/S34_RANK_PB | 210.516 | 6.927606 | 2458.887 | 2579 |

Each maximum adds 120 seconds to the rounded-up prediction. With projection/serving bounds of 180/60 seconds per fit, the entire main roster admits at most 3.650000 GPU-stage hours. An overrun requires investigation and a written reforecast. These bounds do not override the campaign's 8-hour GPU or 40-core-hour CPU ceilings.

The horizon answers a remaining uncertainty: the short probes do not establish whether their recall losses are caused by insufficient optimization. Both sizes and both losses stay in the longer comparison, with full paired short-versus-long contrasts. The cosine schedule stretches and the fixed calibration rule is reapplied at the new warmup trajectory, so this is a training-recipe contrast, not isolated extra updates.

Exact scalar inputs and accounting snapshot: `gsv:/data2/latent-basemap-research/coarse-20261109/reports/probes/cost-forecast.json`. [Registration](../registrations/main-v1.md) and [exact roster](../registrations/main-roster-v1.json) must pass independent review, and P1 claims must be reviewed and locally committed, before any main GPU task launches.
