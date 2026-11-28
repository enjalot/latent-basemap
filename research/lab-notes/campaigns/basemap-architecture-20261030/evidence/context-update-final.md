# Final-session evidence refresh

**Captured 2026-10-30 10:35:22 UTC; published main report updated 10:20:53 UTC.** The [six-report snapshot and source SHA-256 manifest](snapshot-final/manifest.json) is a sequential, read-only capture from the independent, still active universality campaign. This is the final architecture-session context refresh, **not** that campaign's final results. No numerical artifacts were loaded or rerun. Refresh its completed report before admitting the future architecture program.

The native-support and overview-chart reports are byte-identical to the [06:45 snapshot](snapshot-0645/manifest.json); their earlier interpretation stands. Two new completed comparisons materially sharpen the architecture questions.

## Width and output dimension interact in OpenAlex

The [capacity/dimension report](snapshot-final/capacity-dimension.md) completes OpenAlex's width2048, native3D, 4M-support fit at 650,874 successful updates, with 12,597,763 parameters. Retained controls complete width1024/2048 × output2D/3D. Support, graph, seed, sampler and update schedule are fixed within source; compute and head dimension are not held constant. At the primary 1M exposed-development population:

| Contrast at 650,874 updates | B15 change, pp [95% interval] | B250 change | B2000 change |
| --- | ---: | ---: | ---: |
| Wider model in 2D | +0.751 [0.540, 0.964] | +3.839 | +1.694 |
| Wider model in 3D | +1.377 [1.107, 1.650] | +3.866 | +0.757 |
| 3D versus 2D, smaller model | +2.075 [1.851, 2.318] | +6.727 | +1.659 |
| 3D versus 2D, medium model | +2.701 [2.442, 2.975] | +6.753 | +0.721 |
| Width × dimension interaction | +0.626 [0.309, 0.955] | +0.026 [−0.678, 0.812] | −0.938 [−1.642, −0.184] |

This supplies a source-specific, endpoint-specific example of capacity helping tight recovery more in 3D, with a different broad-budget interaction. It is not a monotone improvement of every geometry property. On the separate 1,024-query density panel at 4M clean references, the current-target B15 interaction is +0.104 [−0.320, 0.521]; original-1M-target B15 interaction is +0.202 [−0.177, 0.566]. The primary interaction therefore cannot be extrapolated to a demonstrated dense-population interaction. MONET's width2048/3D fit is still pending or running, with no scientific outcome in this snapshot. No seed/support-draw replication or full-corpus capacity claim follows.

This strengthens the case for keeping internal dimension, model capacity, output dimension and reference density as separate factors. It does not identify the architecture program's learned-code routing effect: these are global 2D/3D maps, not learned high-dimensional windows.

## Arrival optimization and chart dimension combine without uniform synergy

The [arrival-objective factorial](snapshot-final/anchor-dimension.md) reuses fixed 65,536-point support, 16 source windows, exact source-top15 anchors/weights and a 2D overview. The new cell independently places arrivals in the existing 3D charts with attraction-only optimization; no chart is refitted. At 262,144 clean references:

| Source / contrast | B15 change, pp [95% interval] | B250 change | B2000 change |
| --- | ---: | ---: | ---: |
| OpenAlex: attraction versus barycenter in 3D | +2.843 [2.596, 3.104] | +4.816 | −0.562 [−0.798, −0.316] |
| MONET: attraction versus barycenter in 3D | +2.752 [2.458, 3.055] | +2.386 | −0.477 [−0.669, −0.277] |
| OpenAlex: 3D attraction versus 2D barycenter | +4.792 [4.504, 5.070] | +11.624 | +4.476 |
| MONET: 3D attraction versus 2D barycenter | +5.776 [5.423, 6.144] | +7.743 | +1.592 |
| OpenAlex: dimension × objective interaction | +0.145 [−0.109, 0.400] | −4.092 | −2.422 |
| MONET: dimension × objective interaction | −0.959 [−1.265, −0.645] | −3.722 | −0.563 |

The combination improves tight recovery relative to 2D barycenters, while its component gains are not uniformly additive. The MONET tight interaction is negative; that does not negate its positive combined effect. Absolute 3D-attraction B15 recovery is still 7.467% OpenAlex and 15.195% MONET; zero-B15 fractions are 49.902% and 29.663%. The improvement does not establish sufficient application utility.

The bounded solver hits its iteration limit for 2,872/4,096 OpenAlex and 1,732/4,096 MONET development queries. These are not converged optima. Dimension also changes inherited chart scale and fitting history. Exact original-2D fixture/statistic checks, finite-difference gradients and arrival invariance are reported as qualified; **complete insertion timing remains pending**. Source-anchor search, retained support, chart storage and serving work remain part of the system. The experiment does not solve inter-chart seams or demonstrate that a learned feed-forward operator captures the same gains.

For the architecture program, the result motivates keeping actual arrival geometry and full-value/source-access controls alongside attention or unrolled computation. Lower internal energy cannot substitute for tight and broad recovery, and whole-system timing cannot be inferred from the novel block.

## Resource and interpretation status

The [10:20 resource report](snapshot-final/resource-accounting.md) records 11.274/24 closed-stage GPU hours and 51.303/240 charged CPU-core hours; observed GPU occupancy including provisional active work is 12.028 hours. Full running reservations bring the totals to 15.058 GPU hours and 70.219 CPU-core hours. These quantities are different accounting states, not interchangeable totals. Physical allocation is 5.007/6 GiB; free space is 62.34 GiB on `/data` and 63.61 GiB on `/data2`, against 60-GiB floors. None is an architecture-program charge or a future resource reservation.

The current campaign continues to distinguish validity, mechanism, utility and promotion; preserves current versus fixed-original targets; reports broad-budget tradeoffs, bounded-optimization stops and pending cost work; and leaves incomplete MONET capacity outcomes blank. The published interpretation is on a sound track relative to the narrow-screen concern. This assessment reviews its reports, not its implementation or raw measurements, and does not approve any architecture for deployment.
