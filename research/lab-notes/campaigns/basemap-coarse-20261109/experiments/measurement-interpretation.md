# M1 interpretation — choose the global 3D target

The selected coarse target is the universality width2048,3D global neural map, UC_W2048_D3, in both datasets. Its registered common utility is0.837241, versus0.830783 for width1024,3D;0.663334 for the dense16-window layout; and0.629865 for the largest compact2 coarse student. The primary students will therefore have a single3D output and no windows or fine head. A separately registered shared-parent model will test hard routing against boundary blending.

Global visibility; every metric below is a percentage of the mass-15 source-neighbor truth.

| Dataset / references | R0.1% | R1% | Tail10%, lower is better |
| --- | ---: | ---: | ---: |
| openalex / 2,000,000 | 59.608 [58.633, 60.586] | 77.287 [76.502, 78.078] | 8.470 [7.993, 8.947] |
| openalex / 4,000,000 | 62.368 [61.388, 63.346] | 79.049 [78.257, 79.854] | 7.822 [7.344, 8.299] |
| monet / 2,000,000 | 83.918 [83.089, 84.728] | 90.654 [90.034, 91.253] | 3.794 [3.436, 4.170] |
| monet / 4,000,000 | 84.712 [83.905, 85.505] | 90.910 [90.283, 91.494] | 3.730 [3.364, 4.103] |

All intervals are pointwise95% paired whole-family intervals on the4096 exposed development families, conditional on one inherited fit and exposed target selection. They are not adjusted for that selection. At2M, R0.1% equals B2000; at4M it uses4000 map neighbors. The truth remains the same mass15 nearest-source-neighbor distribution.

Relative to the dense16-window target, the selected global map raises R0.1% by13.035–16.774 percentage points and R1% by18.047–20.256 points, while reducing Tail10% by15.843–20.296 points across the four source/tier cells. Every corresponding paired interval excludes zero in the beneficial direction. Relative to compact2 P64_U8 at16 windows, the gains are25.845–29.710 points at R0.1% and18.260–19.777 at R1%, with14.764–16.266 points less tail mass. Again all corresponding intervals exclude zero. These are operational comparisons, not a causal allocation of support, dimensionality, training or architecture effects.

The3D-versus2D comparison at width2048 has positive R0.1% and favorable tail intervals in all four cells, but every R1% difference remains unresolved. At MONET4M, the2D map has the slightly higher R1% point estimate. Thus the chosen common target is not uniformly superior to every other map on every metric. Its target utility and practical broad-recall advantage over the window layouts justify this choice without turning the utility into a uniform-dominance claim.

Global maps are already lookup-free functions. The selected checkpoint is about50.4MB per source, with12,597,763 learned parameters. The width1024,3D checkpoint is already about14.2MB per source and is an important practical alternative. Saved-checkpoint bytes are not a newly audited deployment package or a new request-latency measurement. New students will report complete package bytes and measured request latency, starting near8.6MB and34.1MB; the working shipping ceiling remains35MB. A failed compression result must not hide the existing small global option.

Benchmark maps remain in the full table but cannot select the target: their training populations overlap455 OpenAlex and82 MONET development IDs/families. Their references also overlap training families, as shown in the measurement page. The universality candidates have zero development ID/family overlap and zero reference training-family overlap in the registered populations. The selected teachers have4M support, versus2M direct support for new students and existing window models; teacher exposure carries into distillation. MONET retains inherited6M PCA exposure, and upstream encoder exposure is unknown. No query panel was changed.

[All maps and paired evidence](measurement-learning.md) · [All six budgets and registered contrasts](measurement-all-metrics.csv). Post-run numerical verification and independent claims review are separate evidence; they must pass before the required local measurement commits and GPU admission.

Post-run root verification passed:96 completed tasks,zero failures,54 profiles and108 exhaustive4M rank witnesses across27 maps; inherited six-budget coordinates reproduce their prior profiles. Measured CPU-only work used2.302676core-hours through the saved snapshot; GPU-stage time is zero. Numerical tasks ranNovember 08, 2026, 07:00:28 PM EST throughNovember 08, 2026, 07:47:29 PM EST. Priority, thread limits, input authentication and finite/replay checks passed. These are implementation witnesses, not independent scientific replication.
