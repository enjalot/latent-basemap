# What population and resolution do the existing 2D maps support?

[Full six-budget profiles](operating-range-2d.csv) · [Descriptive recovery contours](operating-range-contours.csv) · [Figure](figures/retained2d-operating-range.svg)

These are all 60 retained density profiles, not newly trained results. Each map is frozen as reference size grows. Training support and mapped population remain separate axes. Clean references exclude the reserved training-family union; serving references can include training members. All results use the same 1,024 fixed development queries and the registered CPU arithmetic path.

The table gives the largest measured clean population for each model. B250 is source 15 recovery among 250 map neighbors; fraction 0.1% uses a neighborhood that grows with the population. The second measure can remain high while fixed-budget detail collapses; it does not establish globally faithful semantics or topology.

| Space / training support / width | Parameters | Largest clean R | B250 %, 95% CI | B2000 % | 0.1% budget recovery % | Zero B15 % |
|---|---|---|---|---|---|---|
| monet / 1,000,000 / 1024 | 3,545,346 | 69,722,800 | 5.13 [4.61,5.64] | 26.67 | 81.07 | 94.82 |
| monet / 1,000,000 / 2048 | 12,595,714 | 69,722,800 | 6.37 [5.79,6.97] | 29.56 | 81.63 | 93.26 |
| monet / 4,000,000 / 1024 | 3,545,346 | 69,722,800 | 5.83 [5.21,6.45] | 28.22 | 85.10 | 94.34 |
| monet / 4,000,000 / 2048 | 12,595,714 | 69,722,800 | 6.73 [6.04,7.43] | 31.18 | 86.00 | 94.04 |
| openalex / 1,000,000 / 1024 | 3,545,346 | 6,275,644 | 8.17 [7.33,9.02] | 33.85 | 54.11 | 92.87 |
| openalex / 1,000,000 / 2048 | 12,595,714 | 6,275,644 | 8.91 [7.99,9.84] | 36.18 | 54.49 | 90.62 |
| openalex / 4,000,000 / 1024 | 3,545,346 | 6,275,644 | 9.01 [8.18,9.84] | 38.67 | 59.27 | 92.09 |
| openalex / 4,000,000 / 2048 | 12,595,714 | 6,275,644 | 12.19 [11.15,13.27] | 42.86 | 61.69 | 87.70 |

The contour CSV reports 25/50/75/90% recovery levels without fitting a new gate. It lists the largest **tested** reference tier reaching each level by mean and by marginal interval lower bound, and retains every crossing. It does not interpolate, establish a universal maximum population, or supply simultaneous 95% coverage across models and thresholds.

**Validity:** Retained exact role, source/model and numerical contracts. **Mechanism:** Separates larger training support, larger network and denser competitors; current versus fixed 1M targets remain in the full CSV. **Utility:** Fine-detail loss and larger-neighborhood retention must be read with tails, coverage, density, cost and the separate broad-geometry panel. **Promotion:** Not assessed.

**What did we test?** Reorganized the completed 2D evidence around population and resolution. **What changed?** Presentation and an explicit operating-range table, not measurements or thresholds. **What did we learn?** A fixed map can retain source-neighborhood information at larger candidate fractions while losing practical fixed-budget detail. **How certain?** Conditional query-family intervals for these models and populations; no independent-fit/draw guarantee. **Unanswered:** Whether native 3D, selection or sampling extends either range. **Distinguishing observation:** Their matched profiles at the same reference tiers and explicit resolution budgets.
