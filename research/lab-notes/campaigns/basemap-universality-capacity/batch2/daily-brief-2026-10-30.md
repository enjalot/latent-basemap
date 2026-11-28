# Daily research brief — October 30

Updated 10:54 PM Eastern. The36-hour batch remains active until October31 at5:13a.m. [Scientific synthesis](window-synthesis.md) · [Question reports](report.md).

- **More unseen points remain the central difficulty.** Fixed maps now cover all6.28M clean OpenAlex and69.72M clean MONET references without moving old coordinates. Native3D helps both datasets, while tight recovery still declines with population. Finer windows trade visibility away; they are not a general capacity solution.
- **Depth helps learned placement, but preserves little native detail.** B15 improves0.475/0.781pp in OpenAlex/MONET with positive conditional intervals; both lower bounds miss the registered0.5pp useful margin. Broader recovery improves, while all teacher-preservation bundles fail. [Full comparison and figure](chart-resolution-depth.md).
- **Weighting redistributes precision.** Densest-quarter coordinate error falls about30%/43%; sparsest-quarter error rises32%/92%. Overall broader quality worsens. These descriptive cohort results explain a tradeoff; they do not reject every density-aware loss.
- **Smaller internal functions do not rescue precision in this recipe.** With unchanged16 visible charts, labels and updates, B2000 falls3.02/2.38pp; training/query errors worsen, internal disagreement appears and local prediction costs more. B15 changes remain unresolved. [Evidence](chart-piecewise.md).
- **Seam fixes have an overview cost.** Parent-group translations reduce cross-parent discrepancies73%/85%, while substantially increasing overview disagreement. Frames alone do not create a coherent learned hierarchy. [Tradeoff](parent-group-offsets.md).
- **Serving and insertion are distinct costs.** Full6.28M/69.72M static index builds take1.46/21.67s; singleton B15 lookup0.040/0.067ms. A512-arrival buffer makes appends cheap, but adds query overhead compared with rebuilding. All retained coordinates and exact neighbor ordering agree. [Full lookup](full-window-lookup.md) · [Updates](window-index-updates.md).

**Spending:** 22.462/24 closed GPU-stage hours and86.726/240 charged CPU-core hours; actual campaign storage5.668/6GiB. [Live charges and full reservations](resource-accounting.md). Final models, exact query arrays and scientific evidence remain after verified retirement of unused continuation states/reference caches.

**New population result:** at4M, depth retains B2000 gains4.401/3.125pp in OpenAlex/MONET; B15 gain is unresolved in OpenAlex and positive in MONET. All old coordinates remain exact. [Comparison and figure](chart-population.md).

**New failure and explanation:** direct local ordering at fixed0.01weight lowers training-pair error but worsens all three main quality budgets in both datasets. A constant-output diagnostic beats H25 under that loss in all16parents; contraction accompanies additional geometry distortion. This is a scaled-recipe failure, not rejection of neighborhood objectives. [Loss](chart-neighbor-objective.md) · [Diagnostic](chart-objective-scale.md).

**Next:** prepare a bounded training-only loss-scale continuation and an independent boundary-crossing diagnostic. Neither is admitted without its own frozen hypothesis, roles, full cost forecast and stopping rules.

**Still unresolved:** direct neighborhood-preserving learned objectives, jointly constrained learned hierarchy, missing global size/width cells, leave-group-out transfer and medium8D/16D. Earlier fixture/execution failures remain charged; no failed usefulness gate becomes a technique-family rejection. New fits stop1:13a.m., numerics4:13a.m., final closeout by5:13a.m. [Original-plan coverage](plan-progress.md).
