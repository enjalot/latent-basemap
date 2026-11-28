# P4: why did the bottleneck residual leave neighborhood geometry unchanged?

**Independent scientific review complete, November 1, 2026.** The joint-feedback and stopped-feedback arms both learned an almost constant translation at the residual displacement limit. Their latent codes continued learning, but the saturated display path supplied essentially no late gradient. This explains the near-parent retrieval geometry in this tested recipe. It does not establish that joint feedback or bottlenecks are generally ineffective.

We compared joint feedback **J**, stopped display-to-code feedback **C**, and the full-input display control **R_HX** on MONET. The native 3D A4M width1024 parent stays frozen. Each arm completed its registered1,024 warm updates and161,551 residual updates;80,000 states remain available. The new fitting support is1M, with an inherited4M parent. This is an exposed development comparison on4,096 query families and nested65,536/262,144 clean references. It is neither fresh confirmation nor the mandatory1M/4M density comparison.

| Final contrast | B15 change at262,144 references | Heldout relation-error change |
|---|---:|---:|
| J minus C |0.000 pp [0.000,0.000]|approximately0%|
| R_HX minus parent |+0.640 pp [−0.069,+1.349]|−6.11% [−7.39%,−4.83%]|

Intervals use the registered simultaneous allocation across20 absolute and20 relative blocks, each with65,536 shared query-family draws. They condition on this fit, support and exposed query population; they do not measure training-seed uncertainty. J–C meets neither its separate0.5 pp useful-recall planning signal nor its10% relation-error signal. R_HX's primary B15 interval crosses zero, and the relation-error reduction is below10%. These signals are not a retrospectively invented composite promotion gate.

![Complete P4 quality profiles](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/complete-report-v1/retained/p4-complete-profiles.png)

The strongest mechanism observation comes from saved coordinates and the original training observer. On all4,096 exposed query rows, J/C displacements are approximately(−10.187775,−10.187775,−10.187775), with RMS17.645743 against the frozen17.645744 radius. Removing that common translation leaves only about7.2e−7 RMS. Absolute movement is large; neighborhood geometry barely changes. J's half/full query coordinates are byte-identical.

By both80,000 and161,551, every sampled display-logit component exceeds absolute3 and every calibration row nearly reaches the cap. Final J has zero display gradients in80/80 fixed-pack encoder checks and zero display-interface Jacobians on16/16 inspected rows. Its latent gradients, code Jacobians and actual encoder updates remain nonzero. No distinct-input code/output collision appears on the16,384 calibration rows. The appropriate explanation is a saturated display path, not a collapsed code. The observer does not locate the saturation onset, and the inherited650,874-step learning-rate schedule was still active at this shorter registered endpoint.

R_HX retains nonconstant deformation and active display gradients. Its relation-error improvement is a useful limited finding, with mixed application effects: at the primary tier the95th-percentile budget for10% recovery worsens225→240, while90% recovery improves97,441→93,997; the75%-recovery99th percentile worsens137,913→151,728. All six budgets, coverage, zero-recovery tails, density behavior, frozen cohorts, collision and movement measurements are retained. A global improvement claim would hide these tradeoffs.

Implementation validity is supported by completed horizons, saved states, canonical coordinate parity and seven production serving checks. Those checks measure fresh-interpreter and warm placement, with uncontrolled OS cache; they do not measure disk-cold whole-catalog search. The scientific reviewer found no material registration/result-join objection, while explicitly limiting its audit to metadata joins, observer summaries and a small saved-array inspection, rather than reexecuting the full training binaries.

Application utility is therefore qualified, and promotion readiness is unestablished. J/C add movement and model work without demonstrated retrieval benefit here. R_HX improves the relation surrogate but has uncertain tight-budget gains and mixed tails. Neither result rejects an architecture family or changes a registered gate.

One bounded continuation is warranted: inspect pre-tanh decoder derivatives, tanh derivatives and output-loss derivatives on the existing0/80,000/161,551 states and frozen rows. It distinguishes an active decoder blocked by saturation from upstream decoder degeneration or an objective-gradient factor. This is a proposed read-only diagnostic, not another fit. Any changed optimization recipe needs a new experiment identity and prospective scientific review.

- [Independent review](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p4-complete-scientific-review-v1.md)
- [Bound review JSON](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reviews/p4-complete-scientific-review-v1.json)
- [Complete profiles, contrasts and artifact bindings](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/complete-report-v1/retained/findings.json)
- [Training mechanism observations](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/complete-report-v1/retained/mechanism.json)
- [Full fit and exports](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/full-fit-v1/result.json)
- [Production serving](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/production-serving-v1/result.json)
- [Figure PDF](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p4/complete-report-v1/retained/p4-complete-profiles.pdf)

All numerical paths above identify GSV artifacts. Original failures remain in the resource record; repaired consumers reused saved fits.

At publication, P4 cumulative charges are 1.440107 GPU-stage hours and 1.920196 CPU-core hours, including previous attempts. The full fitting task itself charged4,556.982585 occupied GPU seconds and4,454.983346 measured CPU seconds. These are separate from completed controls.
