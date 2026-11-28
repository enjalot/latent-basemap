# Next investments after the overnight studies

These are proposals for the next batch, not additional experiments admitted
tonight. They follow the completed [E1](experiments/E1-learning.md) and
[E2](experiments/E2-learning.md) investigations. Each needs a new identity,
an exact roster and a measured complete-path forecast before execution.
Keep both datasets, at least 2M support, and the 2M/4M reference comparison.
Continue testing mechanisms across datasets before investing in replication
or promotion.

## 1. Can the useful 3D local maps be aligned without losing their detail?

The 3D fuzzy heads improve B15 over the restricted overview on both sources
at unchanged coverage. Their raw chart disagreement near window boundaries
is large: mean 50.84 overview units on OpenAlex and 215.81 on MONET, versus
root RMS scales of 12.77 and 25.17. This is alternate-window disagreement
in a seam band, not an observed trajectory crossing an exact boundary.
Translation, orientation, scale and second-window extrapolation all remain
possible causes. We have not established incompatible intrinsic geometry.

Start with a CPU diagnostic using the saved coordinates. Fit rigid chart
transforms on the exposed calibration panel, then assess residual seam
disagreement on the exposed development panel. Preserve the routing and
within-chart rankings; register the residual measures and eligible window
pairs before fitting. A separately specified uniform-scale extension can
test scale mismatch. Sparse calibration overlap must be reported rather
than silently dropping difficult boundaries or fitting on evaluation rows.

**Discriminating observation:** a large reduction in held-out disagreement
with unchanged local retrieval would identify chart-frame mismatch as a
removable component. Persistent residuals would motivate shared overlap
training, anchored local maps, or a continuity objective. Blending would be
a new map and would require its own quality, movement and arrival evaluation.
Alignment alone cannot recover neighbors outside the allowed windows.

Two-window union coverage rises from 82.764% to 88.924% on OpenAlex and from
93.766% to 95.586% on MONET at 2M. These are coverage opportunities, not
measured overlap-layout gains. They help prioritize overlap separately from
chart alignment.

## 2. Does the ranking objective target the wrong neighborhood scale?

Neither tested 2D objective establishes the registered benefit across both
sources. Yet ranking is not uniformly worse: at 2M, the 3D ranking head loses
to the fuzzy head by 1.606 and 3.730 B15 points on OpenAlex and MONET, while
gaining 4.110 [3.768, 4.460] and 2.428 [2.126, 2.738] points at the 1% budget.
Its high training pair-order accuracy comes mostly from uniform negatives;
it is not a test of fine-neighbor ordering on unseen queries.

First freeze a diagnostic set of source-near, hard in-window and uniform
pairs on the exposed calibration panel. Comparing order errors across those
scales can test the mismatch explanation using the saved models before a
new training investment.

Then test one changed sampling/objective hypothesis: emphasize source-neighbor
order at the scale of the target neighborhood, with a registered harder
negative law, while retaining the current features, head capacity, windows,
and matched event/work accounting. Keep the current fuzzy and ranking
artifacts as explicit baselines, with any changed event law named as part of
the treatment. Measure fine-order diagnostics and the full budget curve,
not only B15. Target construction and hard-negative selection have real
costs and must be forecast before admission.

**Discriminating observation:** improved fine-order accuracy accompanied by
tight-budget recovery would support objective-scale mismatch. Better order
accuracy without map recovery would leave geometry, optimization and
capacity open. A separate capacity or window-granularity comparison would
then need matched exposure controls: equal updates across differently sized
windows do not imply equal examples or edges seen per point. Repeating the
unchanged recipe for longer would answer a narrower optimization question.

## 3. Is E2's gain due to the mixer or to decoder allocation?

O6−M256 on shared frozen inputs reaches +0.994 B15 points [0.762, 1.227] on
MONET and +0.368 [0.220, 0.518] on OpenAlex. Only MONET clears the unchanged
0.5-point benefit margin. Parameter counts match, but the downstream decoder
width differs substantially and O6 updates cost about 2.1–2.25 times M256.
This is evidence about complete head designs conditional on fixed inputs.

Use a small mixer-by-decoder-width factorial with common decoder widths
across the operator and MLP treatments. Report parameter count and measured
compute as separate covariates rather than pretending either is held fixed
when it is not. Retain the count-matched artifacts as a reference. If the
operator effect survives common decoder allocations, a later matched
frozen/joint contrast can test representation-training interaction at the
same support and horizon. The historical M3 result is not that control.

**Discriminating observation:** a persistent operator effect across common
decoder widths would support a mixer contribution; a gain that tracks decoder
allocation would support capacity allocation. Neither outcome rejects all
operator architectures or establishes universal superiority.

## Cost and lower-priority work

Tonight's measured study totals are useful anchors: E1 used 1.008 GPU-stage
hours and 2.109 CPU-core hours; E2 used 3.526 GPU-stage hours and 5.339
CPU-core hours. Shared features, role preparation and source truth are
charged once under E2. These are observed costs for the completed rosters,
not forecasts for changed objectives, new targets or joint training. Reuse
saved evidence for the first alignment diagnostic and qualify every larger
comparison before admitting it.

The [M4 note](experiments/M4-inherited-decomposition.md) proposes pairwise
view-preference training as a selector test; its existing decomposition is
smaller and OpenAlex-only, so it does not establish a two-source 2M result.
P2 remains a separate cost question. Its overnight filler condition never
occurred, and it received no new quality evidence. Neither needs to displace
the three mechanism questions above merely because budget remained.

All present intervals are conditional on exposed development families and
one fitted realization. These proposals preserve the sealed and confirmation
roles. No next-batch roster or promotion claim is registered by this document.
