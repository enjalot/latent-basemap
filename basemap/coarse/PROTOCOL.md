# Coarse-map research protocol notes

This package supports lookup-free placement, coarse-map scoring and registered
experiments. Numerical inputs, panels, budgets and artifact destinations are
supplied in JSON; campaign records do not supply importable implementation code.

The request function consumes an already prepared 768-dimensional vector. Its
package contains network weights, an isotropic coordinate frame and, for gated
models, a frozen learned router. It needs no source vectors, neighbor index,
root lookup table or layout at request time. Encoder/PCA preparation and the
Python/PyTorch runtime are outside the model package byte count.

```python
from basemap.coarse.packaging import CoarseMap

mapping = CoarseMap("package.pt", device="cpu", routing="hard")
coordinates = mapping.place(canonical_vectors)  # float32 [n, 2 or 3]
```

`CoarseStudent` in `models` has one global coordinate output, or a shared body
with 16 coarse parent outputs and the frozen classifier. It has no fine head.
Its default body has two GELU hidden layers. An explicit `architecture="residual"`
uses a ReLU bottleneck body with two additive residual blocks, preserving the
historical global model's feature structure. This is an option for separately
registered comparisons; it does not change existing package configurations.
Gated placement supports hard routing or a top-two blend when the parent-score
gap is at most log(3). Exact score ties prefer the lower parent ID. Training
assigns each endpoint to its own learned hard parent; a blended runner-up head
can therefore extrapolate outside the points that directly supervised it.
`routing.routing_exposure` uses the same classifier arithmetic to count boundary
rows in every query panel and complete training/reference prefix. These are
descriptive counts, not a conditional quality comparison. Its post-run audit
checks saved masks, denominators and unchanged nonboundary query coordinates.

Training is in `training`: coordinate MSE, or MSE plus a source-neighbor
log-distance-ratio objective. `prepare_pairs` searches only the registered
training support and persists the registered anchor/endpoint graph. An explicit
`prefix_graph_binding` preserves every old anchor and endpoint while appending
the remaining training anchors in a registered order. A separate calibration
bank can hold the initial gradient-based loss coefficient fixed across a bank
coverage comparison. These options require their own registrations; defaults
preserve the original sampled-bank recipe. Post-run checks verify full anchor
coverage, exact frozen-prefix arrays and, when requested, identical initial
gradient calibration to a named control. `projection`
materializes A-only target frames, all requested coordinate arrays and serving
measurements. `trials` scores and verifies completed fits, then writes paired
reports. Models, heads, restart state and request packages are separate artifacts.
Registered warm starts use a bound model with the same configuration. They retain
its raw output head and request frame, converting predictions into the fixed
teacher frame only inside the training loss. Initial tensors and request frame
are checked against the source after fitting; inherited support and updates are
reported separately from new optimization. Ranking fits also retain `warmup.pt`
for comparisons that require exact coordinate-only warmup equality.
`alignment` can construct a fixed orthogonal loss-space transform using only
registered training coordinates. It preserves the initial request function and
does not ship the alignment with the package. Its source bindings, FP64 fit and
FP32 cast are verified after execution. An explicit ranking-weight multiplier
supports registered dose comparisons; calibration records retain the base and
effective coefficient, and matched-control audits check the declared ratio.
`existing.export_global` remaps a historical residual checkpoint into the same
request package without fitting or changing tensor values. Its audit distinguishes
unchanged weights from numerical differences between CPU and CUDA coordinate
realizations. Historical updates and support remain inherited exposure.
`source_realization` can replay the original historical checkpoint under the
package's CUDA batch policy. The export audit then checks exact source/export
agreement under matched execution and separately records any historical CPU
discrepancy, without widening a failed cross-backend tolerance.

`forecast.probe_cost` separates the final 8,192-update rate from fixed fit
overhead. `forecast.main_horizon` applies the registered 20% cost margin and
reserves before choosing a common horizon. A `cost_report` CPU queue task saves
that calculation and its accounting snapshot; it does not admit new fits.
`evidence.scalar_packet` creates a claims-review packet from named scalar fields
after the saved model and coordinate audits pass. Its request metadata whitelist
omits calibration output coordinates and other arrays; independent claim review
does not substitute for numerical implementation verification.
`diagnostics.coordinate_generalization` compares saved student/target coordinates
in a fixed normalized frame, with full-support/reference means and paired query
family intervals. Its ratio policy preserves point estimates and reports an
undefined interval if any bootstrap denominator is zero; it never drops draws.
`relations` constructs registered offline source pairs and measures the same
surrogate on saved training/query/reference coordinates. It distinguishes FP32
graph selection from FP64 loss readout and retains population differences; its
evaluation graph is never available to fitting or request-time placement.

`scoring.score_coordinates` measures recovered truth mass at the six established
budgets plus 10%, including fractional distance ties and stable-ID self
exclusion. `rank` supplies exact FP64 box ranks from saved FP32 map coordinates;
`inverse` finds the first integer budget recovering 90% of truth mass. `protocol`
authenticates source-truth CSR records. `paired_intervals` uses paired whole
query-family bootstrap draws. `measurement`, `reports` and `verification`
compare existing maps, reconcile training exposure and perform post-run
arithmetic and replay witnesses. The default research protocol is intentionally
explicit; these are not generic statistical confidence guarantees.

The thin campaign driver invokes:

```sh
python -m basemap.coarse.controller /absolute/path/controller-config.json
```

The configuration binds artifact root, record directory, the owner's coordination
file and Python executable. A durable JSON queue has independent CPU workers and
one GPU worker, receipts, cgroup CPU accounting, GPU child-lifetime accounting and
storage guards. Start it under `systemd-run --user` with `Nice=19`, an affinity of
at most eight cores, single-thread BLAS/OMP/Numba and the campaign's approved
limits. GPU tasks additionally require the committed measurement gate and an
exclusive `basemap.run_controller.GpuLease`. Review and admission are external
scientific decisions, not inferred by the trainer. A task exiting successfully
still requires the prescribed post-run verification and claims review.

The request subprocess audit denies other `/data` and `/data2` file opens and
checks fixed calibration rows in batches, reverse order, duplicate requests and
singletons. Reported CUDA latency includes host transfer and coordinate-frame
conversion. It excludes upstream embedding preparation; CPU service latency is
not inferred from a GPU measurement. No import automatically launches training.

`figures.coarse_comparison` renders standalone SVG/PNG comparisons from named,
hash-bound scalar reports. It opens no source vectors or coordinate arrays and
performs no new estimation. Saved plotting scalars retain each report binding.
Point-interval overlap in a figure does not replace the paired contrast tests.

`forecast.adaptive_horizons` enumerates common horizons from measured probe rates,
explicit per-cell guards and a shared remaining stage allowance. It returns cost
candidates only; the caller must first justify which arms remain scientifically
useful and obtain their separate registration/admission.

`anchors.prepare_anchor` can construct training-only initial-map labels in an
already fixed loss frame, using only the registered A coordinates. Its post-run
audit replays every label and checks canonical row provenance. A fitting task may
select that bound anchor while preserving the original target/frame manifest.
`fixed_coefficient_binding` selects a coefficient from an explicitly registered
completed calibration record, without recalibration or a second clamp. This is
useful when comparing coordinate anchors whose initial residuals differ. The
original gradient-balanced recipe remains the default. Zero-warmup fixed-reference
fits retain the initial warmup state, coefficient provenance and final sampled
gradient diagnostics; they do not claim matched fresh calibration norms.

`request_profile.cpu_request_profile` measures the fixed request implementation
on registered calibration vectors after fitting. It reports single-thread CPU
hardware/environment, per-point medians and every timing pass. Identical fresh
CPU execution is checked exactly after timing; reorder/singleton checks use the
established FP32 request tolerance. Isolated access permits only the package. These
measurements add no CPU quality estimate or cross-backend equality guarantee.

`pair_positive_columns` optionally restricts ranking to declared columns of an
existing bank; `pair_positive_ranks` must match that bank's registered ranks.
Anchors remain uniformly sampled from the full bank and the negative endpoints
remain unchanged. Optional first-event witnesses retain the realized columns and
endpoints for post-run checks. They are not an exhaustive sampling audit or a
statistical uniformity test. A fixed numerical coefficient does not imply equal
gradient strength across different positive scales.
