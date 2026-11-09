# Compact coarse maps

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
Gated placement supports hard routing or a top-two blend when the parent-score
gap is at most log(3). Exact score ties prefer the lower parent ID. Training
assigns each endpoint to its own learned hard parent; a blended runner-up head
can therefore extrapolate outside the points that directly supervised it.

Training is in `training`: coordinate MSE, or MSE plus a source-neighbor
log-distance-ratio objective. `prepare_pairs` searches only the registered
training support and persists the sampled anchor/endpoint graph. `projection`
materializes A-only target frames, all requested coordinate arrays and serving
measurements. `trials` scores and verifies completed fits, then writes paired
reports. Models, heads, restart state and request packages are separate artifacts.

`forecast.probe_cost` separates the final 8,192-update rate from fixed fit
overhead. `forecast.main_horizon` applies the registered 20% cost margin and
reserves before choosing a common horizon. A `cost_report` CPU queue task saves
that calculation and its accounting snapshot; it does not admit new fits.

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
