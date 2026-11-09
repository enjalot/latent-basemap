# Compact coarse maps

Importable placement, training and evaluation code for compact coarse maps.
Inputs, artifact destinations and experimental recipes come from registered JSON;
campaign `runtime/` needs only the controller entry point.

```python
from basemap.coarse.packaging import CoarseMap

mapping = CoarseMap("package.pt", device="cpu", routing="hard")
coordinates = mapping.place(canonical_vectors)  # float32 [n, 768] -> [n, 2 or 3]
```

A request needs the canonical query vector and a package containing network
weights and its coordinate frame. Gated packages also contain a learned router.
There is no source-vector, neighbor-index, root-table or layout lookup. The
package byte count excludes upstream encoder/PCA preparation and the runtime.
These are coarse outputs; there is no fine coordinate head.

- `models` defines shallow/residual students, the frozen learned router and hard
  or boundary top-two placement. `packaging` provides the standalone request API.
- `training`, `alignment`, `anchors` and `projection` implement coordinate MSE,
  source-pair ranking, fixed training-only frame alignment, coordinate export and
  request timing. Optional full-support banks, positive-rank subsets, warm starts and ranking doses
  require explicit recipe settings; they are not selected automatically. Optional
  initial-map anchors and fixed coefficient references keep a controlled loss frame.
- `scoring`, `rank`, `inverse` and `protocol` measure fractional source-neighbor
  mass at map budgets, tails and inverse ranks with exact saved-coordinate ranks.
- `measurement`, `trials`, `verification` and `existing` compare maps and verify
  completed fits/exports. `routing`, `diagnostics` and `relations` provide the
  explicitly registered descriptive checks.
- `reports`, `forecast` and `evidence` persist estimates, paired intervals, cost
  forecasts and scalar-only review packets. Optional `figures` renders SVG/PNG
  from published scalar reports (`pip install -e '.[coarse-figures]'`).
  `catalog` inventories persisted outputs against existing audit bindings.
  `request_profile` adds serialized CPU timing and same-backend request checks
  on registered calibration vectors, without rescoring quality.

```sh
python -m basemap.coarse.controller /absolute/path/controller-config.json
```

Launch the controller under `systemd-run --user` with nice19, at most eight cores,
single-thread BLAS/OMP/Numba and explicit stage/CPU/storage limits. Its durable
queue records receipts, resource use and failures. GPU tasks require the committed
measurement gate, exact registered task/adoption bindings and an exclusive GPU
lease. A successful fit still requires its post-run checks. No import launches work.

Persisted fits include model, heads, initialization, optimizer restart, package and
requested coordinates; ranking fits also retain warmup and calibration artifacts.
Warm fits keep the original request frame and apply any alignment only in the
training loss. Historical support/updates are separate from new optimization.
CUDA request timings include transfers and frame conversion; they do not estimate
CPU latency. Point-interval overlap does not replace paired contrast tests.

[Detailed protocol and numerical contracts](PROTOCOL.md).
