# Tile zoom research implementation

This package runs the October 22 tile and voxel research campaign. It compares actual 65K and 262K training supports, adapts the accepted 2M parents, and evaluates unchanged models against up to 8M unseen or 10M mixed references. Ownership comes from a frozen overview and remains fixed at every discrete level.

The experiment contract, source bindings, immutable job specifications, numerical outputs and execution receipts live at `/data2/latent-basemap-research/tile-zoom-20261022/`. The current state is `status.json`; the research notebook is `/home/enjalot/code/latent-labs/logs/process/2026-10-22_tile-zoom-campaign.md`.

## Execution and evidence

| Components | Purpose |
| --- | --- |
| `sources.py`, `small_support.py`, `small_parent.py`, `project.py` | Verify allowed roles, build graphs on actual small supports, fit common parents, and reuse the accepted 2M parents. |
| `tiles.py`, `train.py`, `features.py`, `flat.py` | Implement immutable dyadic owners, bounded residuals, the single feature-reuse repair, and the common flat continuation control. |
| `truth.py`, `truth_review.py`, `score.py`, `fitted.py` | Compute separate exact source truth for each population, preserve per-query ranks and fractional tie credit, and distinguish development from fitted queries. |
| `views.py`, `review_views.py`, `geometry_report.py` | Separate display eligibility from global ranking; replay viewport witnesses; measure occupancy, boundary effects and cross-owner recovery. |
| `teacher.py`, `teacher_batch_review.py`, `teacher_report.py`, `teacher262.py`, `teacher262_report.py` | Diagnose geometric headroom using free coordinates and insertion against frozen training coordinates, then perform one bounded 262K replication after positive 65K results. Insertion uses source anchors, fixed arithmetic batches and a separate cost. |
| `tile_export.py`, `local_export.py` | Export stable ID ranges, parent/child addresses, bounds and lossless local coordinates. |
| `compare.py`, `comparison_job.py`, `dimension_report.py`, `audit.py`, `provenance_review.py`, `decision.py`, `delivery.py` | Apply frozen comparisons, independently replay arithmetic, retain source snapshots, and build the decision, tables and figures. |
| `report.py`, `closeout.py` | Write the readable report after final reviews, verify terminal jobs and complete large panels, and bind the final manifest and cost ledger. |
| `scheduler.py`, `jobs.py`, `queue.py` | Enforce the campaign's GPU leases, time limits and aggregate resource caps. |

Numerical jobs run through the scheduler with a frozen specification. The scheduler retains before/after source snapshots, exit status, actual CPU time, total GPU-job time and sampled resource peaks. A failed job keeps its receipt. A retry needs a new job revision and must preserve any existing outputs. The queue supplies dependencies and priorities; the scheduler remains the admission authority.

The source adapter accepts only `train_2m`, `dev_queries`, `ref_heldout` and `proj_8m`. Existing test and protected roles are outside this campaign. The 1,024-family small screen and all 4,096-query replications are exposed development data. At 262K, seeds 42 and 43 vary the adapter while sharing the same parent, graph and grid.

## Tile contract

Levels 2 and 3 form a fixed dyadic grid. A child's integer owner divided by two is its parent's owner. Routing always uses the frozen overview. Coarse and fine positions may rearrange inside their respective owners; loading a different viewport does not change a point's position. Ghost interactions use each record's single shared output and create no additional exported records.

`tiles/<parent>/manifest.json` describes the grid, cells, half-open bounds, row ranges, stable IDs and original row order. `exports/<model>/manifest.json` binds world coordinates in those same cell ranges. `local-exports/<model>/manifest.json` adds a lossless local representation. Its sibling `deployment-10m.json` combines the 2M training and 8M projection roles into a concrete tile index whose ID set matches the scored 10M population. Every exported row is checked for containment, identity preservation and reconstruction after reload.

The local representation stores a signed FP32 distance from the nearest cell face and a bit mask selecting that face. It avoids rounding a normalized coordinate to exactly one at an upper face. For the rows of one cell:

```python
lower = np.asarray(cell["lower"], dtype=np.float64)
face = ((face_mask[:, None] >> np.arange(dimensions)) & 1).astype(np.float64)
world = (lower + face * cell_width + offsets.astype(np.float64)).astype(np.float32)
```

The manifest supplies `cell_width`, ID ranges and conservative viewport bounds. The conceptual normalized coordinate is `face + offsets / cell_width`; retaining the two components preserves positions near a face. The canonical reconstruction above is checked bitwise against the saved world coordinates.

## Interpretation

B15, B250 and B2000 report recovery of the 15 nearest source neighbors among the first 15, 250 or 2,000 map candidates. Proportional budgets are separate endpoints. Exact source truth is recomputed for each reference population; a filtered larger top-15 list is insufficient. The 10M panel contains 2M fitted and 8M unseen references and stays distinct from the unseen-only density ladder.

Primary geometry scores keep all references eligible. Own-tile and neighboring-tile views retain the unrestricted truth denominator, so `1 − recall = excluded truth + eligible truth missed`. Ghost training does not make an unloaded reference visible.

The ghost versus tile-only contrast changes both positive interaction support and negative sampling. Its results concern that combined recipe. The tested grid is coarse and has unequal cell occupancy. The study does not exhaust deeper hierarchies, adaptive allocation or other objectives.

The first coordinate-insertion attempts were rejected when single-record and batched requests differed numerically. Their outputs are retained under `failed-attempts/`. The corrected insertion always computes 1,024 independent rows, padding short requests, and excludes padding from diagnostics. Full-step real-data witnesses cover permutations and single-record requests. The bounded 262K follow-up keeps that same objective and insertion path, with the registered 8,192-update dose and 1,048,576 coordinate scalars.

`insertion_control.py` and `insertion_report.py` add four matched 65K controls after the positive coordinate screen. They keep the parent's training coordinates unchanged and use the same source anchors and iterative insertion. This separates learning the training coordinates from the extra source-neighbor information and optimization used when placing unseen points. These are diagnostic controls, not another neural architecture.

`rank_gpu_vector.py`, `rank_gpu_profile.py` and `views_gpu.py` are an experimental performance path. Synthetic tests and 64 OpenAlex queries against 8M references matched the CPU rank arrays, but full-query and full-viewport qualification was not run. The campaign retains the existing CPU scorer throughout; this GPU path is not an accepted replacement.

Final delivery is `delivery/README.md` under the campaign directory, with eleven figures in PNG/SVG form, comparison and cost CSVs, and `delivery/final-manifest.json`. The report distinguishes the negative required 2M neural intervention from the positive 65K/262K coordinate-plus-insertion diagnosis. A matched 262K fine viewport check also evaluates the positive tile-only method with own-tile and neighboring-tile loading; it retains the full source-neighbor denominator.
