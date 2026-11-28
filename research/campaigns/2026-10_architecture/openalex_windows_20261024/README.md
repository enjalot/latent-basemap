# OpenAlex fixed-tile experiments, 24 October 2026

This directory contains the code for the 12-hour OpenAlex window and hierarchy campaign. Results, data bindings, immutable registrations and job receipts live in `/data/latent-basemap/sandbox/openalex-windows-20261024`.

Start with the [research report](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/final-report.md), [round catalog](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/final-rounds.csv), and [campaign contract](/data/latent-basemap/sandbox/openalex-windows-20261024/campaign.json). The report distinguishes small fitted maps, joint query/reference fitting, reference-only fitting with independent queries, and insertion into frozen 2M support.

## Main implementation paths

| Purpose | Entry points |
|---|---|
| Corrected-parent provenance | `preflight.py`; recipe audit in the campaign reports |
| Exact large-panel map ranks | `gpu_rank_v2.py`, `scale_score_gpu.py`, `joint_readout_v2.py` |
| Heavy-tail tree solver | `joint_bh_core.py`, `joint_cold_bh_core.py`; qualifications in rounds 43 and 44 |
| Primary cold-plus-loss composition | `joint_cold_exposure.py`, `joint_cold_exposure_score.py`; round 56 |
| Optimizer seed repeat | `joint_seed_exposure.py`, `joint_seed_score.py`; round 60 |
| Qualified fixed-count loss | `fermi_loss.py`, `fermi_trust.py`; round 13 qualification |
| Adaptive chart pruning | `adaptive_defect_core.py`, `joint_defect_refine.py`, `joint_rate_refine.py`; rounds 38, 58 and 59 |
| Independent source offsets | `source_micro_core.py`, `source_microchart.py` and dimensional/hierarchy adapters |
| Independent query occupancy | `query_fermi_nd_v3.py`; aligned arithmetic qualification in round 39 |
| Geometric query extension | `query_geometry_core.py`, `query_geometry_place.py`, `query_geometry_score.py`; round 62 |
| References fitted, queries excluded | `reference_only_layout.py`, `reference_only_queries.py`, `reference_only_score.py`; round 61 |
| Fixed-tile data bundles | `joint_tiles_export.py`, `reference_tiles_export.py`, `hierarchy_source_export.py` |
| Source, resource and artifact audit | `snapshot_audit_v3.py`, `campaign_inventory.py`, `environment_receipt.py`, `delivery_validate.py` |

The primary 8M fit identity is `joint8m-fixed512-cold1000-fermi-linear_lr-u65536-s42`. Its fit receipt records source graph, original geometry, cold parent, optimizer parameters, coordinate hashes and containment checks. Seed43 changes only occupancy sampling; it is not a full-pipeline or new-data replication.

## Inspect or reproduce a job

Every job has `spec.json`, `state.json`, `stdout.log`, `resources.jsonl` and `receipt.json` under the campaign's `jobs/<id>/`. The spec records the interpreter, module, arguments, affinity, memory and time bounds. Queue items record prerequisites and bind the exact spec. Use the receipt's source snapshot as the execution identity, including uncommitted code; the Git commit alone is insufficient.

Each source snapshot contains a relative-path-to-SHA-256 map and an object directory. The original Python bytes are retained under `code/objects/<sha256>`. Restore those objects into a fresh checkout if reproducing an older attempt. The [environment receipt](/data/latent-basemap/sandbox/openalex-windows-20261024/reports/environment-receipt-v1.json) records both Python environments and installed package versions.

The main environment is the repository's `.venv/bin/python`. openTSNE fitting jobs use `/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python`; each actual job spec records this choice. Code reads `ROOT` from `common.py`, so a new campaign needs a fresh namespace and registrations. Existing launchers intentionally reject changed immutable registrations and existing outputs. Preserve the old receipts rather than reusing their identities for a rerun.

Numerical experiments use `queue_v2.py` and `scheduler_v2.py`, which enforce campaign caps and fit/end deadlines. The scheduler separately accounts for failed multiprocessing groups, whose raw child CPU receipts can be incomplete. `cpu-accounting-recovery-v2.json` documents the conservative correction without modifying raw receipts.

## Load the exported maps

- [8M joint map bundle](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/joint-8m-tiles-v1/README.md): 512 independent tile files, stable IDs and three exact FP64 coordinate views, 448 MB of point payload.
- [Reference-only 8M bundle](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/reference-8m-tiles-v1/README.md): 512 reference tiles and a separate independent-query layer, 192 MB plus 262 KB.
- [10M parent/child hierarchy bundle](/data/latent-basemap/sandbox/openalex-windows-20261024/delivery/hierarchy-source10-10m-v1/README.md): exact parent and child source-offset views, adaptive policies and ancestor IDs, 400 MB of point payload.

Their manifests include byte layout, bounds, populations and per-file hashes. Their READMEs include NumPy loaders. IDs remain int64; coordinates remain FP64 to preserve the evaluated values. All exports replay IDs, coordinate values, ownership and binary round trips.

## Interpretation

Recall uses all eligible references and a source-neighbor denominator of 15. It is not renormalized to neighbors retained in a tile. Large-panel scores preserve fractional ties and stable-ID self exclusion. No protected test role is opened by this campaign.

The experiments are adaptive development work. Bootstrap intervals are pointwise and not selection-adjusted. Multiple readouts can refer to the same fit; the number of job receipts or reports is not the number of independent experiments. Failed and stopped attempts remain visible in the catalog and inventory.
