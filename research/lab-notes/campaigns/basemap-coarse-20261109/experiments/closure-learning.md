# C0 — persistence, figures and CPU requests

All 13 CPU-only tasks passed from November 09, 2026, 4:17:24 AM EST to November 09, 2026, 4:18:49 AM EST. No new quality estimator or fitting was run.

The persistence inventory covers 42 new fitted models, two unchanged exports, 46 coordinate maps and 138 coordinate arrays. Model, heads and package files remain present; new fits also retain initialization and optimizer restart, with warmup/coefficient and initial-package artifacts where registered. This checks current sizes and headers against prior successful audits. Prior hashes are not presented as newly recomputed content hashes.

Both fixed overview figures retain every registered profile and saved point estimate/interval. They add no metric, test or selection adjustment. Root visual inspection is recorded separately.

| Source / arm | Package bytes | CPU singleton ms | CPU batch64 ms/point | Load + first batch ms | Max replay error |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex/EXISTING_W1024_D3 | 14,189,695 | 12.315 | 0.193 | 27.067 | 0 |
| monet/EXISTING_W1024_D3 | 14,189,695 | 12.344 | 0.193 | 26.447 | 0 |
| openalex/W14_RANK1_PB | 14,189,695 | 12.351 | 0.193 | 26.445 | 0 |
| monet/W14_RANK1_PB | 14,189,695 | 12.313 | 0.192 | 26.214 | 0 |
| openalex/W14_M1_ANCHOR_U458752 | 14,189,695 | 12.347 | 0.193 | 26.266 | 0 |
| monet/W14_M1_ANCHOR_U458752 | 14,189,695 | 12.373 | 0.193 | 25.909 | 0 |
| openalex/W14_SELF_ANCHOR_U458752 | 14,189,695 | 12.327 | 0.192 | 26.189 | 0 |
| monet/W14_SELF_ANCHOR_U458752 | 14,189,695 | 12.304 | 0.192 | 25.938 | 0 |
| openalex/W14_SELF_RANK100250_U458752 | 14,189,695 | 12.338 | 0.193 | 26.507 | 0 |
| monet/W14_SELF_RANK100250_U458752 | 14,189,695 | 12.338 | 0.193 | 26.774 | 0 |

Each timing uses canonical FP32 inputs, fixed padded-256 inference, one Torch thread, nice 19, at most eight available cores, three warmups and five measured passes over the same 64 calibration vectors. All pass values and CPU identity are retained in the scalar packet. These are observed medians, without timing confidence intervals or a causal speed comparison. Encoder/PCA preparation and shared runtime are excluded. Quality remains the previously registered realization; CPU quality was not rescored.

Fresh same-backend request processes reproduced the identical calibration execution exactly and opened only their own request package under /data or /data2. Order/reverse/duplicate/singleton checks passed the registered atol 1e-5 / rtol 1e-6 tolerance, with exactness flags and maximum errors retained. This does not change the earlier E1 cross-backend tolerance failure.

At closure-task completion, cumulative measured usage was 7.146493 GPU-stage hours, including 6.431774 fitting hours, and 11.013724 CPU-core hours. CPU attribution is the controller cgroup, including failed numerical jobs and repairs; interactive authoring/review and historical training are outside that meter. Final accounting follows queue closure. Independent scalar claims review passed; root adopts these bounded claims. Numerical verification remains root-owned.
