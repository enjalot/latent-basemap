# Why do distinct reference records share exact coordinates?

Updated 2026-10-29T13:03:21.746036+00:00. [Campaign](README.md) · [Width contrasts](comparison-report.md) · [Quality and cost](quality-cost-report.md)

**2/2 registered diagnostics complete.** MONET’s large-width Wshort profile exposed more exact FP32 collisions than its medium-width counterpart. The diagnostic roster then froze both spaces before the OpenAlex large endpoint. This is an exploratory explanation of a selected failure pattern, not confirmation or a new fit.

For each large map, every clean1M reference coordinate is counted. The fixed selection takes at most512 stable-ID-ordered members of the largest exact group,64 members of other collision groups and128 records with unique coordinates. The matched medium and large Wshort checkpoints then evaluate those same canonical FP32 inputs on CPU in FP32 and FP64. FP64 upcasting preserves every stored input and weight value exactly. Official GPUFP32 scores remain unchanged.

| Space | All colliding rows /1M | Largest group / selected members | Unique canonical inputs / source families among selected largest group | Median / maximum source cosine distance within selected largest group |
|---|---|---|---|---|
| monet | 397 | 307 / 307 | 307 / 307 | 0.71854 / 1.04494 |
| openalex | 0 | 1 / 0 | 0 / 0 | not applicable |

Collision rows count every member of a repeated coordinate group, including its first member. Exact canonical input equality concerns the qualified embedding representation; it is not a raw-image or document-duplication claim. Pairwise source distances describe only the selected largest group.

| Space | Width | Selected largest-group rows | Unique CPUFP32 outputs | Unique CPUFP64 outputs | Maximum absolute FP32–FP64 coordinate difference |
|---|---:|---:|---:|---:|
| monet | 2048 | 307 | 307 | 307 | 3.31239e-05 |
| monet | 4096 | 307 | 1 | 1 | 0 |
| openalex | 2048 | 0 | 0 | 0 | not applicable |
| openalex | 4096 | 0 | 0 | 0 | not applicable |

| Space | Selected rows | Stored GPUFP32 versus CPUFP32: exact rows / maximum absolute difference | GPUFP32 versus CPUFP64 maximum difference |
|---|---:|---|---:|
| monet | 499 | 318 / 1.81198e-05 | 3.03568e-05 |
| openalex | 128 | 12 / 7.98702e-06 | 1.27709e-05 |

Backend differences are reported directly. They do not silently replace the registered projection arithmetic or establish a precision repair for the full catalog.

## Where does variation disappear?

Each leaf-module boundary records centered RMS across the selected largest group, exact constant-feature counts and features that are zero for every selected record. Linear-layer inputs also expose the intervening functional ReLU or residual sum. A constant residual-branch output alone does not imply a constant residual state; read the next module’s input as well.

| Space / width / arithmetic | Layer | Input centered RMS | Output centered RMS | Output constant / all-zero / total features |
|---|---|---:|---:|---|
| monet / 2048 / fp32 | proj_in | 0.838009 | 6.60302 | 0 / 0 / 2048 |
| monet / 2048 / fp32 | down.0 | 1.60524 | 11.5871 | 0 / 0 / 1536 |
| monet / 2048 / fp32 | down.1 | 11.5871 | 2.09524 | 895 / 895 / 1536 |
| monet / 2048 / fp32 | blocks.0.0 | 2.09524 | 24.3029 | 0 / 0 / 1536 |
| monet / 2048 / fp32 | blocks.0.1 | 24.3029 | 5.42918 | 702 / 702 / 1536 |
| monet / 2048 / fp32 | blocks.1.0 | 5.84887 | 90.4564 | 0 / 0 / 1536 |
| monet / 2048 / fp32 | blocks.1.1 | 90.4564 | 13.0839 | 1228 / 1228 / 1536 |
| monet / 2048 / fp32 | up.0 | 14.3107 | 229.315 | 0 / 0 / 2048 |
| monet / 2048 / fp32 | up.1 | 229.315 | 16.7263 | 1939 / 1939 / 2048 |
| monet / 2048 / fp32 | proj_out | 16.7263 | 1.95883 | 0 / 0 / 2 |
| monet / 2048 / fp64 | proj_in | 0.838009 | 6.60302 | 0 / 0 / 2048 |
| monet / 2048 / fp64 | down.0 | 1.60524 | 11.5871 | 0 / 0 / 1536 |
| monet / 2048 / fp64 | down.1 | 11.5871 | 2.09524 | 895 / 895 / 1536 |
| monet / 2048 / fp64 | blocks.0.0 | 2.09524 | 24.3029 | 0 / 0 / 1536 |
| monet / 2048 / fp64 | blocks.0.1 | 24.3029 | 5.42918 | 702 / 702 / 1536 |
| monet / 2048 / fp64 | blocks.1.0 | 5.84887 | 90.4564 | 0 / 0 / 1536 |
| monet / 2048 / fp64 | blocks.1.1 | 90.4564 | 13.0839 | 1228 / 1228 / 1536 |
| monet / 2048 / fp64 | up.0 | 14.3107 | 229.315 | 0 / 0 / 2048 |
| monet / 2048 / fp64 | up.1 | 229.315 | 16.7263 | 1939 / 1939 / 2048 |
| monet / 2048 / fp64 | proj_out | 16.7263 | 1.95883 | 0 / 0 / 2 |
| monet / 4096 / fp32 | proj_in | 0.838009 | 9.358 | 0 / 0 / 4096 |
| monet / 4096 / fp32 | down.0 | 2.08825 | 20.0773 | 0 / 0 / 3072 |
| monet / 4096 / fp32 | down.1 | 20.0773 | 3.50533 | 2161 / 2161 / 3072 |
| monet / 4096 / fp32 | blocks.0.0 | 3.50533 | 37.2474 | 0 / 0 / 3072 |
| monet / 4096 / fp32 | blocks.0.1 | 37.2474 | 15.1839 | 2039 / 2039 / 3072 |
| monet / 4096 / fp32 | blocks.1.0 | 15.5892 | 156.876 | 0 / 0 / 3072 |
| monet / 4096 / fp32 | blocks.1.1 | 156.876 | 76.8683 | 2677 / 2677 / 3072 |
| monet / 4096 / fp32 | up.0 | 78.7402 | 1550.95 | 0 / 0 / 4096 |
| monet / 4096 / fp32 | up.1 | 1550.95 | 0 | 4096 / 4096 / 4096 |
| monet / 4096 / fp32 | proj_out | 0 | 0 | 2 / 0 / 2 |
| monet / 4096 / fp64 | proj_in | 0.838009 | 9.358 | 0 / 0 / 4096 |
| monet / 4096 / fp64 | down.0 | 2.08825 | 20.0773 | 0 / 0 / 3072 |
| monet / 4096 / fp64 | down.1 | 20.0773 | 3.50533 | 2161 / 2161 / 3072 |
| monet / 4096 / fp64 | blocks.0.0 | 3.50533 | 37.2474 | 0 / 0 / 3072 |
| monet / 4096 / fp64 | blocks.0.1 | 37.2474 | 15.1839 | 2039 / 2039 / 3072 |
| monet / 4096 / fp64 | blocks.1.0 | 15.5892 | 156.876 | 0 / 0 / 3072 |
| monet / 4096 / fp64 | blocks.1.1 | 156.876 | 76.8683 | 2677 / 2677 / 3072 |
| monet / 4096 / fp64 | up.0 | 78.7402 | 1550.95 | 0 / 0 / 4096 |
| monet / 4096 / fp64 | up.1 | 1550.95 | 0 | 4096 / 4096 / 4096 |
| monet / 4096 / fp64 | proj_out | 0 | 0 | 2 / 0 / 2 |

[All layer traces](collision-layer-traces.csv). The source artifacts retain all selected subgroups, predictions, identities, values and exact model bindings.

## Existing queries at the largest coordinate

| Space / query role | Coincident / total queries | Descriptive B15 / B250 / B2000 recovery (%) |
|---|---|---|
| monet / calibration | 0 / 1024 | not applicable |
| monet / dev | 2 / 4096 | 4.072 / 67.861 / 83.333 |
| monet / fitted_A | 1 / 512 | 3.583 / 59.718 / 100.000 |
| monet / fitted_B | 0 / 512 | not applicable |
| monet / fitted_C | 0 / 512 | not applicable |
| openalex / calibration | 0 / 1024 | not applicable |
| openalex / dev | 0 / 4096 | not applicable |
| openalex / fitted_A | 0 / 512 | not applicable |
| openalex / fitted_B | 0 / 512 | not applicable |
| openalex / fitted_C | 0 / 512 | not applicable |

These are selected, often tiny groups; no uncertainty interval, population failure-rate estimate or selected-subgroup significance claim is made. Their official profiles already integrate complete source/map distance ties fractionally.

Validity: stable selection, duplicate-input, precision-only collision and dead-ReLU fixtures pass before execution. Actual source/model hashes, whole coordinate counts, finite predictions and exact castback of upcast weights are checked. Mechanism: splitting under higher precision supports arithmetic sensitivity; persistence with distinct inputs and zero-variation activations supports checkpoint-specific collapse in the selected region. FP64 is not a proof about exact real arithmetic.

Utility: this diagnosis identifies a failure mode without changing official quality or making a serving fix. It does not identify whether training history, activation choice or representation geometry caused the learned failure. A prospectively registered activation/optimization intervention would distinguish those causes. **Promotion is not assessed.**

The two jobs reserve at most1.7 CPU-core hours including controllers,8GiB per job and0.04GiB output, with no new GPU time or fits. Actual usage and failed attempts enter the unchanged campaign ledger.

- [coordinate-collision-diagnostic-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/coordinate-collision-diagnostic-monet-v1.json) (gsv): exact inputs, complete traces, selected predictions, controls and measured wall time.
- [coordinate-collision-diagnostic-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/coordinate-collision-diagnostic-openalex-v1.json) (gsv): exact inputs, complete traces, selected predictions, controls and measured wall time.

## Was the later collision group already collapsed earlier?

**2/2 registered earlier-checkpoint diagnostics complete.** The fixed selected records from the later323102-update diagnostic are evaluated at161551 updates, using the identical canonical inputs and unchanged stored weights in CPUFP32/FP64. This selection is conditioned on later behavior; it cannot estimate earlier population collision incidence. Snapshot differences can locate change to an interval, without identifying its cause.

| Space / width | Selected later-largest-group rows | Earlier unique CPUFP32 / CPUFP64 coordinates | Earlier / later CPUFP64 centered output RMS | Earlier final-up ReLU: zero / total features |
|---|---:|---|---|---|
| monet / 2048 | 307 | 307 / 307 | 3.78654 / 1.95883 | 1939 / 2048 |
| monet / 4096 | 307 | 122 / 122 | 3.45621 / 0 | 4015 / 4096 |

[collision-timecourse-monet-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/collision-timecourse-monet-v1.json) (gsv) retains every subgroup, complete traces, both precision outputs, unaligned movement and exact identities. Movement is descriptive and includes global layout changes.
| openalex / 2048 | 0 | 0 / 0 | not applicable | not applicable |
| openalex / 4096 | 0 | 0 / 0 | not applicable | not applicable |

[collision-timecourse-openalex-v1](/data2/latent-basemap-research/universality-capacity-20261028/reports/collision-timecourse-openalex-v1.json) (gsv) retains every subgroup, complete traces, both precision outputs, unaligned movement and exact identities. Movement is descriptive and includes global layout changes.

The temporal continuation reserves at most1.7 additional CPU-core hours, zero GPU time and0.04GiB output. A prospective activation or optimizer intervention remains necessary to test a training cause or useful repair; it is not executed by this diagnostic.
