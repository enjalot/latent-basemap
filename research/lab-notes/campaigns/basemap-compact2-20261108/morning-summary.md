# Compact2 basemap batch — morning summary

Updated November 07, 2026, 05:11 PM EST. The requested campaign label is November 8; all execution below occurred November 7, 2026, EST.

**Both capacity and training length help, especially on MONET, but most of the dense-teacher B15 gap remains.** The full 3×3 ladder, the selected teacher-pair comparison and three adaptive 64× horizons are complete: 28 fits, 6.805383 useful fitting-stage hours. Every request still uses the frozen C2 learned router with no source-neighbor lookup. Native layouts are training targets.

- **Scaling:** The original ladder selects P16_U16 by the registered common-cell score. Moving P64 from 1× to 4× updates improves B15 and teacher retention together in all four primary cells. Moving from 4× to 8× improves both on MONET at 2M and 4M, while OpenAlex tight-detail changes remain unresolved. There is no supported overall scaling-plateau claim.
- **Neighborhood loss:** The teacher-pair distance-ratio objective adds only 0.132–0.239 B2000 percentage points over matched MSE continuation. All four B15 and retention differences have intervals containing zero. Both continuations lose OpenAlex 2M B15 against their starting checkpoint. The tested recipe does not meet the joint improvement rule.
- **Why the gap persists:** Training-coordinate reconstruction improves much faster than development-query reconstruction. At the original selected cell, all-A fine MSE improves 276× on OpenAlex and 239× on MONET, while development MSE improves only 1.63× / 2.23×. This is consistent with limited generalization of the teacher coordinate function under this architecture and recipe. It does not identify a unique cause: routing/conditioning mismatch, target-function structure, architecture and objective remain partly entangled.

Main quality results use fine level 64, global visibility and the 4,096 exposed development families. The other panels, both levels/views and original support/component strata remain saved. All intervals are pointwise 95% whole-family bootstrap intervals using the same 8,192 paired draws, conditional on these one-seed fits and exposed adaptive decisions. They do not adjust selection, establish seed robustness or supply independent confirmation/navigation evidence. Recovery and retention percentages use target mass 15; zero-B15 incidence uses queries. Differences are percentage points.

## Absolute tight detail and remaining teacher gap

P16_U16 is the original-ladder selection used for the required pair study. P64_U8 is the final adaptive horizon, not a new uniform-winner selection.

| Dataset / refs | Fresh C2 B15 % [95%] | Selected P16_U16 B15 % [95%] | Final P64_U8 B15 % [95%] | Dense teacher B15 % [95%] | Original gap closed by P64_U8 % [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | 0.350 [0.298, 0.409] | 0.553 [0.485, 0.623] | 0.627 [0.552, 0.708] | 6.597 [6.265, 6.945] | 4.429 [3.100, 5.809] |
| openalex / 4M | 0.246 [0.202, 0.293] | 0.312 [0.264, 0.365] | 0.387 [0.330, 0.446] | 4.907 [4.629, 5.195] | 3.038 [1.554, 4.558] |
| monet / 2M | 0.757 [0.677, 0.840] | 1.929 [1.792, 2.074] | 2.196 [2.036, 2.360] | 12.639 [12.169, 13.108] | 12.109 [10.816, 13.459] |
| monet / 4M | 0.415 [0.356, 0.475] | 0.996 [0.905, 1.092] | 1.261 [1.157, 1.372] | 9.283 [8.900, 9.668] | 9.544 [8.330, 10.813] |

Gap closed is (student−fresh C2)/(teacher−fresh C2), paired within each draw. No denominator was nonpositive. The final model closes only about 3–12% of the original gap. OpenAlex 2M P64_U4 has the higher B15 point estimate, 0.667% [0.594,0.742], compared with U8’s 0.627%; the paired difference is unresolved.

| Dataset / refs | P64_U8 B2000 % [95%] | Teacher B15 retention % [95%] | Zero-B15 queries % [95%] | Remaining B15 gap, pp [95%] |
| --- | ---: | ---: | ---: | ---: |
| openalex / 2M | 28.916 [28.039, 29.808] | 0.586 [0.514, 0.661] | 92.725 [91.895, 93.481] | 5.970 [5.641, 6.309] |
| openalex / 4M | 22.021 [21.229, 22.830] | 0.316 [0.265, 0.369] | 95.190 [94.531, 95.825] | 4.520 [4.238, 4.805] |
| monet / 2M | 53.052 [51.833, 54.266] | 1.675 [1.541, 1.810] | 78.442 [77.173, 79.688] | 10.443 [9.993, 10.898] |
| monet / 4M | 46.126 [44.943, 47.321] | 0.916 [0.832, 1.004] | 85.376 [84.302, 86.426] | 8.021 [7.647, 8.396] |

[Standalone scaling figure](</data2/latent-basemap-research/compact2-20261108/reports/final/quality-vs-updates.png>) · [SVG](</data2/latent-basemap-research/compact2-20261108/reports/final/quality-vs-updates.svg>). Lines join independently trained full-schedule fits; error bars have the conditional scope above.

## What changed with capacity and training length

The required grid crosses 1×/4×/16× resident learned parameters with 1×/4×/16× updates. Exact totals are 2,139,360 / 8,552,160 / 34,231,200 parameters, including the fixed 279,104-parameter router. Horizons are 32,768 / 131,072 / 524,288 updates. Every cell starts fresh with its own full-horizon cosine schedule; longer fits repeat the original event cycle. Thus length includes both added updates and schedule stretching.

The original largest-capacity U16−U4 B15 intervals contain zero in all four cells. However, the adaptive 64× model shows that this does not establish a general capacity/length plateau. At fixed U4, P64−P16 jointly improves B15 and retention only in OpenAlex 2M; OpenAlex 4M B15 improves while retention is unresolved, and MONET tight-detail width effects remain unresolved. The subsequent fixed-P64 length comparisons are more decisive.

| Dataset / refs | P64_U8−P64_U4 B15, pp [95%] | Retention, pp [95%] | B2000, pp [95%] |
| --- | ---: | ---: | ---: |
| openalex / 2M | -0.041 [-0.122, 0.046] | 0.037 [-0.041, 0.117] | -0.254 [-0.592, 0.085] |
| openalex / 4M | 0.000 [-0.070, 0.073] | 0.020 [-0.041, 0.078] | -0.369 [-0.731, -0.008] |
| monet / 2M | 0.342 [0.186, 0.501] | 0.273 [0.132, 0.412] | 1.169 [0.768, 1.572] |
| monet / 4M | 0.156 [0.041, 0.272] | 0.133 [0.033, 0.233] | 1.395 [0.936, 1.857] |

P64 has 136,897,440 total parameters; U8 is 262,144 updates. No P16_U8 comparator was fit, so the final contextual comparison with P16_U16 does not isolate capacity. No formal width-by-length interaction or equivalence test is claimed.

Every adaptive fit had a written reason, roster, measured forecast and independent registration review before launch: [short 64× probe](decisions/06-wide-probe.md), [4× horizon](decisions/07-wide-longer.md), [8× horizon](decisions/08-wide-u8.md). The original cost probes and reforecasts are in decisions 01/02. [Completion forecast](decisions/09-complete-within-target.md) records why the next comparable two-source fits exceed the remaining requested fitting band or hard total ceiling; it leaves further scientific gains open.

## Real teacher-neighbor objective

The required comparison starts from the same selected P16_U16 checkpoint within source. Both arms reset Adam and run 131,072 additional updates. PAIR_CONT keeps coordinate MSE and unchanged coarse steps, adding a SmoothL1 penalty on the difference between student and teacher log distance ratios for A-only top-15 positives against uniform same-parent negatives. Positive/negative endpoints add work, so the comparison is update matched, not FLOP matched.

The fixed A-only gradient-norm calibration gives lambda 1e-5 on both sources, hitting its preregistered lower bound; this is one tested policy, not an optimal-coefficient result. Calibration never uses query or reference truth.

| Dataset / refs | PAIR−MSE B15, pp [95%] | Retention, pp [95%] | B2000, pp [95%] |
| --- | ---: | ---: | ---: |
| openalex / 2M | -0.008 [-0.042, 0.026] | -0.002 [-0.029, 0.028] | 0.132 [0.076, 0.189] |
| openalex / 4M | -0.002 [-0.028, 0.023] | -0.013 [-0.039, 0.013] | 0.132 [0.065, 0.199] |
| monet / 2M | 0.003 [-0.062, 0.068] | 0.050 [-0.013, 0.114] | 0.194 [0.116, 0.273] |
| monet / 4M | 0.005 [-0.049, 0.060] | 0.050 [-0.003, 0.103] | 0.239 [0.158, 0.321] |

Against the starting checkpoint, OpenAlex 2M B15 falls by 0.041 pp [−0.080,−0.002] for MSE_CONT and 0.049 pp [−0.088,−0.010] for PAIR_CONT. The full starting-checkpoint contrasts remain visible in [pair-learning.md](experiments/pair-learning.md). These outcomes do not reject other pair/ranking losses, harder negatives or other coefficients.

## Reconstruction and request cost

Original-conditioned head MSE uses the exact query-like/self-excluded A training labels and conditioning; existing query insertion labels/conditioning are measurement only. It does not change product routing, supply an oracle product score or select a fit. All-A means weight rows and differ from the equal-parent-sum training objective. These means are descriptive, not confidence intervals.

| Dataset | Cell | All-A fine normalized MSE | Development fine normalized MSE |
| --- | --- | ---: | ---: |
| openalex | P1_U1 | 0.012747494 | 0.013197449 |
| openalex | P16_U16 | 4.6114406e-05 | 0.0081012187 |
| openalex | P64_U4 | 0.00042824514 | 0.0068347077 |
| openalex | P64_U8 | 6.7300502e-05 | 0.0070457725 |
| monet | P1_U1 | 0.0070974309 | 0.0073355087 |
| monet | P16_U16 | 2.9720119e-05 | 0.0032921189 |
| monet | P64_U4 | 0.00030825709 | 0.0027174696 |
| monet | P64_U8 | 6.135693e-05 | 0.0027067411 |

The P64 U4→U8 training errors fall strongly while development MSE barely changes; MONET B15 nevertheless rises. Original-conditioned head MSE alone does not track learned-routing B15 across these fits; the readouts use different conditioning and measure different errors. Under learned routing, median query-to-teacher-neighbor vector error remains about 800 teacher top15 radii for OpenAlex and 1,355 for MONET at 4M references. Route-correct query strata also have low recovery, but reference routes can still differ; these diagnostics do not causally isolate routing or prove irreducible target noise.

| Dataset | Cell | Request package bytes | Warm fine singleton ms | Batch64 ms/point |
| --- | --- | ---: | ---: | ---: |
| openalex | P1_U1 | 8,565,168 | 5.829 | 0.095 |
| openalex | P16_U16 | 136,932,528 | 7.186 | 0.114 |
| openalex | P64_U8 | 547,597,488 | 8.739 | 0.139 |
| monet | P1_U1 | 8,565,168 | 5.283 | 0.084 |
| monet | P16_U16 | 136,932,592 | 7.606 | 0.122 |
| monet | P64_U8 | 547,597,552 | 9.142 | 0.143 |

Packages contain the frozen learned router, coordinate heads and frames. Request placement needs the caller’s canonical 768-vector and package, with no source corpus or neighbor lookup. Bytes and latency exclude canonical embedding/preprocessing and shared Python/NumPy/PyTorch/CUDA runtime. Timings are warmed RTX 5090 medians on the same 64 calibration rows, three warmups and five passes, not optimized-serving or hardware-independent claims. Fresh isolated-process file-access checks and singleton/batch/reverse/duplicate witnesses passed. The full fitted/calibration/support readouts and raw timing passes remain in artifacts.

## Full results and preserved boundaries

- [All nine ladder cells: B15, B2000, retention and six budgets](experiments/scaling-learning.md).
- [Pair continuation: all arms and starting/control contrasts](experiments/pair-learning.md).
- [64× U1](experiments/wide-probe-learning.md), [64× U4](experiments/wide-u4-learning.md), [64× U8](experiments/wide-u8-learning.md).
- [All-cell teacher gaps](experiments/final-gap-learning.md) and [reconstruction/request measurements](experiments/final-reconstruction-learning.md).

Both OpenAlex and MONET retain 2M A support, 2M/4M reference prefixes, the same 6,656-query panels and six budgets: 15, 250, 2000, 0.01%, 0.1%, 1%. Scoring retains exact source-cosine truth, stable-ID self exclusion, fractional rank ties, frozen original teacher top15 targets and original same-child/sibling/outside-parent categories. Sealed rows 255000+, confirmation sets and predecessor reserves stayed closed. MONET retains inherited 6M PCA exposure plus disjoint 2M A support (known 8M union); upstream encoder exposure remains unknown.

Artifacts are under `gsv:/data2/latent-basemap-research/compact2-20261108/`. Every fit retains model.pt, heads.pt, frames, restart and a standalone package, plus query/all 2M training/all 4M reference coordinates at both levels. Scalar CSVs and per-query profiles preserve all outcomes, including losses and unresolved effects.

## Measured resources, failures and closure

Numerical tasks ran **November 7, 2026, 09:17:49 AM–04:59:35 PM EST**. Controller closure was **05:01:05 PM EST**. All 28 fits reached their registered horizons; all 456 numerical tasks completed successfully. **Failures: 0.** No scientific arm was shortened or substituted.

- **Useful fitting GPU-stage time:** 6.805383h (24499.380591s), within the requested 5–7h.
- **Optimizer-loop time within those fits:** 6.759945h (24335.802232s).
- **Total GPU-stage time:** 7.088603h (25518.970331s), below 8h.
- **Numerical CPU-core time:** 9.508824h (34231.766197s), below 40h.
- **Final free space:** /data 326.00GiB; /data2 401.91GiB. Storage guards never triggered. Retained artifact logical size is approximately 45.56GiB.

CPU accounting covers the systemd cgroup, controller and numerical children. Interactive authoring/review CPU and historical input construction are outside that charge. GPU-stage time measures GPU-child lifetimes, including load/persistence work; it is not integrated hardware utilization. Calibration, projection, serving and head readouts are excluded from useful fitting hours. Jobs ran under systemd-run --user, nice 19, single-thread BLAS and an eight-core affinity/ceiling. Independent CPU consumers overlapped useful fitting; no unchanged filler fit ran.

The final root audit passed: saved model/head/package hashes and full finite coordinates; restart/final-model equality, optimizer counters and initialization bindings; exact fresh-C2 reproduction; frozen learned routes across every fit; 224 exhaustive 4M rank/top15/teacher-retention witnesses across 28 fits; 224 scored profiles; original-conditioned NumPy/SciPy head witnesses; and A-only pair calibration/graph checks. Input authentication and the measured thread/priority environment also passed. These are implementation checks, not independent scientific replications.

The queue is closed, the service is inactive, own GPU coordination is released, and no campaign jobs or timers remain scheduled. No commits or pushes. Registration and intermediate claims reviews are saved in reviews/. The [final independent claims review](reviews/final-claims-review-v1.md) passed, and [root adoption](reviews/final-claims-adoption.json) binds the reviewed conclusions and completion records. Review covered registrations and scalar claims only; root implementation checks are separately scoped.
