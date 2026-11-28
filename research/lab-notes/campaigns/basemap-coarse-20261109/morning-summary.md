# Coarse basemap campaign — morning summary

The unchanged 14.19 MB global 3D package remains the best packaged option by the common coarse utility. No newly fitted recipe beats the fixed M1 target on both proportional recalls and the tail in all four source/reference cells.

Completed November 09, 2026, 4:19:47 AM EST. Numerical work began 2026-11-08 19:00:28 EST. Measured usage: **7.146493 GPU-stage hours**, including **6.431774 useful fitting hours**, and **11.013777 CPU-core hours**. The requested 5–7 fitting-hour range and the 8 GPU-stage / 40 CPU-core ceilings were respected. All times here are EST (UTC−5).

CPU-only measurement selected the width-2048 global 3D function (`UC_W2048_D3`) before any GPU work. It beats the dense 16-window layouts on both proportional recalls and the tail in all four source/reference cells, with beneficial paired intervals throughout. The 16/64-window layouts and C2/P16/P64 students are weaker coarse targets. The OpenAlex-only benchmark 3D model and benchmark models with development exposure remain labeled context, not eligible target evidence. Both-source universality 2D/3D maps were included. [Complete measurement](experiments/measurement-learning.md) · [interpretation and eligibility](experiments/measurement-interpretation.md).

The best newly trained recipe by exposed common point utility is `W14_SELF_ANCHOR_U458752__none` (0.823882); unchanged E1 is 0.830782. The utility averages R0.1%, R1% and R10% equally across both sources and both reference tiers. This is a descriptive selection over the completed recipes, without a selection-adjusted interval. The working shipping ceiling was 35 MB per source. The selected M1 reference has about 50.4 MB of weights; it was not packaged as a shipping candidate.

Coarse recall is the fraction of the fixed 15-neighbor source-truth mass recovered inside a broad map budget. R0.1% uses approximately 2,000/4,000 candidates at 2M/4M references, R1% uses approximately 20,000/40,000, and Tail10% is the fraction placed beyond the 10% budget. Higher recalls and lower tails are better. Stable-ID self exclusion and fractional ties are retained.

| Map / source / references | R0.1% [95%] | R1% [95%] | Tail10% [95%] |
| --- | ---: | ---: | ---: |
| M1 target / openalex / 2M | 59.608 [58.633, 60.586] | 77.287 [76.502, 78.078] | 8.470 [7.993, 8.947] |
| M1 target / openalex / 4M | 62.368 [61.388, 63.346] | 79.049 [78.257, 79.854] | 7.822 [7.344, 8.299] |
| M1 target / monet / 2M | 83.918 [83.089, 84.728] | 90.654 [90.034, 91.253] | 3.794 [3.436, 4.170] |
| M1 target / monet / 4M | 84.712 [83.905, 85.505] | 90.910 [90.283, 91.494] | 3.730 [3.364, 4.103] |
| Unchanged E1 / openalex / 2M | 57.837 [56.865, 58.805] | 76.829 [76.038, 77.635] | 8.896 [8.395, 9.399] |
| Unchanged E1 / openalex / 4M | 60.487 [59.474, 61.465] | 78.600 [77.809, 79.403] | 8.200 [7.702, 8.703] |
| Unchanged E1 / monet / 2M | 83.193 [82.354, 84.033] | 90.399 [89.761, 91.012] | 4.071 [3.688, 4.478] |
| Unchanged E1 / monet / 4M | 83.934 [83.091, 84.759] | 90.757 [90.132, 91.367] | 3.931 [3.556, 4.323] |
| Best new / openalex / 2M | 54.538 [53.612, 55.485] | 77.677 [76.903, 78.468] | 7.922 [7.454, 8.394] |
| Best new / openalex / 4M | 57.352 [56.379, 58.311] | 79.307 [78.521, 80.099] | 7.349 [6.880, 7.835] |
| Best new / monet / 2M | 79.940 [79.015, 80.820] | 90.571 [89.927, 91.190] | 3.587 [3.232, 3.962] |
| Best new / monet / 4M | 80.762 [79.858, 81.649] | 90.851 [90.215, 91.462] | 3.481 [3.125, 3.853] |

All six original budgets, B15/B250/B2000, proportional recalls and severe tails remain in each learning page and linked CSV. Per-profile score artifacts also retain inverse-90 median/p95 summaries and every query value. The table above reports percentages; paired differences in the study pages use percentage points. Point-interval overlap is not a paired contrast test.

The main findings are:

- **Global targets are stronger coarse maps.** M1 beats dense-16 by 13.035–20.256 points on the proportional recalls and lowers the tail by 15.843–20.296 points across both reference tiers. Its 3D-versus-2D comparison improves R0.1% and tails throughout; R1% differences remain unresolved. [M1](experiments/measurement-interpretation.md).
- **The first pairwise recipe underperformed MSE.** At 294,912 updates, shallow ranking loses both proportional recalls against MSE in all eight source/size/tier cells. Extending that ranking recipe from its short probe also worsens both recalls and tails throughout. The later full-bank comparison changes this result substantially. [Short probes](experiments/probes-learning.md) · [Long comparison](experiments/main-interpretation.md).
- **Architecture and training recipe matter.** At matched size and 32,768 updates, residual bodies improve both recalls over shallow bodies in all eight source/size/tier cells, while worsening tails. The longer residual MSE recipe improves R0.1% by 1.494–1.947 points over its short control; R1% and tail changes remain unresolved. This is not a general training plateau. [A1](experiments/architecture-probes-interpretation.md) · [A2](experiments/residual-followup-interpretation.md).
- **The small pair bank was a substantial limitation.** Expanding from 65,536 to all 2M anchors at held initialization, warmup and loss coefficient improves both recalls and tails throughout. R0.1% rises 19.074–23.153 points. The full-bank recipe still trades tighter recall for R1% and tail improvements against MSE. A longer full-bank horizon further loses R0.1%; only OpenAlex tails improve clearly. These are bank/sampling and recipe effects, not a unique mechanism. [A3](experiments/pair-bank-probes-interpretation.md) · [A4](experiments/pair-bank-horizon-interpretation.md).
- **Warm refinement and coordinate anchoring expose the same tradeoff.** All short warm refinements lose R0.1% against E1. Self anchoring recovers 1.413–2.059 points versus M1 anchoring in all four cells, but still loses 3.135–3.299 points against E1 while improving OpenAlex R1% and both sources’ tails. [W1](experiments/warm-probes-interpretation.md) · [W2](experiments/warm-anchor-interpretation.md).
- **Boundary blending helps its routed control.** Top-two blending improves both recalls and the tail over the same hard-routed weights in all four cells. The blended model remains below the global control by common utility; MONET loses all three metrics against global. The runner-up head was not directly supervised on the hard-assigned point. [R1](experiments/routing-interpretation.md).

Narrowing the final self-anchor recipe to positive ranks 100/250 loses 0.350–0.527 points of R0.1% in all four cells, with adverse paired intervals. OpenAlex 4M R1% also worsens; other R1% changes and all tail changes remain unresolved. [W3](experiments/pair-scale-interpretation.md) retains the full contrasts. The complete recipe index is [final-selection.json](/data2/latent-basemap-research/coarse-20261109/reports/final-selection.json), and selected request packages are bound in [request-packages.json](/data2/latent-basemap-research/coarse-20261109/reports/request-packages.json); the [stopping decision](decisions/21-fit-budget-closure.md) records the measured next-pair cost forecast. No general plateau or claim that all unknown recipes would fail follows.

Long shallow models reduce full-support reconstruction error while development error increases in seven of eight comparisons. Unseen source-pair surrogate loss also worsens for every longer shallow ranking fit versus its short version. Yet short OpenAlex ranking can improve that surrogate while losing coarse recall, so surrogate generalization alone does not explain quality. [Coordinate diagnostic](experiments/coordinate-diagnostic-learning.md) · [Source-relation diagnostic](experiments/relations-interpretation.md).

| Request candidate / source | Package bytes | Warm CUDA singleton ms | CPU singleton ms | CPU batch64 ms/point |
| --- | ---: | ---: | ---: | ---: |
| EXISTING_W1024_D3 / openalex | 14,189,695 | 5.597 | 12.315 | 0.193 |
| EXISTING_W1024_D3 / monet | 14,189,695 | 5.746 | 12.344 | 0.193 |
| W14_SELF_ANCHOR_U458752 / openalex | 14,189,695 | 4.818 | 12.327 | 0.192 |
| W14_SELF_ANCHOR_U458752 / monet | 14,189,695 | 5.050 | 12.304 | 0.192 |

Each source has its own package. Requests consume a canonical FP32 vector with 768 values (3,072 bytes) and return three FP32 coordinates. Packages contain only network weights and the request frame; the selected global candidates have no router, fine head, source-neighbor index, root table or native-layout dependency. Encoder/PCA preparation and shared runtime are excluded from bytes and latency. The fixed padded-256 implementation includes input handling and frame conversion; CUDA timings include transfer. The host used an NVIDIA GeForce RTX 5090 and an AMD Ryzen 9 9950X; CPU profiles used one Torch thread. Timings use three warmups and five passes, with all passes retained. They are measured medians without timing confidence intervals or a causal speed claim. [CPU request results and persistence](experiments/closure-learning.md).

```python
from basemap.coarse.packaging import CoarseMap

mapping = CoarseMap("package.pt", device="cpu")
xyz = mapping.place(canonical_vectors)  # float32 [n, 768] -> [n, 3]
```

The request index binds the candidate package/model/head paths and hashes. Reusable code is in [latent-basemap/basemap/coarse](/home/enjalot/code/latent-basemap/basemap/coarse/README.md), on branch `basemap-coarse-20261109`. Campaign `runtime/` contains only the four-line driver. Standalone figures: [existing maps](/data2/latent-basemap-research/coarse-20261109/figures/existing-maps/comparison.svg) · [objective comparisons](/data2/latent-basemap-research/coarse-20261109/figures/objectives/comparison.svg). PNGs and plotted scalars accompany each SVG.

The final persistence inventory covers **42 newly fitted models**, two unchanged E1 exports, **46 coordinate maps** and **138 coordinate arrays**. Every fit retains model.pt, heads and query/A/4M-reference coordinates, with restart and registered warmup/calibration artifacts. The closing inventory checks current sizes/headers against prior successful audits; it does not relabel prior hashes as newly recomputed content checks. Fresh CPU request replay was exact; order/singleton replay used the registered tolerance. CPU quality was not rescored.

The execution ledger contains 433 numerical task receipts: 431 successful and 2 failed. The two failures were E1 historical CPU4096-versus-CUDA256 coordinate audits. Their original tolerance remains failed. Matched original-source CPU/CUDA execution verified exact source/export identity under each execution, with unchanged weights and quality scores. The failures and repair costs remain charged; they are not scientific negative results. One scalar-packet hygiene correction and a pre-queue authoring assertion changed no numerical result. [Failure interpretation](experiments/existing-interpretation.md) · [every task and EST timestamp](experiments/execution-ledger.csv).

GPU-stage accounting measures complete GPU child lifetimes; fitting hours are the fit-operation subset. Graph preparation, projection and request profiling are charged separately from useful fitting. CPU time is the service cgroup, including numerical children, failures and repairs. Lightweight interactive authoring/review and inherited historical training are outside this numerical meter. Execution used `systemd-run --user`, nice 19, single-thread libraries and at most eight cores; both volumes stayed above 60 GiB free. At closure, /data had 326.01 GiB free and /data2 had 391.39 GiB free. The service exited successfully, and the final queue has no unfinished tasks.

Local round commits are recorded below; nothing was pushed. The final report commit necessarily follows this text and is recorded in the artifact commit ledger and final handoff.

| Round | latent-labs | latent-basemap |
| --- | --- | --- |
| M1 | d9b82616a40acd381cd8f703172968bc47ec8b52 | 5437abf1e28aaeb7ec544d8c0e3917cdefcda875 |
| P1_probes_and_P2_registration | 178b16b1880b4420a35f689ce82a0cd8e073bda8 | 150d4e679633bd2260dd3731b50179e3c2be1317 |
| P2_D1_and_R1_E1_D2_A1_registration | 46225b3f734f4f7681574f9216c070524f59eff3 | 2e07ed599e90e9967666d86b98cf174e62b1fcbf |
| R1_E1_D2_A1_and_A2_registration | 266bea655d419e0a37adb86af163e937a6f2868b | fd559f592ec9aa9e5c38d3dd8bfeee25462346e9 |
| A2_and_A3_registration | 21bc67994ea414be67e0a198c4097ef4603e002e | 16b0c56aefbd7190e297696f64b9a57f3ce92120 |
| W0_CPU_alignment_registration | 11443e6481d448d9822715d98a6bffb87996a554 | cd726cdac30c253798cb6ac170a93b598226db62 |
| W0_CPU_alignment_claims | fd3ee5d89d250c14ddbcac331de4b6cfa5dede51 | cd726cdac30c253798cb6ac170a93b598226db62 |
| A3_and_A4_W1_registrations | 9d9c5bf3cfac59bb8d6fecaaaadc15ef64e8449b | 9a310458ff91375afae37ad2531d4ec6900b98a5 |
| A4_W1_and_W2_registration | a16531ce89bd8fe8f3eeac3060402e55c32ba2e0 | 33aaf3900f9303b6c79238283782469dffd1d5f5 |
| W2_and_W3_registration | 85645c7252893c087b7e37e49c8df8fd33660663 | d893028ae7bc6e56aa72aab4010dddb1720dbc39 |
| W3_and_C0_registration | d681631a59888985105cdd181ac35c6ecf2cc8e0 | d893028ae7bc6e56aa72aab4010dddb1720dbc39 |

Additional intermediate commits: latent-labs probe registration `001a01f3682473d7d0f7a5c098ca9003ed90143c`; latent-basemap cost-forecast promotion `366cf999ef4cd96c5d4293f4f00648d5d0ce21ad`.

CPU-only M1 was committed as latent-labs `d9b82616a40acd381cd8f703172968bc47ec8b52` and latent-basemap `5437abf1e28aaeb7ec544d8c0e3917cdefcda875` before GPU admission. All committed files belong to this work, are below 2 MB and exclude caches.

Scientific limits: the same 4,096 development families and all 6,656 panel rows are retained, with both sources and 2M/4M references in every study. Pointwise 95% family intervals are conditional on one fitted instance, with no adjustment for repeated exposed selection. New students have 2M direct support; warm E1 candidates inherit 4M support and 650,874 historical updates, and M1 contributes 4M teacher exposure. Upstream MONET PCA exposure is separately recorded. These are not 2M-only information experiments. Independent review covers registrations and scalar claims only; implementation checks remain root-owned. No confirmation, unseen population shift, seed robustness or navigation claim is made. Sealed rows 255000+, confirmation sets and predecessor reserves remain closed.

[Closure claims review](reviews/closure-claims-review-v1.md) and [final campaign claims review](reviews/campaign-final-claims-review-v1.md) passed without scientific corrections on November 09, 2026, at 4:26 AM EST. Numerical verification remains root-owned.

Records: `/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/`. Artifacts: `/data2/latent-basemap-research/coarse-20261109/`.
