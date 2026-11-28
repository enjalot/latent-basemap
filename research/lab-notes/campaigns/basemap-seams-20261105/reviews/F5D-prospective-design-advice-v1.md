# F5D: native 2D teacher comparison — prospective advice

**This is a useful, bounded teacher question, conditional on preserving the complete F5R reserve.** It does not require new student training. Compare native 2D and repaired 3D teachers at both 16- and 64-chart levels, asking whether the finer teacher supplies useful unseen detail and how much of that benefit survives global competition.

Both coarse 2D atlases already exist under `hierarchy/{source}/local-support-v1/fit-d2.json`. Their 16 fits use the same 262144 source rows and exact graphs as the corresponding 3D atlases. All recorded cells completed 200 epochs with the patched UMAP 0.6.0 recipe, seed 42 and a full-leaf negative pool. The inspected 2D/3D fitting functions differ only in output dimension and shape. Native 64-chart 2D fits are absent for both sources; the fine graphs and ownership states already exist. The existing `finer_atlas.fit` supports 2D, while the `finer_support.fit` wrapper currently fixes 3D.

Construct authentic 2D frames:

1. Retain the saved coarse 2D display transform, C2, from `retentions/closed-support-charts-v1/{source}-d2-clean1m-and-queries.npz`.
2. Fit the new fine display F2 on the original 65536 native training correspondences to the same 2D root, using the inherited alignment rule and its reflection convention.
3. Fit a **new** proper positive H29-style 2D similarity from FP32 F2-displayed fine points to FP32 C2-displayed parent points on those same correspondences.
4. Serve fine points through F2/cast-FP32 → H2/FP64 → C2 inverse/FP64 → native-parent FP32 → C2 display/cast-FP32. Preserve the inherited rounding sequence and reflections in F2/C2. Do not slice 3D matrices, drop a 3D coordinate, or fit frames on development outcomes.

The minimum complete retrieval roster is **32 logical teacher profiles**: two sources × two dimensions × two levels × two reference tiers × owned/global. Sixteen corrected 3D profiles may be reused only when F5R has completed the exact matching artifacts; all sixteen 2D profiles are new. Retain the current 6656-query roles, all six budgets, full coverage/zero/inverse/excess distributions, undefined populations, and paired development-family pointwise intervals. Old 5120-query/1M retention caches are not substitutes for this roster.

Freeze dimension contrasts at each level, fine-minus-coarse contrasts within each dimension, and their paired interaction. Keep sources, tiers and views separate. Owned recovery helps assess detail within the fixed eligible chart; global recovery also includes relative frames and competition. Fine routing changes coverage, graphs, negative pools and insertion neighborhoods, so finer-minus-coarser is a bundled intervention. Equal seed and epoch count do not establish identical event streams across dimensions or isolate intrinsic dimensional capacity.

For persistent placement, retain root/parent displacement, between-level movement, the existing selected paths with actual routing changes, canonical-source serving and dependency costs. These paths do not establish continuity or natural-arrival frequency. Low B15 alone does not reject overview usefulness. Native support is 262144 rows; calling the reference tier 2M does not turn this into a 2M teacher fit or a neural-trunk experiment. A teacher-only study needs no 2M student-label corpus or pooled student normalization.

The missing native fits are cheap relative to the full application path:

| Completed planning anchor | OpenAlex | MONET |
|---|---:|---:|
| Native 64-chart 3D fit, CPU seconds | 76.529 | 85.293 |
| H29 frame/diagnostic job, CPU seconds | 1.670 | 1.658 |
| Old coarse 2D 4M projection, GPU-stage seconds | 281.048 | 478.498 |

These are historical costs, not guaranteed 2D throughput. The projection jobs included two insertion variants and an older query roster. Prefer current F5/R role timings for pricing; full reference scoring can dominate and its cost depends on the actual 2D geometry. Independent complete costing is assigned separately. No budget, deadline, fit, extra qualification or admission follows from this advice.

The adjacent JSON binds exact fits, graphs, retained frames, source functions and receipts. I inspected source and small metadata only; no model/coordinate arrays or new outcomes were loaded. One truncated output-capture failure and its reread are included in the once-only actual CPU charge at `/data2/latent-basemap-research/seams-20261105/accounting/F5D-prospective-design-advice-v1.json`. Model/tool overhead and the final accounting-write tail are unmetered.
