# S3 — What happens at an actual chart crossing?

**November 6, 2026, complete numerical roster; [independent claims review passed](../reviews/S3-complete-claims-review-v1.md) within its stated scope.**
Agreement reduces the median hard-routing jump on both sources, but leaves
substantial tail jumps. The all-positive-chart blend removes the large finite
switch at these sampled boundaries, including for the older L1 heads that never
received agreement training. That distinguishes a serving repair from learned
compatibility. It does not establish a useful map: the completed MONET quality
profiles show that the smoother blend can lose detail.

## What we tested

The [registration](../registrations/S3-v1.json) froze 64 source-space paths per
dataset before new head-path outcomes. Endpoints came from the exposed calibration
role, using only root coordinates, owner labels, the seam band and stable IDs.
All 64 paths on each source had a sampled routing crossing. The same endpoints
and source inputs were used for both dimensions and all 34 map representations
per source: retained overview, raw/aligned L1 hard maps, L1 blends, and the
C/O/OC/OCA hard and blended S2 maps with their registered precision controls.

Each path has 65 coarse samples, 32 root-only bisection steps, seven symmetric
offsets from 1e-2 to 1e-8, and the final bracket. Interpolation occurs in source
space and can leave the data manifold. All output distances below are divided
by the same source's overview RMS. This normalization allows within-source
comparisons; it does not equate the two embedding spaces. Offsets are path
parameters, not source-vector distances.

## Hard routing: median improvement leaves large tails

Final-bracket output gaps, reported as **median / 95th percentile** over all 64
located crossings in each source. These are descriptive empirical quantiles,
not confidence intervals or natural-arrival frequencies.

| Source | Dimension | Raw L1 | Similarity L1 | O: overlap | OC: agreement | OCA: overview anchor |
| --- | --- | --- | --- | --- | --- | --- |
| OpenAlex | 2D | 3.740 / 8.340 | 0.221 / 0.552 | 0.235 / 0.552 | 0.072 / 0.384 | 0.075 / 0.265 |
| OpenAlex | 3D | 3.451 / 6.767 | 0.287 / 0.598 | 0.316 / 0.625 | 0.099 / 0.371 | 0.076 / 0.308 |
| MONET | 2D | 6.867 / 18.827 | 0.312 / 0.659 | 0.322 / 0.680 | 0.083 / 0.648 | 0.096 / 0.667 |
| MONET | 3D | 7.314 / 17.065 | 0.391 / 0.742 | 0.376 / 0.742 | 0.151 / 0.643 | 0.118 / 0.689 |

The hard gaps stay substantial over multiple decreasing, nonzero input gaps.
The final brackets retain different owners and distinct FP32 source inputs on
all 128 paths. This is direct finite evidence of the routing problem, stronger
than the earlier same-point alternate-head discrepancy. It is still not a
mathematical limiting argument.

Two distinctions matter. First, similarity alignment already removes most of
the raw chart-frame/scale mismatch; the remaining hard jumps are smaller but
not negligible. Second, agreement's median improvement does not describe its
tail. In 3D, O→OC changes the median from 0.316 to 0.099 on OpenAlex and 0.376
to 0.151 on MONET. Their 95th percentiles change from 0.625 to 0.371 and 0.742
to 0.643. MONET's tail improvement is much weaker. Adding the overview anchor
lowers its 3D median further but raises the 95th percentile from 0.643 to
0.689. The 2D MONET median and tail both worsen with that additional anchor.
No single smaller seam mean captures these outcomes.

## Blending changes the crossing behavior without requiring learned agreement

For the native OC blend, the final-bracket 95th-percentile gaps are
3.62e-7/3.78e-7 in OpenAlex 2D/3D and 2.56e-6/2.82e-6 in MONET 2D/3D.
The corresponding L1 blends are also small: 8.35e-7/1.26e-6 and
3.14e-6/3.09e-6. Across the tested shrinking offsets, these blend gaps fall
toward finite-arithmetic scale instead of preserving the large hard-map
plateau. The blend includes every chart with positive weight, so this result
does not conceal a top-two support switch.

That observation supports blending as a way to remove the sampled hard switch.
It does not show that agreement training is unnecessary for geometry or detail.
Nor does it make finite motion harmless. On the 65-point paths, the pooled
3D adjacent-step 95th percentile is 0.02089 for OpenAlex's O blend and 0.01148
for OC; MONET changes from 0.06175 to 0.04621. The maximum adjacent OC step is
0.88295 on OpenAlex and 1.05765 on MONET. Smooth transitions can concentrate
considerable motion in a narrow interval. These coarse-step statistics mix
within-chart motion and transitions; they are not jump estimates. Each path's
median, 95th percentile, maximum and total motion are also retained in the
[per-path profiles](/data2/latent-basemap-research/seams-20261105/crossings/per-path-profiles/result.json).

For example, the distribution of each 3D path's **largest coarse step** is:

| Source | O blend median / p95 | OC blend median / p95 | OCA blend median / p95 |
| --- | --- | --- | --- |
| OpenAlex | 0.0252 / 0.2919 | 0.0077 / 0.2044 | 0.0066 / 0.1870 |
| MONET | 0.1786 / 0.6881 | 0.0892 / 0.6349 | 0.0796 / 0.6449 |

These per-path tails reinforce the distinction: typical motion improves much
more than the difficult MONET transitions. There were no intermediate third
owners in the recorded bisections. The source paths activated one to four charts
at a time; all positive weights were retained.

The [MONET S2 analysis](S2-learning.md) supplies the separate quality cost:
In 3D, OC's blend is worse than its own hard map at B15, B250 and B2000, with resolved
paired intervals at both population tiers. A smooth blend therefore remains
a candidate transition policy, not a promoted global detail map. OpenAlex's
full quality interpretation is still pending.

## Precision and denominator controls

The native heads round the 768-feature bypass through FP16. S3P retains the
same weights, normalization, root, routes and blend formula while keeping
that bypass in FP32. At all sampled points, OC's 95th-percentile movement
from this serving change is 3.29e-6/3.28e-6 overview RMS in OpenAlex 2D/3D
and 2.13e-6/1.87e-6 in MONET. The plotted shrinking-gap profiles closely
track one another. Bypass quantization is therefore not the dominant cause
of the large hard-routing gaps on this roster. Tiny residual motions still
mix floating-point root/head inference and bypass effects; the control does
not prove arbitrary-input continuity or validate a changed deployment path.

All symmetric-gap source inputs remain nonidentical. However, symmetric
endpoints do not always retain different owners at tiny offsets. For OpenAlex,
the owner-change counts at offsets 1e-2 through 1e-8 are
64, 64, 64, 62, 55, 40, 33; for MONET they are
63, 64, 64, 64, 61, 55, 44. The actual final brackets retain 64/64 owner
changes in each source. Their bypass vectors are identical after FP16 rounding,
while their FP32 source and packed trunk inputs differ. All counts and all
gaps remain in the tables. No zero-source cases, missing crossings or failed
outputs were silently converted into successful zero jumps.

![Finite crossing profiles](../figures/s3-finite-crossing-gaps.png)

![Fixed-weight bypass precision control](../figures/s3-bypass-precision.png)

## What this changes, and what remains unanswered

**Implementation validity:** the complete frozen roster executed using the
registered padded-4096 FP32 root path and native head arithmetic. All finite
outputs, source differences, effective-input differences and owner changes
are retained. C and the full raw/quantile profiles remain available even
where the compact figures show fewer curves. Source identity and scientific
claims are subject to independent review; a presentation repair does not
change numerical outcomes.

**Mechanism evidence:** hard routing combines genuinely different chart outputs
at the observed boundaries. Scale/frame alignment reduces the mismatch;
agreement reduces typical remaining jumps but has less success with the MONET
tail. All-active blending removes the large observed switch without requiring
agreement training. The precision control does not support native bypass
rounding as the dominant large-jump explanation here.

**Application utility:** smoother transitions are useful for a retained overview
with persistent detail charts, but must preserve reachable neighbors, useful
local geometry and tolerable finite motion. The current MONET quality loss and
large finite-step maxima prevent a claim that this blend solves that contract.
A global searchable map additionally needs the quality and density results;
S3 cannot substitute for them. New points can be mapped by the fixed functions,
but these purposefully selected calibration paths do not measure natural
arrival reliability or a crossing rate.

**Promotion readiness:** no promotion gate was registered for S3 and none is
introduced after observing outcomes. Neither hard routing nor window/hierarchy
research is rejected as a family. No seed robustness, full-corpus operating
range, batch-size-invariant deployment arithmetic or globally continuous map
is established.

The next discriminating observation should preserve quality while reducing
transition tails. The present source-dependent tail behavior argues for
examining which chart relationships lack training exposure, and for separating
overview anchoring from useful 3D detail. Those are conditional follow-ups,
not an automatic taper/coefficient sweep. The independent local-ordering and
population-growth investigations remain necessary even if a transition is
visually smooth.

## Artifacts and cost

- [OpenAlex path outputs](/data2/latent-basemap-research/seams-20261105/crossings/openalex-paths/result.json) and [full summaries](/data2/latent-basemap-research/seams-20261105/crossings/openalex-summary/result.json).
- [MONET path outputs](/data2/latent-basemap-research/seams-20261105/crossings/monet-paths/result.json) and [full summaries](/data2/latent-basemap-research/seams-20261105/crossings/monet-summary/result.json).
- [Original roster/admission and outputs](/data2/latent-basemap-research/seams-20261105/crossings/) and [resource receipts](/data2/latent-basemap-research/seams-20261105/jobs/).

Each source evaluates 5,184 distinct coarse/gap records and 143,360 padded root
rows. The numerical path workers took 2.83 and 2.88 seconds; their complete
GPU-stage receipts charge 6.01 seconds each, including startup. Peak allocated
device memory was approximately 168–169 MiB. These are batched diagnostic costs,
not per-point production latency. CPU preparation, summaries, figures and
review are charged separately by their receipts. Inherited training and S2
production costs remain attributed to their original experiments. The much
larger measured-admission forecast was a conservative bound, not spending.
