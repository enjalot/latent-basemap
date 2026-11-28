# Why the straight probes miss the gym connector

**Machine:** GSV
**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/probe-path-v1`

**The immediate failure is reference coverage at an overextended probe location.** All 48 frozen gym-core rows fail the original support condition because their negative-axis probe disks contain no point from the fixed 200K reference. Every one of those disks contains actual corpus points: 39–135, with median 64. The opposite probe passes for every row. This explains the detector's zero count without establishing that the occupied tail has the same semantics or topology as the gym connector.

The detector and its thresholds are unchanged: each query uses its nearest 32 map-reference points to estimate a principal axis and radius `r32`; probes lie at `±4r32`; both must lie within `0.5r32` of a reference point. We reproduced the saved 0/48 core and 27/48 flank support results exactly.

## The fixed reach overshoots the dense group

![Fixed probes and original-window path](2026-09-12_band-probe-path-probe-path.png)

Panels show the first, middle, and last core row in frozen axial order. Blue is the query; red disks retain the original tolerance. Disk labels report reference/all-corpus counts. The green line is the transverse median of the occupied original window, using 64 axial bins. Background geometry uses all corpus points in the saved region. No examples were chosen by detector success or image content.

Core query radii are about the original window's reference scale: median `1.119 × original r32`. Multiplying them by four places the failing probe centers at axial positions **−6.036 to −5.078**, beyond the original window's −3 boundary and beyond the dense left group. In the expanded region, the largest left-side axial occupancy bin is centered at **−3.609**. That density peak is itself outside the original window: the old window's left flank bin sampled its shoulder, not a verified physical endpoint.

![Axial occupancy and failed probe positions](2026-09-12_band-probe-path-occupancy-profile.png)

The reach diagnostic keeps each query's axis, radius, and disk tolerance fixed, changing only where occupancy is measured:

| Reach from query | Both disks contain reference points | Both disks contain corpus points |
|---|---:|---:|
|0.5 r32|48/48|48/48|
|1 r32|48/48|48/48|
|2 r32|48/48|48/48|
|4 r32 — original detector|0/48|48/48|

These are diagnostic measurements, not proposed replacement thresholds. The original rule's use of a query-local scale for a long extrapolation sends one probe beyond the dense group into a sparsely sampled tail. Corpus occupancy there is measurable; whether the tail points belong to the same connected or semantic structure remains untested.

## Forty-eight overlapping misses are not independent evidence

The failing disks overlap substantially. Their union contains only **248 unique corpus rows**, with **zero reference rows**. Those exact IDs are retained in `failed-probe-union-ids.npy`.

The reference is a uniform, unstratified draw of 200,000 from 103,816,750 rows, a sampling fraction of **0.19265%**. We regenerated all reference IDs exactly from the original seed; the coverage calculation does not assume a stratified sample. At that fraction, disks containing 39–135 corpus rows have an illustrative expected reference occupancy of only **0.075–0.260**; the median disk has **0.123**. The whole 248-row union corresponds to **0.478 expected reference rows**.

These expectations explain the sampling scale, not a statistical test. The queries, axes, radii, and failed regions depend on this same reference. A fixed-region hypergeometric illustration gives about 0.620 probability of zero hits for 248 rows, but it is **not a p-value for these selected regions**. We did not resample the reference. The 48 failures must not be multiplied together as independent observations.

## What curvature does and does not explain

Within the original observed path, local PCA axes agree closely with the traced tangent: median absolute angle difference **0.83°**, maximum **4.09°** on the 48 core queries. Only **17 of 96** core probe centers fall within the 64-bin trace's axial extent; none is a failed probe. Their median absolute transverse displacement from the trace is **0.275 r32**, and the maximum is **0.466 r32**, below the original `0.5r32` tolerance. Using 32 or 128 bins gives 16 or 17 covered probes respectively, still none beyond that transverse tolerance.

Thus the observed within-window geometry does not implicate a curvature miss. **Every failing probe is outside the traced original path, so curvature at those locations remains inconclusive.** Full-corpus occupancy establishes that the disks are populated, not that a continuous centerline reaches them. The trace is a binned median, not a proven manifold or connected component. We have not labeled the tail's images or encoder neighbors in this follow-up.

## Audit and implications

`audit.json` passes **965 checks**: independent rescan of all 103.8M coordinates confirms the saved region is complete; source coordinates match; exhaustive reference searches and independent SVD reproduce all 96 query radii/axes; exhaustive full/reference searches reproduce 192 endpoint disk counts and nearest distances; reference sampling IDs regenerate exactly. All disks are contained inside the saved region, and every reported nearest full-corpus point is closer than its region boundary, certifying those local full-corpus results. `result.json`, `coverage.json`, `path.json`, `per-query.npz`, and `roi.npz` preserve the numerical evidence and source hashes.

Peak RSS was under **0.92 GiB**, with two CPU threads and a 4 GiB cap. No GPU, training, downloads, or shared runtime/site edits were used. The frozen 192-row and historical 288-row cohorts are unchanged.

For this connector, the strict zero is a failed measurement of sampled support at a long reach; it is not evidence that the visible connector disappeared. A future detector should separate visible occupancy, reference coverage, and endpoint geometry in its validation. That would require a separately frozen evaluation design. This diagnosis neither retunes the current rule nor demonstrates band removal, a universal band mechanism, or global prevalence.
