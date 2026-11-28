# P4 R8 addendum closure

**R8 is closed at the design level.** The [addendum](../../tracks/p4-multiscale-decoder/round1-addendum.md) removes canonical-ID routing and defines one coordinate-only comparison for both construction and insertion. No new first-screen requirement follows: the fixed-state J/C/R_HX comparison still has no router.

Reviewed **2026-10-30 04:54 UTC**. The addendum matches the supplied SHA256 `32d080f27d2724de9299747f1f17ababf62150c39daa18ecafcfacf8c7bcfc24`. The original [closure](round1-closure.md) remains unchanged at `5f5e30fd8c1f63ba1a287951e535ff9536081076ef2379dbeaec889f00cf2714`.

The repair addresses the actual ambiguity:

- Threshold selection groups identical coordinate values with their full multiplicity. The largest distinct value cannot be a threshold, so both constructed children are nonempty.
- Construction and insertion both use `coordinate <= threshold` for the left child and `>` for the right. Equal parent coordinates therefore share a core leaf, without a record ID or arrival-order dependency.
- Leaf selection, axis selection and threshold ties have explicit deterministic rules. The tree may stop below 16 leaves and retain imbalance; it cannot silently recover balance by splitting equal coordinates by identity.
- Unbounded outer faces give finite unseen coordinates a unique core owner. Nonfinite coordinates fail qualification. The tree is frozen across arrivals.
- The halo and radius floors are explicit: `epsilon_r=1e-6*r0`, with positive calibrated r0 required. Centers, finite-face expansions, radii and overlap memberships are frozen and charged separately from the small tree registry.

The stated tied-coordinate fixture is correct by direct arithmetic. For `[-1,0,0,0,1]`, thresholds −1 and 0 give cumulative counts 1 and 4, both 1.5 away from N/2. The smaller-value rule chooses −1, producing loads 1 and 4. All fitted zeros and a new zero go right, independently of row order. `[0,0,0]` has no distinct-value split. This checks the policy; no new code, corpus or device work was needed.

Before an optional atlas experiment, the actual canonical FP32 construction/insertion must still pass tied-value, reordered-input, reload, out-of-range and halo-membership parity checks. Bind the calibration population, arithmetic, thresholds, positive floors and realized leaf count, then report actual payload, imbalance, overlap multiplicity and full-source coverage. A deterministic partition does not establish useful local geometry, continuous camera behavior or a suitable loading policy at 100M records.

The prior G1–G5 implementation and numerical gates remain unchanged. R8 supplies no extra GPU allocation and does not reopen R1–R7. No empirical atlas result has been produced.
