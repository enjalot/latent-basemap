# Plane-only overview anchor: prospective investment advice

**Conditionally worthwhile, behind F4 if resources force a choice.** One two-source 3D ablation would answer a question F4 cannot: can overview placement be retained with a direction-reallocated anchor budget while preserving useful normal-direction detail? F4 instead asks whether an owner-independent shared decoder can retain local recovery without a bank of routed heads. Existing OC and full-XYZ OCA are sufficient controls for this limited question; no coefficient sweep or expanded control matrix is essential.

The motivation is specific. S2B found reduced common-z and minor-direction variance under OCA on both sources despite increased total spread. But only MONET has a resolved 2M hard B15 cost: OCA−OC −0.339 pp [−0.542, −0.137], with a matching native-local loss. OpenAlex is −0.007 pp [−0.125, +0.114]. Compression therefore does not already explain utility loss across sources. The new experiment should not be called a proven repair.

The minimally useful intervention is two fresh fine-tuning fits, one per source, starting from the **same original L1 warm weights** as S2, for exactly 4,096 additional successful updates in all 16 windows. Keep frozen trunk, source arithmetic, router, similarities, overlap, fuzzy/correspondence draw streams, schedule, optimizer reset and agreement coefficient unchanged. Do not start from completed OC/OCA weights.

Apply the anchor in the **fixed common overview frame after the frozen similarity transform**. Penalize squared XY distance to the root, using the same row reduction and root-RMS normalization, and remove only the direct common-z anchor term. Native head coordinates may be rotated, so deleting a native output coordinate is not equivalent. “Free z” means no direct anchor penalty; agreement, fuzzy gradients, shared hidden parameters and weight decay still influence it.

Calibrate once with the original untouched warm weights and exact 128 training-only batches: the original pre-clip parameter-gradient norm, then RMS across batches. Set the new coefficient to 25% of fuzzy RMS using the inherited denominator/clamp rule. Report the achieved weighted RMS and any zero/clamp exception; the original OCA calibration had no clamp hit. Never tune against development outcomes.

This improves identifiability over simply dropping z at the old coefficient, but **matches only initial gradient budget**. It reallocates strength into XY, potentially increasing tangential pressure. Later component norms, gradient cancellation, clipping and AdamW preconditioning can differ. It is an operational direction-allocation intervention, not a pure causal test that z compression mediated the old loss. Reuse the existing gradient/loss/clipping observations, including 1024/2048/3072/4096, rather than adding another fit control.

Keep the proposed **12 new profiles**: both sources × local/hard/blend × 2M/4M, with the original six budgets, zero rates, inverse tails, severity, roles and paired draws against both existing controls. Freeze primary interpretation before new outcomes; candidate−OCA hard 3D/2M is the direct change, with candidate−OC and native-local preservation alongside it. Report XY placement separately from full 3D displacement, and retain spectra, common-z variance and fixed-pair distortion. Reuse all 64 fixed S3 paths per source, actual-owner/input denominators and hard/blend tails. Neither larger z spread nor a smaller median seam is sufficient.

The informative outcome patterns are:

- Better native-local and hard recovery with retained placement and path tails supports a useful anchoring tradeoff, not uniquely compression-mediated causality.
- Restored z/minor variance without recovered quality weakens the simple second-moment explanation at this horizon.
- Better global recovery without better native-local recovery points more directly toward placement/competition changes.
- Quality gains without variance restoration weaken the proposed variance mediator.
- Better XY placement with worse normal drift or hard/blend tails exposes a different operational cost.
- Poor or inconclusive results end this single variant; optimization, exposure, geometry and horizon remain unresolved. They do not trigger a sweep or reject a family.

This is a narrower investment than F4. S3 already shows that blending can remove much of the sampled hard plateau even for L1; a new fit is not needed to demonstrate a continuity formula. S4's missing relationship opportunities also remain unchanged by this ablation. The value must be a better utility/placement/path operating range, not a procedural achievement or an answer to weak local ordering in general.

Reserve the complete two-fit/evaluation package **after F4's measured requirements**. No allowance is assigned here, and no source, horizon or consumer should be trimmed to make it fit. If it cannot fit the unchanged 11 GPUh/60 CPUh and original stops, retain the proposal unadmitted. The parent retains that resource decision.

The exact source bindings, scope and remaining prospective identities are in the adjacent JSON. This advice is adaptive to exposed outcomes, not confirmation; it does not settle 2D utility, seed robustness, natural-arrival frequency, limiting continuity or learned multiscale sharing. No fit, registration, numerical experiment or admission occurred. Actual metadata/publication CPU is self-charged once in [the accounting record](/data2/latent-basemap-research/seams-20261105/accounting/plane-anchor-investment-advice-v1.json); prior charges and all producer costs are excluded.
