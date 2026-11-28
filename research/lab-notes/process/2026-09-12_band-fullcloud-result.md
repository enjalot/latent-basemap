# Broad fixed-query neighborhood-shape comparison

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex`, archived sources in `gsv:/home/enjalot/code/latent-labs/logs/process/2026-09-12_autonomous-24h-followups`.

Every900 source-balanced fixed query and its15 exact encoder neighbors are followed through all9 heads at250K and103815850 reference sizes. Fullcloud geometry audit passes1346checks. CPU producer25.360s, no GPU.

At the full reference, encoder neighborhoods have mean leading-eigenvalue fraction.21543 and participation rank9.17362. The leading2/3encoder PCs retain only.35893/.47035 of encoder cloud variance. Mapped leading fractions are.88695 for12M2D and.85539 for12M3D; most variation is concentrated into one map direction. This is shape concentration, not semantic ambiguity or intrinsic dimension. The finite16-point cloud puts an upper bound on measurable covariance rank.

The paired12M−6M leading-fraction differences are−.0039465 CI[-.0110568,.0031058] in2D and−.0020330 CI[-.0093983,.0051769] in3D. No established size-associated reduction on this panel; existing models also differ in training history. Half−ordinary differences for full-input2M/4M also have CIs includingzero. Two12M2D clouds are constant at both tiers; onehalf4M cloud is constant atfull reference. Undefined shape rows remain counted and excluded only from undefined ratios.

A new audited viewer shows all900queries, all9heads, both encoder-reference tiers, consistent16-point identities, localencoderPCA and3Drotation. Real-data export audit and49browser checks pass, with desktop/320px screenshots inspected. It makes no claim that the sampled clouds estimate visible-band prevalence. URL: http://gsv.local:5194/band-clouds.html .

The all-head tangent follow-up stopped at its unchanged CPU32/savedGPU bound. Read-only precision diagnosis found a few failing components in three2D/repair heads; FP64 did not universally resolve them. A separate six-3D-head follow-up retains the original bound and all900queries, explicitly excludes the three numerical-fidelity failures before tangent outcomes, and leaves original all-head status FAILED_CLOSED. The registration's literal23:41timestamp was an approximate editorial timestamp; filesystem/service receipts show the actual launch before23:38. It is not used as proof of preregistration. Input/guard restrictions were fixed before tangent outputs.
