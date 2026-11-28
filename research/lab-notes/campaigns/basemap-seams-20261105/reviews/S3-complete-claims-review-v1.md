# S3 complete scientific claims review

**Passed for the original finite-path scope, with both wording corrections resolved.** All 34 map representations per source, 64 frozen paths per source, precision controls and registered per-path summaries are present. This is not an S2 promotion decision or campaign certification.

The central result is the distinction between serving and learned compatibility. Similarity alignment reduces much of the raw hard-map mismatch. Agreement improves typical remaining hard gaps, but leaves substantial tails. **L1 blending already suppresses the large sampled hard switch without agreement training.** Further agreement work therefore needs to show value in preserved retrieval and difficult finite-motion tails, rather than count another smaller seam statistic as success.

The final-bracket hard-map median / p95, normalized by each source’s fixed overview RMS, is:

| Source / dimension | Similarity L1 | O | OC | OCA |
| --- | ---: | ---: | ---: | ---: |
| OpenAlex / 2D | .221 / .552 | .235 / .552 | .072 / .384 | .075 / .265 |
| OpenAlex / 3D | .287 / .598 | .316 / .625 | .099 / .371 | .076 / .308 |
| MONET / 2D | .312 / .659 | .322 / .680 | .083 / .648 | .096 / .667 |
| MONET / 3D | .391 / .742 | .376 / .742 | .151 / .643 | .118 / .689 |

Agreement’s MONET tail improvement is much weaker than its median improvement. Adding the overview anchor raises the MONET 3D p95 despite lowering its median; both MONET 2D statistics worsen. These are descriptive empirical quantiles over deliberately chosen paths, not confidence intervals or natural-arrival frequencies.

Native L1 blend final-bracket p95 gaps are 8.35e−7 / 1.26e−6 for OpenAlex 2D/3D and **3.14e−6 / 3.09e−6** for MONET. Native OC blend p95s are 3.62e−7 / 3.78e−7 and 2.56e−6 / 2.82e−6. That finite serving result does not make all motion harmless. The OC 3D blend’s maximum coarse step is .88295 overview RMS on OpenAlex and 1.05765 on MONET. The distribution of each path’s largest step also retains a heavy MONET tail: O→OC median .1786→.0892, p95 .6881→.6349. Coarse steps mix within-chart motion and transitions; they are not exact jump estimates.

The separate **MONET 3D** retrieval result matters: OC blend loses B15/B250/B2000 recovery relative to its own hard map at both reference tiers, with pointwise paired intervals excluding zero. At 2M the changes are −.138pp, −.747pp and −.296pp. This comparison uses 4,096 exposed development families and 65,536 shared resamples, not the 64 calibration paths. It cannot be generalized unchanged to 2D: the 2D/2M B2000 interval includes zero. A smaller crossing gap is not a retrieval-quality result.

All 128 final brackets have different owners and nonzero realized FP32 source and full effective-input gaps. The FP16-roundtrip bypass is identical within every final pair. At tiny symmetric offsets the owner-change counts fall; those denominators remain visible instead of becoming successful zero jumps. Source differences, packed trunk-plus-bypass differences and path-parameter offsets are distinct quantities. The saved output/source ratio uses overview-RMS-normalized output displacement over the raw canonical source-vector gap; it is not a derivative or Lipschitz estimate.

The fixed-weight FP32-bypass control makes only small changes on this roster. It does not support bypass rounding as the dominant explanation for the large hard gaps. It also does not eliminate root/head FP32 arithmetic or validate a new deployment path. L1 transformed/blended accumulation uses FP64 after native FP32 common-frame outputs; S2 blending uses FP32. Tiny residual differences between those families should not be credited solely to learning.

Both the page and review preserve the population boundary: endpoints come from exposed calibration points used to fit the S1 gauges; selection uses root/owner metadata, and interpolation can leave the natural data manifold. The first sampled crossing interval and finite bisection do not establish an exact mathematical boundary or first limiting crossing. No global continuity, natural-arrival reliability, seed robustness or family rejection follows. These are separate local heads over a fixed root, not evidence of learned sharing across scales.

Missing exposure, anchoring and off-manifold extrapolation remain competing explanations for difficult transitions. S4/S2B can guide a later matched intervention, but do not identify its cause here. Keep the inherited L1 blend and continued-training controls visible. Any future intervention should earn its cost through joint quality, overview-preservation and finite-motion-tail evidence; this review authorizes no additional fit or sweep.

The metadata audit verified the complete roster and 4,352 saved map/path scalar rows. Per-path maxima/p95 quantiles, pooled summaries and total-motion identities reconcile within 3.55e−15. Producer receipts, source snapshots, model-result bindings and figure inputs were authenticated; the figure copies match v2. No arrays, models, inference, ranks or bootstrap draws were rerun, and no independent pixel-layout assessment was made.

Two page corrections are closed: MONET L1 blend/2D p95 now rounds to **3.14e−6**, and the three-budget quality-loss statement explicitly says **3D**. Reviewed page SHA256: `ce6b07d7cf2de8172defd1f0e6f76ea12e11bd9f6f4990547450037d260dcf1a`. No unresolved material objection remains within this scope.

The ten listed producer receipts total 33.024402 CPU seconds and 12.025424915 GPU-stage seconds, including both figure versions. This is not an all-in study accounting audit. The two path workers’ 2.83/2.88 seconds, padded batch workload and allocated-memory peaks are diagnostic measurements, not per-point production latency. Inherited training costs are not duplicated.

Actual incremental reviewer CPU, including two failed output-display parsing attempts and publication, is self-charged once in [the review account](/data2/latent-basemap-research/seams-20261105/accounting/S3-complete-claims-review-v1.json). GPU use is zero. Model/tool/waiting overhead and work after the final account CPU sample remain explicitly unmetered; the manager must not charge the review again.
