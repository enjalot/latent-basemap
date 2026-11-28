# Existing local-scale heads on the same corridor queries

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/radius-followup/matched-card013`.

**Machine:** GSV. **Date:** September 12, 2026. **Status:** completed CPU inference and descriptive scoring; no new training or promotion.

The actual-radius head improves retrieval for the fixed mixed-region cohort, but not uniformly across the three cases. This is now a direct comparison of the same card013 intervention arms on the same corridor-derived images. It is **not evidence that the intervention removes bands**: even the ordinary pilot baseline fails the strict band detector on these rows, and two sampled cohorts were not strict band cores on their original heads either.

## Matched query results

Retained the exact 48 corridor-window rows and 48 controls per case, along with the original uniform 200K reference and encoder-k15 truth. Projected them through the existing card013 baseline, actual-radius, and within-source shuffled-radius checkpoints. Query selection never used these pilot heads.

| Case | Baseline B250 | Actual radii B250 | Shuffled B250 | Actual − baseline | Actual − shuffled |
|---|---:|---:|---:|---:|---:|
|3: gym|.9958|.9972|.9972|+.14pp|0.00pp|
|4: mixed region|.7444|.7986|.7431|+5.42pp|+5.56pp|
|10: clothing|.8917|.8875|.9014|−.42pp|−1.39pp|

These are descriptive paired means over 48 fixed queries, not new release gates, population estimates, or training-seed uncertainty.

- **Mixed region:** actual radii also improve B15 by 5.69 points against baseline and 8.33 points against shuffled. Median projected encoder-neighbor spread falls from 3.08 to 2.91, compared with 4.02 for shuffled. Its controls move differently: their B250 falls .97 points against baseline and 4.72 points against shuffled. The selected region benefits beyond a uniform improvement on its matched ordinary controls.
- **Clothing:** actual radii reduce B15 by 3.19 points against baseline, although B15 is 2.36 points better than shuffled. Median spread rises from 2.84 to 3.42 versus baseline, while remaining below shuffled's 5.01. This is a mixed outcome, not an improvement on every axis.
- **Gym:** B250 is near saturation for all arms, while actual radii reduce B15 by 3.75 points against baseline. Its coarse retrieval remains excellent despite changed fine ordering.

Spread is RMS map distance to the 15 encoder neighbors divided by RMS distance to the 15 map neighbors. It is invariant to a global coordinate scale and differs from the canonical continuity metric. We did not recompute continuity on the 288 selected queries: that would not be comparable to card013's fixed 1,800-query panel.

This result also limits the simple “sparse points lose under local scaling” explanation. The prior radius follow-up found the mixed cohort's encoder radii slightly larger than controls; this cohort improves under the matched intervention even though the largest-radius deciles of the canonical card013 instrument lose recall. Those populations, references, and radius distributions differ. Clothing's relatively dense encoder neighborhood does not improve uniformly either.

## Are the same images a band on these pilot heads?

![Fixed corridor rows across original and pilot heads](2026-09-12_band-matched-scale.png)

The figure displays every sampled corridor row. Each panel uses its own coordinate bounds and log-density scale for the same 200K reference; it does not align frames or compare absolute density. All 48 rows are included, so distant subgroups can make a panel span much of a map.

Applied the original local detector to exactly these rows on both their selecting large heads and the three pilots: local linearity at k32/k96, points on both sides of the local axis, and denser probes at ±4 local r32. No thresholds or cases were reselected.

| Case | Strict flags on original selecting head | Baseline flags | Actual-radius flags | Shuffled flags |
|---|---:|---:|---:|---:|
|3|14 / 48|0 / 48|0 / 48|0 / 48|
|4|0 / 48|0 / 48|0 / 48|0 / 48|
|10|0 / 48|0 / 48|0 / 48|0 / 48|

The gym images remain visually arranged along elongated connections, especially under actual and shuffled radii. Their median local k32 linearity is .936 on the original 2M head, .509 on the pilot baseline, .741 on actual radii, and .842 on shuffled radii. A zero strict flag count does not mean the visible connection is absent. It also occurs on the baseline, so it cannot identify an intervention benefit.

The mixed and clothing samples include separated groups on the original maps and pilots. They were sampled uniformly from fixed corridor **windows**, not conditioned to lie in the narrow low-density connecting section. Their whole-cohort covariance can be elongated while their immediate neighborhoods are not: original cohort linearity is .971/.959, but median local k32 linearity is only .614/.453. Whole-group elongation is therefore not a sufficient band-core test.

This is an important qualification to the earlier extraction: it evaluated real images within the apparent corridors, but the two non-gym cohorts should not be described as 48 verified band-core points. Their retrieval results remain valid as fixed-region case studies.

## Provenance and audit

- Card013's `draw_ids.npy` indexes **pool-20m rows**, established from its builder and checked against the original draw hash. Full-corpus positions below 19,344,847 address that same source file; complement positions are offset and cannot belong to this training draw. Reconstructed 32 normalized-fp16 substrate rows exactly before performing this qualified membership join.
- **All 288 queries are outside card013 training.** The 200K reference includes 592 training rows; it is a mixed reference, not a held-out training-disjoint reference. These query/reference identities are unchanged across all three arms. No unrelated instrument IDs were joined by numeric equality.
- All three model hashes match canonical card013 scoring provenance. Copied the standalone inference architecture into this directory and loaded state dictionaries strictly. All 64 validation coordinates per head match the saved independent-panel coordinates **bit-for-bit**. No shared training runtime or scorer was imported or modified.
- Source features were cast from their original fp16 values to fp32 and normalized once. The reference-input cache has a content hash, finite scan, and exact reconstruction of 32 sampled source rows. The large local cache is rebuildable and need not be copied into article archives.
- `identities.npz`, `per-query.npz`, per-arm query/reference XY, `admission.json`, and `result.json` preserve identities, truth, hashes, metrics, and matched contrasts. `original-geometry.json/.npz` record the same-row comparison against selecting heads. The standalone scripts reproduce the computation.
- `audit.json` passes **97 checks**: independent brute-distance top250 neighbors for one band and one control query per case across three heads, recall and radius recomputation, all reported aggregates/contrasts, and provenance guards. The original geometry comparison uses the same documented detector implementation; the 97-check audit is not an independent validation of every detector operation.
- The successful projection/scoring pass took about **66 seconds**, using two CPU threads and **1.96 GiB peak RSS** under the 4 GiB cgroup cap. A first CPU attempt encountered a Boolean-quantile summary formatting error after saving the baseline projection; it is preserved under `attempt1/`. The fix casts summary inputs to numeric values, and the successful run recomputes all three arms. No training or scientific gate changed; no GPU was used.

## Consequence for the next diagnostic

Before labeling another intervention as a band treatment, separate **band cores from dense groups occupying the same narrow window**. A useful next CPU extraction would sample fixed axial bins rather than sample the entire rectangle uniformly, retain the original full-corpus IDs and occupancy counts per bin, and compare thin connector bins with denser endpoint bins. Then measure encoder support and matched-head recall on those separately. This prevents high-density groups from dominating a “band” cohort.

The present experiment supports a local retrieval benefit for one selected mixed region and a heterogeneous response elsewhere. It does not show global band removal, transfer to a larger trained head, or a reason to reverse card013's canonical no-promotion decision.
