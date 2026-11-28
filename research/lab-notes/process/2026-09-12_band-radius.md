# Radius diagnostics separate band types from the card013 tradeoff

**Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/band-investigation-20260911/radius-followup`.

**Machine:** GSV. **Date:** September 12, 2026. **Status:** exploratory CPU analysis; no model trained, projected anew, or promoted.

The same radius measurements can describe both programs, but the evidence does **not** identify one shared failure mechanism. Two visually apparent corridors have *smaller* encoder neighborhoods than their matched controls. Card013's continuity loss also extends beyond its sparse-query recall losses. A single scalar density correction is therefore not yet a supported explanation or remedy for the observed bands.

![Radius and neighborhood diagnostics](2026-09-12_band-radius.png)

## Existing corridor points

Reused all 144 extracted corridor points, their 144 fixed controls, exact saved encoder-k60 identities, and saved map-k15 identities for four 2D heads and two 3D twins. No corridor or query was reselected. The two reference populations remain the nested 50K/200K uniform full-corpus samples from support-v2.

The encoder radius is RMS Euclidean distance to the query's 15 encoder neighbors, with full 1536-D DINO inputs normalized. The map radius uses the query's own 15 map neighbors. These definitions match the *measurement family* in card013; the references and query populations do not match. For descriptive normalization only, each radius is divided by the corresponding reference's pooled matched-control 95th percentile. This is neither a corpus percentile nor card013's training-radius normalizer.

At the 200K reference:

| Case | Median encoder radius, corridor / control | Median of paired radius ratios | Median corridor percentile among 144 controls | B250 on selecting head, corridor / control |
|---|---:|---:|---:|---:|
|3: gym|.4812 / .7666|.6618|17.0th|.9958 / .8389|
|4: mixed region|.8133 / .8015|1.0824|60.1st|.8389 / .7764|
|10: clothing|.4986 / .7728|.7783|18.8th|.8792 / .9056|

The median paired ratio is not the ratio of the marginal medians. The gym and clothing cases retain smaller-radius neighborhoods at 50K too, with paired medians .7112 and .7189. Their apparent bands are therefore not examples of unusually sparse encoder coverage relative to these controls. The mixed case has only a modestly larger paired radius, and it is heterogeneous:35.4% of its points exceed the controls'75th percentile at 200K.

This matters for the clothing example: its 2D deficit and 3D improvement occur in a comparatively **dense** encoder neighborhood. On the 12M PCA head, B250 rises from .8792 in 2D to .9181 in the existing 3D twin. That does not place it in the same measured condition as card013's largest-radius queries. It also does not isolate dimensionality: these are distinct trained heads.

## Endpoint support and neighborhood spread

Define a descriptive endpoint margin as **1 − distance to the nearer endpoint support / encoder RMS-k15**. Distance here is the mean distance to the nearest five rows in each frozen seed's encoder support, using the groups already saved at each reference size. Positive means at least one endpoint support lies within that query's RMS neighborhood scale; it is not a semantic probability or a new quality gate.

At 200K, the median margin is **+.0593** for gym, **−.5370** for mixed, and **−1.0985** for clothing. These retain the earlier conclusion: proximity between the displayed probes does not establish that the mixed or clothing points lie between those groups in encoder space. Their own compact themes may be poorly described by the chosen spatial endpoints.

Also computed a scale-invariant neighborhood-spread ratio:

**RMS map distance to the query's 15 encoder neighbors / RMS distance to its 15 map neighbors.**

It is at least 1 by construction. A large value identifies some encoder neighbors lying far outside the immediate map neighborhood; it is not a continuity score and does not identify why those neighbors are distant. It uses the same reference in both numerator and denominator and is invariant to a head's global translation, rotation, or scaling.

For clothing at 200K, the median spread ratio is **5.73** on 12M2D versus **4.56** for its controls; the 3D twin yields **4.51** versus **2.80** for controls. Its B250 improvement thus coexists with residual spread relative to ordinary regions. A successful metric should not require every form of distortion to move together.

Within the 48 mixed-region points, larger encoder radius correlates with lower B250 across the four 2D heads (Spearman approximately **−.48 to −.59**) and greater map-neighborhood spread (approximately **+.57 to +.59**). This is a concrete sparse-neighborhood diagnostic lead within one case. Clothing has almost no such B250 association on 6M/12M PCA 2D (approximately **−.06**), and its spread association is near zero. These small selected-case correlations are descriptive, without population or seed uncertainty claims.

Reference sensitivity remains substantial. Gym's directed>1.25 edge fraction on 2M changes from 0/720 at 50K to 76/720 at 200K, despite B250 near 1. Encoder radii shrink as the reference expands, and the endpoint support sets also change. The new RMS metrics do not turn that threshold into a universal artifact detector.

## Card013, examined separately

Used card013's 10,660 saved encoder radii and recall arrays, plus its independently audited 1,800-query continuity panel. Joined `panel_local` only to that instrument's own `val_ids`, verifying exact identity. **No card013 numeric IDs were joined to band full-corpus row positions.**

Reconstructed the unrounded radius deciles used in the canonical v2 report. B250 losses in deciles 8/9/10 reproduce **−1.67/−1.98/−.73percentage points**. The continuity losses have a different distribution:

| Encoder-radius decile | Panel queries | Actual-radius minus baseline continuity |
|---|---:|---:|
|1|182|+.85pp|
|5|175|−1.54pp|
|7|171|−1.87pp|
|8|185|−1.37pp|
|9|218|−.66pp|
|10|173|−.42pp|

The strongest decile-average continuity decline is in decile 7, not 10. Across the panel, encoder radius versus continuity change has Spearman **−.0467**; per-query B250 change versus continuity change is **+.0281**. The sparse-query recall cost and continuity cost should therefore remain separate diagnoses. Continuity uses the fixed 1,800-query panel's ranks; recall uses the 250K reference. Neither comparison is a paired global-neighborhood reconstruction or proof of independent mechanisms.

Raw map radii contract across all deciles in the actual-radius head, but that includes a head-wide scale change. The saved arrays additionally normalize each arm by its own evaluation map-radius p95 before reporting relative log-radius change. These normalized statistics are descriptive scale allocation, not map movement or causal density correction.

## One actionable CPU experiment

**Apply the three existing card013 heads to the same fixed band queries and reference.** This closes the missing measurement link without further training:

1. Retain the 144 corridor/144 control full-corpus row IDs and 200K reference IDs exactly. Resolve any 300K training membership through an explicit provenance mapping before labeling a query unseen; do not compare bare integer IDs across instruments.
2. Freeze the baseline, actual-radius, and shuffled-radius checkpoint hashes and their exact preprocessing. Project the 288 queries and 200K reference through each checkpoint on CPU in small batches. Existing ladder coordinates already supply the operational comparison; do not interpret a 300K-versus 12M difference as a treatment effect.
3. Reuse the existing 200K encoder-k15 truth and radius values. Compare **within the matched card013 arms** the changes in B250, neighborhood-spread ratio, and own-map RMS radius for every fixed query. Stratify descriptively by corridor, encoder radius, and endpoint-support margin. Inspect whether the mixed case's larger-radius points deteriorate while the dense clothing case responds differently. The intervention cannot alter the underlying encoder supports.
4. Benchmark a 4,096-row CPU batch first and extrapolate three references; cap the task at 90 minutes with 2 CPU threads and 4 GiB, checkpointing projections. If that bound is insufficient, retain the original 50K nested reference as an explicitly separate low-cost screen, not a silent substitute for 200K results. No coefficient search, new head, or GPU job is needed.

This experiment would test whether the **same trained intervention** changes distortion on these particular examples. It would still not establish band removal, full-corpus prevalence, semantic ambiguity, or transfer of the intervention to a larger trained head. We currently lack its projections on these band queries/reference, so that direct link is not claimed here.

## Audit and limitations

- `results.json` and `per-query.npz` retain radii, endpoint margins, spread ratios, case summaries, separate card013 arrays, source hashes, and input hashes. Reproduction is `analyze.py`; `audit_and_plot.py` produces the figure and audit. Vector SVG and raster PNG are included.
- `audit.json` passes 35 checks: scalar feature-radius recomputation, nested-reference monotonicity, nearest-neighbor RMS bounds, paired aggregates, and canonical card013 decile/continuity agreement. Independent scalar norm accumulation differs by at most 5.73e-8. The initial inappropriate 1e-10 tolerance failed and is preserved in `audit-v1-fp64-tolerance.json`; the 1e-6 FP32-aware tolerance is explicit. No scientific gate was changed.
- The first local analysis used rounded original pilot decile thresholds; `results-v1-rounded-pilot-deciles.json` is preserved. Current results match canonical unrounded v2 deciles. This changes a few boundary assignments, not the conclusions.
- Peak analysis RSS was about 1.06 GiB under a 4 GiB cgroup ceiling and 2 CPU threads; there was no GPU access or new image acquisition. No shared scorer, training runtime, or site was changed.
- Source and selecting-head membership are matched; semantics and encoder density are not. Controls are conditioned on map density and shape. Three purposive cases do not estimate corpus prevalence. Correlations across 48 points are not independent-region evidence, and both references deliberately include the original survey controls with identity-based self exclusion.
- Card013's 250K reference/held-out queries and the band's uniform 103.8M-row-derived references have distinct populations and namespaces. A “sparse” percentile is reference-specific. Identical radius formulas do not make their deciles interchangeable.
