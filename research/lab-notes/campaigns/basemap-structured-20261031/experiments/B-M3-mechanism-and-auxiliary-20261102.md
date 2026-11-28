# M3: active internal computation and mixed calibration geometry

**2026-11-02 07:29 EST. Completed diagnostic observations; full utility comparison pending.**

The six-step operator changes the displayed coordinates and lowers average internal energy on both sources. The original small calibration geometry panel shows no consistent operator advantage over attention and the static MLP. These are separate observations: active computation does not establish useful source-neighbor preservation. Full-million-reference profiles, uncertainty and the remaining application consumers are still running; independent review of the completed components is in progress.

The auxiliary panel uses the original 2,048 calibration rows per source, with stable distance/ID ordering at K15,50,100,250,500. Values below are descriptive means on the0–1 scale. QNX measures neighborhood overlap, RNX adjusts it for chance, and trustworthiness/continuity describe rank distortion. No intervals or new utility gates are attached to this panel. All five neighborhood sizes and four metrics are in the [literal saved-value CSV](../figures/m3-original-auxiliary-20261102.csv) and [authenticated readout](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/auxiliary-readout-v1/result.json).

| Source | Map | QNX at15 | RNX at15 | Trust at15 | Continuity at15 | QNX at500 |
|---|---|---:|---:|---:|---:|---:|
| openalex | O6 | 0.248340 | 0.242791 | 0.884934 | 0.873500 | 0.447865 |
| openalex | A2 | 0.248242 | 0.242693 | 0.884849 | 0.877139 | 0.458740 |
| openalex | M256 | 0.251367 | 0.245841 | 0.891364 | 0.871379 | 0.455616 |
| openalex | F0 (4M context) | 0.254687 | 0.249186 | 0.911862 | 0.880515 | 0.470948 |
| monet | O6 | 0.386133 | 0.381601 | 0.866945 | 0.876380 | 0.357470 |
| monet | A2 | 0.383822 | 0.379273 | 0.865798 | 0.882500 | 0.357198 |
| monet | M256 | 0.378255 | 0.373666 | 0.861892 | 0.882078 | 0.359611 |
| monet | F0 (4M context) | 0.388607 | 0.384094 | 0.879941 | 0.888416 | 0.376860 |

The ordering changes with dataset and neighborhood size. On OpenAlex, O6's K15 overlap is close to A2 and below M256; on MONET its K15 overlap is above both, while its continuity is lower. Larger-neighborhood comparisons differ again. F0 has inherited4M training support and a longer training horizon, so it supplies context rather than an equal-information architecture control. The saved source and map adjacent-distance tie counters are zero throughout this bounded panel; that does not establish absence of full-population near-collisions.

The mechanism observations use the separate original8,192-row calibration panel. They preserve canonical outputs and make no parameter update. The table summarizes O6; full distributions, query/gate variation and all three arms' per-slot covariance arrays remain bound by the [projection result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-m3/candidate-final-projection-v1/result.json).

| Source | Mean energy, step0 → step6 | Maximum internal mean residual | Maximum range violation | Mean per-slot effective rank | Mean zero-step coordinate movement |
|---|---:|---:|---:|---:|---:|
| openalex | 205.719 → 133.364 | 8.52e-08 | 0 | 8.960 | 3.637 |
| monet | 140.920 → 103.016 | 9.31e-08 | 0 | 9.843 | 2.890 |

The effective rank is the average of32 per-slot covariance ranks across calibration rows, not the dimensionality of the output map or a measure of useful information. Energy means decrease at each observed step, but these aggregate summaries do not prove every row decreases or that six steps converge. Zero-step movement uses the fitted decoder and raw coordinate units; movement alone is not quality. The internal slot-range and mean checks support the tested operator computation without establishing unseen-population universality.

All six candidates reproduce final training coordinates and pass the original composition/reload checks. Both sources' four-map GPU serving consumers also pass their recorded checks. These cover saved canonical functions, singleton/duplicate/reordered/boundary batches and GPU reloads; CPU tolerance, complete search/payload costs and the independent full M3 audit remain separate requirements.

The saved-value readout cost1.908701CPU seconds and zeroGPU, already charged once. It copies existing means and summarizes saved tie counters; no distances, neighborhoods, fit or quality score was recomputed. The projection, auxiliary and serving receipts retain their separate existing costs. Their completion does not promote an architecture.

What remains unanswered is whether O6 improves useful native3D geometry over both controls across the registered development populations, budgets and tails. The original full-reference profiles and paired family intervals will distinguish a useful operator from active internal dynamics without the planned retrieval benefit. The bounded backward-scale diagnostic separately tests the initial A2 gradient overflows. No scientific choice, gate, horizon or protected data role changes.
