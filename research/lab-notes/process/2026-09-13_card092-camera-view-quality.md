# Card092: camera projection adds measurable neighborhood distortion

**Machine:** GSV. **Assets:** `gsv:/data/latent-basemap/sandbox/overseer-codex/card092-camera/`. CPU-only descriptive result; no promotion gate.

All twelve prescribed orthographic views of each of five fixed3D heads have lower encoder-neighborhood overlap than the corresponding native3D geometry on the exposed1,800-point panel. Native3D scores therefore cannot be read directly as scores of a flat camera view. This is additional geometric distortion with head and rows held fixed; it is not a comparison against separately trained2D maps.

| Head | Native3D Q15 | Camera Q15 median (min–max) | Native AUC | Camera AUC median (min–max) |
|---|---:|---:|---:|---:|
| original | 0.35189 | 0.29906 (0.29211–0.30726) | 0.27591 | 0.23002 (0.21994–0.23730) |
| ranked43 | 0.34922 | 0.30080 (0.29741–0.31063) | 0.28247 | 0.23489 (0.23221–0.24561) |
| uniform43 | 0.36544 | 0.32076 (0.31133–0.32500) | 0.29192 | 0.24887 (0.24204–0.25556) |
| ranked44 | 0.35356 | 0.30120 (0.29341–0.30744) | 0.28018 | 0.23513 (0.22550–0.23857) |
| uniform44 | 0.36685 | 0.32278 (0.31119–0.32574) | 0.29188 | 0.24973 (0.24258–0.25483) |

Q15 compares equal15-neighbor sets among1799 other panel rows. It is not the15-to250 retrieval score against250K references. Trustworthiness and Continuity at15 also decreased in all60 views; every per-view and source summary remains in score.json. Ranges are extrema/median over12 fixed directions, not confidence intervals or seed uncertainty.

Directions were frozen from PCG64 seed92092 before scoring; no best-view selection. The views are orthographic Euclidean planes: they do not model the production camera, perspective, clipping, point sizes, occlusion, aspect distortion or interaction. No full-density or semantic claim follows, and this does not identify the cause of any selected band.

The independent audit passed4,197 checks, reproducing all1800 per-query AUC/Q15/T15/C15 values in65 native/view maps with separate unique-rank arithmetic, plus12 direct distance-vector rows per map and geometry/source/view summaries. Maximum per-query discrepancy was2.22e-16. No exact distance ties occurred in these audited rankings; the audit would stop for an explicit extension if ties were found. Native baseline AUC matched the prior audited090 values.

The first audit attempt stopped because its direct distance vectors retained storedFP32 arithmetic while production and independent matrix ranks usedFP64. A one-line cast-before-subtraction correction passed under unchanged tolerances; original source, score, arrays and failed execution remain preserved. No scorer rerun or threshold change. Total recorded CPU work plus the declared10-second diagnostic/service allowance is62.753s, within the600-second card cap. No GPU work or GPU debit.
