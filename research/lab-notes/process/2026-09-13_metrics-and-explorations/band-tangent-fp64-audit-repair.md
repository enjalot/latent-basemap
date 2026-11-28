# CPU tangent audit corrections; original failure preserved

2026-09-12T23:44:31.083324+00:00

The six-headv2 audit passed2851/2854checks and failed three. Two half4M tangent-spectrum quantile discrepancies (7.25e-11) exposed that the producer normalized the query direction in FP32 while the independent auditor used FP64. The model/Jacobian were already FP64; fix this remaining geometric normalization toFP64 as intended, with all inputs and model parameters fixed. RerunCPUonly into NEW tangent-fullcloud-3d-v3; v2 results/arrays/source remain preserved.

The third failure was descriptive Spearman agreement: independently recomputed near-tied eigenvalue fractions differed by~1e-15 and induced a6.4e-10rho difference. Audit canonical reported rank statistics directly from stored arrays (whose geometry is independently checked), and separately require independent-geometry rank statistics within1e-7, recorded as numerical sensitivity. No model-quality/promotion gate is changed; these are descriptive correlations, not a primary hypothesis. No precision tolerance on CPU/GPU coordinates is relaxed. All remaining independentJVP/SVD/forward/identity/bootstrap checks remain.
