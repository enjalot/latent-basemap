# Card048 — global geometry on the fixed development panel

Registered 2026-09-12 19:10:24 UTC. CPU only; no GPU, model projection, new training, confirmation query or promotion gate. Root owns implementation and independent audit. This is a diagnostic extension after reading the TriMap and DREAMS metric definitions; it does not retroactively alter Cards023/033/036.

Use the original Card013 1,800-query continuity panel and normalized full1536 encoder inputs. Compare all three execution-valid and audited 2M/400K 3D controls (ordinary, half-radius, full-radius), and all five preselected 4M snapshots per arm (100K/200K/400K/600K/800K). No candidate is omitted because its score is poor. The final complete report waits for the audited033 endpoints; partial results are explicitly incomplete.

Two descriptive metrics:

1. Spearman correlation of all upper-triangle Euclidean distances in encoder space and map space. The 1,619,100 pairs are dependent, not independent observations. Report the fixed-panel point estimate with no pair-bootstrap or significance claim.
2. Best centered linear reconstruction error from each 3D map, and TriMap GS relative to the panel's rank3 PCA optimum. Report PCA explained variance, map explained variance and residuals alongside GS because high-dimensional residuals can compress its apparent range. This is same-panel least-squares reconstruction, not held-out decoder generalization. SVD rank handles singular map coordinates; zero PCA residual yields undefined GS explicitly.

Save panel IDs, groups, exact input and map arrays, source/model/coordinate hashes, and metric quantities. Join existing recall/radius/continuity only as separately named metrics from audited source receipts. Comparisons across 2M/4M remain confounded by support, graph and rank-negative window; one seed. No inference that broad distance ordering explains banding, semantic correctness or stable insertion.

Compute with float64 centered coordinates, streamed/small covariance products and at most a 1,800-square distance matrix. Six GiB RAM, two CPU threads, 1,800-second job cap. Independent audit recomputes pair distances/ranks, reconstructs through least squares and checks PCA residual via a separate SVD path; exercises rotations/scales, rank deficiency, constant maps, exact PCA and null-residual fixtures. All data identity checks must pass; nonfinite results fail closed except declared undefined metrics. No change to existing frozen helpers or runtime files.
