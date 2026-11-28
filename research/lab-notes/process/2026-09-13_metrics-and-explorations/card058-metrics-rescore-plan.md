# Card058: versioned measurement audit, CPU first

Written 2026-09-13 before rescore outcomes. Owner requested a literature audit
and worthwhile rescoring. This is a diagnostic, not a new promotion gate.

Use the existing, exposed, source-balanced 1,800-query Card048 panel and its
13 verified 2M/4M 3D heads. Preserve the original arrays, metrics, gates, and
confirmation verdicts. Reuse encoder normalization and model coordinates as
stored in the independently audited Card048 bundle. Compute all pairwise
distances within this panel; do not call it the 250K or 103.8M reference.

Add Q_NX and chance-corrected R_NX curves, their inverse-K weighted mean
(K=1..N-2), paired Trustworthiness and Continuity at K=5/15/50/150/250/500,
and scale-fitted distance stress (both squared and root conventions), plus
Shepard Spearman. Report exact distance ties, per-query distributions and
source strata. Add same-panel PCA3, fixed-seed Gaussian 3D, and constant-map
controls. PCA is a descriptive same-panel fit, not a held-out trained head.

Exact ties receive expected scores over uniform compatible rankings, with
independent HD/LD tie orders. This is an explicitly declared extension of
the unique-rank metrics. No random perturbation of coordinates and no stable
row-order tie break. Report HD ties because tie convention affects a tied
identity embedding. Metric canaries require identity, random/constant,
rotation/scale and row-permutation behavior, exhaustive small tied examples,
and agreement with an independent implementation in the unique-rank case.

Bootstrap only descriptive query-paired differences on the fixed panel,
stratified by source, 2,000 resamples, seed 58059. CIs do not include seed,
graph, reference sampling, training, or repeated adaptive selection uncertainty.
No claim of fresh confirmation and no multiplication of dependent pair counts
into fictitious sample size. No post-hoc pass/fail threshold for these metrics.

Resource allocation: CPU only, CUDA hidden, two math threads, 8GiB RAM cap,
20-minute wall cap. Persist per-query arrays, complete mean R_NX curves,
source/provenance hashes, implementation checks and independent numerical audit.
If the audit fails, preserve output and diagnose before reporting quality.
