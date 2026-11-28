# Precision and scope: revision closure

Reviewer: `/root/review_p3_unrolled`. Reviewed October 30, 2026. **PREC-1–PREC-3 are closed; the optional PREC-4–PREC-5 clarifications are also incorporated.** No further repair is needed for this planning note. This is a closure of mathematical interpretation and stated scope, not evidence of empirical variance, power or training robustness.

The reviewed revision of `precision-and-scope.md` has SHA256 `46bef0c4a992e7ae951bd21628c4ee2545af7d1a5a4e85459823dc3223e6e809`. The original review, its arithmetic checks and manifest remain byte-for-byte unchanged. P3 round-two review and closure receipts also remain unchanged; the companion manifest records those checks.

| ID | Closure evidence | Status |
| --- | --- | --- |
| PREC-1 | The table now explicitly concerns `H0: delta=0`. A separate paragraph gives `delta = g + 2.8016*SE` for an approximately 80% chance that a two-sided 95% interval's lower endpoint exceeds positive margin `g`. The paragraph expressly introduces no campaign gate or margin change. | Closed |
| PREC-2 | `T` now counts independent paired candidate/control fit replicates, each scored on every query unit. The note explicitly distinguishes a conditional interval for one fixed pair from between-fit uncertainty and identifies dependence from a reused control or common random producer. | Closed |
| PREC-3 | The note explicitly says further checkpoint inspection or track selection does not yield an unconditional 95% claim. It calls for prospective sequential/selection validity when that claim is required, otherwise exploratory interpretation conditional on selection. The existing permitted-query and protected-role limits remain. | Closed |
| PREC-4 | The point-mean resampling clarification preserves the ratio of replicated point sums to replicated point counts; it does not silently substitute an equal-family estimand. The limits of the clustered-sample citation remain explicit. | Verified; optional clarification incorporated |
| PREC-5 | The finite-population statement now names uniform sampling without replacement and distinguishes family restrictions and cohort selection. The rare-count table remains expressly an iid illustration. | Verified; optional clarification incorporated |

For PREC-1, write the illustrative lower endpoint as `L = estimate − 1.96*SE`, with `estimate ~ Normal(delta, SE²)`. Then `P(L > g) = Phi((delta−g)/SE − 1.96)`. Setting this probability to 0.8 gives `delta = g + (1.96 + z_.8)*SE`, yielding the stated rounded coefficient. At `n=4096` and `sigma_D=.10`, `SE=.0015625`; the zero-null approximation is `0.43775` percentage points, and adding the illustrative `0.5` point margin gives `0.93775`, correctly displayed as **0.938 percentage points**. This does not account for clustering, simultaneous contrasts, estimated standard errors or selection; the note explicitly excludes such a power claim.

The crossed-effects variance formula remains valid for the equally weighted grand mean under its declared independent, fully crossed model. Conditioning on a shared producer limits the target of inference; it does not measure that producer's variability. The revision says what was replicated must be named, so the formula is not presented as a certificate for actual campaign dependence. No change to the previously checked primary-source interpretation is required.

Only document reads, hash receipts and elementary standard-library arithmetic were used for closure, under the stated one-thread, nice-19 CPU limits. No metric, query role, fit roster, exposure, experimental gate or portfolio allocation was changed. No corpus, model weights, GPU, source graph, protected outcome or queue was accessed.
