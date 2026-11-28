# D2 independent scalar claims review

November 08, 2026, 11:21 PM EST. **PASS.**

Scope: relations learning/interpretation, `relations-scalar-evidence-v1.json`, the registered diagnostic and supplied post-main completion metadata, with the previously reviewed P1/P2 coarse claims for the cross-metric comparison. Only saved scalars and manager-supplied verification metadata were read. No implementation, source graph, model, coordinate array or bootstrap sample was inspected or recomputed.

The training-bank and paired development records support the stated generalization pattern for these recipes. All four longer RANK models lower their finite training-bank loss, while their development surrogate losses rise against short RANK in all eight source/size/reference cells, with intervals above zero. Long RANK is worse than long MSE in seven cells; OpenAlex large at 2M remains unresolved, with difference 0.004625 [-0.001964, 0.011210]. The exception is accurately retained.

The metric-mismatch example is supported and correctly localized. Short OpenAlex RANK improves this unseen surrogate over short MSE at both sizes and tiers, while the corresponding previously reviewed primary coarse recalls worsen. This demonstrates that a surrogate improvement in those cells does not imply a coarse-recall improvement. Short MONET small differences remain unresolved; short MONET large losses worsen. The interpretation does not turn those particular observations into a universal surrogate failure or a unique causal mechanism.

The diagnostic uses dimensionless loss, not percentages, and distinguishes finite training-bank values from development-family uncertainty. Training and query/reference pair populations differ; their gap is descriptive. Adaptive timing, one fitted instance, exposed development selection and unadjusted pointwise intervals are disclosed. The supplied verification scalars report zero maximum FP64 rank-witness error in both sources and tiers; that statement is about the registered witnesses, not an independent exhaustive graph audit.

D2 fits nothing, changes no placement function or selection pool, and keeps its evaluation graph out of requests. Root corrected the final link description to identify diagnostic estimates and point separately to the underlying fits' serving reports; I reread the correction. No further scientific correction is required. This review does not admit additional diagnostic populations, loss variants or training rounds.
