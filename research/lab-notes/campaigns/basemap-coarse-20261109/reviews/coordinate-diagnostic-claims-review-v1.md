# D1 independent scalar claims review

November 08, 2026, 10:57 PM EST. **PASS for the reported descriptive claims.**

Scope: scientific claims in `experiments/coordinate-diagnostic-learning.md` and the D1 discussion in `experiments/main-interpretation.md`, checked against `reviews/coordinate-diagnostic-scalar-evidence-v1.json` and the registered D1 estimands. I read saved scalars and supplied verification/accounting metadata only. I did not inspect implementation, models, coordinate arrays or bootstrap samples, or recompute outcomes. This is not independent implementation certification.

The absolute and ratio tables agree with the scalar packet. All eight longer fits have lower full-2M training MSE. Seven development longer/shorter ratios have intervals entirely above one; large MONET MSE is the exception, at 0.898839 [0.841224, 0.959811]. The prominent large OpenAlex MSE example is supported: training ratio 0.0163846, development ratio 1.415773 [1.342834, 1.493778], and reference ratios 1.456006/1.455114. The exception prevents a universal claim that longer fits worsen unseen reconstruction.

The reported units and uncertainty match the registration: fixed-frame squared residuals normalized by the A-only RMS radius squared and averaged over three dimensions; complete training/reference means are finite-population quantities, while development intervals resample paired families. The saved development ratio and development/training ratio records report zero undefined bootstrap denominators; positive training means support the displayed point ratios. No denominator substitution or deletion is needed in these records.

The adaptive timing, one fitted instance per recipe, exposed selection and unadjusted pointwise intervals are disclosed. Lower training error with higher development error supports the stated descriptive generalization gap under these fresh-horizon recipes. It does not uniquely identify memorization, explain the causal source of coarse-recall changes, or establish a general training-length plateau. The page and interpretation retain those limits. D1 changes neither the placement function nor the registered recipe-selection pool.

No scientific correction or additional numerical work is required by this review. Root verification, adoption and the local round-commit gate remain separate responsibilities.
