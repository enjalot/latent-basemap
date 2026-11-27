"""Source-only defect sampling with bounded inverse-probability weights."""
import numpy as np


def distribution(hits, scheme, uniform_fraction=.25):
    hits = np.asarray(hits, dtype=np.float64)
    assert hits.ndim == 1 and len(hits) and ((hits >= 0) & (hits <= 15)).all()
    n = len(hits)
    assert scheme in ('uniformcdf', 'defectcdf')
    defect = 1-hits/15
    if scheme == 'uniformcdf' or defect.sum() == 0:
        probability = np.full(n, 1/n)
    else:
        probability = uniform_fraction/n+(1-uniform_fraction)*defect/defect.sum()
    cumulative = np.cumsum(probability, dtype=np.float64)
    cumulative /= cumulative[-1]
    cumulative[-1] = 1.
    # Use the intervals of the actual CDF for inverse-probability weights.
    probability = np.diff(np.r_[0., cumulative])
    assert (probability > 0).all()
    assert n*probability.min() >= uniform_fraction-1e-6
    return cumulative, probability
