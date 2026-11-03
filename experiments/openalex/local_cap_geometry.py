"""Inductive displacement cap and bounded-memory paired resampling."""
import numpy as np


def capped_coordinates(direct, placed, radius, multiplier):
    old, target = np.asarray(direct, dtype=np.float64), np.asarray(placed, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    if old.shape != target.shape or radius.shape != (len(old),) or not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Invalid local-cap inputs')
    if not all(np.isfinite(x).all() for x in [old, target, radius]) or np.any(radius < 0):
        raise ValueError('Nonfinite coordinates or negative radius')
    displacement = target-old
    length = np.linalg.norm(displacement, axis=1)
    fraction = np.zeros(len(old))
    np.divide(multiplier*radius, length, out=fraction, where=length > 0)
    fraction = np.minimum(fraction, 1.)
    return (old+fraction[:, None]*displacement).astype(np.float32), fraction


def paired_bootstrap(delta, draws, seed, check=lambda: None):
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = np.empty((draws, delta.shape[1]))
    for begin in range(0, draws, 100):
        check()
        count = min(100, draws-begin)
        rows = rng.integers(0, len(delta), size=(count, len(delta)))
        frequencies = np.bincount((rows+np.arange(count)[:, None]*len(delta)).ravel(),
            minlength=count*len(delta)).reshape(count, len(delta))
        values[begin:begin+count] = frequencies @ delta / len(delta)
    return values
