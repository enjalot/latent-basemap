"""Cap final displacement, preserving every already-admissible FP32 row."""
import math
import numpy as np


def totalcap(base, proposed, limit=5.):
    assert base.dtype == proposed.dtype == np.float32
    assert base.shape == proposed.shape and base.ndim == 2
    assert np.isfinite(base).all() and np.isfinite(proposed).all()
    assert math.isfinite(limit) and limit > 0
    delta = proposed.astype(np.float64)-base
    lengths = np.linalg.norm(delta, axis=1)
    active = lengths > limit
    result = proposed.copy()
    if active.any():
        origin = base[active]
        clipped = (origin.astype(np.float64)+delta[active]*(limit/lengths[active,None])).astype(np.float32)
        for iteration in range(17):
            outside = np.linalg.norm(clipped.astype(np.float64)-origin, axis=1) > limit
            if not outside.any():
                break
            if iteration == 16:
                raise ArithmeticError('FP32 inward rounding did not satisfy final bound')
            clipped[outside] = np.nextafter(clipped[outside], origin[outside])
        result[active] = clipped
    assert np.all(np.linalg.norm(result.astype(np.float64)-base, axis=1) <= limit)
    return result, active


def scalar_cap(base, proposed, limit=5.):
    """Independent scalar arithmetic and scalar norm for diagnostic witnesses."""
    answer = proposed.copy()
    for row, (origin, point) in enumerate(zip(base, proposed)):
        delta = [float(b)-float(a) for a,b in zip(origin,point)]
        length = math.sqrt(math.fsum(x*x for x in delta))
        if length <= limit:
            continue
        candidate = np.array([float(a)+d*limit/length for a,d in zip(origin,delta)],dtype=np.float32)
        for iteration in range(17):
            length = math.sqrt(math.fsum((float(a)-float(b))**2 for a,b in zip(candidate,origin)))
            if length <= limit:
                break
            if iteration == 16:
                raise ArithmeticError('Scalar inward rounding failed')
            candidate = np.array([np.nextafter(a,b) for a,b in zip(candidate,origin)],dtype=np.float32)
        answer[row] = candidate
    return answer
