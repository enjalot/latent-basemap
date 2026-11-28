"""Exact scalar oracle from the completed affinity-numerics-v1 worker."""
import math
import numpy as np
from scipy.special import xlogy

def raw_solver_witness(distances, target):
    squared = np.square(np.asarray(distances, dtype=np.float64))
    low, high, tau = -math.inf, math.inf, 1.
    for iteration in range(200):
        w = math.sqrt(tau) * np.exp(-.5 * tau * squared)
        raw_sum = float(w.sum())
        adjusted_sum = raw_sum + np.finfo(np.float64).eps
        proxy_entropy = .5 * tau * float(np.dot(w / adjusted_sum, squared)) + math.log(adjusted_sum) - .5 * math.log(tau)
        difference = proxy_entropy - math.log(target)
        if abs(difference) <= 1e-8:
            break
        if difference > 0:
            low = tau
            tau = tau * 2 if math.isinf(high) else (tau + high) / 2
        else:
            high = tau
            tau = tau / 2 if math.isinf(low) else (tau + low) / 2
    return w / raw_sum, {'iterations': iteration + 1,
        'epsilon_over_raw_sum': np.finfo(np.float64).eps / raw_sum,
        'computed_entropy': proxy_entropy,
        'actual_entropy': float(-xlogy(w / raw_sum, w / raw_sum).sum())}
