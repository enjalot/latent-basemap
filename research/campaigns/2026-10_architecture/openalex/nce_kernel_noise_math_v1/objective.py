"""NCE with common global noise-pair estimator; native or matched-radius Student kernel."""
import math
import torch
from torch.nn import functional as F

A = 1.9328
B = .7905
STUDENT_A = A ** (1 / B)
POSITIVE_FACTOR = 1638 / 16384


def log_kernel(squared_distance, kernel):
    if kernel == 'native':
        radial = torch.where(squared_distance == 0, torch.zeros_like(squared_distance),
            squared_distance.clamp_min(torch.finfo(squared_distance.dtype).tiny).pow(B))
        return -torch.log1p(A * radial)
    if kernel == 'student':
        return -torch.log1p(STUDENT_A * squared_distance)
    raise ValueError('Unregistered kernel')


def nce_loss(positive_source, positive_target, noise_source, noise_target,
             noise_source_ids, noise_target_ids, population, log_mean_kernel, kernel, m):
    """Independent uniform noise pools yield a correlated, unbiased pair-mean estimator.

    The diagonal correction is exact in expectation: E[1(i!=j)f(i,j)]*N/(N-1).
    m is the NCE prior/weight ratio. Both m levels use the same number of
    sampled noise vectors and Cartesian pairs; m is not an independence count.
    """
    assert population > 1 and m > 0
    assert positive_source.shape == positive_target.shape
    assert noise_source.shape[0] == len(noise_source_ids)
    assert noise_target.shape[0] == len(noise_target_ids)
    dtype = torch.float64 if positive_source.dtype == torch.float64 else torch.float32
    ps, pt = positive_source.to(dtype), positive_target.to(dtype)
    ns, nt = noise_source.to(dtype), noise_target.to(dtype)
    positive_distance = (ps - pt).square().sum(-1)
    noise_distance = (ns[:, None, :] - nt[None, :, :]).square().sum(-1)
    shift = log_mean_kernel + math.log(m)
    positive_logits = log_kernel(positive_distance, kernel) - shift
    noise_logits = log_kernel(noise_distance, kernel) - shift
    valid = noise_source_ids[:, None] != noise_target_ids[None, :]
    positive = F.softplus(-positive_logits).mean()
    # Divide by the fixed pool-product count, not the random valid-pair count.
    noise = (F.softplus(noise_logits) * valid).mean() * (population / (population - 1))
    # Fixed positive coefficient keeps the two m levels on the same loss scale.
    return POSITIVE_FACTOR * (positive + m * noise)
