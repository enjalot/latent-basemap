"""Common-draw positive breadth/weight sampler, not yet a trained intervention."""
import torch


def rank_from_uniform(cdf_rows, uniforms, width, weighted):
    if width not in (15, 300) or uniforms.dtype != torch.float64:
        raise ValueError('Expected width15/300 and FP64 uniform variates')
    if not weighted:
        return (uniforms*width).long().clamp_max(width-1)
    if cdf_rows.dtype != torch.float64 or cdf_rows.shape != (len(uniforms), 300):
        raise ValueError('Expected bound FP64 CDF rows')
    selected = cdf_rows[:, :width].contiguous()
    cap = selected[:, -1]
    threshold = torch.minimum(uniforms*cap, torch.nextafter(cap, torch.zeros_like(cap)))
    return torch.searchsorted(selected, threshold[:, None].contiguous(), right=True).squeeze(1)


def sample(neighbors, cdf, generator, width, weighted, positive_count=1638,
           batch_size=16384, nonself_noise=True):
    n, k = neighbors.shape
    if n <= k or k != 300 or cdf.shape != neighbors.shape or cdf.device != neighbors.device:
        raise ValueError('Expected common training graph and CDF')
    if not 0 < positive_count < batch_size:
        raise ValueError('Invalid pair balance')
    device = neighbors.device
    anchors = torch.randint(n, (positive_count,), generator=generator, device=device)
    uniforms = torch.rand(positive_count, generator=generator, device=device, dtype=torch.float64)
    rows = cdf[anchors] if weighted else None
    ranks = rank_from_uniform(rows, uniforms, width, weighted)
    positives = neighbors[anchors, ranks].long()
    noise_heads = torch.randint(n, (batch_size-positive_count,), generator=generator, device=device)
    raw_tails = torch.randint(n-1 if nonself_noise else n, (len(noise_heads),),
                             generator=generator, device=device)
    noise_tails = raw_tails + (raw_tails >= noise_heads).long() if nonself_noise else raw_tails
    return torch.cat([anchors, noise_heads]), torch.cat([positives, noise_tails]), ranks
