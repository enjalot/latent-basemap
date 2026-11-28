"""Frozen local source tangent frames; canonical per-request CUDA arithmetic."""
import numpy as np

WIDTH = 256


def rotation(torch, projected, target):
    cross = torch.bmm(projected.transpose(1, 2), target)
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    result = torch.bmm(u, vh)
    zero = cross.square().sum(dim=(1, 2)) == 0
    result[zero] = torch.eye(2, device=result.device, dtype=result.dtype)
    return result


def frames(torch, delta, target, mask, basis):
    """Return small dual coefficients rather than storing 768-dimensional frames."""
    n, k, d = delta.shape
    assert n <= WIDTH and k == 15 and target.shape == (n, 15, 2)
    z = torch.zeros((WIDTH, 15, d), device='cuda', dtype=torch.float32)
    z[:n] = delta*mask[:, :, None]
    t = torch.zeros((WIDTH, 15, 2), device='cuda', dtype=torch.float64)
    t[:n] = target.double()*mask[:, :, None]
    count = torch.ones(WIDTH, device='cuda', dtype=torch.float64)
    count[:n] = mask.sum(dim=1).clamp(min=1)
    g = torch.bmm(z, z.transpose(1, 2)).double()
    eigen, vectors = torch.linalg.eigh(g)
    value = eigen[:, -2:].flip(1)
    vectors = vectors[:, :, -2:].flip(2)
    trace = g.diagonal(dim1=1, dim2=2).sum(dim=1)
    active = value > torch.maximum(trace[:, None]*1e-8, torch.full_like(value, 1e-12))
    coefficient = vectors/torch.sqrt(value.clamp(min=1e-12))[:, None, :]
    coefficient *= active[:, None, :]
    projected = torch.bmm(g, coefficient)
    orient = rotation(torch, projected, t)
    coefficient = torch.bmm(coefficient, orient)
    # Invalid stencil rows contribute no basis vector, including zero-eigenvalue noise.
    padded_mask = torch.zeros((WIDTH, 15), device='cuda', dtype=torch.bool)
    padded_mask[:n] = mask
    coefficient *= padded_mask[:, :, None]
    scale2 = projected.square().sum(dim=(1, 2))/count
    random_projected = torch.matmul(z, basis).double()
    random_rotation = rotation(torch, random_projected, t)
    random_scale2 = random_projected.square().sum(dim=(1, 2))/count
    captured = (value.clamp(min=0)*active).sum(dim=1)/trace.clamp(min=1e-24)
    return dict(coefficient=coefficient[:n].float().cpu().numpy(),
        scale2=scale2[:n].cpu().numpy(), random_rotation=random_rotation[:n].float().cpu().numpy(),
        random_scale2=random_scale2[:n].cpu().numpy(), captured=captured[:n].float().cpu().numpy())


def directions(torch, query, center, neighbors, coefficient, scale2, random_rotation, random_scale2, basis, method):
    n, d = query.shape
    assert n <= WIDTH and neighbors.shape == (n, 15, d)
    q = torch.zeros((WIDTH, d), device='cuda', dtype=torch.float32)
    q[:n] = torch.as_tensor(query, device='cuda')-center
    if method == 'micro_tangent':
        z = torch.zeros((WIDTH, 15, d), device='cuda', dtype=torch.float32)
        z[:n] = neighbors-center[:, None]
        c = torch.zeros((WIDTH, 15, 2), device='cuda', dtype=torch.float32)
        c[:n] = coefficient
        dot = torch.bmm(q[:, None], z.transpose(1, 2))
        projected = torch.bmm(dot, c)[:, 0]
        scale = scale2
    else:
        assert method == 'micro_randomproj'
        r = torch.zeros((WIDTH, 2, 2), device='cuda', dtype=torch.float32)
        r[:n] = random_rotation
        projected = torch.bmm((q@basis)[:, None], r)[:, 0]
        scale = random_scale2
    value = projected[:n].cpu().numpy().astype(np.float64)
    denominator = np.sqrt(np.maximum(np.asarray(scale, np.float64), 1e-24)+np.sum(value*value, axis=1))
    return value/denominator[:, None]
