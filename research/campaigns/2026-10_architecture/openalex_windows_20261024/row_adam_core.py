"""Adam moments advance only for rows present in a sampled interaction."""
import torch


def update(delta, first, second, clocks, rows, gradient, learning_rate, mode, global_step,
           betas=(.9, .999), epsilon=1e-8):
    """Rows must be unique. Inactive rows, moments and clocks are untouched."""
    assert mode in ('localclock', 'maskedglobal')
    beta1, beta2 = betas
    with torch.no_grad():
        g = gradient.clamp(-4., 4.)
        m = beta1*first[rows]+(1-beta1)*g
        v = beta2*second[rows]+(1-beta2)*g.square()
        count = clocks[rows]+1
        clock = count.to(delta.dtype) if mode == 'localclock' else torch.full_like(count, global_step).to(delta.dtype)
        bias1 = 1-torch.pow(torch.full_like(clock, beta1), clock)
        bias2 = 1-torch.pow(torch.full_like(clock, beta2), clock)
        delta[rows] -= learning_rate*(m/bias1[:, None])/(torch.sqrt(v/bias2[:, None])+epsilon)
        first[rows], second[rows], clocks[rows] = m, v, count


def gather(delta, anchor, candidate):
    rows, inverse = torch.unique(torch.cat((anchor, candidate.flatten())), sorted=True, return_inverse=True)
    values = delta[rows].detach().requires_grad_(True)
    return rows, values, inverse[:len(anchor)], inverse[len(anchor):].reshape(candidate.shape)
