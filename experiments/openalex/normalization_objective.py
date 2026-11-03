"""Matched plain, fixed-logit and learned-normalization neighbor objectives."""
import math
import torch
import native

ARMS = ['plain_bce', 'fixed_logit', 'learned_logit']
BETA_LR = .001


def sample(neighbors, generator):
    """Uniform directed positives and uniform ordered nonself noise pairs."""
    n, device = len(neighbors), neighbors.device
    if n <= 15 or neighbors.shape[1] != 15:
        raise ValueError('Expected a directed k15 graph')
    def rand(high, count):
        return torch.randint(high, (count,), generator=generator, device=device)
    anchors = rand(n, native.POSITIVES)
    positive = neighbors[anchors, rand(15, native.POSITIVES)].long()
    heads = rand(n, native.BATCH - native.POSITIVES)
    compressed = rand(n - 1, len(heads))
    tails = compressed + (compressed >= heads).long()
    return torch.cat([anchors, heads]), torch.cat([positive, tails])


def loss_function(source, target, labels, beta, arm):
    if arm not in ARMS:
        raise ValueError('Unknown objective family')
    # Production AMP outputs are promoted toFP32; FP64 inputs support independent CPU oracles.
    source = source if source.dtype == torch.float64 else source.float()
    target = target if target.dtype == torch.float64 else target.float()
    r2 = (source - target).square().sum(dim=1)
    radial = torch.where(r2 == 0, torch.zeros_like(r2),
        r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(native.CONFIG['b']))
    log_kernel = -torch.log1p(native.CONFIG['a'] * radial)
    if arm == 'plain_bce':
        q = torch.pow(1 + native.CONFIG['a'] * radial, -1.).clamp(1e-7, 1 - 1e-7)
        return torch.nn.functional.binary_cross_entropy(q, labels, reduction='mean')
    return torch.nn.functional.binary_cross_entropy_with_logits(log_kernel - beta, labels, reduction='mean')


def step(model, optimizer, scaler, vectors, roles, beta, arm):
    source, target = roles
    labels = torch.cat([torch.ones(native.POSITIVES, device=vectors.device),
        torch.zeros(native.BATCH - native.POSITIVES, device=vectors.device)])
    retries = 0
    for _ in range(9):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            z = model(vectors[torch.cat([source, target])])
        loss = loss_function(z[:native.BATCH], z[native.BATCH:], labels, beta, arm)
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite objective loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        parameters = list(model.parameters()) + ([beta] if arm == 'learned_logit' else [])
        if any(p.grad is None for p in parameters):
            raise ValueError('Missing model or normalizer gradient')
        if not all(bool(torch.isfinite(p.grad).all()) for p in parameters):
            old = scaler.get_scale()
            if old <= 1:
                raise ValueError('Nonfinite gradients at minimum AMP scale')
            scaler.step(optimizer); scaler.update()
            if scaler.get_scale() != old * .5:
                raise ValueError('Unexpected AMP retry state')
            retries += 1
            continue
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        beta_grad = float(beta.grad) if arm == 'learned_logit' else None
        old = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        if scaler.get_scale() < old or not bool(torch.isfinite(beta)):
            raise ValueError('Skipped update or nonfinite normalizer')
        if arm != 'learned_logit' and float(beta) != 0:
            raise ValueError('Fixed normalizer changed')
        return {'loss': float(loss.detach()), 'gradient_norm': float(norm),
            'beta': float(beta.detach()), 'beta_gradient': beta_grad,
            'log_Z': float(beta.detach()) - math.log((native.BATCH - native.POSITIVES) / native.POSITIVES)
                     + math.log(len(vectors) * (len(vectors) - 1)),
            'amp_scale': scaler.get_scale(), 'overflow_retries': retries}
    raise RuntimeError('More than eight retries on one fixed sampled batch')
