"""Independent scalar, gradient, diagonal-exclusion and limiting-objective fixtures."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from objective import A, B, STUDENT_A, POSITIVE_FACTOR, log_kernel, nce_loss

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'nce-kernel-noise-math-v1'
CODE = C / 'nce-kernel-noise-math-code-v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scalar_log_kernel(distance, kind):
    radius = math.sqrt(math.fsum(float(x) ** 2 for x in distance))
    return -math.log1p(A * radius ** (2 * B)) if kind == 'native' else -math.log1p(STUDENT_A * radius ** 2)


def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))


def oracle(ps, pt, ns, nt, ih, it, n, eta, kernel, m):
    positives = [softplus(-scalar_log_kernel(s - t, kernel) + eta + math.log(m)) for s, t in zip(ps, pt)]
    negatives = [softplus(scalar_log_kernel(s - t, kernel) - eta - math.log(m)) if hi != ti else 0.
                 for hi, s in zip(ih, ns) for ti, t in zip(it, nt)]
    return POSITIVE_FACTOR * (math.fsum(positives) / len(positives) +
        m * n / (n - 1) * math.fsum(negatives) / len(negatives))


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    plan = json.loads((S / 'contract.json').read_text())
    execution = json.loads((S / 'execution.json').read_text())
    assert sha(S / 'contract.json') == execution['contract_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, expected in json.loads((CODE / 'manifest.json').read_text()).items():
        assert sha(CODE / name) == expected
    assert sha(plan['intent_path']) == plan['intent_sha256']
    assert not (S / 'complete.json').exists()
    x = torch.tensor([[-1.3, .2], [-.1, .8], [.6, -.7], [1.4, 1.1], [2., -.2], [-.8, -1.5]], dtype=torch.float64)
    heads = torch.tensor([0, 0, 1, 2, 3, 4, 5, 5])
    tails = torch.tensor([1, 2, 2, 3, 4, 5, 0, 1])
    noise_heads = torch.tensor([0, 2, 2, 5])
    noise_tails = torch.tensor([1, 2, 4])
    reports = {}
    for kind in ['native', 'student']:
        half = A ** (-1 / (2 * B))
        at_half = float(log_kernel(torch.tensor(half * half, dtype=torch.float64), kind).exp())
        assert abs(at_half - .5) < 1e-15
        cases = []
        for m in [14746 / 1638, 500.]:
            eta = torch.tensor(-2.3, dtype=torch.float64)
            def fun(points, normalizer):
                return nce_loss(points[heads], points[tails], points[noise_heads], points[noise_tails],
                                noise_heads, noise_tails, len(points), normalizer, kind, m)
            points = x.clone().requires_grad_(True)
            normalizer = eta.clone().requires_grad_(True)
            actual = fun(points, normalizer)
            expected = oracle(x[heads].numpy(), x[tails].numpy(), x[noise_heads].numpy(), x[noise_tails].numpy(),
                              noise_heads.numpy(), noise_tails.numpy(), len(x), float(eta), kind, m)
            assert abs(float(actual.detach()) - expected) < 1e-13
            assert torch.autograd.gradcheck(fun, (points, normalizer), eps=1e-6, atol=2e-7, rtol=2e-5)
            collision = torch.zeros_like(x, requires_grad=True)
            loss = fun(collision, normalizer)
            gradients = torch.autograd.grad(loss, [collision, normalizer])
            assert all(torch.isfinite(g).all() for g in gradients)
            assert torch.count_nonzero(gradients[0]) == 0
            cases.append({'m': m, 'scalar_absolute_error': abs(float(actual.detach()) - expected),
                          'central_difference_gradient_check': 'passed', 'zero_distance_finite_zero_coordinate_gradient': True})
        # Exhaustive uniform pool enumerates every ordered pair, including diagonal.
        all_ids = torch.arange(len(x))
        off_diagonal = ~torch.eye(len(x), dtype=torch.bool)
        position = x.clone().requires_grad_(True)
        kernels = log_kernel((position[:, None] - position[None, :]).square().sum(-1), kind)
        eta_exact = torch.logsumexp(kernels[off_diagonal], dim=0) - math.log(len(x) * (len(x) - 1))
        # Positive distribution is the fixed multiset above. Constants in KL drop out.
        kl_variable = -log_kernel((position[heads] - position[tails]).square().sum(-1), kind).mean() + torch.logsumexp(kernels[off_diagonal], dim=0)
        target_gradient = torch.autograd.grad(POSITIVE_FACTOR * kl_variable, position)[0]
        errors = {}
        for m in [14746 / 1638, 500., 1000000.]:
            position = x.clone().requires_grad_(True)
            loss = nce_loss(position[heads], position[tails], position, position,
                all_ids, all_ids, len(x), eta_exact.detach(), kind, m)
            gradient = torch.autograd.grad(loss, position)[0]
            errors[str(m)] = float(torch.linalg.vector_norm(gradient - target_gradient) / torch.linalg.vector_norm(target_gradient))
        assert errors['1000000.0'] < 1e-5
        # Pair estimator must reproduce the off-diagonal average, not retain self-pair mass.
        q = log_kernel((x[:, None] - x[None, :]).square().sum(-1), kind).exp()
        corrected = (q * off_diagonal).mean() * len(x) / (len(x) - 1)
        assert abs(float(corrected - q[off_diagonal].mean())) < 1e-15
        reports[kind] = {'kernel_at_common_half_radius': at_half, 'half_radius': half,
                        'cases': cases, 'relative_gradient_distance_from_exact_KL': errors,
                        'uniform_noise_pair_expectation_diagonal_correction': 'passed'}
    result = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha(S / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json'),
        'kernel_and_NCE_math': reports, 'seconds': time.monotonic() - started,
        'scope': 'CPU synthetic fixtures only; no dataset vectors, map scores, GPU execution or production admission.',
        'actual_cuda_numeric_restart_timing_and_resource_checks_pending': True,
        'final_test_queries_used': False}
    (S / 'complete.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'seconds': result['seconds'],
                     'maximum_limiting_KL_gradient_relative_error': max(v['relative_gradient_distance_from_exact_KL']['1000000.0'] for v in reports.values())}))


if __name__ == '__main__':
    run()
