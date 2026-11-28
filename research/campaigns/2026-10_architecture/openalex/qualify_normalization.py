"""CPU arithmetic, gradient, sampler and continuity oracles for the normalization study."""
from datetime import datetime, timezone
from pathlib import Path
import math
import numpy as np
import torch
from common import ROOT, sha256, write_json
import native
import normalization_objective as objective
from continuity_validation import continuity, exhaustive_witnesses

STUDY = ROOT / 'research/fidelity-20261017/normalization-v1'


def run():
    torch.set_num_threads(4)
    checks = {}
    distances = np.array([0, 1e-6, 1e-3, .1, 1, 10, 10000.], dtype=np.float64)
    source = torch.zeros((len(distances), 2), dtype=torch.float64, requires_grad=True)
    target = torch.tensor(np.column_stack([distances, np.zeros_like(distances)]), requires_grad=True)
    labels = torch.tensor([1, 0, 1, 0, 1, 0, 1], dtype=torch.float64)
    beta = torch.tensor(-.7, dtype=torch.float64, requires_grad=True)
    q = 1 / (1 + native.CONFIG['a'] * distances ** (2 * native.CONFIG['b']))
    for arm in objective.ARMS:
        value = objective.loss_function(source, target, labels, beta, arm)
        if arm == 'plain_bce':
            prob = np.clip(q, 1e-7, 1 - 1e-7)
            expected = -(labels.detach().numpy() * np.log(prob) + (1 - labels.detach().numpy()) * np.log1p(-prob)).mean()
        else:
            logit = np.log(q) - float(beta.detach())
            expected = (np.logaddexp(0, logit) - labels.detach().numpy() * logit).mean()
        np.testing.assert_allclose(float(value.detach()), expected, atol=1e-12, rtol=0)
        gradients = torch.autograd.grad(value, [source, target], retain_graph=True)
        if not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError('Nonfinite endpoint gradient')
        np.testing.assert_array_equal(gradients[0][0].numpy(), [0, 0])
        checks[f'{arm}_scalar_loss_zero_and_extreme_gradients'] = 'passed'
    value = objective.loss_function(source, target, labels, beta, 'learned_logit')
    grad = torch.autograd.grad(value, beta)[0]
    expected = (labels - torch.sigmoid(torch.log(torch.tensor(q)) - beta)).mean()
    torch.testing.assert_close(grad, expected, atol=1e-14, rtol=0)
    eps = 1e-6
    plus = objective.loss_function(source, target, labels, beta + eps, 'learned_logit')
    minus = objective.loss_function(source, target, labels, beta - eps, 'learned_logit')
    np.testing.assert_allclose(float(grad), float(((plus - minus) / (2 * eps)).detach()), atol=1e-9, rtol=0)
    fixed = objective.loss_function(source, target, labels, torch.tensor(0., dtype=torch.float64), 'fixed_logit')
    learned = objective.loss_function(source, target, labels, torch.tensor(0., dtype=torch.float64, requires_grad=True), 'learned_logit')
    torch.testing.assert_close(fixed, learned, atol=0, rtol=0)
    for left, right in zip(torch.autograd.grad(fixed, [source, target]), torch.autograd.grad(learned, [source, target])):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    checks['beta_gradient_analytic_and_finite_difference'] = 'passed'
    checks['fixed_learned_initial_losses_and_model_coordinate_gradients_exact'] = 'passed'
    a = torch.tensor([[.2, .5], [3., 1.]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[.1, .1], [-2., 3.]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([0., 1.], dtype=torch.float64)
    for arm in objective.ARMS:
        if not torch.autograd.gradcheck(lambda x, y: objective.loss_function(x, y, t, beta, arm), (a, b)):
            raise ValueError('Endpoint finite-difference gradient check')
    checks['endpoint_finite_difference_gradients'] = 'passed'
    for n in [17, 513]:
        for head in range(n):
            compressed = np.arange(n - 1)
            np.testing.assert_array_equal(compressed + (compressed >= head), np.delete(np.arange(n), head))
        neighbors = ((torch.arange(n)[:, None] + torch.arange(1, 16)[None]) % n).int()
        generator = torch.Generator().manual_seed(2026101713)
        state = generator.get_state()
        source_ids, target_ids = objective.sample(neighbors, generator)
        if bool(torch.any(source_ids[native.POSITIVES:] == target_ids[native.POSITIVES:])):
            raise ValueError('Self noise pair')
        if not bool((neighbors[source_ids[:native.POSITIVES]] == target_ids[:native.POSITIVES, None]).any(dim=1).all()):
            raise ValueError('Positive identity mismatch')
        generator.set_state(state)
        replay = objective.sample(neighbors, generator)
        for x, y in zip((source_ids, target_ids), replay):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    checks['uniform_nonself_bijection_positive_membership_and_sampler_replay'] = 'passed'
    offsets = np.array([0, 2], dtype=np.uint64)
    references = np.array([[0.], [1.], [2.], [3.]])
    queries = np.array([[0.]])
    for ids, expected in [([0, 1], 1.), ([2, 3], 0.)]:
        values, _ = continuity(references, queries, offsets, np.array(ids), np.ones(2), k=2)
        np.testing.assert_allclose(values, expected, atol=1e-14, rtol=0)
        exhaustive_witnesses(references, queries, offsets, np.array(ids), np.ones(2), values, k=2)
    tied = np.array([[0.], [0.], [0.], [1.]])
    values, _ = continuity(tied, queries, offsets, np.array([0, 3]), np.ones(2), k=2)
    np.testing.assert_allclose(values, 2 / 9, atol=1e-14, rtol=0)
    exhaustive_witnesses(tied, queries, offsets, np.array([0, 3]), np.ones(2), values, k=2)
    zeros = np.zeros((4, 1)); tied_offsets = np.array([0, 4], dtype=np.uint64)
    values, _ = continuity(zeros, queries, tied_offsets, np.arange(4), np.full(4, .5), k=2)
    np.testing.assert_allclose(values, .5, atol=1e-14, rtol=0)
    exhaustive_witnesses(zeros, queries, tied_offsets, np.arange(4), np.full(4, .5), values, k=2)
    checks['continuity_perfect_worst_map_ties_and_simultaneous_source_map_ties'] = 'passed'
    rng = np.random.default_rng(2026101714)
    for dimension in [2, 3]:
        references, queries = rng.normal(size=(100, dimension)), rng.normal(size=(4, dimension))
        ids = np.concatenate([rng.choice(100, 15, replace=False) for _ in queries])
        offsets = np.arange(0, 61, 15, dtype=np.uint64); mass = np.ones(60)
        values, _ = continuity(references, queries, offsets, ids, mass)
        exhaustive_witnesses(references, queries, offsets, ids, mass, values)
        moved, _ = continuity(references * 73 + 19, queries * 73 + 19, offsets, ids, mass)
        np.testing.assert_array_equal(values, moved)
    checks['continuity_random_full_distance_witnesses_and_similarity_transform'] = 'passed'
    STUDY.mkdir(exist_ok=True)
    sources = [Path(__file__), Path(objective.__file__), Path(__file__).with_name('continuity_validation.py')]
    result = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(), 'checks': checks,
        'files_sha256': {p.name: sha256(p) for p in sources},
        'actual_noise_positive_ratio': (native.BATCH - native.POSITIVES) / native.POSITIVES,
        'ordered_nonself_noise_probability': 1 / (2000000 * 1999999),
        'beta_relation': 'beta=logZ+log(actual_noise_positive_ratio)-log(N*(N-1))',
        'gpu_full_state_restart_and_throughput_gates_pending': True, 'final_test_queries_used': False}
    write_json(STUDY / 'cpu-qualification.json', result)
    print(result)


if __name__ == '__main__':
    run()
