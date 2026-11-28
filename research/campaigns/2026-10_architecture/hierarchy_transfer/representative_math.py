"""Deterministic support selectors and independent distance qualifications."""
import time
import numpy as np
from scipy.spatial.distance import cdist
import torch
from common import guard, now, write


def first_per_family(family, count):
    _, first = np.unique(family, return_index=True)
    indices = np.sort(first)[:count].astype(np.int32)
    assert len(indices) == count and len(np.unique(family[indices])) == count
    return indices


def unit64(x):
    result = np.array(x, np.float64)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def greedy(x, count, device, check, folder=None, deadline=None):
    """Follow FP64 chord-distance ordering; the CPU oracle follows selected IDs."""
    tick = time.monotonic()
    n = len(x)
    data = torch.as_tensor(x, dtype=torch.float64, device=device)
    minimum = torch.full((n,), float('inf'), dtype=torch.float64, device=device)
    used = torch.zeros(n, dtype=torch.bool, device=device)
    sequence = np.empty(count, np.int32)
    cpu_min = np.full(n, np.inf)
    cpu_used = np.zeros(n, bool)
    oracle_steps = min(64, count)
    max_greedy_gap, max_update_error = 0., 0.
    performance_tick, canary = None, None
    for step in range(count):
        if step % 128 == 0:
            check()
        selected = 0 if step == 0 else int(torch.argmax(minimum.masked_fill(used, -1)).item())
        assert not cpu_used[selected]
        sequence[step] = selected
        if step < oracle_steps:
            if step:
                optimum = float(cpu_min[~cpu_used].max())
                gap = max(0., optimum-float(cpu_min[selected]))
                assert gap <= 1e-12, ('greedy_oracle', step, gap)
                max_greedy_gap = max(max_greedy_gap, gap)
            difference = x-x[selected]
            distance = np.einsum('nd,nd->n', difference, difference)
            cpu_min = np.minimum(cpu_min, distance)
            del difference, distance
        distance = torch.clamp(2-2*(data @ data[selected]), min=0)
        distance[selected] = 0
        minimum = torch.minimum(minimum, distance)
        used[selected] = True
        cpu_used[selected] = True
        if step < oracle_steps:
            observed = minimum.cpu().numpy()
            error = float(abs(observed-cpu_min).max())
            max_update_error = max(max_update_error, error)
            assert error <= 1e-12
        if step == oracle_steps-1:
            performance_tick = time.monotonic()
        if folder is not None and (step+1) % 1024 == 0:
            elapsed = time.monotonic()-performance_tick
            elapsed_steps = step+1-oracle_steps
            if step+1 == 1024:
                estimate = elapsed/elapsed_steps*(count-step-1)
                canary = {'utc': now(), 'full_reservoir_rows': n, 'dimension': x.shape[1],
                          'selected': 1024, 'seconds_after_CPU_oracle': elapsed,
                          'timed_iterations': elapsed_steps, 'estimated_remaining_seconds': estimate,
                          'admission_margin': '1.5timesestimateplus90secondsinsideoriginalstudydeadline'}
                write(folder/'selection-canary.json', canary)
                np.save(folder/'canary-selection-order.i32.npy', sequence[:1024])
                if deadline is not None:
                    assert time.time()+1.5*estimate+90 < deadline, 'full-support selection timing gate'
            write(folder/'progress.json', {'status': 'farthest_first_selection', 'utc': now(), 'selected': step+1,
                  'target': count, 'maximum_squared_chord_distance': float(minimum.max().item())})
    minimum = minimum.cpu().numpy()
    assert len(np.unique(sequence)) == count
    np.testing.assert_array_equal(minimum[sequence], np.zeros(count))
    return sequence, minimum, {'seconds': time.monotonic()-tick, 'CPU_full_reservoir_greedy_steps': oracle_steps,
          'maximum_greedy_gap': max_greedy_gap, 'maximum_running_distance_error': max_update_error,
          'timing_canary': canary}


def distance_witness(x, indices, observed, count=512):
    selected = x[indices]
    witness = np.sort(np.random.default_rng(202610182030).choice(len(x), min(count, len(x)), replace=False))
    error = 0.
    for begin in range(0, len(witness), 16):
        guard()
        rows = witness[begin:begin+16]
        # Direct coordinate differences inside SciPy, independent of 2-2dot.
        expected = cdist(x[rows], selected, metric='sqeuclidean').min(axis=1)
        error = max(error, float(abs(expected-observed[rows]).max()))
        np.testing.assert_allclose(expected, observed[rows], atol=1e-12, rtol=0)
    return {'rows': witness.tolist(), 'maximum_squared_distance_error': error,
            'oracle': 'SciPydirectsquaredEuclideandistanceagainstALLselectedpoints'}


def coverage(x, indices, device, check):
    data = torch.as_tensor(x, dtype=torch.float64, device=device)
    selected = data[torch.as_tensor(indices.astype(np.int64), device=device)]
    result = np.empty(len(x), np.float64)
    for begin in range(0, len(x), 256):
        check()
        maximum = (data[begin:begin+256] @ selected.T).max(dim=1).values
        result[begin:begin+256] = torch.clamp(2-2*maximum, min=0).cpu().numpy()
    result[indices] = 0
    return result


def fixtures(device='cpu', check=guard):
    rng = np.random.default_rng(202610182030)
    cases = [unit64(rng.normal(size=(101, 7))),
             np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 0.]])]
    records = []
    for number, x in enumerate(cases):
        count = min(17, len(x))
        distances = cdist(x, x, metric='sqeuclidean')
        selected, minimum, used = [], np.full(len(x), np.inf), np.zeros(len(x), bool)
        for step in range(count):
            i = 0 if step == 0 else int(np.argmax(np.where(used, -1, minimum)))
            selected.append(i)
            used[i] = True
            minimum = np.minimum(minimum, distances[:, i])
        observed, result, _ = greedy(x, count, device, check)
        np.testing.assert_array_equal(observed, np.asarray(selected))
        np.testing.assert_allclose(result, minimum, atol=1e-12, rtol=0)
        np.testing.assert_allclose(coverage(x, observed, device, check), minimum, atol=1e-12, rtol=0)
        records.append({'fixture': number, 'rows': len(x), 'selected': count,
                        'sequence_exact': True, 'maximum_distance_error': float(abs(result-minimum).max())})
    family = np.array([5, 5, 3, 4, 3, 7, 8, 7])
    np.testing.assert_array_equal(first_per_family(family, 4), [0, 2, 3, 5])
    return {'status': 'passed', 'device': str(device), 'farthest_first': records, 'first_family_order_witness': True}
