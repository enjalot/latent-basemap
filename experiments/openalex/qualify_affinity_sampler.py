"""CPU-only distribution, boundary and RNG checks for a possible later fit."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from affinity_positive_sampler import rank_from_uniform, sample

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C / 'affinity-sampler-cpu-v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def write(name, value):
    (STUDY / name).write_text(json.dumps(value, indent=2)+'\n')


def run():
    started = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only qualification required')
    STUDY.mkdir(exist_ok=False)
    cdf_study = C / 'affinity-sampler-prep-v2'
    receipt = json.loads((cdf_study / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['gpu_used'] or receipt['final_test_queries_used']:
        raise ValueError('Unqualified CDF')
    path = cdf_study / 'conditional-cdf.f64.npy'
    if digest(path) != receipt['cdf_sha256']:
        raise ValueError('Changed CDF')
    source = Path(__file__).with_name('affinity_positive_sampler.py')
    (STUDY / 'code').mkdir()
    for p in [Path(__file__), source]:
        shutil.copyfile(p, STUDY / 'code' / p.name)
    binding = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'sampler_sha256': digest(source), 'qualifier_sha256': digest(Path(__file__)),
        'cdf_receipt_sha256': digest(cdf_study / 'complete.json'), 'cdf_sha256': receipt['cdf_sha256'],
        'scope': 'CPU distribution/boundary/RNG qualification only; no trained intervention or CUDA qualification',
        'widths': [15, 300], 'weighted': [False, True], 'synthetic_nodes': 512,
        'full_size_batches_per_arm': 128, 'positive_slots': 1638, 'batch_size': 16384,
        'monte_carlo_count_tolerance': '8*sqrt(M*p*(1-p))+5 per bin; no map-quality selection',
        'cpu_threads': 4, 'maximum_seconds': 600, 'gpu_used': False, 'final_test_queries_used': False}
    write('contract.json', binding)
    n, k = 512, 300
    neighbors = (torch.arange(n)[:, None]+torch.arange(1, k+1)[None, :]) % n
    p = np.exp(-np.arange(k)/20.)
    p /= p.sum()
    row = np.minimum(p.cumsum(), 1.); row[-1] = 1.
    cdf = torch.tensor(np.tile(row, (n, 1)), dtype=torch.float64)
    arms = {}
    shared_draw_hashes, final_states = [], []
    for width in [15, 300]:
        for weighted in [False, True]:
            generator = torch.Generator().manual_seed(2026101725)
            rank_counts = np.zeros(width, dtype=np.int64)
            source_counts = np.zeros(n, dtype=np.int64)
            shared = hashlib.sha256()
            checkpoint = None
            for iteration in range(128):
                heads, tails, ranks = sample(neighbors, cdf, generator, width, weighted)
                if torch.any(heads[1638:] == tails[1638:]) or ranks.min() < 0 or ranks.max() >= width:
                    raise ValueError('Illegal endpoint or positive support')
                torch.testing.assert_close(tails[:1638], neighbors[heads[:1638], ranks], rtol=0, atol=0)
                rank_counts += np.bincount(ranks.numpy(), minlength=width)
                source_counts += np.bincount(heads[:1638].numpy(), minlength=n)
                for tensor in [heads, tails[1638:]]:
                    shared.update(tensor.numpy().tobytes())
                if iteration == 63:
                    checkpoint = generator.get_state().clone()
            replay = torch.Generator(); replay.set_state(checkpoint)
            for _ in range(64):
                replayed = sample(neighbors, cdf, replay, width, weighted)
            if not torch.equal(replay.get_state(), generator.get_state()):
                raise ValueError('Sampler restart RNG mismatch')
            for a, b in zip(replayed, (heads, tails, ranks)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            probability = np.diff(row[:width], prepend=0.)/row[width-1] if weighted else np.full(width, 1/width)
            count = rank_counts.sum()
            expected = count*probability
            tolerance = 8*np.sqrt(count*probability*(1-probability))+5
            if np.any(np.abs(rank_counts-expected) > tolerance):
                raise ValueError('Empirical rank law outside declared numerical gate')
            source_tolerance = 8*np.sqrt(count/n*(1-1/n))+5
            if np.any(np.abs(source_counts-count/n) > source_tolerance):
                raise ValueError('Positive source law not uniform')
            arms[f'{width}/{weighted}'] = {'positive_draws': int(count),
                'max_rank_frequency_error': float(np.max(np.abs(rank_counts/count-probability))),
                'max_error_fraction_of_declared_tolerance': float(np.max(np.abs(rank_counts-expected)/tolerance)),
                'source_uniformity': 'passed', 'nonself_noise': 'passed', '64plus64_sampler_restart': 'exact'}
            shared_draw_hashes.append(shared.hexdigest())
            final_states.append(generator.get_state())
    if len(set(shared_draw_hashes)) != 1 or not all(torch.equal(final_states[0], x) for x in final_states):
        raise ValueError('Breadth/weight arm changes shared source/noise draws')
    # Explicit CDF plateaus: zero-mass bins and u=0 must follow right-side inversion.
    plateau = torch.ones((8, 300), dtype=torch.float64)
    plateau[:, :4] = torch.tensor([0., .25, .25, .5])
    u = torch.tensor([0., .125, .25, .375, .5, .75, .875, np.nextafter(1., 0.)], dtype=torch.float64)
    for width in [15, 300]:
        actual = rank_from_uniform(plateau, u, width, True).numpy()
        np.testing.assert_array_equal(actual, [1, 1, 3, 3, 4, 4, 4, 4])
    real = np.load(path, mmap_mode='r')
    failures = json.loads((C / 'affinity-native2m-v1/result-audit.json').read_text())['entropy_outlier_rows_over1percent']
    chosen = np.unique(np.r_[0, 1, 271, 8778, 9021, 1999999, failures,
        np.random.default_rng(2026101726).choice(len(real), 32, replace=False)])
    for width in [15, 300]:
        for weighted in [False, True]:
            for index in chosen:
                row = np.array(real[index], copy=True)
                rng = np.random.default_rng(2026101727+int(index))
                values = np.r_[0., np.nextafter(1., 0.), rng.random(128)]
                rows = torch.tensor(np.tile(row, (len(values), 1)), dtype=torch.float64)
                actual = rank_from_uniform(rows, torch.tensor(values), width, weighted).numpy()
                threshold = np.minimum(values*row[width-1], np.nextafter(row[width-1], 0.))
                expected = np.array([sum(boundary <= value for boundary in row[:width]) for value in threshold]) if weighted else np.minimum((values*width).astype(int), width-1)
                np.testing.assert_array_equal(actual, expected)
    # Practical-baseline noise option remains explicitly self-allowed.
    generator = torch.Generator().manual_seed(2026101728)
    count_self, count_noise = 0, 0
    for _ in range(64):
        heads, tails, _ = sample(neighbors, cdf, generator, 15, False, nonself_noise=False)
        count_self += int((heads[1638:] == tails[1638:]).sum())
        count_noise += len(heads)-1638
    expected = count_noise/n
    if abs(count_self-expected) > 8*np.sqrt(expected*(1-1/n))+5:
        raise ValueError('Self-allowed noise frequency mismatch')
    if digest(source) != binding['sampler_sha256'] or time.monotonic()-started > 600:
        raise ValueError('Changed sampler or exceeded CPU cap')
    result = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': digest(STUDY / 'contract.json'), 'arms': arms,
        'common_source_and_noise_draws_sha256': shared_draw_hashes[0],
        'all_arms_same_final_generator_state': True, 'plateau_boundary_oracle': 'passed',
        'real_cdf_scalar_witness_rows': chosen.tolist(),
        'self_allowed_noise': {'draws': count_noise, 'self_pairs': count_self, 'expected': expected},
        'seconds': time.monotonic()-started, 'gpu_used': False, 'final_test_queries_used': False,
        'limitations': 'CUDA sampling, actual training restart, residency and runtime remain unqualified. No GPU fit registered.'}
    write('complete.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        try:
            run()
        except Exception as exc:
            if STUDY.exists() and not (STUDY / 'complete.json').exists():
                write('error.json', {'status': 'failed', 'error': repr(exc),
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
            raise
