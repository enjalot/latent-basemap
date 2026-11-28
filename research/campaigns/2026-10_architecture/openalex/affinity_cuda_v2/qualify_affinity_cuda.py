"""Training-data-only CUDA qualification; no map evaluation or production fit."""
import os
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import gc
import hashlib
from pathlib import Path
import signal
import time
import numpy as np

from affinity_cuda_common import (C, ROOT, FROZEN, STUDY, read, checked, sha256,
    write_json, qualify_code, qualify_inputs, guard, now, case_name)
import torch
import native
from gpu import GpuLease
from train import normalized, save_checkpoint
from affinity_positive_sampler import sample, rank_from_uniform
from affinity_training_state import TrainingState, digest


def sampler_checks(real, plan, check):
    """CUDA samples against analytical frequencies and independent scalar inversion."""
    n = 512
    neighbors = ((torch.arange(n)[:, None] + torch.arange(1, 301)[None]) % n).int().cuda()
    p = np.exp(-np.arange(300)/20.); p /= p.sum()
    row = np.minimum(p.cumsum(), 1.); row[-1] = 1.
    cdf = torch.tensor(np.tile(row, (n, 1)), dtype=torch.float64, device='cuda')
    records = {}
    for nonself in [False, True]:
        hashes, final_states = [], []
        for width in [15, 300]:
            for weighted in [False, True]:
                generator = torch.Generator(device='cuda').manual_seed(plan['sampler_seed'])
                rank_counts, source_counts = np.zeros(width, dtype=np.int64), np.zeros(n, dtype=np.int64)
                shared = hashlib.sha256()
                self_pairs = 0
                for iteration in range(128):
                    check()
                    heads, tails, ranks = sample(neighbors, cdf, generator, width, weighted, nonself_noise=nonself)
                    if not torch.equal(tails[:1638], neighbors[heads[:1638], ranks].long()):
                        raise ValueError('Sampled neighbor identity mismatch')
                    h, t, r = heads.cpu().numpy(), tails.cpu().numpy(), ranks.cpu().numpy()
                    if r.min() < 0 or r.max() >= width:
                        raise ValueError('Sample rank outside declared support')
                    self_pairs += int(np.sum(h[1638:] == t[1638:]))
                    rank_counts += np.bincount(r, minlength=width)
                    source_counts += np.bincount(h[:1638], minlength=n)
                    shared.update(h.tobytes()); shared.update(t[1638:].tobytes())
                    if iteration == 63:
                        saved_generator = generator.get_state().clone()
                replay = torch.Generator(device='cuda'); replay.set_state(saved_generator)
                for _ in range(64):
                    replayed = sample(neighbors, cdf, replay, width, weighted, nonself_noise=nonself)
                for actual, expected in zip(replayed, (heads, tails, ranks)):
                    if not torch.equal(actual, expected):
                        raise ValueError('CUDA sampler restart differs')
                if not torch.equal(generator.get_state(), replay.get_state()):
                    raise ValueError('CUDA sampler generator restart differs')
                probability = np.diff(row[:width], prepend=0)/row[width-1] if weighted else np.full(width, 1/width)
                count = rank_counts.sum()
                tolerance = 8*np.sqrt(count*probability*(1-probability))+5
                if np.any(np.abs(rank_counts-count*probability) > tolerance):
                    raise ValueError('CUDA rank frequencies fail analytical bound')
                if np.any(np.abs(source_counts-count/n) > 8*np.sqrt(count/n*(1-1/n))+5):
                    raise ValueError('CUDA source frequencies fail uniformity bound')
                noise_count = 128*(16384-1638)
                if nonself and self_pairs:
                    raise ValueError('Self pair under nonself noise')
                if not nonself and abs(self_pairs-noise_count/n) > 8*np.sqrt(noise_count/n*(1-1/n))+5:
                    raise ValueError('Self-allowed noise frequency failed')
                records[f'{nonself}/{width}/{weighted}'] = {'status': 'passed', 'positive_draws': int(count),
                    'self_noise_pairs': self_pairs, 'noise_draws': noise_count,
                    'max_rank_error_fraction_of_tolerance': float(np.max(abs(rank_counts-count*probability)/tolerance)),
                    'restart_64plus64': 'exact'}
                hashes.append(shared.hexdigest()); final_states.append(generator.get_state())
        if len(set(hashes)) != 1 or not all(torch.equal(final_states[0], state) for state in final_states):
            raise ValueError('CUDA positive law changed common source/noise draws')
        records[f'common_draws_nonself{nonself}'] = hashes[0]
    plateau = torch.ones((8, 300), dtype=torch.float64, device='cuda')
    plateau[:, :4] = torch.tensor([0, .25, .25, .5], dtype=torch.float64, device='cuda')
    uniforms = torch.tensor([0, .125, .25, .375, .5, .75, .875, np.nextafter(1., 0.)], dtype=torch.float64, device='cuda')
    for width in [15, 300]:
        np.testing.assert_array_equal(rank_from_uniform(plateau, uniforms, width, True).cpu().numpy(), [1, 1, 3, 3, 4, 4, 4, 4])
    chosen = read(C / 'affinity-sampler-cpu-v1/complete.json')['real_cdf_scalar_witness_rows']
    for index in chosen:
        check()
        row = np.array(real[index], copy=True)
        u = np.r_[0., np.nextafter(1., 0.), np.random.default_rng(2026101727+index).random(128)]
        rows = torch.tensor(np.tile(row, (len(u), 1)), dtype=torch.float64, device='cuda')
        values = torch.tensor(u, dtype=torch.float64, device='cuda')
        for width in [15, 300]:
            for weighted in [False, True]:
                threshold = np.minimum(u*row[width-1], np.nextafter(row[width-1], 0.))
                expected = (np.array([sum(boundary <= value for boundary in row[:width]) for value in threshold])
                            if weighted else np.minimum((u*width).astype(int), width-1))
                np.testing.assert_array_equal(rank_from_uniform(rows, values, width, weighted).cpu().numpy(), expected)
    return {'status': 'passed', 'cases': records, 'real_scalar_witness_rows': chosen, 'plateau_oracles': 'passed'}


def run():
    started = time.monotonic()
    plan = qualify_code()
    check = lambda: guard(started)
    qualify_inputs(plan, check)
    if read(C / 'normalization-runtime-recovery-v1/gpu-queue-terminal.json')['reason'] != 'all_production_stages_complete':
        raise ValueError('Original GPU training queue has not completed')
    if not (C / 'normalization-density-v1/terminal.json').exists():
        raise ValueError('Density supplement controller has not terminated')
    ids = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    if ids.shape != (2000000,) or np.any(ids < 260000):
        raise ValueError('Evaluation rows included in qualification training data')
    source = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    neighbors_path = C / 'large-tsne-2m-v1/graph/neighbors.u32.npy'
    cdf_path = C / 'affinity-sampler-prep-v2/conditional-cdf.f64.npy'
    real = np.load(cdf_path, mmap_mode='r')
    if real.shape != (2000000, 300) or real.dtype != np.float64:
        raise ValueError('Changed CDF representation')
    results, timing = {}, {}
    with GpuLease('openalex-attraction-cuda-qualification', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        def live_check():
            check(); lease.check()
        samplers = sampler_checks(real, plan, live_check)
        write_json(STUDY / 'sampler-complete.json', {**samplers, 'completed_utc': now()})
        vectors = torch.empty((2000000, 768), dtype=torch.float16, device='cuda')
        for begin in range(0, len(ids), 32768):
            live_check()
            end = min(begin+32768, len(ids))
            vectors[begin:end] = torch.from_numpy(normalized(source[ids[begin:end]])).cuda()
        neighbors = torch.from_numpy(np.array(np.load(neighbors_path, mmap_mode='r'), dtype=np.int32)).cuda()
        cdf = torch.from_numpy(np.array(real, copy=True)).cuda()
        if neighbors.shape != (2000000, 300):
            raise ValueError('Changed graph representation')
        resident = {name: tensor.numel()*tensor.element_size() for name, tensor in
                    [('training_vectors', vectors), ('neighbors', neighbors), ('conditional_cdf', cdf)]}
        for dimension in [2, 3]:
            parent_path = C / f'dose/constant-{dimension}d/u0200000/checkpoint.pt'
            for recipe in ['native', 'learned_logit']:
                for width in [15, 300]:
                    for weighted in [False, True]:
                        live_check()
                        name = case_name(dimension, recipe, width, weighted)
                        folder = STUDY / 'cases' / name
                        folder.mkdir(parents=True, exist_ok=False)
                        binding = {'dimension': dimension, 'recipe': recipe, 'width': width, 'weighted': weighted,
                            'parent_checkpoint_sha256': plan['input_sha256'][str(parent_path)],
                            'contract_sha256': sha256(STUDY / 'contract.json'), 'scope': 'qualification_only'}
                        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
                        parent_receipt = read(parent_path.with_name('complete.json'))
                        if parent_receipt['torch_version'] != torch.__version__ or parent_receipt['cuda_version'] != torch.version.cuda:
                            raise ValueError('Changed training runtime')
                        parent_digest = digest(parent)
                        state = TrainingState(parent, binding)
                        state.advance(vectors, neighbors, cdf, 128, live_check)
                        if digest(parent) != parent_digest:
                            raise ValueError('Constructor/training mutated caller parent')
                        full = state.snapshot()
                        del state
                        state = TrainingState(parent, binding)
                        state.advance(vectors, neighbors, cdf, 64, live_check)
                        if digest(parent) != parent_digest:
                            raise ValueError('Split training mutated caller parent')
                        mid = state.snapshot()
                        save_checkpoint(folder / 'mid64.pt', mid)
                        del state, mid, parent
                        gc.collect()
                        saved = torch.load(folder / 'mid64.pt', map_location='cpu', weights_only=False)
                        saved_digest = digest(saved)
                        state = TrainingState(saved, binding, own=True)
                        state.advance(vectors, neighbors, cdf, 64, live_check)
                        if digest(saved) != saved_digest:
                            raise ValueError('Restored training mutated caller checkpoint')
                        del saved
                        resumed = state.snapshot()
                        if full['completed_total'] != 200128 or digest(full) != digest(resumed):
                            raise ValueError('Full128 and restored64plus64 training differ')
                        components = {key: digest(value) for key, value in full.items()}
                        results[name] = {'status': 'passed', 'binding': binding, 'successful_updates': 128,
                            'caller_parent_state_preserved': True, 'caller_resume_state_preserved': True,
                            'full_state_sha256': digest(full), 'resumed_state_sha256': digest(resumed),
                            'component_sha256': components, 'mid64_checkpoint_sha256': sha256(folder / 'mid64.pt'),
                            'overflow_retries_total': full['overflow_retries'], 'beta': float(full['beta'])}
                        write_json(folder / 'restart-audit.json', results[name])
                        del full, resumed
                        if width == 300 and weighted:
                            torch.cuda.synchronize(); timed = time.monotonic()
                            state.advance(vectors, neighbors, cdf, 2048, live_check)
                            torch.cuda.synchronize(); elapsed = time.monotonic()-timed
                            saved = state.snapshot()
                            save_checkpoint(folder / 'timing2176.pt', saved)
                            timing[name] = {'successful_updates': 2048, 'seconds': elapsed,
                                'updates_per_second': 2048/elapsed, 'completed_total': state.completed,
                                'checkpoint_sha256': sha256(folder / 'timing2176.pt'),
                                'scope': 'Weighted300 timing only; not all variants individually timed',
                                'state_sha256': digest(saved)}
                            write_json(folder / 'timing.json', timing[name])
                            del saved
                        del state
                        gc.collect()
                        write_json(STUDY / 'progress.json', {'status': 'qualifying', 'completed_cases': list(results),
                            'completed_timings': list(timing), 'pid': os.getpid(), 'seconds': time.monotonic()-started,
                            'updated_utc': now()})
        lease.check(force=True)
    check()
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > 4*2**30:
        raise ValueError('Qualification storage cap exceeded')
    write_json(STUDY / 'complete.json', {'status': 'passed', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'execution_sha256': sha256(STUDY / 'execution.json'),
        'sampler_receipt_sha256': sha256(STUDY / 'sampler-complete.json'),
        'restart_cases': results, 'timing_cases': timing, 'resident_tensor_bytes': resident,
        'peak_device_bytes': lease.peak_bytes, 'stored_bytes_before_receipt': stored,
        'seconds': time.monotonic()-started, 'training_rows_only': True, 'evaluation_coordinates_produced': False,
        'final_test_queries_used': False, 'production_fit_registered': False,
        'interpretation': 'Implementation and cost qualification only; no fidelity outcome or production admission'})


if __name__ == '__main__':
    def stop(*unused):
        raise InterruptedError('GPU qualification interrupted; outputs retained')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run()
    except Exception as exc:
        write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
