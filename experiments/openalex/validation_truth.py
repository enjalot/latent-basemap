"""Exhaustive, tie-aware source-neighbor truth for the frozen validation split."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np

from common import ROOT, sha256, write_json, disk_guard
from gpu import GpuLease
from qualify_selection import load_qualified

K = 15
TOL = 1e-12


def boundary_members(scores, k=K, tolerance=TOL):
    scores = np.asarray(scores, dtype=np.float64)
    boundary = np.partition(scores, -k)[-k]
    inside = scores > boundary + tolerance
    tied = np.abs(scores - boundary) <= tolerance
    ids = np.flatnonzero(inside | tied)
    weights = np.where(inside[ids], 1., (k - int(inside.sum())) / int(tied.sum()))
    if not np.isclose(weights.sum(), k, rtol=0, atol=1e-9):
        raise ValueError('Source truth mass is not k')
    return ids, weights, boundary


def run(root):
    out = root / 'validation/source-truth'
    if (out / 'complete.json').exists():
        receipt = json.loads((out / 'complete.json').read_text())
        for name, info in receipt['files'].items():
            if sha256(out / name) != info['sha256']:
                raise ValueError('Changed source truth')
        return receipt
    qualified, _ = load_qualified(root, verify_vectors=True)
    out.mkdir(parents=True, exist_ok=False)
    contract = {'schema': 'openalex-validation-truth-v1', 'query_offset': 250000, 'query_rows': 5000,
                'reference_offset': 0, 'reference_rows': 250000, 'k': K, 'tie_tolerance': TOL,
                'source_metric': 'original fp16 -> numpy float32 L2-normalize -> float64 dot product; exhaustive every reference',
                'source_boundary_ties': 'all scores within 1e-12 of rank15 share remaining mass; total mass exactly15 per query',
                'final_test_queries_used': False, 'qualified_selection_sha256': sha256(root / 'qualified-selection/complete.json'),
                'gather_sha256': sha256(root / 'candidate-pool/complete.json'), 'code_sha256': sha256(Path(__file__)),
                'planned_map_budgets': [250, 2000], 'started_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out / 'contract.json', contract)
    disk_guard(root, 2**30)
    store = np.load(root / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    x = np.array(store[:255000], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    source_ids = np.load(root / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    np.save(out / 'reference_source_rows.u32.npy', source_ids[:250000])
    np.save(out / 'query_source_rows.u32.npy', source_ids[250000:255000])
    started = time.monotonic()
    offsets, indices, masses, boundaries = [0], [], [], []
    cpu_checks = []
    with GpuLease('openalex-validation-source-truth', root) as lease:
        import torch
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.5)
        ref = torch.from_numpy(x[:250000].astype(np.float64)).cuda()
        for start in range(0, 5000, 64):
            stop = min(start + 64, 5000)
            query = torch.from_numpy(x[250000 + start:250000 + stop].astype(np.float64)).cuda()
            score = query @ ref.T
            boundary = torch.topk(score, K, dim=1, largest=True, sorted=False).values.min(dim=1).values
            inside = score > boundary[:, None] + TOL
            tied = (score - boundary[:, None]).abs() <= TOL
            strict_count = inside.sum(dim=1)
            tie_count = tied.sum(dim=1)
            selected = torch.nonzero(inside | tied)
            row_ids, ref_ids = selected[:, 0], selected[:, 1]
            weight = torch.where(inside[row_ids, ref_ids], torch.ones(len(selected), device='cuda', dtype=torch.float64),
                                 (K - strict_count[row_ids]).double() / tie_count[row_ids])
            ids_cpu, weight_cpu = ref_ids.cpu().numpy().astype('<u4'), weight.cpu().numpy()
            lengths = torch.bincount(row_ids, minlength=len(query)).cpu().numpy()
            boundaries.extend(boundary.cpu().numpy().tolist())
            cursor = 0
            for count in lengths:
                count = int(count)
                if not np.isclose(weight_cpu[cursor:cursor + count].sum(), K, atol=1e-9, rtol=0):
                    raise ValueError('Invalid exhaustive source mass')
                offsets.append(offsets[-1] + count)
                cursor += count
            indices.append(ids_cpu)
            masses.append(weight_cpu)
            if start == 0:
                # All 250K references, independently accumulated on CPU for
                # four fixed witnesses, including complete tie membership.
                for j in range(4):
                    s = np.einsum('ij,j->i', x[:250000], x[250000 + j], dtype=np.float64)
                    expected_ids, expected_weights, expected_boundary = boundary_members(s)
                    a, b = offsets[j], offsets[j + 1]
                    if not np.array_equal(expected_ids, ids_cpu[a:b]) or not np.allclose(expected_weights, weight_cpu[a:b], atol=1e-12, rtol=0):
                        raise ValueError('CPU exhaustive source witness mismatch')
                    cpu_checks.append({'query': j, 'members': len(expected_ids), 'boundary': expected_boundary,
                                       'gpu_boundary_error': abs(boundaries[j] - expected_boundary)})
            lease.check()
            if start % 640 == 0:
                print(f'Exhaustive validation truth {stop}/5000', flush=True)
        lease.check(force=True)
    np.save(out / 'offsets.u64.npy', np.array(offsets, dtype='<u8'))
    np.save(out / 'reference_indices.u32.npy', np.concatenate(indices))
    np.save(out / 'mass.f64.npy', np.concatenate(masses))
    np.save(out / 'boundary.f64.npy', np.array(boundaries, dtype='<f8'))
    result = {**contract, 'status': 'complete', 'wall_seconds': time.monotonic() - started,
              'cpu_exhaustive_witnesses': cpu_checks, 'maximum_members_per_query': int(np.diff(offsets).max()),
              'queries_with_more_than_k_members': int(np.count_nonzero(np.diff(offsets) > K)),
              'observed_device_peak_bytes': lease.peak_bytes,
              'files': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(out.glob('*.npy'))}}
    write_json(out / 'complete.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    run(p.parse_args().root)
