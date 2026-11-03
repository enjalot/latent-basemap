"""Exact local CLIP graphs and development truth for32 full-density views."""
import gc
import hashlib
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header, membership

OUT = H / 'monet-local-graphs-v1'
ROLES = H / 'monet-regional-roles-v1'
D = Path('/data2/monet')
SPLIT = 19344847
K = 30
TOL = 1e-12


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def norm(a):
    x = np.array(a, np.float32, order='C', copy=True)
    length = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and np.all(length > 0)
    x /= length
    return x


def hashes(a):
    return np.frombuffer(b''.join(hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest()
                                 for row in a), dtype='V16')


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def run():
    started = time.monotonic(); plan = read(H / 'monet-local-graphs-intent-v1.json')
    checked(ROLES / 'summary.json', plan['roles_summary_sha256'])
    write(OUT / 'contract.json', plan)
    roles = read(ROLES / 'summary.json')
    assert roles['status'] == 'complete' and not roles['confirmation_quality_opened']
    for record in roles['source_headers'] + roles['map_headers']:
        assert header(Path(record['path'])) == record
    source = [np.load(D / part / 'clip512.f32.npy', mmap_mode='r') for part in ['pool-20m', 'pool-complement-88m']]
    def gather(rows):
        check(); out = np.empty((len(rows), 512), np.float32); mask = rows < SPLIT
        out[mask] = source[0][rows[mask]]; out[~mask] = source[1][rows[~mask]-SPLIT]
        for a in source: a._mmap.madvise(mmap.MADV_DONTNEED)
        return norm(out)
    query_rows = []; windows = []
    for record in roles['windows']:
        d, w = record['dimension'], record['window']; path = ROLES / f'{d}d-w{w:02d}'
        for name, digest in record['files'].items(): checked(path / name, digest)
        dev = np.load(path / 'development-fullpos.u32.npy'); confirm = np.load(path / 'confirmation-fullpos.u32.npy')
        query_rows += [dev, confirm]; windows.append((d, w, path))
    allq = np.concatenate(query_rows); allq_vectors = gather(allq); allq_hashes = hashes(allq_vectors)
    assert len(np.unique(allq_hashes)) == len(allq_hashes), 'Exact-vector collision between selected query roles'
    sorted_hashes = np.sort(allq_hashes)
    train = np.load(D / 'random-clip-4m/clip-substrate.f32.npy', mmap_mode='r')
    collisions = []
    for begin in range(0, len(train), 65536):
        check(); h = hashes(norm(train[begin:begin+65536])); hit = np.flatnonzero(membership(h, sorted_hashes))
        collisions.extend((hit+begin).tolist())
        if begin % (65536*8) == 0:
            write(OUT / 'progress.json', {'status': 'exact_vector_query_leakage_check', 'utc': now(),
                  'native_training_rows_checked': min(begin+65536, len(train)), 'total': len(train)})
    assert not collisions, f'Queries duplicate native training vectors: {len(collisions)}'
    np.save(OUT / 'query-feature-digests.v16.npy', allq_hashes)
    write(OUT / 'query-leakage.json', {'status': 'passed', 'utc': now(), 'queries': len(allq),
          'native_rows_scanned': len(train), 'exact_normalized_FP32_vector_collisions': 0,
          'query_roles_mutually_vector_disjoint': True, 'query_features_sha256': array_sha(allq_vectors),
          'source_of_query_features': 'Full-corpus CLIP512 arrays; normalizedFP32',
          'confirmation_features_used_only_for_identity_leakage_exclusion': True,
          'confirmation_quality_opened': False})
    del train, allq_vectors; gc.collect()
    records = []
    torch.backends.cuda.matmul.allow_tf32 = False; torch.set_num_threads(2)
    with Lease('hierarchy-monet-exact-local-graphs') as lease:
        for d, w, path in windows:
            tick = time.monotonic(); lease.check()
            folder = OUT / f'{d}d-w{w:02d}'; folder.mkdir()
            ids = np.load(path / 'reference-fullpos.u32.npy'); qids = np.load(path / 'development-fullpos.u32.npy')
            x = gather(ids); q = gather(qids)
            assert not membership(hashes(x), sorted_hashes).any(), 'Exact query-vector leakage into local fit'
            data = torch.from_numpy(x.astype(np.float64)).to('cuda')
            nearest = np.empty((len(x), K), np.int32); values = np.empty((len(x), K), np.float64)
            for begin in range(0, len(x), 2048):
                lease.check(); end = min(begin+2048, len(x))
                score = data[begin:end] @ data.T
                score[torch.arange(end-begin, device='cuda'), torch.arange(begin, end, device='cuda')] = -torch.inf
                val, index = torch.topk(score, K, dim=1)
                nearest[begin:end] = index.cpu().numpy(); values[begin:end] = val.cpu().numpy()
                del score, val, index
            assert not (nearest == np.arange(len(x))[:, None]).any()
            assert all(len(np.unique(row)) == K for row in nearest)
            witnesses = np.linspace(0, len(x)-1, 8, dtype=int)
            cpu = x[witnesses].astype(np.float64) @ x.astype(np.float64).T
            cpu[np.arange(len(witnesses)), witnesses] = -np.inf
            cpu_top = np.sort(np.partition(cpu, -K, axis=1)[:, -K:], axis=1)[:, ::-1]
            np.testing.assert_allclose(cpu_top, values[witnesses], atol=TOL, rtol=0)
            # UMAP graph convention: first entry is exact self at distance zero.
            gi = np.column_stack([np.arange(len(x), dtype=np.int32), nearest])
            gd = np.column_stack([np.zeros(len(x), np.float64), np.maximum(0, 1-values)]).astype(np.float32)
            np.save(folder / 'neighbors-with-self.i32.npy', gi); np.save(folder / 'cosdist-with-self.f32.npy', gd)
            query = torch.from_numpy(q.astype(np.float64)).to('cuda')
            score = query @ data.T; top, index = torch.topk(score, K, dim=1)
            qs = score.cpu().numpy(); qi = index.cpu().numpy().astype(np.int32); qv = top.cpu().numpy()
            direct = q[:8].astype(np.float64) @ x.astype(np.float64).T
            np.testing.assert_allclose(direct, qs[:8], atol=TOL, rtol=0)
            np.save(folder / 'development-nearest.i32.npy', qi)
            np.save(folder / 'development-cosine.f64.npy', qv)
            truth_indices, truth_weights, pointer, boundaries, above_counts, band_counts = [], [], [0], [], [], []
            for row, scores in enumerate(qs):
                boundary = float(qv[row, 14]); above = np.flatnonzero(scores > boundary+TOL)
                band = np.flatnonzero(abs(scores-boundary) <= TOL)
                assert len(above) < 15 and len(band) >= 15-len(above)
                truth_indices.extend(above.tolist()+band.tolist())
                truth_weights.extend([1.]*len(above)+[(15-len(above))/len(band)]*len(band))
                pointer.append(len(truth_indices)); boundaries.append(boundary)
                above_counts.append(len(above)); band_counts.append(len(band))
            np.save(folder / 'truth-indices.u32.npy', np.asarray(truth_indices, np.uint32))
            np.save(folder / 'truth-weights.f64.npy', np.asarray(truth_weights, np.float64))
            np.save(folder / 'truth-indptr.u32.npy', np.asarray(pointer, np.uint32))
            np.save(folder / 'truth-boundary.f64.npy', np.asarray(boundaries, np.float64))
            for i in range(len(q)): assert abs(sum(truth_weights[pointer[i]:pointer[i+1]])-15) < 1e-10
            record = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
                  'reference_rows': len(x), 'development_queries': len(q), 'nonself_neighbors': K,
                  'reference_vectors_sha256': array_sha(x), 'query_vectors_sha256': array_sha(q),
                  'reference_positions_sha256': sha(path / 'reference-fullpos.u32.npy'),
                  'query_positions_sha256': sha(path / 'development-fullpos.u32.npy'),
                  'roles_receipt_sha256': sha(path / 'roles.json'),
                  'source_metric': plan['source_metric'], 'tie_tolerance': TOL,
                  'complete_boundary_band': True, 'strict_above_counts': above_counts, 'boundary_band_counts': band_counts,
                  'CPU_full_reference_training_witnesses': witnesses.tolist(),
                  'CPU_training_top30_max_error': float(abs(cpu_top-values[witnesses]).max()),
                  'CPU_development_allscore_max_error': float(abs(direct-qs[:8]).max()),
                  'exact_query_vector_overlap_with_training': 0, 'seconds': time.monotonic()-tick,
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                  'confirmation_quality_opened': False, 'candidate_quality_computed': False}
            write(folder / 'complete.json', record); records.append(record)
            del data, query, score, top, index, x, q, qs, nearest, values, gi, gd, cpu, direct, cpu_top
            gc.collect(); torch.cuda.empty_cache(); lease.check()
            write(OUT / 'progress.json', {'status': 'exact_local_graphs_and_development_truth', 'utc': now(),
                  'completed': len(records), 'total': 32, 'seconds': time.monotonic()-started})
    for record in roles['source_headers'] + roles['map_headers']: assert header(Path(record['path'])) == record
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'windows': records, 'roles_summary_sha256': sha(ROLES / 'summary.json'),
          'sampled_peak_device_bytes': lease.peak, 'query_leakage_sha256': sha(OUT / 'query-leakage.json'),
          'confirmation_quality_opened': False, 'candidate_quality_computed': False,
          'source_files_unchanged_by_header': True, 'no_embedding_cache_written': True})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
