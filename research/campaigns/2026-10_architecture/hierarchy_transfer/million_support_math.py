"""Bound query memory while retaining the existing exact-candidate search rule."""
import mmap
import time
import numpy as np
import torch
from common import guard, now, write


def normalize(x):
    out = np.array(x, dtype=np.float64, order='C', copy=True)
    for first in range(0, len(out), 8192):
        guard()
        part = out[first:first+8192]
        lengths = np.linalg.norm(part, axis=1, keepdims=True)
        assert np.isfinite(part).all() and np.all(lengths > 0)
        part /= lengths
    if isinstance(x, np.memmap):
        x._mmap.madvise(mmap.MADV_DONTNEED)
    return out


def gather_parts(parts, ids):
    ids = np.asarray(ids)
    ends = np.cumsum([len(x) for x in parts])
    starts = np.r_[0, ends[:-1]]
    assert ids.min() >= 0 and ids.max() < ends[-1]
    result = np.empty((len(ids), parts[0].shape[1]), np.float32)
    group = np.searchsorted(ends, ids, side='right')
    for j in np.unique(group):
        mask = group == j
        result[mask] = parts[j][ids[mask]-starts[j]]
        if isinstance(parts[j], np.memmap):
            parts[j]._mmap.madvise(mmap.MADV_DONTNEED)
    return result


class CandidateSearch:
    def __init__(self, reference, lease):
        self.lease = lease
        self.reference = normalize(reference)
        self.gpu = torch.as_tensor(self.reference.astype(np.float32), device='cuda')

    def close(self):
        del self.gpu, self.reference
        torch.cuda.empty_cache()

    def search(self, parts, k, folder, label, exclude_self=None, batch=1024):
        tick = time.monotonic()
        n = len(self.reference)
        nq = sum(len(x) for x in parts)
        take = min(n-(exclude_self is not None), 96)
        assert k < take and batch > 0 and nq > 0
        if exclude_self is not None:
            exclude_self = np.asarray(exclude_self)
            assert exclude_self.shape == (nq,) and exclude_self.min() >= 0 and exclude_self.max() < n
        index, cosine = np.empty((nq, k), np.int32), np.empty((nq, k), np.float64)
        for begin in range(0, nq, batch):
            self.lease.check()
            end = min(begin+batch, nq)
            query = normalize(gather_parts(parts, np.arange(begin, end)))
            qg = torch.as_tensor(query.astype(np.float32), device='cuda')
            scores = qg @ self.gpu.T
            if exclude_self is not None:
                scores[torch.arange(end-begin, device='cuda'),
                       torch.as_tensor(exclude_self[begin:end].astype(np.int64), device='cuda')] = -torch.inf
            _, candidate = torch.topk(scores, take, dim=1)
            candidate = candidate.cpu().numpy()
            for first in range(0, len(query), 128):
                ids = candidate[first:first+128]
                dots = np.einsum('nd,nkd->nk', query[first:first+len(ids)], self.reference[ids])
                order = np.lexsort((ids, -dots), axis=1)[:, :k]
                index[begin+first:begin+first+len(ids)] = np.take_along_axis(ids, order, axis=1)
                cosine[begin+first:begin+first+len(ids)] = np.take_along_axis(dots, order, axis=1)
            if begin % 8192 == 0:
                write(folder/'progress.json', {'status': label, 'utc': now(), 'rows': end, 'total': nq,
                                              'seconds': time.monotonic()-tick})
        del scores, qg
        torch.cuda.empty_cache()
        boundaries = np.cumsum([len(x) for x in parts])
        witness = np.unique(np.r_[np.linspace(0, nq-1, min(64, nq)).astype(int),
                                  np.arange(max(0, nq-16), nq), boundaries-1, boundaries[:-1]])
        recovery, max_error = [], 0.
        for begin in range(0, len(witness), 8):
            self.lease.check()
            chosen = witness[begin:begin+8]
            query = normalize(gather_parts(parts, chosen))
            oracle = query @ self.reference.T
            if exclude_self is not None:
                oracle[np.arange(len(chosen)), exclude_self[chosen]] = -np.inf
            for row, qid in zip(oracle, chosen):
                cutoff = np.partition(row, -k)[-k]
                strict = np.flatnonzero(row > cutoff+1e-12)
                selected = index[qid]
                assert len(np.unique(selected)) == k
                if exclude_self is not None:
                    assert exclude_self[qid] not in selected
                credit = np.isin(selected, strict).sum()+min(int(np.sum(abs(row[selected]-cutoff) <= 1e-12)), k-len(strict))
                recovery.append(float(credit/k))
                max_error = max(max_error, float(np.max(abs(row[selected]-cosine[qid]))))
        assert np.mean(recovery) >= .995 and min(recovery) >= .98
        assert max_error < 2e-13
        return index, cosine, {'status': 'passed', 'k': k, 'reference_rows': n, 'query_rows': nq,
            'mean_recall': float(np.mean(recovery)), 'minimum_recall': float(min(recovery)),
            'max_cosine_discrepancy': max_error, 'witness_rows': witness.tolist(),
            'witness': 'CPUFP64 exhaustive with strict/cutoff-tie capacity credit',
            'candidate_count': take, 'query_batch': batch, 'query_FP64_memory_bounded': True,
            'self_exclusion': exclude_self is not None, 'seconds': time.monotonic()-tick}


def pca_initials(vectors):
    tick = time.monotonic()
    x = np.array(vectors, np.float64, order='C', copy=True)
    if isinstance(vectors, np.memmap):
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
    mean = x.mean(0)
    x -= mean
    eigenvalues, basis = np.linalg.eigh(x.T @ x)
    basis = basis[:, -3:][:, ::-1]
    for j in range(3):
        if basis[np.argmax(abs(basis[:, j])), j] < 0:
            basis[:, j] *= -1
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=2e-13, rtol=0)
    initial, scales = {}, {}
    for d in [2, 3]:
        y = x @ basis[:, :d]
        scale = float(np.max(abs(y)))
        assert scale > 0
        initial[d] = (y/scale*10).astype(np.float32)
        scales[d] = scale
    del x
    return initial, {'seconds': time.monotonic()-tick, 'rows': len(vectors),
                     'mean': mean.tolist(), 'basis3': basis.tolist(), 'unscaled_maxabs': scales,
                     'top3_gram_eigenvalues': eigenvalues[-3:][::-1].tolist(),
                     'method': 'Same centeredFP64 gram/eigh/canonicalsign/maxabs10 as existing262K; center in-place to avoid a second fullFP64 allocation.'}


def qualification(lease, out):
    from common import H, read, sha
    from source_search import normalized
    rng = np.random.default_rng(202610182620)
    small = rng.normal(size=(513, 17)).astype(np.float32)
    small[1:112] = small[0]
    np.testing.assert_array_equal(normalize(small), normalized(small))
    search = CandidateSearch(small, lease)
    checks = []
    try:
        for batch in [17, 128]:
            _, _, c = search.search([small], 50, out, 'synthetic_ties_and_self', np.arange(len(small)), batch)
            assert c['mean_recall'] == c['minimum_recall'] == 1.
            checks.append(c)
        selected = np.r_[np.arange(10), np.arange(230, 260)]
        parts = [small[:123], small[123:400], small[400:]]
        np.testing.assert_array_equal(gather_parts(parts, selected), small[selected])
    finally:
        search.close()
    actual = []
    for name in ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']:
        root = H/'training-panels-v1'/name
        receipt = read(root/'complete.json')
        assert sha(root/'vectors.f32.npy') == receipt['files']['vectors.f32.npy']
        vectors = np.load(root/'vectors.f32.npy', mmap_mode='r')
        profile = H/'scale-profiles-v1'/name
        roles = H/'evaluation-panels-v1'/name
        neighbors = H/'large-source-search-v1'/name
        positions = np.unique(np.r_[np.linspace(0, len(vectors)-1, 24).astype(int), np.arange(16)])
        search = CandidateSearch(vectors, lease)
        try:
            nn, cos, training_check = search.search([np.asarray(vectors[positions])], 50, out, 'old_training_parity', positions)
            for filename, actual_ in [('neighbors.i32.npy', nn), ('cosine.f64.npy', cos)]:
                assert sha(profile/filename) == read(profile/'complete.json')['files'][filename]
                np.testing.assert_array_equal(actual_, np.load(profile/filename, mmap_mode='r')[positions])
            parts = [np.load(roles/f, mmap_mode='r') for f in ['reference-vectors.f32.npy', 'query-vectors.f32.npy']]
            positions = np.unique(np.r_[np.linspace(0, 264191, 24).astype(int), 262143, 262144, np.arange(264176, 264192)])
            nn, cos, query_check = search.search([gather_parts(parts, positions)], 30, out, 'old_query_parity')
            for filename, actual_ in [('nearest-support.i32.npy', nn), ('support-cosine.f64.npy', cos)]:
                assert sha(neighbors/filename) == read(neighbors/'complete.json')['files'][filename]
                np.testing.assert_array_equal(actual_, np.load(neighbors/filename, mmap_mode='r')[positions])
        finally:
            search.close()
        initials, pca = pca_initials(vectors)
        pca_checks = []
        for d in [2, 3]:
            path = H/'large-maps-v1'/f'{name}-{d}d'/'initial.f32.npy'
            assert sha(path) == read(path.parent/'complete.json')['files'][path.name]
            expected = np.load(path)
            maximum = float(np.max(abs(initials[d].astype(np.float64)-expected)))
            bound = float(2*np.spacing(np.float32(10)))
            assert maximum <= bound, 'PCA reconstruction exceeds two float32 ULPs at canonical scale10'
            pca_checks.append({'dimension': d, 'maximum_absolute_coordinate_difference': maximum,
                'changed_FP32_entries': int(np.count_nonzero(initials[d] != expected)),
                'entries': int(expected.size), 'absolute_tolerance': bound,
                'tolerance_basis': 'Two float32 ULPs at the prescribed maximum coordinate magnitude10; not a relative bound nearzero.',
                'original_initial_file_sha256': sha(path), 'old_control_coordinates_modified': False})
        actual.append({'name': name, 'training_search': training_check, 'query_search': query_check,
                       'same_old_NN_IDs_and_FP64_cosines_bitexact': True, 'PCA_2D_3D_precision_checks': pca_checks,
                       'PCA_seconds': pca['seconds'], 'training_receipt_sha256': sha(root/'complete.json')})
    return {'status': 'passed', 'synthetic_tied_search_fixtures': checks, 'actual_262K_cases': actual,
            'normalization_and_joined_query_replay': True, 'fresh_query_quality_opened': False}
