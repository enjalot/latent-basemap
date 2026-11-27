"""Exhaustive fixed-reference source truth, without opening confirmation map scores."""
import mmap
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from openalex_confirmation_roles import normalize

OUT = H/'openalex-confirmation3d-truth-v3'
ROLES = H/'openalex-confirmation3d-roles-v3'
PANELS = {'original250k': 250000, 'density2m': 2000000}
WITNESSES = [0, 1, 271, 4999]


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def members(scores):
    boundary = float(np.partition(scores, -15)[-15]); inside = scores > boundary+1e-12; tied = abs(scores-boundary) <= 1e-12
    assert inside.sum() < 15 <= inside.sum()+tied.sum()
    indices = np.flatnonzero(inside | tied).astype(np.uint32)
    weights = np.where(inside[indices], 1., (15-int(inside.sum()))/int(tied.sum()))
    return indices, weights, boundary


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'truth'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-truth-intent-v3.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    for name, digest in read(ROLES/'summary.json')['files'].items(): checked(ROLES/name, digest)
    ids = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); qids = np.load(ROLES/'query_store_rows.u32.npy')
    assert not np.intersect1d(ids, qids).size; np.testing.assert_array_equal(ids[:250000], np.arange(250000))
    storepath = ROOT/'candidate-pool/embeddings.f16.npy'; before = storepath.stat()
    assert {'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns, 'inode': before.st_ino} == plan['embedding_header']
    store = np.load(storepath, mmap_mode='r'); x = np.empty((2000000, 768), np.float32)
    for begin in range(0, len(x), 32768):
        check(); end = min(begin+32768, len(x)); x[begin:end] = normalize(store[ids[begin:end]])
        store._mmap.madvise(mmap.MADV_DONTNEED)
    query = np.load(ROLES/'query-vectors.f32.npy'); np.testing.assert_array_equal(query, normalize(store[qids]))
    oldquery = normalize(store[250000+np.array(WITNESSES)]); store._mmap.madvise(mmap.MADV_DONTNEED)
    expected = {name: {} for name in PANELS}; old_replay_error = 0.
    for number, qi in enumerate(WITNESSES):
        check(); dots = np.einsum('nd,d->n', x, oldquery[number], dtype=np.float64)
        for name, n in PANELS.items():
            old = ROOT/'validation/source-truth' if name == 'original250k' else C/'density-2m-v1/source-truth'
            offsets = np.load(old/'offsets.u64.npy'); a, b = offsets[qi:qi+2]; actual, mass, boundary = members(dots[:n])
            np.testing.assert_array_equal(actual, np.load(old/'reference_indices.u32.npy')[a:b])
            np.testing.assert_allclose(mass, np.load(old/'mass.f64.npy')[a:b], atol=1e-12, rtol=0)
            error = abs(boundary-np.load(old/'boundary.f64.npy')[qi]); assert error <= 1e-12; old_replay_error = max(old_replay_error, error)
        dots = np.einsum('nd,d->n', x, query[qi], dtype=np.float64)
        for name, n in PANELS.items(): expected[name][qi] = members(dots[:n])
    collected = {name: {'offsets': [0], 'ids': [], 'mass': [], 'boundary': []} for name in PANELS}
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32 = False
    with Lease('hierarchy-openalex-confirmation3d-truth') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        reference = torch.empty(x.shape, dtype=torch.float64, device='cuda')
        for begin in range(0, len(x), 32768):
            check(); end = min(begin+32768, len(x)); reference[begin:end] = torch.from_numpy(x[begin:end]).cuda().double(); lease.check()
        for begin in range(0, len(query), 64):
            check(); end = min(begin+64, len(query)); q = torch.from_numpy(query[begin:end].astype(np.float64)).cuda(); all_scores = q @ reference.T
            for name, n in PANELS.items():
                scores = all_scores[:, :n]; boundary = torch.topk(scores, 15, dim=1, largest=True, sorted=False).values.min(1).values
                strict = scores > boundary[:, None]+1e-12; tied = torch.abs(scores-boundary[:, None]) <= 1e-12
                counts = strict.sum(1); bands = tied.sum(1); assert bool(torch.all((counts < 15) & (counts+bands >= 15)))
                selected = torch.nonzero(strict | tied); rows, ref = selected[:, 0], selected[:, 1]
                mass = torch.where(strict[rows, ref], torch.ones(len(ref), dtype=torch.float64, device='cuda'), (15-counts[rows]).double()/bands[rows])
                lengths = torch.bincount(rows, minlength=end-begin).cpu().numpy(); item = collected[name]
                item['ids'].append(ref.cpu().numpy().astype(np.uint32)); item['mass'].append(mass.cpu().numpy()); item['boundary'].extend(boundary.cpu().numpy().tolist())
                for length in lengths: item['offsets'].append(item['offsets'][-1]+int(length))
                del scores, boundary, strict, tied, selected, rows, ref, mass
            del q, all_scores; lease.check(); write(OUT/'progress.json', {'status': 'building_exact_confirmation_source_truth', 'utc': now(), 'queries': end, 'total_queries': 5000})
    summaries = {}; max_error = 0.
    for name, n in PANELS.items():
        item = collected[name]; offsets = np.array(item['offsets'], np.uint64); indices = np.concatenate(item['ids']); mass = np.concatenate(item['mass']); boundary = np.array(item['boundary'])
        assert offsets.shape == (5001,) and np.all(np.diff(offsets) >= 15)
        for q in range(5000): assert abs(mass[offsets[q]:offsets[q+1]].sum()-15) < 1e-9
        for q, (wanted, weights, bound) in expected[name].items():
            a, b = offsets[q:q+2]; np.testing.assert_array_equal(indices[a:b], wanted)
            np.testing.assert_allclose(mass[a:b], weights, atol=1e-12, rtol=0)
            error = abs(boundary[q]-bound); assert error <= 1e-12; max_error = max(max_error, error)
        folder = OUT/name; folder.mkdir()
        for filename, array in [('offsets.u64.npy', offsets), ('reference_indices.u32.npy', indices), ('mass.f64.npy', mass), ('boundary.f64.npy', boundary)]: np.save(folder/filename, array)
        summaries[name] = {'status': 'complete', 'utc': now(), 'references': n, 'queries': 5000, 'source_k': 15,
                          'metric': 'OriginalFP16->NumPyFP32 L2 normalization->FP64 dot, no second normalization',
                          'complete_boundary_tolerance': 1e-12, 'CPU_full_reference_witnesses': WITNESSES,
                          'query_role_sha256': sha(ROLES/'query_store_rows.u32.npy'),
                          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'final_test_queries_used': False}
        write(folder/'complete.json', summaries[name])
    assert np.all(np.asarray(collected['density2m']['boundary']) >= np.asarray(collected['original250k']['boundary'])-1e-12)
    after = storepath.stat(); assert (before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'panels': summaries,
          'old_source_truth_replay_queries': WITNESSES, 'old_replay_max_boundary_error': float(old_replay_error),
          'new_CPU_witness_max_boundary_error': float(max_error), 'sampled_whole_device_peak_bytes': lease.peak,
          'role_summary_sha256': sha(ROLES/'summary.json'), 'confirmation_quality_opened': False, 'final_test_queries_used': False,
          'scope': 'Exact source truth for frozen5K confirmation identities and fixed250K/2M reference roles. Existing source metric replayed on old queries first. No candidate map quality computed.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
