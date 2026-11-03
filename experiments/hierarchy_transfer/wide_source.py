"""Bounded source search for extra references and fresh1M-population truth."""
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from gpu import Lease
import source_search as kernels


def bounded_normalized(x):
    result = np.array(x, dtype=np.float64, copy=True)
    if isinstance(x, np.memmap):
        x._mmap.madvise(mmap.MADV_DONTNEED)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def qualify_normalization():
    rng = np.random.default_rng(202610182010)
    fixtures = [rng.normal(size=(37, 17)).astype(np.float32), rng.normal(size=(74, 34))[::2, ::2]]
    original = kernels.normalized
    for x in fixtures:
        before = x.copy()
        np.testing.assert_array_equal(original(x), bounded_normalized(x))
        np.testing.assert_array_equal(x, before)
    kernels.normalized = bounded_normalized
    return {'status': 'passed', 'fixtures': 2, 'same_FP64_values_bitexact': True,
            'input_unchanged': True, 'purpose': 'AvoidsecondfullFP64normalizedquerycopy; arithmeticunchanged.'}


def joined(folder, stem, original, extra):
    result = np.lib.format.open_memmap(folder/stem, mode='w+', dtype=original.dtype, shape=(1048576+2048, 30))
    result[:262144] = original[:262144]
    result[262144:1048576] = extra
    result[1048576:] = original[262144:]
    np.testing.assert_array_equal(result[:262144], original[:262144])
    np.testing.assert_array_equal(result[1048576:], original[262144:])
    result.flush()
    del result


def one(name, out, lease):
    tick = time.monotonic()
    folder = out/name
    folder.mkdir()
    extra_root = H/'wide-roles-v2'/name
    er = read(extra_root/'complete.json')
    original = H/'evaluation-panels-v1'/name
    assert er['original_role_receipt_sha256'] == sha(original/'complete.json')
    for filename in ['extra-vectors.f32.npy', 'extra-rows.u32.npy', 'extra-vector-digest.v16.npy']:
        assert sha(extra_root/filename) == er['files'][filename]
    extra = np.load(extra_root/'extra-vectors.f32.npy', mmap_mode='r')
    training_root = H/'training-panels-v1'/name
    tr = read(training_root/'complete.json')
    assert sha(training_root/'vectors.f32.npy') == tr['files']['vectors.f32.npy']
    training = np.load(training_root/'vectors.f32.npy', mmap_mode='r')
    qualifications = {}
    for label, n, dirname in [('small', 65536, 'source-search-v1'), ('large', 262144, 'large-source-search-v1')]:
        guard()
        old = H/dirname/name
        old_receipt = read(old/'complete.json')
        for filename in ['nearest-support.i32.npy', 'support-cosine.f64.npy']:
            assert sha(old/filename) == old_receipt['files'][filename]
        nearest, cosine, qualified = kernels.support_neighbors(training[:n], extra, lease, folder)
        assert qualified['max_score_error'] <= 1e-12
        oldnn = np.load(old/'nearest-support.i32.npy', mmap_mode='r')
        oldcos = np.load(old/'support-cosine.f64.npy', mmap_mode='r')
        joined(folder, f'{label}-nearest.i32.npy', oldnn, nearest)
        joined(folder, f'{label}-cosine.f64.npy', oldcos, cosine)
        qualifications[label] = {**qualified, 'original_support_neighbors_receipt_sha256': sha(old/'complete.json'),
                                 'original_reference_and_query_neighbors_copied_bitexact': True}
        del nearest, cosine, oldnn, oldcos
        extra._mmap.madvise(mmap.MADV_DONTNEED)
        training._mmap.madvise(mmap.MADV_DONTNEED)
    orr = read(original/'complete.json')
    for filename in ['reference-vectors.f32.npy', 'query-vectors.f32.npy']:
        assert sha(original/filename) == orr['files'][filename]
    oldref = np.load(original/'reference-vectors.f32.npy', mmap_mode='r')
    query = np.load(original/'query-vectors.f32.npy')
    witness = np.unique(np.linspace(0, len(query)-1, 64).astype(int))
    ids0, mass0, ptr0, old_check = kernels.source_truth(oldref, query[witness], lease)
    oldsource = H/'source-search-v1'/name
    oldr = read(oldsource/'complete.json')
    prior = []
    for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        assert sha(oldsource/filename) == oldr['files'][filename]
        prior.append(np.load(oldsource/filename))
    off, ids, mass = prior
    for i, q in enumerate(witness):
        a, b = ptr0[i:i+2]
        left, right = off[q:q+2]
        np.testing.assert_array_equal(ids0[a:b], ids[left:right])
        np.testing.assert_array_equal(mass0[a:b], mass[left:right])
    reference = np.empty((1048576, extra.shape[1]), np.float32)
    reference[:262144] = oldref
    oldref._mmap.madvise(mmap.MADV_DONTNEED)
    reference[262144:] = extra
    extra._mmap.madvise(mmap.MADV_DONTNEED)
    indices, weights, offsets, truth_check = kernels.source_truth(reference, query, lease)
    for filename, value in [('truth-indices.i32.npy', indices), ('truth-weights.f64.npy', weights), ('truth-indptr.i64.npy', offsets)]:
        np.save(folder/filename, value)
    # How much new-neighbor mass replaces the old262K task, before any map score.
    retained = np.array([weights[offsets[i]:offsets[i+1]][indices[offsets[i]:offsets[i+1]] < 262144].sum()/15 for i in range(len(query))])
    np.save(folder/'source15-old-prefix-mass.f64.npy', retained)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'references': 1048576, 'queries': 2048,
              'support_qualification': qualifications, 'truth_qualification': truth_check,
              'old64query_truth_replay_bitexact': True, 'old_truth_replay_qualification': old_check,
              'mean_source15_mass_inside_old_prefix': float(retained.mean()),
              'extra_role_receipt_sha256': sha(extra_root/'complete.json'),
              'original_role_receipt_sha256': sha(original/'complete.json'),
              'training_receipt_sha256': sha(training_root/'complete.json'),
              'seconds': time.monotonic()-tick, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'scope': '1Mreferenceoriginalcosinetruth andsupportNN; oldprefix/queryNNbitexactreused. No mapquality.'}
    write(folder/'complete.json', record)
    return record


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-reference-intent-v1.json')
    write(out/'intent.json', intent)
    qualified = qualify_normalization()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []
    with Lease('hierarchy-transfer-wide-source') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in intent['panels']:
            records.append(one(name, out, lease))
            write(out/'progress.json', {'status': 'wide_source_cases', 'utc': now(), 'completed': len(records), 'total': 4})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'normalization_qualification': qualified, 'panels': records, 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
