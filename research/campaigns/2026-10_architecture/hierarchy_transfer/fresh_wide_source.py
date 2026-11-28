"""Query-only exhaustive 1M-reference truth; reuse main cohorts and placements."""
import argparse
import gc
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from gpu import Lease
from fresh_wide_math import WideWorkflow, NREF, OLD
from fresh_validation_math import upstream as main_upstream, subset_truth
from wide_source import qualify_normalization
import source_search as kernels


def one(w, name, out, lease):
    tick = time.monotonic(); folder = out/name; folder.mkdir()
    role, positions, families = w.main.query_role(name)
    main_source = H/w.main.intent['source_stage']/name; msr = w.receipt(main_source)
    np.testing.assert_array_equal(positions, w.local_array(main_source, 'role-positions.i32.npy'))
    np.testing.assert_array_equal(families, w.local_array(main_source, 'query-family.npy'))
    queries = np.array(w.local_array(role, 'query-vectors.f32.npy')[positions])
    pop = w.populations[name]; prefix, extra = w.array(pop['reference_vectors']), w.array(pop['extra_reference_vectors'])
    references = np.empty((NREF, prefix.shape[1]), np.float32)
    for begin, a in [(0, prefix), (OLD, extra)]:
        for lo in range(0, len(a), 8192):
            guard(); references[begin+lo:begin+lo+len(a[lo:lo+8192])] = a[lo:lo+8192]
            if isinstance(a, np.memmap): a._mmap.madvise(mmap.MADV_DONTNEED)
    start = time.monotonic()
    ids, mass, ip, check = kernels.source_truth(references, queries, lease)
    truth_seconds = time.monotonic()-start
    assert check['exact_source_ID_and_weight_parity'] and check['maximum_weight_difference'] <= 1e-14
    if w.mode == 'development_canary':
        original = H/'wide-source-v2'/name
        oldtruth = subset_truth(w.local_array(original, 'truth-indptr.i64.npy'), w.local_array(original, 'truth-indices.i32.npy'),
            w.local_array(original, 'truth-weights.f64.npy'), positions)
        for a, b in zip((ip, ids, mass), oldtruth): np.testing.assert_array_equal(a, b)
    for filename, a in [('truth-indptr.i64.npy', ip), ('truth-indices.i32.npy', ids), ('truth-weights.f64.npy', mass)]: np.save(folder/filename, a)
    files = ['role-positions.i32.npy', 'query-family.npy', 'query-rows.u32.npy', 'labels.json']
    files += [f'boundary-{d}d.bool.npy' for d in sorted({r['dimension'] for r in w.recipes if r['name'] == name})]
    for filename in files:
        w.bind(main_source/filename, msr['files'][filename]); os.link(main_source/filename, folder/filename)
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'mode': w.mode, 'name': name,
        'references': NREF, 'queries': len(queries), 'truth_qualification': check, 'truth_seconds': truth_seconds,
        'main_source_receipt_sha256': w.bind(main_source/'complete.json'),
        'source_role_receipt_sha256': w.bind(role/'complete.json'), 'reference_population': pop,
        'old_truth_bitexact': w.mode == 'development_canary', 'main_query_roles_and_cohorts_reused_bitexact': True,
        'temporary_disk_vector_bytes': 0, 'seconds': time.monotonic()-tick,
        'files': {p.name: sha(p) for p in folder.iterdir() if p.suffix in ['.npy', '.json']}})
    del references, queries, prefix, extra
    gc.collect(); torch.cuda.empty_cache()
    return {'name': name, 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); w = WideWorkflow(intent_name)
    write(out/'intent.json', w.intent); main_upstream(w.main, H/w.main.intent['source_stage'], allow_source_reuse=True)
    write(out/'opening-gate.json', {'status': 'passed', 'utc': now(), 'mode': w.mode,
        'intent_sha256': w.intent_sha, 'opening_contract': w.main.intent.get('opening_contract'), 'fresh_vectors_read_before_this_receipt': False})
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    normalization = qualify_normalization(); records = []
    with threadpool_limits(limits=2), Lease('hierarchy-transfer-fresh-wide-source-'+w.mode) as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in w.populations:
            records.append(one(w, name, out, lease))
            write(out/'progress.json', {'status': 'wide_query_truth', 'utc': now(), 'complete': len(records), 'total': len(w.populations)})
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode, 'seconds': time.monotonic()-tick,
        'intent_sha256': w.intent_sha, 'bindings_sha256': sha(out/'bindings.json'), 'populations': records,
        'normalization_qualification': normalization, 'fresh_vectors_source_truth_opened': w.mode == 'fresh',
        'fresh_map_outcomes_computed': False, 'temporary_disk_vector_bytes': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); run(p.parse_args().intent_name)
