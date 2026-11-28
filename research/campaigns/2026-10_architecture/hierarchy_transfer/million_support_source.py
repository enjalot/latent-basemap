"""Qualify 1M training graphs and placement search without retaining vector copies."""
import argparse
import mmap
import os
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import H, guard, now, read, write, sha
from gpu import Lease
from bounded_gather import stream
from million_support_roles import N, PREFIX, PANELS, exclusions
from million_support_math import CandidateSearch, pca_initials, qualification


def incremental_bytes(out):
    paths = [p for p in H.glob('million-support-*') if p.is_dir()]+[out]
    seen, total = set(), 0
    for root in paths:
        for p in root.rglob('*'):
            if p.is_file():
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    total += st.st_blocks*512
                    seen.add(key)
    assert total < 14*2**30, 'million-support incremental peak cap'
    return total


def one(name, out, lease):
    tick = time.monotonic()
    folder = out/name
    folder.mkdir()
    roles = H/'million-support-roles-v1'/name
    receipt = read(roles/'complete.json')
    assert receipt['rows'] == N and receipt['nested_prefix_rows'] == PREFIX
    for filename, digest in receipt['files'].items():
        assert sha(roles/filename) == digest
    for path, digest in receipt['bindings'].items():
        assert sha(path) == digest
    ex = exclusions(name)
    rows, family, expected_hash = [np.load(roles/f) for f in ['source-rows.u32.npy', 'family.npy', 'vector-digest.v16.npy']]
    from training_panels import contains
    assert not contains(family, ex['families']).any()
    assert not contains(expected_hash, ex['query_hashes']).any()
    np.testing.assert_array_equal(rows[:PREFIX], ex['prefix'])
    temporary = folder/'support-vectors.temporary.f32.npy'
    def progress(done, total):
        incremental_bytes(out)
        write(out/'progress.json', {'status': 'regenerating_million_support', 'utc': now(), 'name': name,
                                   'rows': done, 'total': total})
    shard, hashes, norms, streaming = stream(receipt['source'], rows, temporary, progress)
    np.testing.assert_array_equal(hashes, expected_hash)
    np.testing.assert_array_equal(shard, np.load(roles/'source-shard.u16.npy'))
    vectors = np.load(temporary, mmap_mode='r')
    oldroot = H/'training-panels-v1'/name
    old_receipt = read(oldroot/'complete.json')
    assert sha(oldroot/'vectors.f32.npy') == old_receipt['files']['vectors.f32.npy']
    old = np.load(oldroot/'vectors.f32.npy', mmap_mode='r')
    for begin in range(0, PREFIX, 8192):
        np.testing.assert_array_equal(vectors[begin:begin+8192], old[begin:begin+8192])
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        old._mmap.madvise(mmap.MADV_DONTNEED)
    del old
    evalroot, wideroot = H/'evaluation-panels-v1'/name, H/'wide-roles-v2'/name
    files = [(evalroot, 'reference-vectors.f32.npy'), (wideroot, 'extra-vectors.f32.npy'), (evalroot, 'query-vectors.f32.npy')]
    bindings = {str(roles/'complete.json'): sha(roles/'complete.json'), str(oldroot/'complete.json'): sha(oldroot/'complete.json')}
    parts = []
    for root, filename in files:
        r = read(root/'complete.json')
        assert sha(root/filename) == r['files'][filename]
        bindings[str(root/'complete.json')] = sha(root/'complete.json')
        bindings[str(root/filename)] = r['files'][filename]
        parts.append(np.load(root/filename, mmap_mode='r'))
    assert [len(x) for x in parts] == [262144, 786432, 2048]
    search = CandidateSearch(vectors, lease)
    try:
        nn, cosine, graph_check = search.search([vectors], 50, folder, 'million_training_NN50', np.arange(N))
        np.save(folder/'training-neighbors.i32.npy', nn)
        np.save(folder/'training-cosine.f64.npy', cosine)
        del nn, cosine
        nearest, cos, placement_check = search.search(parts, 30, folder, 'million_placement_NN30')
        np.save(folder/'nearest-support.i32.npy', nearest)
        np.save(folder/'support-cosine.f64.npy', cos)
        del nearest, cos
    finally:
        search.close()
    del parts
    initial, pca = pca_initials(vectors)
    for d in [2, 3]:
        np.save(folder/f'initial-{d}d.f32.npy', initial[d])
    from profiles import metrics, spectrum
    nn = np.load(folder/'training-neighbors.i32.npy')
    cosine = np.load(folder/'training-cosine.f64.npy')
    features, distance = metrics(vectors, nn, cosine)
    del nn, cosine, distance
    spec, eigenvalues = spectrum(vectors)
    np.save(folder/'covariance-eigenvalues.f64.npy', eigenvalues)
    temporary_sha = sha(temporary)
    del vectors
    temporary.unlink()  # Regeneration verified; this stage owns the temporary.
    truth_receipts = {}
    for label, stage in [('current', 'wide-source-v2'), ('prefix', 'source-search-v1')]:
        source = H/stage/name
        r = read(source/'complete.json')
        for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
            assert sha(source/filename) == r['files'][filename]
            os.link(source/filename, folder/(label+'-'+filename))
        truth_receipts[label] = {'path': str(source/'complete.json'), 'sha256': sha(source/'complete.json')}
    record = {'status': 'complete', 'utc': now(), 'name': name, 'training_rows': N,
        'reference_rows': N, 'query_rows': 2048, 'dimension': receipt['dimension'],
        'role_receipt_sha256': sha(roles/'complete.json'), 'bindings': bindings,
        'source_graph_qualification': graph_check, 'placement_source_qualification': placement_check,
        'training_geometry': {'spectrum': spec, **features},
        'PCA_initialization': pca, 'truth_receipts': truth_receipts,
        'all_role_digests_replayed_exactly': True, 'all_original262K_vectors_replayed_exactly': True,
        'preprocessing_exclusion_checks': ex['fresh_checks'], 'fresh_vectors_or_quality_read': False,
        'streaming': streaming, 'raw_norm_quantiles': norms, 'removed_owned_temporary_vector_sha256': temporary_sha,
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Qualified source graph/placement neighbors and training-only PCA. No map fit or map quality. Preserves existing1M/262K truth and allqueryidentities.'}
    write(folder/'complete.json', record)
    incremental_bytes(out)
    return {'name': name, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run(qualify_only=False, qualification_stage='million-support-search-qualification-v1'):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'million-support-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if qualify_only:
        with Lease('hierarchy-transfer-million-search-qualification') as lease:
            torch.cuda.set_per_process_memory_fraction(.8)
            result = qualification(lease, out)
        write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                                  'qualification': result, 'new_1M_source_or_map_quality_computed': False})
        return
    gate_root = H/qualification_stage
    tr = read(gate_root/'terminal.json')
    assert tr['status'] == 'complete' and tr['summary_sha256'] == sha(gate_root/'summary.json')
    records = []
    with Lease('hierarchy-transfer-million-source') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        for name in PANELS:
            records.append(one(name, out, lease))
            if len(records) == 1:
                projected = records[0]['seconds']*6*1.5  # Remaining embedding widths:3+1.5+1.5.
                worker_remaining = float(os.environ['TRANSFER_DEADLINE'])-time.time()
                campaign_remaining = read(H/'contract.json')['deadline_timestamp']-time.time()
                assert projected < worker_remaining and projected+8*3600 < campaign_remaining, 'measured first1M source gate'
                write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), 'first_seconds': records[0]['seconds'],
                    'remaining_width_weight': 6, 'slowdown_allowance': 1.5, 'projected_remaining_seconds': projected,
                    'source_worker_remaining_seconds': worker_remaining, 'campaign_remaining_seconds': campaign_remaining,
                    'downstream_fit_evaluation_reserve_seconds': 8*3600})
            write(out/'progress.json', {'status': 'million_source_cases', 'utc': now(), 'complete': len(records), 'total': len(PANELS)})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'panels': records, 'qualification_summary_sha256': sha(gate_root/'summary.json'),
        'new_map_quality_computed': False, 'incremental_allocated_bytes': incremental_bytes(out)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--qualify-only', action='store_true')
    parser.add_argument('--qualification-stage', default='million-support-search-qualification-v1')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.qualify_only, args.qualification_stage)
