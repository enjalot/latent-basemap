"""Independent completed-file bindings and CPU cosine witnesses for4M preparation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'support4m-graph-v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    started = time.monotonic()
    assert not (STUDY / 'independent-array-audit.json').exists()
    launch = read(STUDY / 'launch.json')
    assert not Path('/proc', str(launch['pid'])).exists()
    terminal = read(STUDY / 'preparation-complete.json')
    assert terminal['status'] == 'complete' and terminal['anchors'] == 4000000
    assert terminal['peak_device_bytes'] <= 30000000000
    assert terminal['RMM_allocation_counts']['peak_bytes'] <= 28000000000
    for name, key in [('graph', 'graph_receipt_sha256'), ('placement-search', 'placement_receipt_sha256')]:
        directory = STUDY / name
        assert sha(directory / 'complete.json') == terminal[key]
        receipt = read(directory / 'complete.json')
        assert receipt['status'] == 'complete' and receipt['anchors'] == 4000000
        assert receipt['large_contract_sha256'] == sha(STUDY / 'contract.json')
        for filename, digest in receipt['files'].items():
            assert sha(directory / filename) == digest
    graph = read(STUDY / 'graph/complete.json')
    quality = graph['audits'][-1]['quality']
    assert all(quality[str(k)]['mean'] >= .995 and quality[str(k)]['p10'] >= .98 for k in [90, 300])
    placement = read(STUDY / 'placement-search/complete.json')['audits'][-1]
    assert placement['mean'] >= .995 and placement['p10'] >= 1
    vectors = np.load(STUDY / 'graph/anchor-vectors.f32.npy', mmap_mode='r')
    neighbors = np.load(STUDY / 'graph/neighbors.u32.npy', mmap_mode='r')
    distance = np.load(STUDY / 'graph/cosine-distance.f32.npy', mmap_mode='r')
    assert vectors.shape == (4000000, 768) and neighbors.shape == distance.shape == (4000000, 300)
    graph_ids = [0, 1, 271, 999999, 1999999, 2000000, 2999999, 3999999]
    graph_error = 0.
    for row in graph_ids:
        ids = neighbors[row]
        assert len(np.unique(ids)) == 300 and np.all(ids < 4000000) and row not in ids
        actual = np.einsum('ij,j->i', vectors[ids].astype(np.float64), vectors[row].astype(np.float64))
        expected = np.maximum(0, 1 - actual)
        error = float(np.max(np.abs(expected - distance[row])))
        assert error <= 2e-6
        graph_error = max(graph_error, error)
    panel = C / 'density-2m-v1'
    evaluation = np.concatenate([np.load(panel / 'reference_store_rows.u32.npy'), np.load(panel / 'query_store_rows.u32.npy')])
    nearest = np.load(STUDY / 'placement-search/nearest.u32.npy', mmap_mode='r')
    cosine = np.load(STUDY / 'placement-search/cosine.f32.npy', mmap_mode='r')
    assert nearest.shape == cosine.shape == (2005000, 30)
    placement_ids = [0, 1, 271, 249999, 250000, 1048576, 1999999, 2000000, 2000271, 2004999]
    assert not np.any((evaluation[placement_ids] >= 255000) & (evaluation[placement_ids] < 260000))
    store = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    placement_error = 0.
    for row in placement_ids:
        q = np.array(store[evaluation[row]], dtype=np.float32)
        q /= np.linalg.norm(q)
        ids = nearest[row]
        assert len(np.unique(ids)) == 30 and np.all(ids < 4000000)
        actual = np.einsum('ij,j->i', vectors[ids].astype(np.float64), q.astype(np.float64))
        error = float(np.max(np.abs(actual - cosine[row])))
        assert error <= 2e-6
        placement_error = max(placement_error, error)
    record = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'preparation_receipt_sha256': sha(STUDY / 'preparation-complete.json'),
        'graph_receipt_sha256': terminal['graph_receipt_sha256'],
        'placement_receipt_sha256': terminal['placement_receipt_sha256'],
        'all_completed_array_hashes_verified': True, 'original_worker_exited': True,
        'graph_CPU_witness_rows': graph_ids, 'graph_maximum_distance_error': graph_error,
        'placement_CPU_witness_rows': placement_ids, 'placement_maximum_cosine_error': placement_error,
        'scope': 'Complete hashes and selected independent saved-cosine witnesses;512-query search recall and all-row structural validation are inherited from the pinned completed worker.',
        'seconds': time.monotonic() - started, 'worker_sha256': sha(Path(__file__)),
        'GPU_used': False, 'coordinate_fit_admitted': False, 'final_test_queries_used': False}
    (STUDY / 'independent-array-audit.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    run()
