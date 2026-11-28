"""Freeze geometric and source-neighbor routes before local UMAP insertion."""
import os
import time
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from monet_roles import header

OUT = H/'openalex-local-routes-v1'
GRAPH = H/'openalex-4m-window-graphs-full2d-v1'
NATIVE = C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H/'openalex-local-route-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    base = np.load(NATIVE); assert base.shape == (2005000, 2)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    reference = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    ids = np.r_[reference, queries].astype(np.uint32); assert len(ids) == len(base) and len(np.unique(ids)) == len(ids)
    anchors = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    assert not np.intersect1d(ids, anchors).size and anchors.min() >= 260000
    nn = np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')
    cosine = np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')
    assert nn.shape == cosine.shape == (len(ids), 30)
    rows, cols, bindings = [], [], []
    for w in range(128):
        path = GRAPH/f'2d-w{w:03d}'; record = read(path/'complete.json'); assert record['graph_gate_passed']
        checked(path/'anchor_indices.u32.npy', record['files']['anchor_indices.u32.npy'])
        selected = np.load(path/'anchor_indices.u32.npy'); rows.append(selected); cols.append(np.full(len(selected), w, np.int32))
        bindings.append({'window': w, 'graph_receipt_sha256': sha(path/'complete.json')})
    row = np.concatenate(rows); col = np.concatenate(cols)
    membership = csr_matrix((np.ones(len(row), np.float64), (row, col)), shape=(4000000, 128)); membership.sort_indices()
    geometry = np.empty(len(ids), np.int16); votes = np.empty(len(ids), np.int16); concentration = np.empty(len(ids), np.float32)
    max_error = 0.; zero = 0; witness = []
    for begin in range(0, len(ids), 8192):
        check(); end = min(begin+8192, len(ids)); near = nn[begin:end]; cos = cosine[begin:end].astype(np.float64)
        dist = np.linalg.norm(base[begin:end].astype(np.float64)[:, None]-centers, axis=2)
        geometry[begin:end] = dist.argmin(1)
        weights = np.exp((cos-cos.max(1, keepdims=True))/.05); weights /= weights.sum(1, keepdims=True)
        lookup = csr_matrix((weights.ravel(), near.ravel(), np.arange(end-begin+1)*30), shape=(end-begin, 4000000))
        scores = (lookup @ membership).toarray(); best = scores.max(1)
        tied = scores == best[:, None]
        votes[begin:end] = np.where(tied, dist, np.inf).argmin(1)
        concentration[begin:end] = best; zero += int((best == 0).sum())
        if begin % 131072 == 0 or end == len(ids):
            for i in [0, end-begin-1]:
                exact = np.zeros(128, np.float64)
                for anchor, weight in zip(near[i], weights[i]):
                    exact[membership.indices[membership.indptr[anchor]:membership.indptr[anchor+1]]] += weight
                error = float(abs(exact-scores[i]).max()); max_error = max(max_error, error); assert error <= 1e-14
                expected = np.argmin(np.where(exact == exact.max(), dist[i], np.inf))
                assert votes[begin+i] == expected; witness.append(begin+i)
            write(OUT/'progress.json', {'status': 'freezing_local_routes', 'utc': now(), 'rows': end, 'total': len(ids)})
    for name, array in [('evaluation-store-rows.u32.npy', ids), ('geometry-route.i16.npy', geometry),
                        ('source-vote-route.i16.npy', votes), ('source-vote-maximum.f32.npy', concentration)]: np.save(OUT/name, array)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'rows': len(ids), 'windows': bindings, 'route_agreement': float((geometry == votes).mean()),
          'zero_source_votes_geometric_fallback_rows': zero, 'scalar_route_witness_rows': witness,
          'scalar_vote_max_error': max_error, 'pool_header': header(ROOT/'candidate-pool/embeddings.f16.npy'),
          'source_metric': 'Routes useexistingqualified global4Mtop30cosines,exp temperature.05;weighted fullwindowmembership. Tieschooseclosestnativecenter.',
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'candidate_quality_computed': False, 'final_test_queries_used': False,
          'scope': 'Freeze two2D routes for same2Mreferences andold5Kdevelopmentqueries. Next qualify exactlocal queryneighbors before UMAPinsertion. No new quality.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
