"""Coherent4M2D hard windows with matched incumbent placement and evaluation."""
import gc
import time
from pathlib import Path
from threadpoolctl import threadpool_limits
from openalex_evaluation import *
from openalex_placement import input_binding
import openalex_strong_parent_scores as placement

OUT = H/'openalex-4m-full-scores-v1'
FIT = H/'openalex-4m-full-fit-v1'
GRAPHS = H/'openalex-4m-window-graphs-full2d-v1'
SEARCH = C/'support4m-graph-v1/placement-search'
placement.OUT = OUT


def progress(status, **kw):
    write(OUT/'progress.json', {'status': status, 'utc': now(), **kw})


def geometry_audit():
    folder = FIT/'fits/2d'; record = read(folder/'complete.json')
    for name, digest in record['files'].items(): checked(folder/name, digest)
    native = np.load(C/'support4m-projection-v1/native-2d.f32.npy').astype(np.float64)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    owner = np.load(folder/'owner.i16.npy'); rebuilt = np.full(4000000, -1, np.int16)
    best = np.full(4000000, np.inf); count = np.zeros(4000000, np.uint8)
    final = np.load(folder/'hard-anchors.f64.npy')
    parent = np.load(C/'support4m-refinement-v2/fits/2d/i00050/anchors.f64.npy')
    frame = read(C/'support4m-projection-v1/complete-2d.json')
    scale = frame['scale']; center = np.asarray(frame['mean_native_coordinates'])
    for w in range(128):
        check(); path = FIT/f'2d-w{w:03d}'; graph = GRAPHS/path.name
        item = record['window_receipts'][w]; assert item['window'] == w
        checked(path/'complete.json', item['fit_receipt_sha256'])
        checked(graph/'complete.json', item['graph_receipt_sha256'])
        local_record = read(path/'complete.json'); gr = read(graph/'complete.json')
        assert gr['graph_gate_passed']
        for name, digest in local_record['files'].items(): checked(path/name, digest)
        for name, digest in gr['files'].items(): checked(graph/name, digest)
        rows = np.load(graph/'anchor_indices.u32.npy')
        distance = np.linalg.norm(native[rows]-centers[w], axis=1)
        closer = distance < best[rows]
        best[rows[closer]] = distance[closer]; rebuilt[rows[closer]] = w
        raw = np.load(path/'local.f32.npy').astype(np.float64); a = local_record['alignment']
        aligned = a['scale']*raw @ np.asarray(a['rotation'])+a['offset']
        np.testing.assert_array_equal(aligned, np.load(path/'aligned.f64.npy'))
        chosen = owner[rows] == w
        np.testing.assert_array_equal((aligned[chosen]-center)*scale, final[rows[chosen]])
        assert int(chosen.sum()) == item['owned_rows']; count[rows[chosen]] += 1
    np.testing.assert_array_equal(owner, rebuilt)
    np.testing.assert_array_equal(count, (owner >= 0).astype(np.uint8))
    np.testing.assert_array_equal(final[owner < 0], parent[owner < 0])
    write(OUT/'geometry-audit.json', {'status': 'passed', 'all4M_ownership_independently_rebuilt': True,
          'all_owned_rows_rebuilt_exactly': True, 'covered_rows': int(count.sum()),
          'uncovered_strong_parent_unchanged': True, 'fit_receipt_sha256': sha(folder/'complete.json')})
    return final, center, scale


def analyze(plan):
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values = {}; records = {}
    for control, (path, folder) in controls(2).items():
        check(); points = np.load(path)
        checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[control], records[control], _ = verify_metrics(folder, points, metadata, truths, check)
    for method in ['affine', 'conditional']:
        check(); progress('scoring', method=method)
        path = OUT/f'maps/hard/{method}/coordinates.f32.npy'; points = np.load(path)
        folder = OUT/f'scores/{method}'; folder.mkdir(parents=True)
        values[method], records[method] = score(points, folder,
            {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent/'complete.json')}, metadata, truths, check)
        np.save(folder/'values.f64.npy', values[method])
        write(folder/'complete.json', {'status': 'complete', 'utc': now(),
              'values_sha256': sha(folder/'values.f64.npy'), 'coordinate_sha256': sha(path),
              'scores': {p: sha(folder/p/'score.json') for p in BUDGETS}})
    base = np.load(controls(2)['native'][0])[-5000:].astype(np.float64)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    dist = np.sort(np.linalg.norm(base[:, None]-centers, axis=2), axis=1)[:, :2]
    seam = dist[:, 0]/dist[:, 1] > .8; masks = {'seam': seam, 'interior': ~seam}
    families = {}
    for method in ['affine', 'conditional']:
        delta = np.concatenate([values[method]-values[c] for c in CONTROLS], axis=1)
        assert delta.shape == (5000, 27); seed = plan['families'][method]['bootstrap_seed']
        progress('bootstrap', method=method); boot = paired_bootstrap(delta, 100000, seed, check)
        interval = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
        replay = explicit_bootstrap(delta, 256, seed, check)
        np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
        np.save(OUT/f'{method}-differences.f64.npy', delta); np.save(OUT/f'{method}-bootstrap.f64.npy', boot)
        contrasts = []
        for k, control in enumerate(CONTROLS):
            change = delta[:, k*9:k*9+9]; mean = change.mean(0); ci = interval[k*9:k*9+9]
            worst = macro(records[method], records[control])
            boundary = {name: change[mask].mean(0).tolist() for name, mask in masks.items()}
            retain = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
            gain = min(mean[[0, 4]]) >= .005 and min(ci[[0, 4], 0]) > 0
            contrasts.append({'candidate': 'coherent4M2Dhard', 'method': method, 'control': control,
                  'difference': mean.tolist(), 'family95_intervals': ci.tolist(),
                  'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary,
                  'retention_passed': bool(retain), 'tight_gain_passed': bool(gain), 'screen_passed': bool(retain and gain)})
        families[method] = {'family_size': 27, 'seed': seed, 'bootstrap_draws': 100000,
              'independent256draw_max_error': float(abs(replay-boot[:256]).max()), 'comparisons': contrasts}
    return {'means': {name: array.mean(0).tolist() for name, array in values.items()}, 'families': families,
            'boundary_counts': {name: int(mask.sum()) for name, mask in masks.items()}}


def run():
    start = time.monotonic(); plan = read(H/'openalex-4m-full-score-intent-v1.json')
    write(OUT/'contract.json', plan)
    while not (FIT/'terminal.json').exists():
        check(); progress('waiting_for_full_fit_exit'); time.sleep(5)
    assert read(FIT/'terminal.json')['status'] == 'complete'
    input_binding(plan)
    write(OUT/'qualification.json', {'status': 'passed', 'utc': now(),
          'old_selected32row_replay': qualify_old_kernel(2), 'force_fixture': pc.scalar_force_fixture(),
          'candidate_quality_used': False})
    anchors, center, scale = geometry_audit()
    nn = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r'); cos = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r')
    matrix = csr(nn, cos, 4000000)
    write(OUT/'affinity.json', {'shape': list(matrix.shape), 'nnz': matrix.nnz,
          'data_sha256': pc.array_sha(matrix.data), 'indices_sha256': pc.array_sha(matrix.indices),
          'indptr_sha256': pc.array_sha(matrix.indptr)})
    placement.make_map('hard', anchors, center, scale, matrix, nn, cos)
    del matrix, anchors; gc.collect(); result = analyze(plan)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, **result,
          'dimension': 2, 'map_rows': 2005000, 'support_rows': 4000000, 'source_search_k': 30,
          'scope': 'Original5K development only. Coherent4M local fits, same4M search and conditional100 placement as incumbent.',
          'final_test_queries_used': False, 'new_confirmation_used': False, 'production_promotion': False})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
