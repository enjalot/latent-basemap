"""Compare equal-budget geometric and source-graph halos before local fitting."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import fuzzy_graph
from monet_zoom_scores import bound_record
from monet_scale_scores import remap_truth

OUT = H/'monet-graph-halos-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
S = Path('/data/latent-basemap/sandbox')
SIZE = 200000


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def partition(points, positions):
    nodes = []; owner = np.empty(len(points), np.int8); cores = []
    def split(rows, depth):
        node = len(nodes); nodes.append({})
        if depth == 4:
            label = len(cores); owner[rows] = label; cores.append(rows)
            nodes[node] = {'leaf': label, 'rows': len(rows)}; return node
        axis = int(np.var(points[rows], axis=0).argmax())
        order = rows[np.lexsort((positions[rows], points[rows, axis]))]; half = len(order)//2
        threshold = float(points[order[half], axis]); boundary_id = int(positions[order[half]])
        left = split(order[:half], depth+1); right = split(order[half:], depth+1)
        nodes[node] = {'axis': axis, 'coordinate': threshold, 'fullpos': boundary_id, 'left': left, 'right': right}
        return node
    assert split(np.arange(len(points), dtype=np.int32), 0) == 0
    np.testing.assert_array_equal(np.sort(np.concatenate(cores)), np.arange(len(points)))
    assert len(cores) == 16 and max(map(len, cores))-min(map(len, cores)) <= 1
    return owner, cores, nodes


def route(points, positions, nodes):
    result = []
    for point, position in zip(points, positions):
        i = 0
        while 'leaf' not in nodes[i]:
            node = nodes[i]; key = (float(point[node['axis']]), int(position))
            i = node['left'] if key < (node['coordinate'], node['fullpos']) else node['right']
        result.append(nodes[i]['leaf'])
    return np.asarray(result, np.int8)


def coverage(offsets, truth, mass, routes, windows):
    answer = np.empty(len(routes))
    sets = [set(a.tolist()) for a in windows]
    for q, target in enumerate(routes):
        begin, end = offsets[q:q+2]
        answer[q] = sum(float(weight) for index, weight in zip(truth[begin:end], mass[begin:end]) if int(index) in sets[target])/15
    return answer


def region(d):
    started = time.monotonic(); key = f'{d}d-w00'; source = GRAPH/key
    while not (source/'complete.json').exists():
        check()
        if (GRAPH/'terminal.json').exists(): assert read(GRAPH/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    gr = bound_record(source); assert gr['graph_gate_passed'] and gr['training_admitted']
    ids = np.load(source/'reference-fullpos.u32.npy'); qids = np.load(source/'development-fullpos.u32.npy')
    name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
    mm = np.load(S/name/'coords.f32.npy', mmap_mode='r'); points = mm[ids].astype(np.float64); queries = mm[qids].astype(np.float64); del mm
    folder = OUT/key; folder.mkdir(); owner, cores, nodes = partition(points, ids)
    witnesses = np.sort(np.random.default_rng(2026101954+d).choice(len(ids), 4096, replace=False))
    np.testing.assert_array_equal(route(points[witnesses], ids[witnesses], nodes), owner[witnesses])
    np.save(folder/'core-owner.i8.npy', owner); write(folder/'binary-partition.json', nodes)
    knn = np.load(source/'neighbors-with-self.i32.npy'); distance = np.load(source/'cosdist-with-self.f32.npy')
    graph, _, _ = fuzzy_graph(knn, distance, 2026101954+d)
    windows = {'geometry': [], 'sourcegraph': []}; mass_retained = {'geometry': 0., 'sourcegraph': 0.}; total = 0.; diagnostics = []
    for j, core in enumerate(cores):
        check(); center = points[core].mean(0); dist = np.linalg.norm(points-center, axis=1)
        eligible = owner != j; outside = np.flatnonzero(eligible); count = SIZE-len(core); assert count > 0
        block = graph[core]; score = np.asarray(block.sum(axis=0)).ravel().astype(np.float64)
        denominator = float(block.sum(dtype=np.float64)); total += denominator
        selected = {}
        selected['geometry'] = outside[np.lexsort((ids[outside], dist[outside]))[:count]]
        selected['sourcegraph'] = outside[np.lexsort((ids[outside], dist[outside], -score[outside]))[:count]]
        rejected = np.ones(len(ids), bool); rejected[core] = False; rejected[selected['sourcegraph']] = False
        assert score[rejected].max() <= score[selected['sourcegraph']].min()
        row = {'core': j, 'rows': len(core), 'total_directed_affinity_mass': denominator, 'retained': {}}
        for case, halo in selected.items():
            candidate = np.sort(np.r_[core, halo]).astype(np.uint32)
            assert len(candidate) == SIZE and len(np.unique(candidate)) == SIZE
            inside = np.zeros(len(ids), bool); inside[candidate] = True
            retained = float(block[:, candidate].sum(dtype=np.float64))
            independent = float(np.sum(block.data[inside[block.indices]], dtype=np.float64))
            assert abs(retained-independent) < 1e-7
            mass_retained[case] += retained; row['retained'][case] = retained/denominator
            windows[case].append(candidate); np.save(folder/f'{case}-child{j:02d}.u32.npy', candidate)
        diagnostics.append(row)
        write(OUT/'progress.json', {'status': 'constructing_equal_budget_graph_halos', 'utc': now(), 'dimension': d, 'completed_cores': j+1, 'total_cores': 16})
    geometric_routes = route(queries, qids, nodes)
    nn = np.load(source/'development-nearest.i32.npy'); cos = np.load(source/'development-cosine.f64.npy')
    weights = np.exp((cos-cos.max(1, keepdims=True))/.05); weights /= weights.sum(1, keepdims=True)
    votes = np.zeros((128, 16), np.float64)
    for q in range(128): np.add.at(votes[q], owner[nn[q]], weights[q])
    # Exact source-vote ties prefer the geometric core, then the lowest core ID.
    source_routes = np.array([min(range(16), key=lambda j: (-votes[q, j], j != geometric_routes[q], j)) for q in range(128)], np.int8)
    np.save(folder/'geometry-query-routes.i8.npy', geometric_routes); np.save(folder/'source-query-routes.i8.npy', source_routes)
    np.save(folder/'source-query-votes.f64.npy', votes)
    truth = [np.load(source/name) for name in ['truth-indptr.u32.npy', 'truth-indices.u32.npy', 'truth-weights.f64.npy']]
    global_root = H/'monet-global-coverage-v1'; specs = read(global_root/'query-roles.json')
    selected = np.array([i for i, item in enumerate(specs) if item['dimension'] == d and item['window'] == 0])
    local = np.array([specs[i]['development_local_row'] for i in selected]); assert len(local) == 16
    np.testing.assert_array_equal(qids[local], np.load(global_root/'query-fullpos.u32.npy')[selected])
    global_truth, parent_coverage = remap_truth(ids, np.load(global_root/'truth-indices.u32.npy'), np.load(global_root/'truth-weights.f64.npy'), np.load(global_root/'truth-indptr.u32.npy'), selected)
    np.save(folder/'global-development-local.u32.npy', local.astype(np.uint32))
    np.save(folder/'parent-global-coverage.f64.npy', parent_coverage)
    results = {}
    for panel, tr, take in [('regional1m', truth, np.arange(128)), ('global', global_truth, local)]:
        results[panel] = {}
        for router, routes in [('geometry', geometric_routes), ('sourcevote', source_routes)]:
            results[panel][router] = {}
            for case in windows:
                cov = coverage(*tr, routes[take], windows[case]); np.save(folder/f'{panel}-{router}-{case}-coverage.f64.npy', cov)
                results[panel][router][case] = float(cov.mean())
    retained = {name: value/total for name, value in mass_retained.items()}
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': 0, 'seconds': time.monotonic()-started,
              'parent_rows': len(ids), 'cores': 16, 'context_rows_each': SIZE, 'total_fitted_row_occurrences_if_all_fit': 16*SIZE,
              'training_fuzzy_affinity_retention': retained, 'core_diagnostics': diagnostics,
              'coverage': results, 'parent_global_source_coverage': float(parent_coverage.mean()),
              'source_route_first_agreement': float((source_routes == geometric_routes).mean()),
              'training_affinity_gain_gate_passed': retained['sourcegraph']-retained['geometry'] >= .02,
              'source_graph_receipt_sha256': sha(source/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'partition_sha256': sha(folder/'binary-partition.json'),
              'query_features_used_for_partition_or_halo': False, 'confirmation_quality_opened': False,
              'map_quality_computed': False}
    write(folder/'complete.json', result); return result


def run():
    started = time.monotonic(); plan = read(H/'monet-graph-halo-intent-v1.json'); write(OUT/'contract.json', plan)
    dependency = H/'monet-free-zoom-audit-v1'
    while not (dependency/'terminal.json').exists(): check(); time.sleep(5)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    results = [region(d) for d in [2, 3]]
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': results, 'training_gate_both_dimensions': all(r['training_affinity_gain_gate_passed'] for r in results),
          'scope': 'Twofixed1Mparentregions,balancednativebinarycores,200Kcore+halo children. Sourcehalo maximizesretainedcorefuzzyaffinityatfixedcount;geometryfallbacktie. Heldoutsourcecoverageonly,notmapfidelityorHSNE. No newqueryrolesorconfirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
