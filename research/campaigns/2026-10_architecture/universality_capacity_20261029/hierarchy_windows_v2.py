"""Frozen-coordinate window ceilings; never relabel coverage as retrieval."""
from .common import *
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-windows-execution-v2.json'


def make_tree(x, depth):
    size = 2**(depth+1)
    axes = np.zeros(size, np.int64)
    cuts = np.zeros(size, np.float64)
    lower = np.full((size, 2), -np.inf)
    upper = np.full((size, 2), np.inf)
    span = np.zeros((size, 2), np.float64)
    counts = np.zeros(size, np.int64)

    def split(rows, node, level):
        a = x[rows].astype(np.float64)
        counts[node] = len(a)
        span[node] = np.ptp(a, axis=0)
        if level == depth:
            return
        axis = int(np.argmax(span[node]))
        values = np.unique(a[:, axis])
        assert len(values) > 1, 'Degenerate calibration window; requires review'
        mid = len(values)//2
        cut = float(values[mid-1] + (values[mid]-values[mid-1])/2)
        axes[node], cuts[node] = axis, cut
        left = a[:, axis] < cut
        assert left.any() and (~left).any()
        for child in [2*node, 2*node+1]:
            lower[child], upper[child] = lower[node], upper[node]
        upper[2*node, axis] = cut
        lower[2*node+1, axis] = cut
        split(rows[left], 2*node, level+1)
        split(rows[~left], 2*node+1, level+1)
    split(np.arange(len(x)), 1, 0)
    return dict(axes=axes, cuts=cuts, lower=lower, upper=upper, span=span,
                counts=counts, depth=np.array(depth))


def route(x, tree, depth):
    node = np.ones(len(x), np.int64)
    for _ in range(depth):
        node = node*2 + (x[np.arange(len(x)), tree['axes'][node]] >= tree['cuts'][node])
    return node


def in_window(x, tree, node, halo):
    pad = halo*tree['span'][node]
    return ((x >= tree['lower'][node]-pad) & (x < tree['upper'][node]+pad)).all(axis=1)


def qualify():
    rng = np.random.default_rng(291029)
    x = rng.normal(size=(2048, 2))
    tree = make_tree(x, 4)
    query = np.r_[x[:64], [[1e8, -1e8], [0., 0.]]]
    for d in range(5):
        owner = route(query, tree, d)
        assert np.array_equal(route(query[::-1], tree, d)[::-1], owner)
        assert np.array_equal(np.concatenate([route(q[None], tree, d) for q in query]), owner)
        for n in np.unique(owner):
            assert in_window(query[owner == n], tree, n, 0).all()
            base = in_window(x, tree, n, 0)
            assert np.all(~base | in_window(x, tree, n, .125))
        if d:
            assert np.array_equal(owner//2, route(query, tree, d-1))
    immutable(ROOT/'reports/hierarchy-window-qualification-v1.json', dict(
        status='complete', registration=bind(REG), completed_utc=now(),
        reverse_singleton_and_outside_calibration_extent_exact=True,
        nested_ancestors_and_halo_superset_exact=True,
        scope='Spatial routing and inclusion fixtures; no learned chart or retrieval claim.'))


def summary(coverage, payload, families):
    from experiments.universality_capacity_20261028.profiles import mean_intervals
    return dict(queries=len(coverage), coverage=mean_intervals(coverage[:, None], families),
                coverage_quantiles=np.quantile(coverage, [0, .05, .1, .5, .9, .95, 1]).tolist(),
                zero_coverage_fraction=float(np.mean(coverage == 0)),
                at_least_half_fraction=float(np.mean(coverage >= .5)),
                at_least_ninety_fraction=float(np.mean(coverage >= .9)),
                payload_mean=float(np.mean(payload)),
                payload_quantiles=np.quantile(payload, [0, .1, .5, .9, .95, .99, 1]).tolist())


def run(ds):
    start = time.monotonic()
    reg = read(REG)
    for b in reg['sources']:
        checked(b)
    assert read(ROOT/'reports/hierarchy-window-qualification-v1.json')['status'] == 'complete'
    inputs = reg['datasets'][ds]
    projection = read(checked(inputs['projection']))
    model = projection['models']['w1024-u650874']
    co = model['coordinates']
    fit = np.load(checked(co['alignment_fit']))
    refs = np.load(checked(co['reference_clean']), mmap_mode='r')[:1000000]
    assert refs.shape == (1000000, 2)
    query_all = np.load(checked(co['queries']))
    ev = read(checked(inputs['evaluation']))
    pack = np.load(checked(ev['queries']))
    lo, hi = ev['query_ranges']['dev']
    qpos = np.arange(lo, hi)
    queries = query_all[qpos]
    families = pack['families'][qpos]
    roles = read(checked(inputs['roles']))
    ref_ids = np.load(checked(roles['records']['reference_clean']['ids']), mmap_mode='r')[:len(refs)]
    assert not np.isin(pack['ids'][qpos], ref_ids).any()
    truth_record = read(checked(inputs['truth']))
    from experiments.universality_capacity_20261028.observed_training import load_truth
    truth = load_truth(truth_record['records']['1000000']['directory'])
    assert np.array_equal(np.asarray(truth_record['query_pack_positions'])[qpos], qpos)
    pieces = [np.arange(truth['offsets'][q], truth['offsets'][q+1]) for q in qpos]
    flat = np.concatenate(pieces)
    counts = np.array([len(a) for a in pieces])
    owner_query = np.repeat(np.arange(len(queries)), counts)
    order = np.argsort(ref_ids, kind='stable')
    sought = truth['ids'][flat]
    index = np.searchsorted(ref_ids[order], sought)
    assert (index < len(refs)).all()
    index = order[index]
    assert np.array_equal(ref_ids[index], sought)
    weight = truth['weights'][flat]
    assert np.allclose(np.bincount(owner_query, weight)/15, 1, rtol=0, atol=1e-12)
    depth = reg['hierarchy']['depth']
    tree = make_tree(fit, depth)
    qleaf, rleaf = route(queries, tree, depth), route(refs, tree, depth)
    assert np.array_equal(route(queries[::-1], tree, depth)[::-1], qleaf)
    # Boundary definition uses only calibration geometry and the frozen query position.
    distances = np.minimum(queries-tree['lower'][qleaf], tree['upper'][qleaf]-queries)
    boundary_distance = np.min(distances, axis=1)/np.maximum(np.linalg.norm(tree['span'][qleaf], axis=1), 1e-30)
    boundary = boundary_distance < reg['boundary_margin_fraction']
    results, arrays, root_values = {}, {}, []
    for d in reg['hierarchy']['report_depths']:
        qo, ro = qleaf//2**(depth-d), rleaf//2**(depth-d)
        for halo in ([0, .125] if d in [4, 6, 8] else [0]):
            name = f'd{d}-halo{halo:g}'
            coverage = np.zeros(len(queries))
            payload = np.zeros(len(queries), np.int64)
            if halo == 0:
                selected = ro[index] == qo[owner_query]
                coverage = np.bincount(owner_query, weight*selected, minlength=len(queries))/15
                population = np.bincount(ro, minlength=2**(d+1))
                payload = population[qo]
            else:
                for node in np.unique(qo):
                    members = np.flatnonzero(qo == node)
                    allowed = in_window(refs, tree, node, halo)
                    payload[members] = np.count_nonzero(allowed)
                    flat_members = qo[owner_query] == node
                    coverage += np.bincount(owner_query[flat_members],
                        weight[flat_members]*allowed[index[flat_members]], minlength=len(queries))/15
                base = arrays[f'd{d}-halo0_coverage']
                assert np.all(coverage >= base-1e-12)
            if d == 0:
                assert np.allclose(coverage, 1, rtol=0, atol=1e-12)
                assert np.all(payload == len(refs))
            if halo == 0:
                root_values.append((d, coverage, payload))
            arrays[name+'_coverage'], arrays[name+'_payload'] = coverage, payload
            groups = dict(all=np.ones(len(queries), bool), boundary=boundary, interior=~boundary)
            results[name] = dict(depth=d, halo=halo, groups={
                k: summary(coverage[m], payload[m], families[m]) for k,m in groups.items() if m.sum() >= 30})
    for (_, a, _), (_, b, _) in zip(root_values, root_values[1:]):
        assert np.all(a >= b-1e-12)
    oracle = {}
    for target in [.5, .9]:
        chosen = np.full(len(queries), -1, np.int64)
        loaded = np.zeros(len(queries), np.int64)
        for d, cov, pay in reversed(root_values):
            hit = (chosen < 0) & (cov >= target)
            chosen[hit], loaded[hit] = d, pay[hit]
        assert (chosen >= 0).all()
        oracle[str(target)] = dict(mean_loaded=float(loaded.mean()),
            loaded_quantiles=np.quantile(loaded, [.1, .5, .9, .95, .99]).tolist(),
            depth_counts={str(d):int(np.sum(chosen == d)) for d in reg['hierarchy']['report_depths']},
            warning='Truth-selected ancestor diagnostic; not a deployable routing policy.')
    timings = []
    for _ in range(5):
        t = time.perf_counter(); assert np.array_equal(route(queries, tree, depth), qleaf)
        timings.append(time.perf_counter()-t)
    out = ROOT/'hierarchy'/ds; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'windows.npz', **arrays, query_ids=pack['ids'][qpos], families=families,
                        boundary=boundary, boundary_distance=boundary_distance, **tree)
    immutable(out/'window-ceilings-v1.json', dict(status='complete', dataset=ds,
        experiment_id=reg['experiment_id'], registration=bind(REG), inputs=inputs,
        model=model['model'] if 'model' in model else model.get('fit'),
        inherited_map_profile=inputs['profile'], arrays=bind(out/'windows.npz'),
        query_count=len(queries), reference_rows=len(refs), boundary_queries=int(boundary.sum()),
        interior_queries=int((~boundary).sum()), window_results=results, oracle_ancestors=oracle,
        coordinate_movement=0, note='All old/new coordinates remain byte-identical; this is window exclusion, not a new local layout.',
        routing_seconds=timings, routing_scope='Warm vectorized CPU routing of4096 already projected queries only; excludes encoder, neural map, I/O and loading. Not end-to-end placement.',
        validity='Frozen roles/truth/coordinates verified; root coverage1; nested/halo invariants passed.',
        mechanism='Exact source-neighbor mass excluded by spatial windows with no change in coordinates.',
        utility='Coverage ceilings, loading tails and boundary heterogeneity; achieved ranking requires a separate comparison.',
        promotion='Not assessed', elapsed_seconds=time.monotonic()-start, completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
