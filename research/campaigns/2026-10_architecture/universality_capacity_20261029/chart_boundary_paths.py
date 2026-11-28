"""H44: finite input paths across fixed internal chart boundaries."""
from .common import *
from . import chart_piecewise as piece
from . import chart_resolution_depth as depth
from experiments.universality_capacity_20261028 import sources
import numpy as np
import sys
import time

parent = piece.parent
REG = ROOT/'registrations/hierarchy-chart-boundary-paths-v1.json'
QUAL = ROOT/'reports/hierarchy-chart-boundary-paths-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-chart-boundary-paths-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H44-chart-boundary-paths-v1'
LEVELS = (0, 4, 8, 12, 16, 20, 24)
KINDS = ('teacher', 'baseline', 'depth', 'piecewise')


def directory(ds):
    return ROOT/'hierarchy'/ds/'chart-boundary-paths-v1'


def registry():
    r = read(REG)
    for binding in r['sources']:
        checked(binding)
    return r


def interpolate(a, b, t):
    """Exact original endpoints; normalized float64 interior, public float32."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    t = np.asarray(t, np.float64)
    x = (1-t[..., None])*a.astype(np.float64)+t[..., None]*b.astype(np.float64)
    norm = np.linalg.norm(x, axis=-1)
    assert np.all(norm > 1e-12), 'Degenerate antipodal path is unresolved'
    x = (x/norm[..., None]).astype(np.float32)
    x = np.where((t == 0)[..., None], a, x)
    x = np.where((t == 1)[..., None], b, x)
    return x


def choose_pairs(vectors, ids, owners):
    """One source-distance-minimal pair per sibling pair; stable ID tie order."""
    result = []
    for left in range(0, 64, 2):
        a, b = np.flatnonzero(owners == left), np.flatnonzero(owners == left+1)
        if not len(a) or not len(b):
            result.append(dict(left_leaf=left, status='unavailable', reason='No exposed query in one sibling leaf'))
            continue
        a, b = a[np.argsort(ids[a], kind='stable')], b[np.argsort(ids[b], kind='stable')]
        distances = np.square(vectors[a, None].astype(np.float64)-vectors[b][None].astype(np.float64)).sum(-1)
        ai, bi = np.unravel_index(np.argmin(distances), distances.shape)
        result.append(dict(left_leaf=left, status='selected', left_index=int(a[ai]), right_index=int(b[bi]),
                           source_squared_distance=float(distances[ai, bi])))
    return result


def bracket_paths(a, b, leaves, route):
    """Grid first, then at most 24 bisections; retain detours and precision stops."""
    n = len(a)
    grid_t = np.linspace(0, 1, 33)
    grid_x = interpolate(a[:, None], b[:, None], np.broadcast_to(grid_t, (n, 33)))
    grid_leaf = route(grid_x.reshape(-1, a.shape[-1])).reshape(n, 33)
    records, snapshots = [], []
    for i in range(n):
        hits = np.flatnonzero((grid_leaf[i, :-1] == leaves[i]) & (grid_leaf[i, 1:] == leaves[i]+1))
        if not len(hits):
            records.append(dict(path=i, left_leaf=int(leaves[i]), status='unresolved', reason='No adjacent grid nodes with the selected sibling owners'))
        else:
            j = int(hits[0])
            records.append(dict(path=i, left_leaf=int(leaves[i]), status='active', lo=float(grid_t[j]), hi=float(grid_t[j+1]), steps=0))
    def snapshot(rec, reason):
        i = rec['path']
        snapshots.append(dict(path=i, step=rec['steps'], lo=rec['lo'], hi=rec['hi'], reason=reason))
    for rec in records:
        if rec['status'] == 'active':
            snapshot(rec, 'initial grid bracket')
    for step in range(1, 25):
        active = [v for v in records if v['status'] == 'active']
        if not active:
            break
        ix = np.array([v['path'] for v in active])
        mid = np.array([(v['lo']+v['hi'])/2 for v in active])
        xm = interpolate(a[ix], b[ix], mid)
        hm = route(xm)
        for j, rec in enumerate(active):
            i = rec['path']
            xl = interpolate(a[i], b[i], rec['lo'])
            xr = interpolate(a[i], b[i], rec['hi'])
            if np.array_equal(xm[j], xl) or np.array_equal(xm[j], xr):
                rec.update(status='precision_stop', reason='Midpoint equals a bracket endpoint in float32')
                snapshot(rec, rec['reason'])
                continue
            if hm[j] == leaves[i]:
                rec['lo'] = float(mid[j])
            elif hm[j] == leaves[i]+1:
                rec['hi'] = float(mid[j])
            else:
                rec.update(status='unresolved_detour', reason='Midpoint routes outside the selected sibling pair', detour_leaf=int(hm[j]))
                snapshot(rec, rec['reason'])
                continue
            rec['steps'] = step
            if step in LEVELS:
                snapshot(rec, 'registered step')
            if step == 24:
                rec.update(status='bounded_complete', reason='Completed 24 finite bisections')
    return records, snapshots, grid_t, grid_leaf


def qualify():
    registry()
    a = np.array([[-1., 1.], [-2., 1.]], np.float32)
    b = np.array([[1., 1.], [2., 1.]], np.float32)
    a /= np.linalg.norm(a, axis=1)[:, None]
    b /= np.linalg.norm(b, axis=1)[:, None]
    assert np.array_equal(interpolate(a, b, np.zeros(2)), a)
    assert np.array_equal(interpolate(a, b, np.ones(2)), b)
    records, snaps, _, _ = bracket_paths(a, b, np.zeros(2, np.int64), lambda x: (x[:, 0] >= 0).astype(np.int64))
    assert all(v['status'] == 'bounded_complete' for v in records)
    assert all(v['hi']-v['lo'] == 1/(32*2**24) for v in records)
    for s in snaps:
        z = interpolate(a[s['path']], b[s['path']], np.array([s['lo'], s['hi']]))
        assert z[0, 0] < 0 <= z[1, 0]
    x = np.zeros((4, 2), np.float32)
    ids = np.array([9, 3, 8, 2], np.int64)
    owners = np.array([0, 0, 1, 1])
    p = choose_pairs(x, ids, owners)[0]
    assert ids[p['left_index']] == 3 and ids[p['right_index']] == 2
    permutation = np.array([3, 0, 2, 1])
    q = choose_pairs(x[permutation], ids[permutation], owners[permutation])[0]
    assert ids[permutation[q['left_index']]] == 3 and ids[permutation[q['right_index']]] == 2
    detour = lambda x: np.where(np.abs(x[:, 0]) < .01, 2, (x[:, 0] >= 0).astype(np.int64))
    no, _, _, _ = bracket_paths(a, b, np.zeros(2, np.int64), detour)
    assert all(v['status'] == 'unresolved' for v in no)
    immutable(QUAL, dict(status='passed', registration=bind(REG), exact_endpoints=True,
        analytic_sign_boundary_brackets=True, bounded_width_exact=True, stable_id_ties_and_permutation=True,
        missing_and_detouring_paths_not_reselected=True, completed_utc=now()))


def prepare(ds):
    r = registry(); out = directory(ds); out.mkdir(parents=True, exist_ok=True)
    assert read(QUAL)['status'] == 'passed'
    inp = r['inputs'][ds]
    pre = read(checked(inp['support_prepare']))
    roles = np.load(checked(pre['roles'])); selected = roles['selected_positions']
    q, pos, _ = parent.atlas.query_pack(ds, parent.atlas.registry())
    assert np.array_equal(q['ids'][pos], roles['query_ids'])
    fine = np.load(checked(r['fine_states'][ds]))
    x, ids, owners = q['vectors'][pos[selected]], roles['query_ids'][selected], fine['query_owner'][selected]
    pairs = choose_pairs(x, ids, owners)
    for pair in pairs:
        if pair['status'] == 'selected' and np.linalg.norm((x[pair['left_index']].astype(np.float64)+x[pair['right_index']])/2) <= 1e-12:
            pair.update(status='unavailable', reason='Selected pair has a degenerate antipodal midpoint; no replacement')
    good = [v for v in pairs if v['status'] == 'selected']
    ai = np.array([v['left_index'] for v in good], np.int64); bi = np.array([v['right_index'] for v in good], np.int64)
    path = out/'endpoints.npz'
    np.savez_compressed(path, left=x[ai], right=x[bi], left_ids=ids[ai], right_ids=ids[bi],
        left_positions=selected[ai], right_positions=selected[bi], left_leaf=owners[ai],
        left_family=roles['query_families'][selected[ai]], right_family=roles['query_families'][selected[bi]])
    immutable(out/'prepare.json', dict(status='complete', scientific_status='complete', registration=bind(REG),
        dataset=ds, arrays=bind(path), pairs=pairs, selected_pairs=len(good), total_possible_pairs=32,
        selection='One minimum float64 source-distance pair per sibling pair from the fixed 1024 exposed development queries; stable source-ID ties. No coordinate outcome used for selection.', completed_utc=now()))


def run(ds):
    start = time.monotonic(); r = registry(); out = directory(ds); inp = r['inputs'][ds]
    prep = read(out/'prepare.json'); ep = np.load(checked(prep['arrays']))
    if not prep['selected_pairs']:
        immutable(out/'paths.json', dict(status='complete', scientific_status='unresolved', registration=bind(REG), reason='No eligible endpoint pairs', completed_utc=now())); return
    pre = read(checked(inp['support_prepare'])); state = np.load(checked(pre['state']))
    fine = np.load(checked(r['fine_states'][ds]))
    source = sources.Source(ds)
    assert source.source_bindings == pre['source_bindings'] and bind(source.role_path) == r['source_roles'][ds]
    support = source.role('train_A_1000000', parent.SMALL); x = support.materialize()
    assert parent.atlas.sha_bytes(x) == pre['support_sha256']
    root = state['root_training'][:parent.ROOT_SUPPORT]
    layout = np.load(checked(read(checked(inp['teacher_fit_d3']))['coordinates']))
    models = {name: (piece.load_model if name == 'piecewise' else depth.load_model)(checked(r['fits'][ds][name]))
              for name in ('baseline', 'depth', 'piecewise')}
    mean, scale = models['baseline'][1:]
    for _, m, s in models.values():
        assert np.array_equal(m, mean) and np.array_equal(s, scale)
    def route(v, ids=None, details=False):
        if ids is None: ids = np.arange(len(v), dtype=np.int64)+2**62
        assert not np.isin(ids, support.ids).any()
        nn, dd = parent.fast.nearest(v, x[:parent.ROOT_SUPPORT], ids, support.ids[:parent.ROOT_SUPPORT])
        rz = parent.geometry.interpolation(root, nn, dd)
        owners = parent.spatial.route(rz, state, 4)-16
        heads = piece.route_inside_parent(rz, fine, owners)
        assert np.array_equal(heads, parent.spatial.route(rz, fine, 6)-64)
        return (rz, heads, nn) if details else heads
    def evaluate(v, ids=None):
        if ids is None: ids = np.arange(len(v), dtype=np.int64)+2**62
        rz, heads, rn = route(v, ids, True); owner = heads//4
        nn, dd = parent.base.local_search(x, v, support.ids, ids, state['training_owner'], owner)
        teacher, _ = parent.kernel.place(layout, nn, dd, owner, state['negative_candidates'], r['kernel']['a'], r['kernel']['b'], 0.)
        outputs = [teacher]
        for name in ('baseline', 'depth', 'piecewise'):
            model, m, s = models[name]
            outputs.append(piece.predict(model, v, heads, m, s) if name == 'piecewise' else parent.predict(model, v, owner, m, s))
        return dict(root=rz, heads=heads, root_neighbors=rn, local_neighbors=nn, coordinates=np.stack(outputs, axis=1))
    endpoints = np.concatenate([ep['left'], ep['right']]); ids = np.r_[ep['left_ids'], ep['right_ids']]
    positions = np.r_[ep['left_positions'], ep['right_positions']]
    endpoint = evaluate(endpoints, ids)
    assert np.array_equal(endpoint['heads'], np.r_[ep['left_leaf'], ep['left_leaf']+1])
    retained = r['retained_queries'][ds]
    for index, name in enumerate(KINDS):
        arrays = np.load(checked(retained[name])); key = 'queries_dense' if name == 'teacher' else 'queries_d3'
        assert np.array_equal(endpoint['coordinates'][:, index], arrays[key][positions]), name
    rp = np.load(checked(read(checked(inp['root_projection']))['arrays']))
    assert np.array_equal(endpoint['root'], rp['queries_global'][positions])
    for ix in (np.arange(len(endpoints)-1, -1, -1), np.array([0]), np.r_[0:4, 0]):
        check = evaluate(endpoints[ix], ids[ix])
        for key in endpoint: assert np.array_equal(check[key], endpoint[key][ix]), key
    records, snaps, grid_t, grid_leaf = bracket_paths(ep['left'], ep['right'], ep['left_leaf'], route)
    results = []; vectors = []; forced = []
    for snap in snaps:
        i = snap['path']; leaves = np.array([ep['left_leaf'][i], ep['left_leaf'][i]+1])
        v = interpolate(ep['left'][i], ep['right'][i], np.array([snap['lo'], snap['hi']]))
        result = evaluate(v); assert np.array_equal(result['heads'], leaves)
        midpoint = interpolate(ep['left'][i], ep['right'][i], (snap['lo']+snap['hi'])/2)
        model, m, s = models['piecewise']
        forced.append(piece.predict(model, np.repeat(midpoint[None], 2, axis=0), leaves, m, s))
        vectors.append(v); results.append(result)
    payload = dict(grid_t=grid_t, grid_leaf=grid_leaf, endpoint_ids=ids, endpoint_positions=positions,
        endpoint_coordinates=endpoint['coordinates'], endpoint_roots=endpoint['root'], training_scale=scale,
        snapshot_paths=np.array([v['path'] for v in snaps], np.int64), snapshot_steps=np.array([v['step'] for v in snaps], np.int64),
        snapshot_t=np.array([[v['lo'], v['hi']] for v in snaps], np.float64).reshape(-1, 2))
    if results:
        payload.update(vectors=np.stack(vectors), forced_piecewise=np.stack(forced))
        payload.update({k:np.stack([v[k] for v in results]) for k in results[0]})
    path = out/'paths.npz'; np.savez_compressed(path, **payload)
    immutable(out/'paths.json', dict(status='complete', scientific_status='complete' if snaps else 'unresolved', registration=bind(REG),
        dataset=ds, arrays=bind(path), prepare=bind(out/'prepare.json'), paths=records, snapshots=snaps, kinds=KINDS,
        all_original_endpoint_coordinates_and_roots_exact=True, singleton_reverse_duplicate_coordinates_and_neighbors_exact=True,
        support_sha256=parent.atlas.sha_bytes(x), source_pca_verified_rows=source.verified_rows,
        interpretation='Synthetic normalized source paths, not new semantic examples. Finite float32 brackets do not prove a mathematical limit. Forced same-point head comparisons isolate learned function mismatch inside an unchanged parent frame.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now())); source.close()


def analyze(ds):
    r = registry(); out = directory(ds); p = out/'paths.json'
    if not p.exists() or read(p)['scientific_status'] != 'complete':
        immutable(out/'analysis.json', dict(status='complete', scientific_status='unresolved', registration=bind(REG), reason='No completed finite boundary traces', completed_utc=now())); return
    trace = read(p); a = np.load(checked(trace['arrays'])); records = []
    for index, snap in enumerate(trace['snapshots']):
        owner = int(a['heads'][index, 0]//4); scale = a['training_scale'][owner]
        assert a['heads'][index, 1]//4 == owner
        delta = a['coordinates'][index, 1].astype(np.float64)-a['coordinates'][index, 0]
        forced = a['forced_piecewise'][index, 1].astype(np.float64)-a['forced_piecewise'][index, 0]
        records.append(dict(**snap, input_distance=float(np.linalg.norm(a['vectors'][index, 1].astype(np.float64)-a['vectors'][index, 0])),
            root_distance=float(np.linalg.norm(a['root'][index, 1].astype(np.float64)-a['root'][index, 0])),
            root_neighbor_overlap=int(len(np.intersect1d(*a['root_neighbors'][index]))),
            local_neighbor_overlap=int(len(np.intersect1d(*a['local_neighbors'][index]))),
            gaps={kind:dict(native=float(np.linalg.norm(delta[j])), parent_normalized_rms=float(np.sqrt(np.square(delta[j]/scale).mean()))) for j,kind in enumerate(KINDS)},
            forced_same_point_piecewise_gap=float(np.linalg.norm(forced)), forced_same_point_parent_normalized_rms=float(np.sqrt(np.square(forced/scale).mean()))))
    by_path = []
    for rec in trace['paths']:
        selected = [v for v in records if v['path'] == rec['path']]
        by_path.append(dict(**rec, initial=selected[0] if selected else None, final=selected[-1] if selected else None))
    valid = [v for v in by_path if v['final'] is not None and v['status'] in ('bounded_complete','precision_stop')]
    levels = [0, .1, .5, .9, 1]
    summary = dict(completed_paths=len(valid), selected_paths=len(by_path), quantile_levels=levels)
    if valid:
        summary.update(input_distance_quantiles=np.quantile([v['final']['input_distance'] for v in valid],levels).tolist(),
            input_contraction_quantiles=np.quantile([v['final']['input_distance']/v['initial']['input_distance'] for v in valid],levels).tolist(),
            final_gap_quantiles={kind:np.quantile([v['final']['gaps'][kind]['parent_normalized_rms'] for v in valid],levels).tolist() for kind in KINDS},
            forced_piecewise_gap_quantiles=np.quantile([v['final']['forced_same_point_parent_normalized_rms'] for v in valid],levels).tolist(),
            unchanged_root_neighbor_paths=sum(v['final']['root_neighbor_overlap']==15 for v in valid),
            unchanged_local_neighbor_paths=sum(v['final']['local_neighbor_overlap']==15 for v in valid))
    immutable(out/'analysis.json', dict(status='complete', scientific_status='complete', registration=bind(REG), dataset=ds,
        traces=bind(p), summary=summary, paths=by_path, all_snapshots=records,
        validity='Original endpoint map identities and order/singleton/duplicate checks pass. All bracket endpoints retain the selected sibling owners in one parent. Missing groups and detours remain explicit.',
        mechanism='Finite near-boundary changes and same-point forced head mismatch distinguish piecewise function jumps from ordinary within-function variation. Native anchor-neighbor changes are recorded separately.',
        utility='No new quality or promotion gate. This measures path behavior only; existing fixed-map quality, cost and population profiles remain authoritative.',
        uncertainty='Descriptive finite set selected from exposed queries. Paths can share endpoints/families; no IID interval, semantic interpolation or mathematical continuity claim.',
        promotion='Not assessed', completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
