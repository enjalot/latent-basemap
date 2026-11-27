"""H34: translate each fixed 3D parent and its children as one group."""
from .common import *
from . import cross_parent_seams as prior, hierarchical_frames as frames
from . import cross_parent_seams_execution_v2 as seam_execution
import numpy as np
import io
import sys
import time

REG = ROOT/'registrations/hierarchy-parent-group-offsets-v1.json'
QUAL = ROOT/'reports/hierarchy-parent-group-offsets-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-parent-group-offsets-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H34-parent-group-offsets-v1'
ARMS = ('parent', 'fine')
PER_SIDE = 64


def directory(ds):
    return ROOT/'hierarchy'/ds/'parent-group-offsets-v1'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def unresolved(out, name, reason):
    out.mkdir(parents=True, exist_ok=True)
    immutable(out/name, dict(status='complete', scientific_status='unresolved',
        registration=bind(REG), reason=reason, completed_utc=now()))


def solve(edges, differences):
    """Equal-edge/equal-correspondence squared error, zero-mean group gauge."""
    edges = np.asarray(edges, np.int64)
    delta = np.asarray(differences, np.float64)
    assert delta.ndim == 3 and delta.shape[0] == len(edges) and delta.shape[2] == 3
    a = np.zeros((len(edges), 16), np.float64)
    a[np.arange(len(edges)), edges[:, 0]] = 1
    a[np.arange(len(edges)), edges[:, 1]] = -1
    assert (edges[:, 0] != edges[:, 1]).all()
    lap = a.T@a/len(edges)
    assert np.linalg.matrix_rank(lap, tol=1e-10) == 15
    means = delta.mean(1)
    rhs = -a.T@means/len(edges)
    kkt = np.block([[lap, np.ones((16, 1))], [np.ones((1, 16)), np.zeros((1, 1))]])
    solution = np.linalg.solve(kkt, np.vstack([rhs, np.zeros((1, 3))]))
    offsets = solution[:16]
    assert np.isfinite(offsets).all() and np.abs(offsets.mean(0)).max() < 1e-12
    assert np.abs(lap@offsets+solution[16]-rhs).max() < 1e-12
    residual = delta+(a@offsets)[:, None]
    variance = np.square(delta-means[:, None]).sum(2).mean(1)
    cycle = np.square(means+a@offsets).sum(1)
    mse = np.square(residual).sum(2).mean(1)
    assert np.allclose(mse, variance+cycle, atol=1e-12, rtol=1e-12)
    assert mse.mean() <= np.square(delta).sum(2).mean()+1e-12
    return offsets, dict(baseline_mse=float(np.square(delta).sum(2).mean()),
        fitted_mse=float(mse.mean()), within_edge_variance_lower_bound=float(variance.mean()),
        graph_cycle_residual=float(cycle.mean()), edge_variance=variance.tolist(),
        edge_cycle_residual=cycle.tolist(), edge_fitted_mse=mse.tolist())


def apply(z, parent_owner, offsets):
    return np.asarray(z, np.float64)+np.asarray(offsets, np.float64)[np.asarray(parent_owner, np.int64)]


def qualify():
    start = time.monotonic()
    r = registry()
    for b in r['inherited_qualifications']:
        assert read(checked(b))['status'] == 'passed'
    rng = np.random.default_rng(301034)
    edges = np.array([(i, (i+1)%16) for i in range(16)]+[(i, (i+4)%16) for i in range(16)])
    planted = rng.normal(size=(16, 3))
    planted -= planted.mean(0)
    means = -planted[edges[:, 0]]+planted[edges[:, 1]]
    exact = np.repeat(means[:, None], 128, axis=1)
    got, _ = solve(edges, exact)
    assert np.allclose(got, planted, atol=1e-12, rtol=0)
    noisy = exact+rng.normal(size=exact.shape)*.1
    offsets, diagnostic = solve(edges, noisy)
    a = np.zeros((len(edges), 16))
    a[np.arange(len(edges)), edges[:, 0]] = 1
    a[np.arange(len(edges)), edges[:, 1]] = -1
    oracle = np.linalg.lstsq(np.vstack([a, np.ones((1, 16))]),
        np.vstack([-noisy.mean(1), np.zeros((1, 3))]), rcond=None)[0]
    assert np.allclose(offsets, oracle, atol=1e-12, rtol=0)
    owner = np.repeat(np.arange(64), 8)
    z, parent, sibling = [rng.normal(size=(len(owner), 3)) for _ in range(3)]
    changed = apply(z, owner//4, offsets)
    changed_parent = apply(parent, owner//4, offsets)
    changed_sibling = apply(sibling, (owner^1)//4, offsets)
    assert np.allclose(changed-changed_parent, z-parent, atol=1e-12, rtol=0)
    assert np.allclose(changed-changed_sibling, z-sibling, atol=1e-12, rtol=0)
    for ix in (np.arange(len(z)-1, -1, -1), np.array([0]), np.r_[32:64, 0:32, 0]):
        assert np.array_equal(changed[ix], apply(z[ix], owner[ix]//4, offsets))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, offsets=offsets)
    buffer.seek(0)
    with np.load(buffer) as loaded:
        assert np.array_equal(changed, apply(z, owner//4, loaded['offsets']))
    integer = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    shift = apply(integer, np.zeros(3, np.int64), np.full((16, 3), 4.))
    assert np.array_equal(np.square(integer[:, None]-integer).sum(2), np.square(shift[:, None]-shift).sum(2))
    immutable(QUAL, dict(status='passed', registration=bind(REG),
        planted_group_offsets_recovered=True, independent_augmented_lstsq_tolerance=1e-12,
        mse_variance_cycle_identity=True, within_group_and_child_parent_vectors_preserved=True,
        integer_distance_ties_exact=True, singleton_reverse_duplicate_reload_exact=True,
        noisy_fixture=diagnostic, elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def prepare(ds):
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True, exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status'] != 'passed':
        unresolved(out, 'prepare-attempt.json', 'Numerical qualification did not pass')
        return
    inp = r['inputs'][ds]
    with np.load(checked(inp['fine_state'])) as s:
        ids, owner, roots = s['training_ids'][:65536], s['training_owner'][:65536], s['root_training'][:65536]
        directed = prior.adjacency(s['lower'][64:128], s['upper'][64:128])
    edges = [(a, b, axis, face, low, high) for a, b, axis, face, low, high in directed if a < b and a//4 != b//4]
    assert edges
    role = read(checked(r['source_roles'][ds]))['records']['train_A_1000000']
    rows = np.load(checked(role['selector']), mmap_mode='r')[:65536]
    role_ids = np.load(checked(role['ids']), mmap_mode='r')[:65536]
    assert np.array_equal(ids, role_ids)
    components = np.load(checked(r['components'][ds]), mmap_mode='r')
    families = np.asarray(components[rows])
    with np.load(checked(inp['roles'])) as q:
        assert not np.intersect1d(families, q['query_families']).size
    roster, fine_edges, descriptors = [], [], []
    for a, b, axis, face, low, high in edges:
        selected = []
        for label in (a, b):
            ix = np.flatnonzero(owner == label)
            assert len(ix) >= PER_SIDE
            z = roots[ix].astype(np.float64)
            off = z[:, 1-axis]-np.clip(z[:, 1-axis], low, high)
            squared = (z[:, axis]-face)**2+off**2
            selected.append(ix[np.lexsort((ids[ix], squared))[:PER_SIDE]])
        roster.append(np.r_[selected[0], selected[1]])
        fine_edges.append((a, b))
        descriptors.append(dict(owner=a, alternate=b, axis=axis, face=face,
            low=None if not np.isfinite(low) else low, high=None if not np.isfinite(high) else high))
    roster, fine_edges = np.stack(roster), np.asarray(fine_edges, np.int64)
    path = out/'training-roster.npz'
    np.savez_compressed(path, positions=roster, ids=ids[roster], families=families[roster],
        fine_edges=fine_edges, parent_edges=fine_edges//4)
    immutable(out/'prepare.json', dict(status='complete', registration=bind(REG), dataset=ds,
        roster=bind(path), fine_edges=descriptors, edge_count=len(edges), correspondences=int(roster.size),
        unique_training_points=int(len(np.unique(roster))), unique_training_families=int(len(np.unique(families[roster]))),
        training_and_query_families_disjoint=True,
        selection='All cross-parent positive-length fine faces, equal128 correspondences each;64 original65536 training points per incident leaf nearest the face with stable-ID ties. Frozen before placement outcomes.',
        completed_utc=now()))
    immutable(out/'prepare-attempt.json', dict(status='complete', scientific_status='complete',
        registration=bind(REG), preparation=bind(out/'prepare.json'), completed_utc=now()))


def project(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease()
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    if not (out/'prepare.json').exists():
        unresolved(out, 'projection-attempt.json', 'No valid training roster')
        return
    inp = r['inputs'][ds]
    pre = read(out/'prepare.json')
    with np.load(checked(pre['roster'])) as a:
        rows, ids, edges = a['positions'].reshape(-1), a['ids'].reshape(-1), a['fine_edges']
    fr, _, _, state, source, support, x, _ = prior.fine.source_state(ds)
    assert bind(source.role_path) == r['source_roles'][ds]
    assert np.array_equal(ids, support.ids[rows])
    fine_layout = np.load(checked(inp['fine_coordinates']))
    parent_layout = np.load(checked(inp['coarse_coordinates']))
    with np.load(checked(inp['coarse_state'])) as p:
        parent_owner, parent_candidates = p['training_owner'], p['negative_candidates']
    assert np.array_equal(parent_owner, state['training_owner']//4)
    cr = prior.coarse.registry()
    assert cr['kernel'] == fr['kernel']
    labels = [np.repeat(edges[:, side], PER_SIDE*2) for side in (0, 1)]

    def request(ix):
        result = {}
        qx, qi = np.ascontiguousarray(x[rows[ix]]), ids[ix]
        for side in (0, 1):
            label = labels[side][ix]
            result['fine_'+str(side)] = prior.fine.place(x, support.ids, fine_layout,
                state['training_owner'], qx, qi, label, state['negative_candidates'], fr)[0]
            result['parent_'+str(side)] = prior.coarse.place(x, support.ids, parent_layout,
                parent_owner, qx, qi, label//4, parent_candidates, cr)[0]
        return result

    pilot = np.linspace(0, len(rows)-1, min(384, len(rows)), dtype=np.int64)
    tick = time.monotonic()
    first = request(pilot)
    cold = time.monotonic()-tick
    tick = time.monotonic()
    second = request(pilot)
    warm = time.monotonic()-tick
    assert all(np.array_equal(first[k], second[k]) for k in first)
    forecast = 4*warm*len(rows)/len(pilot)+60
    admitted = forecast < 600-(time.monotonic()-start)
    immutable(out/'projection-cost.json', dict(status='admitted' if admitted else 'resource_limited',
        registration=bind(REG), cold_seconds=cold, warm_seconds=warm, pilot_rows=len(pilot),
        forecast_remaining_seconds=forecast, bound_seconds=600,
        formula='4*warm384 four training placements * totalcorrespondences/pilotrows +60; all source reads/pilots charged', created_utc=now()))
    if not admitted:
        source.close()
        unresolved(out, 'projection-attempt.json', 'Registered correspondence-placement cost gate')
        return
    tick = time.monotonic()
    values = request(np.arange(len(rows)))
    placement_seconds = time.monotonic()-tick
    for ix in (np.arange(31, -1, -1), np.array([0]), np.r_[32:64, 0:32, 0]):
        got = request(ix)
        assert all(np.array_equal(got[k], values[k][ix]) for k in values)
    path = out/'training-coordinates.npz'
    np.savez_compressed(path, **values)
    with np.load(path) as a:
        assert all(np.array_equal(a[k], values[k]) for k in values)
    immutable(out/'projection.json', dict(status='complete', registration=bind(REG), dataset=ds,
        preparation=bind(out/'prepare.json'), arrays=bind(path), source_pca_verified_rows=source.verified_rows,
        exact_self_exclusion='Inherited qualified source-ID exclusion in both source lookup functions; all queries are explicit training-role IDs.',
        singleton_reverse_duplicate_reload_exact=True, placement_seconds=placement_seconds,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    immutable(out/'projection-attempt.json', dict(status='complete', scientific_status='complete',
        registration=bind(REG), projection=bind(out/'projection.json'), completed_utc=now()))
    source.close()


def fit(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    if not (out/'projection.json').exists():
        unresolved(out, 'fit-attempt.json', 'No valid training correspondence placements')
        return
    inp = r['inputs'][ds]
    with np.load(checked(read(out/'prepare.json')['roster'])) as a:
        edges, parent_edges = a['fine_edges'], a['parent_edges']
    a = np.load(checked(read(out/'projection.json')['arrays']))
    with np.load(checked(inp['fine_arrays'])) as old:
        ft = {k:old['alignment_'+k] for k in ('rotation', 'scale', 'translation')}
    with np.load(checked(inp['coarse_arrays'])) as old:
        pt = {k:old['alignment_'+k] for k in ('rotation', 'scale', 'translation')}
    rigid = dict(np.load(checked(inp['rigid_frames'])))
    fine_z, parent_z = [], []
    for side in (0, 1):
        labels = np.repeat(edges[:, side], PER_SIDE*2)
        baseline = prior.fine.fine.apply_transform(a['fine_'+str(side)], labels, ft)
        fine_z.append(frames.apply(baseline, labels, rigid).reshape(len(edges), PER_SIDE*2, 3))
        parent_z.append(prior.fine.fine.apply_transform(a['parent_'+str(side)], labels//4, pt).astype(np.float64).reshape(len(edges), PER_SIDE*2, 3))
    deltas = dict(fine=fine_z[0]-fine_z[1], parent=parent_z[0]-parent_z[1])
    offsets, diagnostics = {}, {}
    rms = float(read(checked(inp['parent_frame_result']))['root_rms'])
    for arm in ARMS:
        offsets[arm], diagnostic = solve(parent_edges, deltas[arm])
        diagnostic['offsets_over_root_rms'] = (offsets[arm]/rms).tolist()
        diagnostic['training_target'] = arm
        diagnostics[arm] = diagnostic
    path = out/'offsets.npz'
    np.savez_compressed(path, **offsets)
    immutable(out/'fit.json', dict(status='complete', registration=bind(REG), dataset=ds,
        preparation=bind(out/'prepare.json'), projection=bind(out/'projection.json'), offsets=bind(path),
        arms=diagnostics, root_rms=rms, coordinate_state_bytes=sum(v.nbytes for v in offsets.values()),
        scope='Two exact zero-mean group-translation optima on training-only insertion correspondences. Equal fine-face weights, not corpus weights. Within-edge variance and cycle residual bound this translation class only; no bound on rotations or nonlinear joint geometry.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    immutable(out/'fit-attempt.json', dict(status='complete', scientific_status='complete',
        registration=bind(REG), fit=bind(out/'fit.json'), completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
