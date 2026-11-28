"""H29: proper rigid/similarity display frames for existing3D parent/children."""
from .common import *
from . import finer_atlas, hierarchy_math
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import time
import sys
import io

REG = ROOT/'registrations/hierarchy-parent-frames-v1.json'
QUAL = ROOT/'reports/hierarchy-parent-frames-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-parent-frames-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H29-parent-frames-v1'
ARMS = ('rigid', 'similarity')
METRICS = ('parent_child', 'root_child', 'sibling_disagreement', 'frame_version_movement')


def directory(ds):
    return ROOT/'hierarchy'/ds/'parent-frames-v1'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def apply(z, owner, t):
    return (np.einsum('ni,nij->nj', np.asarray(z, np.float64), t['rotation'][owner], optimize=False)
        *t['scale'][owner, None]+t['translation'][owner])


def fit(local, target, owner, arm):
    assert arm in ARMS
    rotation, scale, translation, diagnostics = [], [], [], []
    assert local.shape == target.shape and local.shape[1] == 3
    for label in range(int(owner.max())+1):
        a = np.asarray(local[owner == label], np.float64)
        b = np.asarray(target[owner == label], np.float64)
        assert len(a) >= 16
        am, bm = a.mean(0), b.mean(0)
        ac, bc = a-am, b-bm
        u, s, vh = np.linalg.svd(ac.T@bc, full_matrices=False)
        parity = np.ones(3)
        if np.linalg.det(u@vh) < 0:
            parity[-1] = -1
        rot = (u*parity)@vh
        denominator = float(np.square(ac).sum())
        assert denominator > 0
        sc = 1. if arm == 'rigid' else float((s*parity).sum()/denominator)
        assert np.isfinite(sc) and sc > 1e-12
        assert np.allclose(rot.T@rot, np.eye(3), atol=1e-12, rtol=0)
        assert abs(np.linalg.det(rot)-1) < 1e-12
        shift = bm-sc*am@rot
        error = np.square(sc*a@rot+shift-b).sum(1)
        original = np.square(a-b).sum(1)
        assert error.mean() <= original.mean()+1e-10
        diagnostics.append(dict(chart=label, rows=len(a), scale=sc,
            proper_rotation=True, unrestricted_solution_would_reflect=bool(parity[-1] < 0),
            singular_values=s.tolist(), baseline_mse=float(original.mean()), fitted_mse=float(error.mean())))
        rotation.append(rot)
        scale.append(sc)
        translation.append(shift)
    return dict(rotation=np.stack(rotation), scale=np.asarray(scale), translation=np.stack(translation)), diagnostics


def shape_check(z, owner, frames):
    changed = apply(z, owner, frames)
    records = []
    for label in range(len(frames['scale'])):
        ix = np.flatnonzero(owner == label)
        assert len(ix) >= 16
        ix = ix[:64]
        # All pair distances in a fixed training-only witness, including zeros.
        before = np.square(z[ix, None].astype(np.float64)-z[None, ix].astype(np.float64)).sum(2)
        after = np.square(changed[ix, None]-changed[None, ix]).sum(2)
        expected = before*frames['scale'][label]**2
        maximum = float(np.abs(after-expected).max())
        assert maximum < 1e-10*(1+float(expected.max()))
        records.append(dict(chart=label, pairs=int(before.size), max_absolute_squared_distance_error=maximum,
            squared_distance_scale=float(frames['scale'][label]**2)))
    return records


def qualify():
    start = time.monotonic()
    registry()
    rng = np.random.default_rng(301029)
    owner = np.repeat(np.arange(64), 32)
    x = rng.normal(size=(len(owner), 3))
    rotations = []
    for _ in range(64):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        rotations.append(q)
    planted = dict(rotation=np.stack(rotations), scale=np.ones(64), translation=rng.normal(size=(64, 3)))
    records = []
    for arm in ARMS:
        planted['scale'] = np.ones(64) if arm == 'rigid' else rng.uniform(.3, 2., 64)
        target = apply(x, owner, planted)
        t, diagnostic = fit(x, target, owner, arm)
        assert np.allclose(apply(x, owner, t), target, atol=1e-12, rtol=0)
        for key in t:
            assert np.allclose(t[key], planted[key], atol=1e-12, rtol=0)
        value = apply(x, owner, t)
        for ix in (np.arange(len(x)-1, -1, -1), np.array([0]), np.r_[32:64, 0:32, 0]):
            assert np.array_equal(value[ix], apply(x[ix], owner[ix], t))
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **t)
        buffer.seek(0)
        with np.load(buffer) as loaded:
            assert np.array_equal(value, apply(x, owner, dict(loaded)))
        checks = shape_check(x, owner, t)
        records.append(dict(arm=arm, all64_owners=True, planted_transform_recovered=True,
            singleton_reorder_duplicate_reload_exact=True, shape_checks=checks))
    # Reflection is deliberately disallowed, even when an improper fit is exact.
    reflected = x.copy()
    reflected[:, 0] *= -1
    t, d = fit(x, reflected, owner, 'rigid')
    assert all(v['unrestricted_solution_would_reflect'] for v in d)
    assert np.allclose(np.linalg.det(t['rotation']), 1, atol=1e-12, rtol=0)
    immutable(QUAL, dict(status='passed', registration=bind(REG), cases=records,
        reflection_control_passed=True, elapsed_seconds=time.monotonic()-start, completed_utc=now(),
        scope='Proper3D rigid/similarity solver, positive scalar scale, known-transform recovery, shape algebra and deterministic per-row application. No new native/learned chart fit or scientific replicate.'))


def summarize(values, families, cohorts):
    return {key: dict(mean_intervals=profiles.mean_intervals(values[ix], families[ix]),
        quantile_levels=[0,.1,.5,.9,.95,.99,1], quantiles=np.quantile(values[ix], [0,.1,.5,.9,.95,.99,1], axis=0).tolist(),
        rows=len(ix), unique_families=int(len(np.unique(families[ix]))))
        for key, ix in cohorts.items() if len(ix) >= 30}


def run(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True, exist_ok=True)
    if not QUAL.exists() or read(QUAL).get('status') != 'passed':
        immutable(out/'frames.json', dict(status='complete', scientific_status='unresolved',
            registration=bind(REG), dataset=ds, reason='Numericalqualification did notpass', completed_utc=now()))
        return
    inp = r['inputs'][ds]
    for b in inp.values():
        checked(b)
    with np.load(inp['fine_state']['path']) as a:
        fine_owner = a['training_owner']
        query_owner = a['query_owner']
        root = a['root_training']
        ids = a['training_ids']
    with np.load(inp['coarse_state']['path']) as a:
        assert np.array_equal(fine_owner//4, a['training_owner'])
        assert np.array_equal(root, a['root_training']) and np.array_equal(ids, a['training_ids'])
    with np.load(inp['roles']['path']) as a:
        selected = a['selected_positions']
        query_ids, families = a['query_ids'][selected], a['query_families'][selected]
    with np.load(inp['fine_profile_arrays']['path']) as a:
        assert np.array_equal(query_ids, a['query_ids']) and np.array_equal(families, a['query_families'])
        assert np.array_equal(query_owner[selected], a['fine_owner'])
        boundary, overview_boundary = a['boundary'], a['overview_boundary']
    with np.load(inp['root_arrays']['path']) as a:
        assert np.array_equal(query_owner//4, a['query_owner'])
        root_query = np.c_[a['queries_global'], np.zeros(5120, np.float32)]
    fine_layout = np.load(inp['fine_coordinates']['path'])
    coarse_layout = np.load(inp['coarse_coordinates']['path'])
    assert fine_layout.shape == coarse_layout.shape == (262144, 3)
    with np.load(inp['fine_arrays']['path']) as a:
        old_frames = {key:a['alignment_'+key] for key in ('rotation','scale','translation')}
        old_query, old_sibling = a['queries_dense_aligned'], a['queries_dense_sibling_aligned']
        assert np.array_equal(finer_atlas.apply_transform(a['queries_dense'], query_owner, old_frames), old_query)
    with np.load(inp['coarse_arrays']['path']) as a:
        coarse_frames = {key:a['alignment_'+key] for key in ('rotation','scale','translation')}
        parent_query = a['queries_dense_aligned']
        assert np.array_equal(finer_atlas.apply_transform(a['queries_dense'], query_owner//4, coarse_frames), parent_query)
    # Preserve the already stored FP32 display frame as the baseline. No inversion
    # of rounded sibling coordinates, no reconstruction of missing raw siblings.
    local_training = finer_atlas.apply_transform(fine_layout, fine_owner, old_frames)
    parent_training = finer_atlas.apply_transform(coarse_layout, fine_owner//4, coarse_frames)
    root64 = root[:65536].astype(np.float64)
    rms = float(read(inp['fine_movement']['path'])['root_rms'])
    recomputed_rms = float(np.sqrt(np.square(root64-root64.mean(0)).sum(1).mean()))
    assert rms > 0 and np.isclose(rms,recomputed_rms,atol=1e-10,rtol=1e-10)
    cohorts = dict(all=np.arange(len(selected)), original_source_boundary=np.flatnonzero(boundary),
        original_source_interior=np.flatnonzero(~boundary), overview_boundary=np.flatnonzero(overview_boundary),
        overview_interior=np.flatnonzero(~overview_boundary))
    cohorts.update({f'parent_window_{i}':np.flatnonzero(query_owner[selected]//4 == i) for i in range(16)})

    def measurements(z, sibling):
        return np.stack([np.linalg.norm(z-parent_query, axis=1), np.linalg.norm(z-root_query, axis=1),
            np.linalg.norm(z-sibling, axis=1), np.linalg.norm(z-old_query, axis=1)], axis=1)[selected]/rms

    baseline = measurements(old_query.astype(np.float64), old_sibling.astype(np.float64))
    results = []
    arrays = dict(query_ids=query_ids, families=families, fine_owner=query_owner[selected],
        parent_owner=query_owner[selected]//4, baseline=baseline)
    for arm in ARMS:
        tick = time.monotonic()
        t, diagnostics = fit(local_training[:65536], parent_training[:65536], fine_owner[:65536], arm)
        fitting_seconds = time.monotonic()-tick
        shape = shape_check(local_training[:65536], fine_owner[:65536], t)
        if arm == 'rigid':
            assert np.array_equal(t['scale'], np.ones(64))
        z, sibling = apply(old_query, query_owner, t), apply(old_sibling, query_owner^1, t)
        for ix in (np.arange(31,-1,-1), np.array([0]), np.r_[32:64,0:32,0]):
            assert np.array_equal(z[ix], apply(old_query[ix], query_owner[ix], t))
            assert np.array_equal(sibling[ix], apply(old_sibling[ix], (query_owner^1)[ix], t))
        path = out/(arm+'-frames.npz')
        np.savez_compressed(path, **t)
        with np.load(path) as loaded:
            assert np.array_equal(z, apply(old_query, query_owner, dict(loaded)))
        values = measurements(z, sibling)
        arrays[arm] = values
        arrays[arm+'_delta'] = values-baseline
        arrays[arm+'_query_display'] = z[selected]
        arrays[arm+'_sibling_display'] = sibling[selected]
        partitions = []
        transformed_training = apply(local_training, fine_owner, t)
        for name, ix in [('alignment_anchors', np.arange(65536)), ('other_fitted_support', np.arange(65536,262144))]:
            before = np.linalg.norm(local_training[ix].astype(np.float64)-parent_training[ix], axis=1)/rms
            after = np.linalg.norm(transformed_training[ix]-parent_training[ix], axis=1)/rms
            partitions.append(dict(name=name, rows=len(ix), before_mean=float(before.mean()), after_mean=float(after.mean()),
                before_rms=float(np.sqrt(np.square(before).mean())), after_rms=float(np.sqrt(np.square(after).mean())),
                scope='Nativefitted support, not unseenqueries; onlyold65536fitframe parameters.'))
        timings = []
        for batch in (1,32,256,1024):
            for repeat in range(3):
                tick = time.monotonic()
                value = apply(old_query[4096:4096+batch], query_owner[4096:4096+batch], t)
                seconds = time.monotonic()-tick
                assert np.array_equal(value, z[4096:4096+batch])
                timings.append(dict(batch=batch, repeat=repeat, seconds=seconds))
        results.append(dict(arm=arm, frames=bind(path), fitting_seconds=fitting_seconds,
            transform_bytes=int(sum(v.nbytes for v in t.values())), scale_quantiles=np.quantile(t['scale'], [0,.1,.5,.9,1]).tolist(),
            frame_fit_diagnostics=diagnostics, distance_shape_checks=shape, training_partitions=partitions,
            groups=summarize(values,families,cohorts), paired_change_groups=summarize(values-baseline,families,cohorts),
            frame_application_ordered_timings=timings))
    arrays['similarity_minus_rigid'] = arrays['similarity']-arrays['rigid']
    path = out/'measurements.npz'
    np.savez_compressed(path, **arrays)
    # The source charts and retained owner-ranking profiles are the serving state;
    # these display transforms do not replace any raw local lookup coordinates.
    for key in ('fine_coordinates','coarse_coordinates','fine_arrays','coarse_arrays','fine_profile_arrays'):
        checked(inp[key])
    immutable(out/'frames.json', dict(status='complete', scientific_status='complete', registration=bind(REG),
        dataset=ds, qualification=bind(QUAL), input_artifacts=inp, per_query=bind(path), metric_order=list(METRICS),
        root_rms=rms, baseline_groups=summarize(baseline,families,cohorts), arms=results,
        similarity_minus_rigid=summarize(arrays['similarity_minus_rigid'],families,cohorts),
        frozen_local_coordinates_and_profiles_unchanged=True, elapsed_seconds=time.monotonic()-start, completed_utc=now(),
        validity='Same1024exposed families/oldfine andparent queries. Onlytrainingold65536correspondences fitframes. Properrotations, scalarpositive scales, exactrow/reload behavior and same-chart distance algebra qualified. Inputhashes unchanged.',
        mechanism='Directfine-to-overview display gauge versus properrigid orproperuniform-similarity alignment toexisting3Dparent. Rigidcontrol preservesabsoluteinternal distances; similarity addsoneuniformscale perchild. Neitherchangesrawcharts, router, candidatevisibility, anchors orpointplacement.',
        utility='Completeparent/child,sibling,overview andframe-version movement profiles/tails/cohorts, scaleandcost profiles. No preregisteredperceptual threshold; effect/tradeoff investigation. Owner-window retrieval usesunchangedrawcoordinates andinheritsH24quality. No claimaboutmixed-window ranking innewdisplayframe.',
        limits='Sampledsame-point switches amongnamedviews, notcontinuousseams, naturalnavigation trajectories orperceptual validation. Fine sibling isownerXOR1:32siblingpairs withincoarseparents, notalladjacentboundarypairs orcross-parent seams. Parent-frame alignment isnot learnedmultiscale sharing. No new chartfit, data/embedding, confirmation orscientificreplication.',
        uncertainty='Conditional2000family intervals on1024exposedqueryfamilies and fixednativefits. Nativefitted-supportdiagnostics separatefromunseenqueries. Timingsarethreeorderedobservations offramearithmetic only.',
        promotion='Not assessed'))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
