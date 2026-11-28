"""Independent tiny residual charts inside disjoint anchor-centered balls."""
from .common import *
from .scale_place_v2 import context, pair_sum
import numpy as np
import sys
import time


def residual_chart(query, source, target, mask, kind):
    """Fit an anchored local deformation from original to relaid-out coordinates."""
    first = np.argmax(mask, axis=1)
    rows = np.arange(len(query))
    u = source-source[rows, first, None]
    v = target-target[rows, first, None]
    q = query-source[rows, first]
    weights = mask/(np.arange(15)[None, :]+1)
    weights /= pair_sum(weights).clip(1e-300)[:, None]
    if kind == 'affine':
        covariance = pair_sum(u[:, :, :, None]*u[:, :, None, :]*weights[:, :, None, None])
        cross = pair_sum(u[:, :, :, None]*v[:, :, None, :]*weights[:, :, None, None])
        ridge = np.maximum(.01*np.trace(covariance, axis1=1, axis2=2)/2, 1e-14)
        covariance[:, 0, 0] += ridge
        covariance[:, 1, 1] += ridge
        matrix = np.linalg.solve(covariance, cross)
        # Explicit fixed component order makes request batching irrelevant.
        direction = q[:, 0, None]*matrix[:, 0]+q[:, 1, None]*matrix[:, 1]
        scale2 = pair_sum(weights*(v*v).sum(axis=2))
    else:
        assert kind == 'neural'
        direction = q
        scale2 = pair_sum(weights*(u*u).sum(axis=2))
    denominator = np.sqrt(np.maximum(scale2, 1e-24)+(direction*direction).sum(axis=1))
    return direction/denominator[:, None]


def random_disk(ids):
    """Fixed stable-ID control, uniform in the unit disk; no source information."""
    def mix(x):
        x = x+np.uint64(0x9E3779B97F4A7C15)
        x = (x^(x >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x = (x^(x >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        return x^(x >> np.uint64(31))
    a = mix(np.asarray(ids, np.uint64)^np.uint64(42))
    b = mix(a)
    u = (a >> np.uint64(11)).astype(np.float64)/2**53
    v = (b >> np.uint64(11)).astype(np.float64)/2**53
    radius = np.sqrt(u)
    return np.column_stack((radius*np.cos(2*np.pi*v), radius*np.sin(2*np.pi*v)))


def qualify():
    rng = np.random.default_rng(12)
    source = rng.normal(size=(31, 15, 2))
    linear = np.array([[1.2, -.5], [.2, .7]])
    target = source@linear+np.array([3., -2.])
    query = rng.normal(size=(31, 2))
    mask = rng.random((31, 15)) > .2
    mask[0] = False
    mask[1] = False; mask[1, 4] = True
    for kind in ('affine', 'neural'):
        actual = residual_chart(query, source, target, mask, kind)
        assert np.isfinite(actual).all() and (np.linalg.norm(actual, axis=1) <= 1+1e-14).all()
        np.testing.assert_array_equal(residual_chart(query[::-1], source[::-1], target[::-1], mask[::-1], kind), actual[::-1])
        for row in range(31):
            np.testing.assert_array_equal(residual_chart(query[row:row+1], source[row:row+1], target[row:row+1], mask[row:row+1], kind)[0], actual[row])
        if kind == 'affine':
            for row in range(2, 31):
                first = np.flatnonzero(mask[row])[0]
                u = source[row]-source[row, first]
                v = target[row]-target[row, first]
                w = mask[row]/(np.arange(15)+1)
                w /= max(1e-300, sum(w))
                a = sum(w[j]*np.outer(u[j], u[j]) for j in range(15))
                c = sum(w[j]*np.outer(u[j], v[j]) for j in range(15))
                a += np.eye(2)*max(.01*np.trace(a)/2, 1e-14)
                d = (query[row]-source[row, first])@np.linalg.solve(a, c)
                s = sum(w[j]*sum(v[j]**2) for j in range(15))
                expected = d/np.sqrt(max(s, 1e-24)+sum(d*d))
                np.testing.assert_allclose(actual[row], expected, atol=2e-12, rtol=0)
    ids = np.arange(101, dtype=np.uint64)
    points = random_disk(ids)
    assert (np.linalg.norm(points, axis=1) <= 1).all()
    np.testing.assert_array_equal(random_disk(ids[::-1]), points[::-1])
    for row in range(101):
        np.testing.assert_array_equal(random_disk(ids[row:row+1])[0], points[row])
    write(ROOT/'reports/round15-microchart-qualification-v1.json', dict(status='passed',
        scalar_regularized_affine_system_replayed=True, normalized_residual_cap=True,
        single_and_permuted_requests_bitwise=True, stable_id_random_control_bounded=True,
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round15-v1.json'), completed_utc=now()))
    print('MICROCHART QUALIFIED', flush=True)


def prepare(name):
    start = time.monotonic()
    rp = ROOT/'registrations/round15-v1.json'
    assert name in read(rp)['teachers']
    assert read(ROOT/'reports/round15-microchart-qualification-v1.json')['status'] == 'passed'
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    assert p['dimension'] == 2
    from scipy.spatial import cKDTree
    radii = np.zeros(len(tc), np.float64)
    cells = []
    for cell in np.unique(owner[:, 1]):
        rows = np.flatnonzero((owner[:, 0] == 0) & (owner[:, 1] == cell))
        points, reverse = np.unique(np.asarray(tc[rows], np.float64), axis=0, return_inverse=True)
        distance = np.zeros(len(points))
        if len(points) > 1:
            distance = cKDTree(points).query(points, k=2, workers=4)[0][:, 1]
            assert (distance > 0).all()
        _, lo, hi = geo.route(base[rows])
        margin = np.minimum(np.asarray(tc[rows])-lo, hi-np.asarray(tc[rows])).min(axis=1)
        assert margin.min() >= 0
        radii[rows] = np.minimum(.45*distance[reverse], .9*margin)
        # Exact center equality defines a shared cell for duplicate training coordinates.
        cells.append(dict(owner=int(cell), rows=len(rows), distinct_centers=len(points),
            radius_quantiles=np.quantile(radii[rows], [0, .5, .95, 1]).tolist()))
    assert np.isfinite(radii).all() and (radii >= 0).all()
    out = ROOT/'data/microcharts'/name
    out.mkdir(parents=True)
    np.save(out/'radii.f64.npy', radii)
    write(out/'complete.json', dict(status='complete', fit=bind(fp), partition=fit['partition'],
        radii=bind(out/'radii.f64.npy'), cells=cells,
        construction='Radius=min(.45nearest-distinct-teacher-center-distance,.9distance-to-original-tile-boundary). Duplicate centers share a ball; distinct balls are disjoint.',
        training_only_support=True, source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('MICROCHART RADII READY', name, time.monotonic()-start, flush=True)


def run(name, method, role, first='0', count='4096'):
    start = time.monotonic()
    first, count = int(first), int(count)
    rp = ROOT/'registrations/round15-v1.json'
    reg = read(rp)
    assert method in reg['methods'] and name in reg['teachers']
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m')
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    prep = ROOT/'data/microcharts'/name/'complete.json'
    pr = read(prep)
    assert pr['status'] == 'complete' and pr['fit'] == bind(fp)
    assert bind(pr['radii']['path']) == pr['radii']
    radii = np.load(pr['radii']['path'], mmap_mode='r')
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    ab = manifest['anchors'][role]['neighbors']
    assert bind(ab['path']) == ab
    anchors = np.load(ab['path'], mmap_mode='r')
    from experiments.tile_zoom_round2_20261022.score import load_ids
    ids = load_ids('openalex-denseon', role)
    assert first+count <= len(rb)
    out = ROOT/'placements'/name/method
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{role}.{first:08d}-{count}.npy'
    assert not path.exists()
    output = np.lib.format.open_memmap(path, mode='w+', dtype='<f8', shape=(count, 2))
    kind = method.removeprefix('micro_')
    def insert(relative):
        rows = first+relative
        qo, lo, hi = geo.route(rb[rows])
        aa = np.asarray(anchors[rows])
        mask = np.all(owner[aa] == qo[:, None, :], axis=2)
        active = mask.any(axis=1)
        selected = aa[np.arange(len(rows)), np.argmax(mask, axis=1)]
        center = np.asarray(tc[selected], np.float64)
        radius = radii[selected]
        if kind == 'random':
            direction = random_disk(ids[rows])
        else:
            direction = residual_chart(np.asarray(rb[rows], np.float64), np.asarray(base[aa], np.float64),
                np.asarray(tc[aa], np.float64), mask, kind)
        value = center+radius[:, None]*direction
        # The clamp protects roundoff and preserves the original FP32-export interior.
        value = np.clip(value, lo, hi)
        value = np.where(active[:, None], value, rb[rows])
        movement = np.linalg.norm(value-center, axis=1)
        assert np.all(movement[active] <= radius[active]+1e-11)
        return value, dict(fallback=int((~active).sum()), zero_radius=int((active & (radius == 0)).sum()),
                          coverage=float(mask.mean()))
    total = dict(fallback=0, zero_radius=0, coverage=0.)
    for i in range(0, count, 4096):
        take = np.arange(i, min(i+4096, count))
        value, detail = insert(take)
        output[take] = value
        for k in total:
            total[k] += detail[k]*(len(take) if k == 'coverage' else 1)
        if i % 262144 == 0:
            print('MICROCHART INSERT', name, method, role, first+i, first+count, flush=True)
    output.flush()
    witness = np.unique([0, count//2, count-1])
    np.testing.assert_array_equal(insert(witness)[0], output[witness])
    np.testing.assert_array_equal(insert(witness[::-1])[0], output[witness[::-1]])
    for row in witness:
        np.testing.assert_array_equal(insert(np.array([row]))[0][0], output[row])
    audit = geo.audit(rb[first:first+count], output)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), output)
    write(path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(path),
        parent_coordinates=parent['roles'][role], anchors=ab, microchart_preparation=bind(prep),
        containment=audit, bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        identity_fallback_rows=total['fallback'], zero_radius_rows=total['zero_radius'],
        retained_source_anchor_fraction=total['coverage']/count, fixed_anchor_center_cell=True,
        training_only_support=True, query_interactions=False, source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('MICROCHART COMPLETE', name, method, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'qualify':
        qualify()
    elif sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        run(*sys.argv[1:])
