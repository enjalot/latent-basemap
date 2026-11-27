"""Independent tiny residual charts inside disjoint anchor-centered balls."""
from .common import *
from .support_context import context, pair_sum, features
import numpy as np
import sys
import time


from experiments.openalex_windows_20261024.microchart import residual_chart, random_disk
from experiments.openalex_windows_20261024.source_micro_core import source_chart


def prepare(name):
    start = time.monotonic()
    rp = ROOT/'registrations/support-insertion-v1.json'
    assert name in read(rp)['teachers']
    qualification = read(WINDOW/'reports/round20-source-chart-qualification-v1.json')
    assert qualification['status'] == 'passed'
    assert qualification['core'] == bind(REPO/'experiments/openalex_windows_20261024/source_micro_core.py')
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
    if (out/'complete.json').exists():
        previous = read(out/'complete.json')
        assert previous['fit'] == bind(fp)
        np.testing.assert_array_equal(np.load(previous['radii']['path']), radii)
        write(out/'round30-reuse.json', dict(status='complete', original=bind(out/'complete.json'), radii_recomputed_bitwise=True, registration=bind(rp), source=bind(Path(__file__)), completed_utc=now()))
        return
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
    rp = ROOT/'registrations/support-insertion-v1.json'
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
    feature = None
    if kind.startswith('source'):
        feature_path = features(fit['training_rows'],role,first,count)
        feature = read(feature_path)
        assert feature['status'] == 'complete' and feature['independent_requests_bitwise']
        assert feature['anchors'] == ab and bind(feature['gram']['path']) == feature['gram']
        packed = np.load(feature['gram']['path'], mmap_mode='r')
    def insert(relative):
        rows = first+relative
        qo, lo, hi = geo.route(rb[rows])
        aa = np.asarray(anchors[rows])
        mask = np.all(owner[aa] == qo[:, None, :], axis=2)
        active = mask.any(axis=1)
        selected = aa[np.arange(len(rows)), np.argmax(mask, axis=1)]
        center = np.asarray(tc[selected], np.float64)
        radius = radii[selected]
        if kind.startswith('source'):
            fraction = .01 if kind == 'source01' else .1
            assert kind in ('source01', 'source10')
            direction = source_chart(np.asarray(packed[relative]), np.asarray(tc[aa], np.float64), mask, fraction)
        elif kind == 'random':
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
        source_features=bind(feature_path) if feature is not None else None,
        source_core=bind(REPO/'experiments/openalex_windows_20261024/source_micro_core.py'),
        containment=audit, bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        identity_fallback_rows=total['fallback'], zero_radius_rows=total['zero_radius'],
        retained_source_anchor_fraction=total['coverage']/count, fixed_anchor_center_cell=True,
        training_only_support=True, query_interactions=False, source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('MICROCHART COMPLETE', name, method, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        run(*sys.argv[1:])
