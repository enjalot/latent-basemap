"""Apply a registered conditional occupancy objective to frozen2M support."""
from .common import *
from .scale_place_v2 import context
from .query_fermi_nd_v3 import stencil, optimize, WIDTH
import numpy as np
import sys
import time


def prepare(name):
    start = time.monotonic()
    rp = ROOT/'registrations/round39-alignment-recovery-v2.json'
    assert name == read(rp)['teacher']
    qualification = read(ROOT/'reports/round39-query-nd-qualification-v3.json')
    assert qualification['status'] == 'passed'
    assert qualification['core'] == bind(Path(__file__).with_name('query_fermi_nd_v3.py'))
    manifest, fp, fit, p, geo, parent, base, tc, routed = context(name)
    assert p['dimension'] == 3
    owner = np.load(p['owner']['path'])
    np.testing.assert_array_equal(routed[:, 1], owner)
    assert not routed[:, 0].any()
    from scipy.spatial import cKDTree
    out = ROOT/'data/query-fermi3d'/name
    out.mkdir(parents=True)
    near = np.lib.format.open_memmap(out/'near128.i32.npy', mode='w+', dtype='<i4', shape=(len(tc), 128))
    scale = np.empty(len(tc), np.float64)
    records = []
    for cell in np.unique(owner):
        rows = np.flatnonzero(owner == cell)
        assert len(rows) >= 512
        points = np.asarray(tc[rows], np.float64)
        tree = cKDTree(points)
        radii = np.empty(len(rows))
        for i in range(0, len(rows), 4096):
            stop = min(i+4096, len(rows))
            distance, indices = tree.query(points[i:stop], k=128, workers=4)
            near[rows[i:stop]] = rows[indices]
            radii[i:stop] = distance[:, 15]
        scale[rows] = max(float(np.median(radii)), 1e-6)
        records.append(dict(owner=int(cell), rows=len(rows), scale=float(scale[rows[0]])))
    near.flush()
    assert np.all(owner[near] == owner[:, None])
    np.save(out/'scale.f64.npy', scale)
    write(out/'complete.json', dict(status='complete', fit=bind(fp), partition=fit['partition'],
        nearest=bind(out/'near128.i32.npy'), scale=bind(out/'scale.f64.npy'), owners=records,
        candidates='128nearest fixed training positions including self where selected; exactsource15 traininganchors appended if missing. Proposals only, not evaluationneighbors.',
        source=bind(Path(__file__)), registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('QUERY OCCUPANCY PREPARED', time.monotonic()-start, flush=True)


def run(name, method, role, first='0', count='4096'):
    from .prepare import setup
    from experiments.tile_zoom_round2_20261022.score import load_ids
    torch = setup()
    start = time.monotonic()
    first, count = int(first), int(count)
    rp = ROOT/'registrations/round39-alignment-recovery-v2.json'
    reg = read(rp)
    assert name == reg['teacher'] and method in reg['methods']
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m')
    radius = reg['methods'][method]['radius']
    steps = reg['methods'][method]['steps']
    manifest, fp, fit, p, geo, parent, base, tc, routed = context(name)
    assert p['dimension'] == 3
    qualification = read(ROOT/'reports/round39-query-nd-qualification-v3.json')
    assert qualification['status'] == 'passed'
    assert qualification['core'] == bind(Path(__file__).with_name('query_fermi_nd_v3.py'))
    prep_path = ROOT/'data/query-fermi3d'/name/'complete.json'
    prep = read(prep_path)
    assert prep['status'] == 'complete' and prep['fit'] == bind(fp)
    for key in ('nearest', 'scale'):
        assert bind(prep[key]['path']) == prep[key]
    nearest = np.load(prep['nearest']['path'], mmap_mode='r')
    scale = np.load(prep['scale']['path'], mmap_mode='r')
    owner = np.load(p['owner']['path'])
    order = np.argsort(owner, kind='stable')
    counts = np.bincount(owner)
    begin = np.r_[0, np.cumsum(counts)[:-1]]
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    ab = manifest['anchors'][role]['neighbors']
    assert bind(ab['path']) == ab
    anchors = np.load(ab['path'], mmap_mode='r')
    ids = load_ids('openalex-denseon', role)
    assert first+count <= len(rb)
    output_path = ROOT/'placements'/name/method/f'{role}.{first:08d}-{count}.npy'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assert not output_path.exists()
    output = np.lib.format.open_memmap(output_path, mode='w+', dtype='<f8', shape=(count, 3))
    source_initial = None
    initial_binding = None
    if reg['methods'][method]['initialization'] == 'micro_source01':
        initial_path = ROOT/'placements'/name/'micro_source01'/f'{role}.{first:08d}-{count}.json'
        initial_receipt = read(initial_path)
        assert initial_receipt['bitwise_independent_requests'] and initial_receipt['fit'] == bind(fp)
        initial_binding = initial_receipt['coordinates']
        assert bind(initial_binding['path']) == initial_binding
        source_initial = np.load(initial_binding['path'], mmap_mode='r')
    def insert(relative):
        rows = first+relative
        routing, lower, upper = geo.route(rb[rows])
        assert not routing[:, 0].any()
        aa = np.asarray(anchors[rows])
        chosen, candidate, weights, labels, active = stencil(ids[rows], aa, routing[:, 1], owner, nearest, order, begin, counts)
        result = np.asarray(rb[rows], np.float64).copy()
        if active.any():
            initial = np.asarray(tc[chosen[active]], np.float64) if source_initial is None else np.asarray(source_initial[relative[active]], np.float64)
            result[active] = optimize(torch, initial,
                lower[active].astype(np.float64), upper[active].astype(np.float64), np.asarray(scale[chosen[active]]),
                np.asarray(tc[candidate[active]], np.float64), weights[active], labels[active], radius, steps)
        return result, int((~active).sum())
    fallback = 0
    for i in range(0, count, WIDTH):
        rows = np.arange(i, min(i+WIDTH, count))
        output[rows], missing = insert(rows)
        fallback += missing
        if i % 131072 == 0:
            print('QUERY OCCUPANCY', method, role, first+i, first+count, time.monotonic()-start, flush=True)
    output.flush()
    witness = np.unique([0, count//2, count-1])
    np.testing.assert_array_equal(insert(witness)[0], output[witness])
    np.testing.assert_array_equal(insert(witness[::-1])[0], output[witness[::-1]])
    for row in witness:
        np.testing.assert_array_equal(insert(np.array([row]))[0][0], output[row])
    audit = geo.audit(rb[first:first+count], output)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(np.load(output_path, mmap_mode='r'), output)
    write(output_path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(output_path),
        parent_coordinates=parent['roles'][role], anchors=ab, preparation=bind(prep_path),
        containment=audit, bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        identity_fallback_rows=fallback, training_only_support=True, query_interactions=False,
        radius=radius, steps=steps, temperature=.1, target_occupancy=15,
        initialization=reg['methods'][method]['initialization'], source_initial_coordinates=initial_binding, dimension=3,
        surrogate='Frozen128near+missingretainedsource15+32stableIDuniform-remainder proposals weighted by training-window population. Finite-sample surrogate; no unbiased-gradient claim.',
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('query_fermi_nd_v3.py')),
        registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('QUERY OCCUPANCY PLACEMENT COMPLETE', method, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        run(*sys.argv[1:])
