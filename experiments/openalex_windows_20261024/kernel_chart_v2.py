"""Train-only random-feature tile charts and bounded independent insertion."""
from .common import *
from .prepare import setup
from .scale_place_v2 import context
from .tangent_place_v3 import resident_source
from .kernel_chart_core import features, ridge, predict, direction, WIDTH, FEATURES
import numpy as np
import time
import sys


def qualification():
    path = ROOT/'reports/round36-kernel-qualification-v1.json'
    q = read(path)
    assert q['status'] == 'passed'
    assert q['core'] == bind(Path(__file__).with_name('kernel_chart_core.py'))
    return path


def prepare(name, arm):
    torch = setup()
    start = time.monotonic()
    rp = ROOT/'registrations/round36-v1.json'
    reg = read(rp)
    assert name == reg['teacher'] and arm in reg['arms']
    qp = qualification()
    manifest, fp, fit, p, geo, parent, base, tc, owners = context(name)
    assert p['dimension'] == 2 and (owners[:, 0] == 0).all()
    owner = owners[:, 1]
    source, tx = resident_source(torch, manifest)
    graph = manifest['source_graph']
    for key in ('indices', 'distances', 'receipt'):
        b = graph[key]
        assert bind(b['path']) == b
    assert isinstance(graph['scope'], str)
    knn = np.load(graph['indices']['path'], mmap_mode='r')[:, :15]
    distance = np.load(graph['distances']['path'], mmap_mode='r')[:, :15]
    assert np.isfinite(distance).all() and (distance >= 0).all()
    inside = owner[knn] == owner[:, None]
    retained_radius = np.sqrt(2*np.where(inside, distance, 0).max(axis=1))
    cells = np.unique(owner)
    assert np.array_equal(cells, np.arange(len(cells)))
    bandwidth = np.empty(len(cells), np.float32)
    for cell in cells:
        value = retained_radius[(owner == cell) & (retained_radius > 0)]
        assert len(value)
        bandwidth[cell] = max(float(np.median(value)), 1e-4)
    projection = np.random.default_rng(36024).normal(size=(768, FEATURES)).astype(np.float32)
    tw = torch.from_numpy(projection).cuda()
    tb = torch.from_numpy(bandwidth[owner]).cuda()
    phi = torch.empty((2000000, FEATURES), dtype=torch.float32, device='cuda')
    with torch.inference_mode():
        for first in range(0, 2000000, WIDTH):
            last = min(first+WIDTH, 2000000)
            phi[first:last] = features(torch, tx[first:last], tw, tb[first:last], arm)
    coefficients = np.empty((len(cells), FEATURES, 2), np.float64)
    diagnostics = []
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        for cell in cells:
            rows = np.flatnonzero(owner == cell)
            selected = torch.from_numpy(rows).cuda()
            a = phi[selected].cpu().numpy()
            target = np.asarray(tc[rows], np.float64)
            coefficients[cell], detail = ridge(a, target, .01)
            diagnostics.append(dict(owner=int(cell), rows=len(rows), **detail))
            if cell % 32 == 0:
                print('KERNEL RIDGE FIT', arm, int(cell), len(cells), time.monotonic()-start, flush=True)
    coeff = torch.from_numpy(coefficients).cuda()
    train_prediction = np.empty((2000000, 2), np.float64)
    with torch.inference_mode():
        for first in range(0, 2000000, WIDTH):
            last = min(first+WIDTH, 2000000)
            cells_t = torch.from_numpy(owner[first:last].astype(np.int64)).cuda()
            train_prediction[first:last] = predict(torch, phi[first:last], coeff[cells_t]).cpu().numpy()
        witness = np.array([0, 999999, 1999999])
        for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
            tr = torch.from_numpy(rows.copy()).cuda()
            own = torch.from_numpy(owner[rows].astype(np.int64)).cuda()
            f = features(torch, tx[tr], tw, tb[tr], arm)
            np.testing.assert_array_equal(f.cpu(), phi[tr].cpu())
            np.testing.assert_array_equal(predict(torch, f, coeff[own]).cpu(), train_prediction[rows])
    scale2 = np.empty(2000000, np.float64)
    for first in range(0, 2000000, 8192):
        last = min(first+8192, 2000000)
        delta = train_prediction[knn[first:last]]-train_prediction[first:last, None]
        scale2[first:last] = np.sum(np.sum(delta*delta, axis=2)*inside[first:last], axis=1)/inside[first:last].sum(axis=1).clip(1)
    out = ROOT/'data/kernel-charts-v2'/name/arm
    out.mkdir(parents=True)
    values = dict(coefficient=coefficients, projection=projection, bandwidth=bandwidth,
        train_prediction=train_prediction, scale2=scale2)
    for key, value in values.items():
        assert np.isfinite(value).all()
        np.save(out/(key+'.npy'), value)
    write(out/'complete.json', dict(status='complete', teacher=name, arm=arm, training_rows=2000000,
        fit=bind(fp), partition=fit['partition'], source_graph=graph,
        arrays={key: bind(out/(key+'.npy')) for key in values}, diagnostics=diagnostics,
        bandwidth_quantiles=np.quantile(bandwidth, [0, .5, 1]).tolist(),
        training_r2_quantiles=np.quantile([d['training_r2'] for d in diagnostics], [0, .5, 1]).tolist(),
        training_only_support=True, protected_roles_opened=False,
        canonical_feature_and_prediction_witnesses_bitwise=True,
        source_training_gather=manifest['gather_receipt'], qualification=bind(qp),
        core=bind(Path(__file__).with_name('kernel_chart_core.py')), source=bind(Path(__file__)),
        registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()
    print('KERNEL CHART READY', arm, time.monotonic()-start, flush=True)


def run(name, method, role, first='0', count='4096'):
    torch = setup()
    start = time.monotonic()
    first, count = int(first), int(count)
    rp = ROOT/'registrations/round36-v1.json'
    reg = read(rp)
    arm = method.removeprefix('micro_kernel_')
    assert name == reg['teacher'] and arm in reg['arms'] and method == 'micro_kernel_'+arm
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m') and count <= 1000000
    qp = qualification()
    manifest, fp, fit, p, geo, parent, base, tc, owners = context(name)
    prep = ROOT/'data/kernel-charts-v2'/name/arm/'complete.json'
    pr = read(prep)
    assert pr['status'] == 'complete' and pr['fit'] == bind(fp)
    values = {}
    for key, b in pr['arrays'].items():
        assert bind(b['path']) == b
        values[key] = np.load(b['path'], mmap_mode='r')
    tw = torch.from_numpy(np.array(values['projection'])).cuda()
    coeff = torch.from_numpy(np.array(values['coefficient'])).cuda()
    ballpath = ROOT/'data/microcharts'/name/'complete.json'
    ball = read(ballpath)
    assert ball['fit'] == bind(fp) and bind(ball['radii']['path']) == ball['radii']
    radii = np.load(ball['radii']['path'])
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    ab = manifest['anchors'][role]['neighbors']
    assert bind(ab['path']) == ab
    anchors = np.load(ab['path'], mmap_mode='r')
    from experiments.tile_zoom_round2_20261022.sources import Source
    source = Source('openalex-denseon')
    source_rows, ids, _, idpath = source.arrays(role)
    assert first+count <= len(rb)
    order = np.argsort(source_rows[first:first+count], kind='stable')+first
    out = ROOT/'placements'/name/method
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{role}.{first:08d}-{count}.npy'
    assert not path.exists()
    output = np.lib.format.open_memmap(path, mode='w+', dtype='<f8', shape=(count, 2))
    def insert(rows):
        qo, lo, hi = geo.route(rb[rows])
        aa = np.asarray(anchors[rows])
        mask = np.all(owners[aa] == qo[:, None], axis=2)
        assert mask.any(axis=1).all() and (qo[:, 0] == 0).all()
        selected = aa[np.arange(len(rows)), np.argmax(mask, axis=1)]
        cell = qo[:, 1].astype(np.int64)
        query = torch.from_numpy(source.vectors(role, rows, normalize=True)).cuda()
        tb = torch.from_numpy(np.array(values['bandwidth'][cell])).cuda()
        phi = features(torch, query, tw, tb, arm)
        prediction = predict(torch, phi, coeff[torch.from_numpy(cell).cuda()]).cpu().numpy()
        delta = direction(prediction, values['train_prediction'][selected], values['scale2'][selected])
        center = np.asarray(tc[selected], np.float64)
        result = np.clip(center+radii[selected, None]*delta, lo, hi)
        assert np.all(np.linalg.norm(result-center, axis=1) <= radii[selected]+1e-11)
        return result
    with torch.inference_mode():
        for i in range(0, count, WIDTH):
            rows = order[i:i+WIDTH]
            output[rows-first] = insert(rows)
            if i % 262144 == 0:
                print('KERNEL INSERT', arm, role, first+i, first+count, time.monotonic()-start, flush=True)
        witness = np.unique([first, first+count//2, first+count-1])
        for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
            np.testing.assert_array_equal(insert(rows), output[rows-first])
    output.flush()
    audit = geo.audit(rb[first:first+count], output)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), output)
    write(path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(path),
        parent_coordinates=parent['roles'][role], anchors=ab, source_charts=bind(prep),
        role_manifest=manifest['role_manifest'], stable_ids_prefix_of=bind(idpath),
        microchart_preparation=bind(ballpath), containment=audit,
        bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        fixed_anchor_center_cell=True, shared_nonlinear_source_map_per_tile=True,
        training_only_support=True, query_interactions=False, protected_roles_opened=False,
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('kernel_chart_core.py')),
        registration=bind(rp), qualification=bind(qp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()
    print('KERNEL INSERT COMPLETE', arm, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
