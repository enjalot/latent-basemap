"""Train-only anchor frames and independent source-vector microchart insertion."""
from .common import *
from .prepare import setup
from .scale_place_v2 import context
from .tangent_core import frames, directions, WIDTH
import numpy as np
import sys
import time


def resident_source(torch, manifest):
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole
    from experiments.tile_zoom_round2_20261022.sources import Source
    gather = read(manifest['gather_receipt']['path'])
    assert sha(gather['output']['path']) == gather['output']['sha256']
    assert Path(gather['output']['path']).stat().st_size == gather['output']['bytes']
    source = Source('openalex-denseon')
    view = NormalizedRole({}, dict(vectors=gather['output']['path'], rows=2000000))
    witness = np.linspace(0, 1999999, 128, dtype=np.int64)
    np.testing.assert_array_equal(view[witness], source.vectors('train_2m', witness, normalize=True))
    tx = torch.empty((2000000, 768), device='cuda', dtype=torch.float32)
    for first in range(0, 2000000, 65536):
        last = min(first+65536, 2000000)
        tx[first:last] = torch.from_numpy(view[np.arange(first, last)]).cuda()
    return source, tx


def qualification():
    path = ROOT/'reports/round32-tangent-qualification-v1.json'
    q = read(path)
    assert q['status'] == 'passed'
    assert q['core'] == bind(Path(__file__).with_name('tangent_core.py'))
    return path


def prepare(name):
    torch = setup()
    start = time.monotonic()
    rp = ROOT/'registrations/round32-v1.json'
    assert name in read(rp)['teachers']
    qp = qualification()
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    assert p['dimension'] == 2
    source, tx = resident_source(torch, manifest)
    graph = manifest['source_graph']['indices']
    assert bind(graph['path']) == graph
    knn = np.asarray(np.load(graph['path'], mmap_mode='r')[:, :15], np.int64)
    rng = np.random.default_rng(32024)
    basis = np.linalg.qr(rng.normal(size=(768, 2)))[0].astype(np.float32)
    tb = torch.from_numpy(basis).cuda()
    out = ROOT/'data/tangent-v3'/name
    out.mkdir(parents=True)
    np.save(out/'basis.f32.npy', basis)
    shapes = dict(coefficient=((2000000, 15, 2), '<f4'), scale2=((2000000,), '<f8'),
        random_rotation=((2000000, 2, 2), '<f4'), random_scale2=((2000000,), '<f8'), captured=((2000000,), '<f4'))
    arrays = {k: np.lib.format.open_memmap(out/(k+'.npy'), mode='w+', dtype=dtype, shape=shape)
              for k, (shape, dtype) in shapes.items()}
    def evaluate(rows):
        near = knn[rows]
        mask = np.all(owner[near] == owner[rows, None], axis=2)
        tr = torch.as_tensor(np.ascontiguousarray(rows), device='cuda')
        tn = torch.as_tensor(near, device='cuda')
        target = np.asarray(tc[near]-tc[rows, None], np.float32)
        return frames(torch, tx[tn]-tx[tr, None], torch.from_numpy(target).cuda(),
            torch.from_numpy(mask).cuda(), tb)
    with torch.inference_mode():
        for first in range(0, 2000000, WIDTH):
            rows = np.arange(first, min(first+WIDTH, 2000000))
            result = evaluate(rows)
            for key in arrays:
                arrays[key][rows] = result[key]
            if first % 262144 == 0:
                print('TANGENT FRAMES', first, 2000000, time.monotonic()-start, flush=True)
        witness = np.array([0, 999999, 1999999])
        for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
            result = evaluate(rows)
            for key in arrays:
                np.testing.assert_array_equal(result[key], arrays[key][rows])
    for arr in arrays.values():
        arr.flush()
        assert np.isfinite(arr).all()
    assert (arrays['scale2'] >= 0).all() and (arrays['random_scale2'] >= 0).all()
    write(out/'complete.json', dict(status='complete', fit=bind(fp), partition=fit['partition'],
        arrays={key: bind(out/(key+'.npy')) for key in arrays}, basis=bind(out/'basis.f32.npy'),
        source_graph=manifest['source_graph'], source_training_gather=manifest['gather_receipt'],
        frames=2000000, training_only_support=True, protected_roles_opened=False,
        captured_source_variance_quantiles=np.quantile(arrays['captured'], [0, .05, .5, .95, 1]).tolist(),
        construction='Anchor-centered same-owner source15 displacement Gram, top2 eigenvectors, eigenvalue cutoff=max(1e-8trace,1e-12), orthogonal Procrustes orientation to teacher displacements. Fixed global random768-to2 projection with its own matched local Procrustes rotation is the control. Each frame normalized by within-owner neighbor projected RMS.',
        frame_single_and_permuted_witnesses_bitwise=True, witnesses=witness.tolist(), qualification=bind(qp),
        core=bind(Path(__file__).with_name('tangent_core.py')), source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()
    print('TANGENT FRAMES READY', name, time.monotonic()-start, flush=True)


def run(name, method, role, first='0', count='4096'):
    torch = setup()
    start = time.monotonic()
    first, count = int(first), int(count)
    rp = ROOT/'registrations/round32-v1.json'
    reg = read(rp)
    assert name in reg['teachers'] and method in reg['methods']
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m') and count <= 1000000
    qp = qualification()
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    prep = ROOT/'data/tangent-v3'/name/'complete.json'
    pr = read(prep)
    assert pr['status'] == 'complete' and pr['fit'] == bind(fp)
    values = {}
    for key, binding in pr['arrays'].items():
        assert bind(binding['path']) == binding
        values[key] = np.load(binding['path'], mmap_mode='r')
    assert bind(pr['basis']['path']) == pr['basis']
    basis = torch.from_numpy(np.load(pr['basis']['path'])).cuda()
    coefficient = torch.from_numpy(np.array(values['coefficient'])).cuda()
    random_rotation = torch.from_numpy(np.array(values['random_rotation'])).cuda()
    source, tx = resident_source(torch, manifest)
    graph = manifest['source_graph']['indices']
    assert pr['source_graph'] == manifest['source_graph'] and bind(graph['path']) == graph
    knn = np.asarray(np.load(graph['path'], mmap_mode='r')[:, :15], np.int64)
    ballpath = ROOT/'data/microcharts'/name/'complete.json'
    ball = read(ballpath)
    assert ball['fit'] == bind(fp) and bind(ball['radii']['path']) == ball['radii']
    radii = np.load(ball['radii']['path'])
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    ab = manifest['anchors'][role]['neighbors']
    assert bind(ab['path']) == ab
    anchors = np.load(ab['path'], mmap_mode='r')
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
        mask = np.all(owner[aa] == qo[:, None], axis=2)
        assert mask.any(axis=1).all()
        selected = aa[np.arange(len(rows)), np.argmax(mask, axis=1)].astype(np.int64)
        ts = torch.as_tensor(selected, device='cuda')
        neighbor = torch.as_tensor(knn[selected], device='cuda')
        query = source.vectors(role, rows, normalize=True)
        direction = directions(torch, query, tx[ts], tx[neighbor], coefficient[ts], values['scale2'][selected],
            random_rotation[ts], values['random_scale2'][selected], basis, method)
        center = np.asarray(tc[selected], np.float64)
        result = np.clip(center+radii[selected, None]*direction, lo, hi)
        assert np.all(np.linalg.norm(result-center, axis=1) <= radii[selected]+1e-11)
        return result
    with torch.inference_mode():
        for i in range(0, count, WIDTH):
            rows = order[i:i+WIDTH]
            output[rows-first] = insert(rows)
            if i % 262144 == 0:
                print('TANGENT INSERT', name, method, role, first+i, first+count, time.monotonic()-start, flush=True)
        witness = np.unique([first, first+count//2, first+count-1])
        for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
            np.testing.assert_array_equal(insert(rows), output[rows-first])
    output.flush()
    audit = geo.audit(rb[first:first+count], output)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), output)
    write(path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(path),
        parent_coordinates=parent['roles'][role], anchors=ab, source_frames=bind(prep),
        source_training_gather=manifest['gather_receipt'], role_manifest=manifest['role_manifest'], stable_ids_prefix_of=bind(idpath),
        microchart_preparation=bind(ballpath), containment=audit,
        bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        fixed_anchor_center_cell=True, shared_source_frame_per_anchor=True,
        training_only_support=True, query_interactions=False, protected_roles_opened=False,
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('tangent_core.py')),
        registration=bind(rp), qualification=bind(qp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()
    print('TANGENT INSERT COMPLETE', name, method, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        run(*sys.argv[1:])
