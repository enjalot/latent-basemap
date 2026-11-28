"""L0/L1 query placement on the October scale48 reference-fitted 512-tile map.

Re-executes the October chain for the cell support4m-reference4m-direct512-cold1000-s42
(4M fitted proj_8m references, 4,096 benchmark dev queries) with the October core functions:

  anchors -> prepare -> micro_source10 -> queryfermi_source10 (GPU) -> querygeometry_source15_r1
          -> querylines8_s2 -> queryrace_halving8to4

Only the first step, the query's 15 nearest references inside its tile, depends on the lookup.
Arm 'exact' recomputes it from 768-number float32 vectors; L1 arms swap in compressed codes.
Reference coordinates, tile ownership, routing and every optimizer stay fixed. Outputs go
under ruler-20261109/l0/chain/<arm>/; October artifacts are only read.
"""
import json, sys, time
from pathlib import Path

import numpy as np

S48 = Path('/data/latent-basemap/sandbox/openalex-scale48-20261024')
WINDOW = Path('/data/latent-basemap/sandbox/openalex-windows-20261024')
NAME = 'support4m-reference4m-direct512-cold1000-s42'
OUT = Path('/data2/latent-basemap-research/ruler-20261109/l0/chain')
PLACED = S48 / 'placements' / NAME
N = 4000000
STAGES = ('micro_source10', 'queryfermi_source10', 'querygeometry_source15_r1', 'querylines8_s2', 'queryrace_halving8to4')


def saved(method):
    return np.load(PLACED / method / 'dev_queries.00000000-4096.npy')


def context():
    from experiments.openalex_scale48_20261024.reference_queries import context as ctx
    rp, reg, fp, fit, p, world, anchors = ctx(NAME)
    assert fit['reference_count'] == N and fit['reference_role'] == 'proj_8m'
    owner = np.load(p['owner']['path']); qowner = owner[N:]; owner = owner[:N]
    order = np.argsort(owner, kind='stable'); counts = np.bincount(owner); begin = np.r_[0, np.cumsum(counts)[:-1]]
    return dict(fit=fit, p=p, world=world, saved_anchors=anchors, owner=owner, qowner=qowner, order=order, counts=counts, begin=begin)


def owner_refs(c, cell):
    return c['order'][c['begin'][cell]:c['begin'][cell] + c['counts'][cell]]


# ------------------------------------------------------------------ step 1: the lookup
def anchors_exact(c, qv, ref_unit):
    """Top-15 references inside the query's tile by float32 dot product; ties by reference position."""
    out = np.empty((4096, 15), np.int32)
    for cell in np.unique(c['qowner']):
        refs = owner_refs(c, cell); qs = np.flatnonzero(c['qowner'] == cell)
        s = qv[qs] @ ref_unit(refs).T
        o = np.argsort(-s, axis=1, kind='stable')[:, :15]
        out[qs] = refs[o]
    return out


# ------------------------------------------------------------------ step 2: preparation (reference_queries.prepare)
def prepare(c, anchors, anchor_vectors, query_vectors):
    """Same arithmetic as reference_queries.prepare; vectors come from the arm's representation."""
    from scipy.spatial import cKDTree
    from experiments.openalex_windows_20261024.source_micro_core import TRI
    from experiments.openalex_windows_20261024.query_fermi_core_v2 import hash_draws
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    p, world = c['p'], c['world']; qowner, order, counts, begin = c['qowner'], c['order'], c['counts'], c['begin']
    owner = c['owner']
    center = world[anchors[:, 0]]
    geo = Rectangles(p); routing, lower, upper = geo.route(center); np.testing.assert_array_equal(routing[:, 1], qowner)
    near = np.empty((4096, 128), np.int32); scales = np.empty(4096, np.float64); radii = np.empty(4096, np.float64)
    for cell in np.unique(qowner):
        rows = order[begin[cell]:begin[cell] + counts[cell]]; select = np.flatnonzero(qowner == cell); points = np.asarray(world[rows]); tree = cKDTree(points)
        near[select] = rows[tree.query(center[select], k=128, workers=4)[1]]
        d15 = tree.query(points, k=16, workers=4)[0][:, 15]; scales[select] = max(float(np.median(d15)), 1e-6)
        distinct = np.unique(points, axis=0); distance = cKDTree(distinct).query(center[select], k=2, workers=4)[0][:, 1] if len(distinct) > 1 else np.zeros(len(select))
        margin = np.minimum(center[select] - lower[select], upper[select] - center[select]).min(axis=1)
        radii[select] = np.minimum(.45 * distance, .9 * margin)
    append = ~(anchors[:, :, None] == near[:, None, :]).any(axis=2)
    candidate = np.c_[near, np.where(append, anchors, anchors[:, :1])]; valid = np.c_[np.ones_like(near, bool), append]
    labels = np.c_[(near[:, :, None] == anchors[:, None, :]).any(axis=2), append]
    ids = np.load(p['ids']['path'])[N:]; far = order[begin[qowner, None] + (hash_draws(ids) % counts[qowner, None].astype(np.uint64)).astype(np.int64)]
    allowed = ~((far[:, :, None] == candidate[:, None, :]) & valid[:, None, :]).any(axis=2); assert (allowed.sum(axis=1) >= 32).all()
    far = np.take_along_axis(far, np.argsort(~allowed, axis=1, kind='stable')[:, :32], axis=1)
    weights = np.c_[valid.astype(np.float64), np.repeat(((counts[qowner] - valid.sum(axis=1)) / 32)[:, None], 32, axis=1)]
    candidate = np.c_[candidate, far]; labels = np.c_[labels, np.zeros_like(far, bool)]
    assert (owner[candidate] == qowner[:, None]).all(); np.testing.assert_array_equal(labels.sum(axis=1), np.full(4096, 15))
    packed = np.empty((4096, 120), np.float32)
    for first in range(0, 4096, 64):
        sel = np.arange(first, min(first + 64, 4096))
        a = anchor_vectors(anchors[sel].ravel()).reshape(len(sel), 15, -1).astype(np.float64)
        q = query_vectors(sel).astype(np.float64); z = a - q[:, None, :]
        value = np.einsum('bid,bjd->bij', z, z, optimize=False)
        packed[sel] = value[:, TRI[0], TRI[1]].astype(np.float32)
    return dict(center=center, lower=lower, upper=upper, scale=scales, radius=radii, candidate=candidate, weights=weights, labels=labels, gram=packed)


# ------------------------------------------------------------------ steps 3-7: placement
def micro(c, anchors, a):
    from experiments.openalex_windows_20261024.source_micro_core import source_chart
    world = c['world']
    value = np.asarray(a['center']).copy()
    direction = source_chart(np.asarray(a['gram']), np.asarray(world[anchors]), np.ones((4096, 15), bool), .1)
    return np.clip(value + a['radius'][:, None] * direction, a['lower'], a['upper'])


def fermi(c, a, value):
    """GPU stage; needs the GPU lease."""
    from basemap.run_controller import GpuLease
    from experiments.openalex_windows_20261024.query_fermi_nd_v3 import optimize
    import os
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'; os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    lease = GpuLease(timeout=None, controller_id='ruler-l0-fermi'); lease.acquire()
    try:
        world = c['world']
        out = optimize(torch, value, np.asarray(a['lower']), np.asarray(a['upper']), np.asarray(a['scale']),
                       np.asarray(world[a['candidate']]), np.asarray(a['weights']), np.asarray(a['labels']), 1., 64)
    finally:
        lease.release()
    return out


def geometry(c, anchors, a, initial, optimized):
    from scipy.spatial import cKDTree
    from experiments.openalex_windows_20261024.query_geometry_core import proposals, scores, full_scores
    world = c['world']; result = np.empty_like(optimized)
    for cell in np.unique(c['qowner']):
        rows = owner_refs(c, cell); points = np.asarray(world[rows]); tree = cKDTree(points)
        for row in np.flatnonzero(c['qowner'] == cell):
            positive = np.asarray(world[anchors[row]])
            positions = proposals(positive, initial[row], optimized[row], a['lower'][row], a['upper'][row], a['scale'][row])
            values = scores(tree, points, positions, positive)
            pick = int(np.argmax(values)); check = full_scores(points, positions[[0, pick]], positive)
            np.testing.assert_array_equal(check, values[[0, pick]]); assert check[1] >= check[0]
            result[row] = positions[pick]
    return result


def _lines_task(args):
    from experiments.openalex_scale48_20261024.query_lines import task
    return task(args)


def _race_task(args):
    from experiments.openalex_scale48_20261024.query_racing import task
    return task(args)


def _single():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def lines(c, anchors, a, initial, center):
    import multiprocessing as mp
    world = c['world']; tasks = []
    for cell in np.unique(c['qowner']):
        qrows = np.flatnonzero(c['qowner'] == cell); points = np.asarray(world[owner_refs(c, cell)])
        for b in range(0, len(qrows), 16):
            rows = qrows[b:b + 16]
            tasks.append((rows, points, np.asarray(world[anchors[rows]]), initial[rows], center[rows], a['scale'][rows], a['lower'][rows], a['upper'][rows]))
    coords = np.empty((4096, 2, 2)); seen = np.zeros(4096, bool)
    with mp.get_context('spawn').Pool(4, initializer=_single) as pool:
        for rows, v, s, n, sec in pool.imap_unordered(_lines_task, tasks, chunksize=1):
            assert not seen[rows].any(); seen[rows] = True; coords[rows] = v
    assert seen.all()
    return coords[:, 1]


def race(c, anchors, a, initial):
    import multiprocessing as mp
    world = c['world']; tasks = []
    for cell in np.unique(c['qowner']):
        points = np.asarray(world[owner_refs(c, cell)]); queries = np.flatnonzero(c['qowner'] == cell)
        for first in range(0, len(queries), 16):
            rows = queries[first:first + 16]; positive = np.asarray(world[anchors[rows]])
            tasks.append((rows, points, positive, initial[rows], a['scale'][rows], a['lower'][rows], a['upper'][rows]))
    out = np.empty((4096, 2)); seen = np.zeros(4096, bool); cpu = np.zeros(4096)
    with mp.get_context('spawn').Pool(4, initializer=_single) as pool:
        for records in pool.imap_unordered(_race_task, tasks, chunksize=1):
            for row, values in records:
                assert not seen[row]; seen[row] = True
                out[row] = values['halving8to4']['coordinates']; cpu[row] = values['halving8to4']['cpu_seconds']
    assert seen.all()
    return out, cpu


# ------------------------------------------------------------------ driver
def run(arm, fermi_mode='auto'):
    """arm: 'exact' or an L1 lookup name (see l1_lookup.py). fermi_mode: 'auto', 'gpu' or 'saved-if-identical'."""
    t0 = time.monotonic(); out = OUT / arm; out.mkdir(parents=True, exist_ok=True)
    c = context(); rec = dict(arm=arm, cell=NAME, stages={})
    from experiments.ruler_20261109 import l1_lookup as L
    look = L.lookup(arm)
    anchors = np.load(out / 'anchors.npy') if (out / 'anchors.npy').exists() else look.anchors(c)
    np.save(out / 'anchors.npy', anchors)
    same = (anchors == c['saved_anchors']).all(axis=1)
    rec['anchors_rows_identical_to_october'] = int(same.sum())
    rec['anchor_set_overlap_with_october'] = float(np.mean([len(np.intersect1d(x, y)) / 15 for x, y in zip(anchors, c['saved_anchors'])]))
    print(arm, 'anchors identical rows', int(same.sum()), 'overlap', rec['anchor_set_overlap_with_october'], flush=True)
    a = prepare(c, anchors, look.anchor_vectors, look.query_vectors)
    prep_saved = {k: np.load(S48 / 'data/reference-only-queries' / NAME / f'{k}.npy') for k in a}
    rec['prepare_identical_to_october'] = {k: bool(np.array_equal(a[k], prep_saved[k])) for k in a}
    print('prepare identical', rec['prepare_identical_to_october'], flush=True)
    np.savez(out / 'prepare.npz', **a)
    coords = {}
    coords['micro_source10'] = micro(c, anchors, a)
    identical_inputs = bool(same.all() and all(rec['prepare_identical_to_october'].values()) and np.array_equal(coords['micro_source10'], saved('micro_source10')))
    if fermi_mode == 'gpu' or (fermi_mode == 'auto' and not identical_inputs):
        coords['queryfermi_source10'] = fermi(c, a, coords['micro_source10']); rec['fermi'] = 'replayed on GPU'
    else:
        assert identical_inputs, 'saved fermi output may only be reused when every input is identical'
        coords['queryfermi_source10'] = saved('queryfermi_source10'); rec['fermi'] = 'October output reused; inputs bitwise identical'
    coords['querygeometry_source15_r1'] = geometry(c, anchors, a, coords['micro_source10'], coords['queryfermi_source10'])
    coords['querylines8_s2'] = lines(c, anchors, a, coords['querygeometry_source15_r1'], coords['micro_source10'])
    coords['queryrace_halving8to4'], cpu = race(c, anchors, a, coords['querylines8_s2'])
    for m in STAGES:
        np.save(out / f'{m}.npy', coords[m])
        if arm in ('exact', 'october'):
            s = saved(m)
            rec['stages'][m] = dict(identical=bool(np.array_equal(coords[m], s)), max_abs_diff=float(np.abs(coords[m] - s).max()),
                                    rows_differing=int(np.any(coords[m] != s, axis=1).sum()))
            print(m, rec['stages'][m], flush=True)
    rec['race_cpu_seconds'] = float(cpu.sum()); rec['elapsed_seconds'] = time.monotonic() - t0
    rec['lookup'] = look.describe()
    (out / 'chain.json').write_text(json.dumps(rec, indent=1))
    print('chain done', arm, round(rec['elapsed_seconds']), flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
