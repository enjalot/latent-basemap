"""Part E2: what sets the ceiling near 75% (OpenAlex, 4M references).

One change at a time from the tiles arm (D1's emeans-5 262K swap cell, C1's 256 tiles):
  a  none (e1-tiles-k262144, prefix 4M)
  b  tile from October's rule on exact training anchors (majority of the exact source15 train_2m
     anchors' owners, ties to the nearest anchor group), not from the nearest centroid
  c  lookup (routing and the 15 nearest in the tile) and placement on the centroids' full vectors
  d  each centroid at the mean position of its members (those in its majority tile) in the fitted
     2M layout, with no separate centroid layout
  e  262,144 random training points at their fitted 2M-layout positions with exact vectors, in place
     of centroids (routing by the nearest such point, exact lookup)
  f  the exact frozen-support cell (FROZEN2M_micro_source10)

  gpu        exact top-15 over the centroids and over the 262K sampled points (4M refs, queries)
  cell <x>   build and place cell x in {b, c, d, e}
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import c_layer as CL, e1 as E1, l1_lookup as L, l2

E = E1.E
N = 4000000
K = 262144
ANCH = Path('/data2/latent-basemap-research/tile-zoom-round2-20261022/anchors-2m/openalex-denseon')
FIT2M = Path('/data/latent-basemap/sandbox/openalex-windows-20261024/fits/scale2m-N2-metis256-s42-tsne15_heavy-s42/coordinates.f32.npy')
SEED = 20261112


def base():
    z = np.load(CL.C / f'd1-emeans-5-k{K}' / 'kept.npz'); return {a: z[a] for a in ('vectors', 'owner', 'mass', 'initial', 'world')}


def sample_rows():
    p = E / 'e2-sample-rows.npy'
    if not p.exists():
        np.save(p, np.sort(np.random.default_rng(SEED).choice(2000000, K, replace=False)))
    return np.load(p)


def gpu():
    from experiments.ruler_20261109 import d1
    d = E1.edir('e2'); g = E1.lease('e2-exact'); os.environ['RULER_TOPK_DEVICE'] = 'cuda'; rec = {}
    try:
        V = base()['vectors']; t = time.monotonic()
        for tag, X in (('centroids', V), ('sample', d1.unit_rows(d1.TRAIN, 0, 2000000)[sample_rows()])):
            X = np.ascontiguousarray(X, np.float32)
            if not (d / f'exact15-{tag}-reference-{N}.npy').exists():
                np.save(d / f'exact15-{tag}-query.npy', CL.topk(lambda s: L.queries()[s], CL.NQ, X))
                np.save(d / f'exact15-{tag}-reference-{N}.npy', CL.topk(lambda s: L.unit(s), N, X, log=f'exact {tag}'))
            if tag == 'sample':
                np.save(d / 'sample-vectors.npy', X)
        rec['seconds'] = time.monotonic() - t
    finally:
        g.release()
    (d / 'gpu.json').write_text(json.dumps(rec)); print('gpu', rec, flush=True)


def vote_owner(O):
    """October's rule (scale_atlas.vote_owner): most votes, ties to the earliest rank."""
    m = (O[:, :, None] == O[:, None, :]).sum(axis=2); return O[np.arange(len(O)), np.argmax(m, axis=1)]


def cell(x):
    name = f'e2-{x}'; out = E1.edir(name)
    if (out / 'cell.json').exists():
        print('done', name); return
    t0 = time.monotonic(); b = base(); p, towner, _ = CL.windows_partition()
    pq = L.lookup('pq32'); Dpq = pq.index().sa_decode(pq.index().sa_encode(b['vectors'])).astype(np.float32)
    d = E / 'e1-k262144'; Ir = np.load(d / f'top15-reference-{E1.NREF}.npy', mmap_mode='r')[:N]; Iq = np.load(d / 'top15-query.npy')
    world, owner, D = b['world'], b['owner'], Dpq
    ro = CL.route_fast(Ir, owner, 'nearest'); qo = CL.route_fast(Iq, owner, 'nearest'); rec = dict(cell=x)
    if x == 'b':
        A = np.load(ANCH / 'proj_8m.indices.npy', mmap_mode='r')[:N]; Aq = np.load(ANCH / 'dev_queries.indices.npy')
        meta = json.loads((ANCH / 'proj_8m.json').read_text()); rec['anchors'] = {k: meta[k] for k in list(meta)[:12]}
        ro2 = np.concatenate([vote_owner(towner[np.asarray(A[a:a + 500000])]) for a in range(0, N, 500000)]).astype(np.int32)
        qo2 = vote_owner(towner[Aq]).astype(np.int32)
        rec.update(agreement_with_nearest_centroid=dict(reference=float((ro2 == ro).mean()), query=float((qo2 == qo).mean())))
        ro, qo = ro2, qo2
    elif x == 'c':
        D = b['vectors'].astype(np.float32)
        ro = CL.route_fast(np.load(E / 'e2' / f'exact15-centroids-reference-{N}.npy'), owner, 'nearest')
        qo = CL.route_fast(np.load(E / 'e2' / 'exact15-centroids-query.npy'), owner, 'nearest')
        rec['route_agreement_with_pq32'] = float((ro == CL.route_fast(Ir, owner, 'nearest')).mean())
    elif x == 'd':
        lab = np.load(d / 'train-label.npy'); F = np.load(FIT2M).astype(np.float64)
        inside = owner[lab] == towner; W = np.zeros((len(owner), 2)); c = np.zeros(len(owner))
        np.add.at(W, lab[inside], F[inside]); np.add.at(c, lab[inside], 1)
        assert (c > 0).all(); world = W / c[:, None]; rec['members_in_majority_tile'] = float(inside.mean())
    elif x == 'e':
        rows = sample_rows(); D = np.load(E / 'e2' / 'sample-vectors.npy'); owner = towner[rows].astype(np.int32)
        world = np.load(FIT2M)[rows].astype(np.float64)
        ro = CL.route_fast(np.load(E / 'e2' / f'exact15-sample-reference-{N}.npy'), owner, 'nearest')
        qo = CL.route_fast(np.load(E / 'e2' / 'exact15-sample-query.npy'), owner, 'nearest')
    else:
        raise ValueError(x)
    t1 = time.monotonic(); dec = lambda ix: D[ix]
    ref, _ = l2.insert(lambda s: L.unit(s), ro, world, owner, dec, p)
    q, _ = l2.insert(lambda s: L.queries()[s], qo, world, owner, dec, p)
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q)
    rec.update(references=N, place_wall_seconds=time.monotonic() - t1, wall_seconds=time.monotonic() - t0)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1, default=float)); print('cell', name, json.dumps(rec, default=float), flush=True)


def notile(x, arm='net3'):
    """c and e repeated on a no-tile E1 arm: c = exact centroid vectors for lookup and placement;
    e = 262,144 random training points at the arm's network positions (UC_W2048_D3/D2 of each point) with exact vectors."""
    name = f'e2-{arm}-{x}'; out = E1.edir(name)
    if (out / 'cell.json').exists():
        print('done', name); return
    t0 = time.monotonic(); rec = dict(cell=x, arm=arm)
    if x == 'c':
        W, _ = E1.positions(arm, K, 42 if arm.startswith('refit') else 0); D = base()['vectors'].astype(np.float32)
        Ir = np.load(E / 'e2' / f'exact15-centroids-reference-{N}.npy'); Iq = np.load(E / 'e2' / 'exact15-centroids-query.npy')
    elif x == 'e':
        net = 'UC_W2048_D3' if arm.endswith('3') else 'UC_W2048_D2'
        W = (E1.train_positions(net) if net == 'UC_W2048_D3' else CL.project(net, np.load(E / 'e2' / 'sample-vectors.npy')))
        W = (W[sample_rows()] if net == 'UC_W2048_D3' else W).astype(np.float64); D = np.load(E / 'e2' / 'sample-vectors.npy')
        Ir = np.load(E / 'e2' / f'exact15-sample-reference-{N}.npy'); Iq = np.load(E / 'e2' / 'exact15-sample-query.npy')
    else:
        raise ValueError(x)
    t1 = time.monotonic(); ref = E1.place_all(Ir, W, D, False); q = E1.place_all(Iq, W, D, True)
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q)
    rec.update(references=N, place_wall_seconds=time.monotonic() - t1, wall_seconds=time.monotonic() - t0)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1, default=float)); print('cell', name, json.dumps(rec, default=float), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
