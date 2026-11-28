"""map2d base: the MONET 19.3M centroid-chain basemap in 2D, same vectors / centroids / assignments / queries as the 3D
t0_monet19m map (local_surgery_20261123/s2b_s3_external.py cmd_t0_monet19m), only the top layout is 2D.

  PY=/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python
  $PY base2d.py top <cand>        2D layout of the 2^15 centroids (cand in CANDS)
  $PY base2d.py place <cand>      chain 2^18 (micro_source10, K15, radius .45), place all rows, cut rooms, score
  $PY base2d.py score3d           the 3D map rescored with the same CPU scorer (second method for the GPU numbers)

Writes /data2/hunt-lab/map2d/work/base/<cand>/. Scale: after the rooms are cut, all positions are multiplied by one
factor so the median room radius (room_stats) equals the 3D map's (0.2306), so the round 6 surgery constants, which are
in 3D map units, mean the same thing in room radii.
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '20')
import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import M1, OUT as SURG, log  # noqa: E402
from experiments.local_surgery_20261123.surgery_core import KS, chain_step, cut_rooms_kmeans, place_rows_ms10, room_stats  # noqa: E402

T0 = SURG / 't0_monet19m'
WORK = Path('/data2/hunt-lab/map2d/work/base')
CANDS = {
    'umap15': dict(n_neighbors=15, min_dist=0.1),
    'umap50': dict(n_neighbors=50, min_dist=0.1),
    'umap15md8': dict(n_neighbors=15, min_dist=0.8),
}
TARGET_ROOM_SIZE = 10_000
THREADS = int(os.environ.get('MAP2D_THREADS', '20'))


def pad3(W):
    W = np.asarray(W, np.float64); return np.c_[W, np.zeros(len(W))] if W.shape[1] == 2 else W


def cmd_top(cand):
    import umap
    d = WORK / cand; d.mkdir(parents=True, exist_ok=True)
    if (d / 'w15.npy').exists():
        log('top exists', cand); return
    C15 = np.load(M1 / 'levels' / '15' / 'centroids.npy').astype(np.float32)
    t = time.monotonic()
    W = umap.UMAP(n_components=2, metric='cosine', random_state=0, init='spectral', **CANDS[cand]).fit_transform(C15)
    np.save(d / 'w15_raw.npy', W.astype(np.float64))
    log(f'top {cand}: {time.monotonic() - t:.0f}s')
    return W


def cmd_place(cand):
    d = WORK / cand; t_all = time.monotonic()
    if not (d / 'w15_raw.npy').exists():
        cmd_top(cand)
    W15 = np.load(d / 'w15_raw.npy')
    C15 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    par18_15 = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    I15 = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    X = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    t = time.monotonic()
    W18 = chain_step(C18, C15, W15, par18_15, rfrac=0.45, K=15); log(f'chain 2^18: {time.monotonic() - t:.0f}s')

    def get(s):
        idx = np.asarray(s)
        if len(idx) > 1 and idx[-1] - idx[0] == len(idx) - 1:
            return np.asarray(X[int(idx[0]):int(idx[-1]) + 1], np.float32)
        return np.asarray(X[idx], np.float32)
    t = time.monotonic()
    pos = place_rows_ms10(I15, get, W18, C18, threads=THREADS).astype(np.float64); log(f'rows placed: {time.monotonic() - t:.0f}s')
    assert np.isfinite(pos).all() and pos.shape[1] == 2
    # rooms exactly as 3D: mass-weighted k-means over the 2^18 placement centroids, ~10,000 rows each
    c18_mass = np.bincount(np.asarray(I15[:, 0]), minlength=len(C18)).astype(np.int64)
    k_rooms = int(round(len(pos) / TARGET_ROOM_SIZE))
    t = time.monotonic()
    node_room, _ = cut_rooms_kmeans(W18, c18_mass, k_rooms, seed=0); log(f'rooms cut: {time.monotonic() - t:.0f}s')
    rmass, rcen, rrad = room_stats(pad3(W18), c18_mass, node_room, k_rooms)
    rrad3 = np.load(T0 / 'rooms_t0.npz')['rrad']
    s = float(np.median(rrad3) / np.median(rrad))
    W15 *= s; W18 *= s; pos *= s; rcen *= s; rrad *= s
    np.save(d / 'w15.npy', W15); np.save(d / 'w18.npy', W18); np.save(d / 'pos.f32.npy', pos.astype(np.float32))
    np.savez(d / 'rooms.npz', c18_mass=c18_mass, node_room=node_room, rmass=rmass, rcen=rcen[:, :2], rrad=rrad)
    row_room = node_room[np.asarray(I15[:, 0])].astype(np.int32); np.save(d / 'row_room.i32.npy', row_room)
    sc = score(pos.astype(np.float32))
    rec = dict(cand=cand, umap=CANDS[cand], scale_to_3d_room_radius=s, k_rooms=k_rooms, median_room_mass=float(np.median(rmass)),
               score_old=sc, seconds=round(time.monotonic() - t_all, 1))
    (d / 'summary.json').write_text(json.dumps(rec, indent=1)); log('DONE', json.dumps(rec))


def score(pos):
    from experiments.local_surgery_20261123.r6_outskirts_sequence import score_map_cpu
    q = np.load(T0 / 'q_old.i32.npy'); tt = np.load(T0 / 'truth_t0.i32.npy')
    sc = score_map_cpu(pos, q, tt, workers=THREADS)
    out = {f'wide{k}': round(100.0 * float(sc['wide'][:, i].mean()), 2) for i, k in enumerate(KS)}
    out['B15'] = round(100.0 * float(sc['b15'].mean()), 2); out['R01'] = round(100.0 * float(sc['r01'].mean()), 2)
    out['n_queries'] = int(len(q)); return out


def cmd_score3d():
    d = WORK / '3d'; d.mkdir(parents=True, exist_ok=True)
    sc = score(np.load(T0 / 'pos_t0.f32.npy'))
    gpu = json.loads((T0 / 't0_summary.json').read_text())['score_t0_old']
    (d / 'summary.json').write_text(json.dumps(dict(cpu_ckdtree=sc, gpu_recorded=gpu), indent=1)); log('3D', sc, 'recorded', gpu)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'top':
        cmd_top(sys.argv[2])
    elif cmd == 'place':
        cmd_place(sys.argv[2])
    elif cmd == 'score3d':
        cmd_score3d()
