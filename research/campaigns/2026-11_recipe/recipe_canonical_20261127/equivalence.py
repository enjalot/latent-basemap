"""Does basemap.recipe reproduce saved artifacts of the finished runs? CPU only.

Each check recomputes a saved array (or a slice of it) with the package's functions from the same saved
inputs and reports the difference. Paths are the workstation's (gsv_paths.MACHINE_DEFAULTS).

  python experiments/recipe_canonical_20261127/equivalence.py [check ...]    (default: all)
  checks: top chain19 rows19 chain104 score104 rooms_t0 rooms_r5
Writes <scratch>/equivalence.json.
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from basemap.recipe import config as cfg  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsv_paths as gp  # noqa: E402  (workstation paths, moved out of the package)
from basemap.recipe.build import project_net  # noqa: E402
from basemap.recipe.place import chain_step, place_rows, step_place  # noqa: E402
from basemap.recipe.rooms import balance_new_rooms, cut_rooms_kmeans, room_stats, space_rooms, space_rooms_numpy  # noqa: E402
from basemap.recipe.score import score_map  # noqa: E402

M = gp.MACHINE_DEFAULTS
M1, N104, T0 = M['monet_19m_build'], M['monet_104m_build'], M['surgery_t0_state']
SURG = gp.RESEARCH_ROOT / 'local-surgery-20261123'
OUT = M['scratch'] / 'equivalence.json'


def diff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {'shape': list(a.shape), 'bitwise_equal': bool(np.array_equal(a, b)), 'max_abs_diff': float(d.max()), 'saved_abs_max': float(np.abs(b).max())}


def top():
    """N6 positions of the 19.3M map's 2^15 centroids against the saved w15_t0.npy."""
    C15 = np.load(M1 / 'levels/15/centroids.npy')
    return diff(project_net(M['monet_top_network'], C15), np.load(T0 / 'w15_t0.npy'))


def chain19():
    """The whole 2^18 level of the 19.3M map (c18-15) against the saved w18_t0.npy."""
    C15 = np.load(M1 / 'levels/15/centroids.npy'); C18 = np.load(M1 / 'levels/18/centroids.npy')
    par = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    return diff(chain_step(C18, C15, np.load(T0 / 'w15_t0.npy'), par, rfrac=0.45, K=15), np.load(T0 / 'w18_t0.npy'))


def rows19(n_each=65536):
    """Rows 0..65,535 and 10,000,000..10,065,535 of the 19.3M map against the saved pos_t0.f32.npy."""
    X = np.load(M1 / 'pca768.f16.npy', mmap_mode='r'); I = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    C18 = np.load(M1 / 'levels/18/centroids.npy'); W18 = np.load(T0 / 'w18_t0.npy'); saved = np.load(T0 / 'pos_t0.f32.npy', mmap_mode='r')
    out = {}
    for a in (0, 10_000_000):
        Xs = np.asarray(X[a:a + n_each], np.float32)
        got = place_rows(np.asarray(I[a:a + n_each]), lambda s: Xs[s], W18, C18, threads=8)
        out[f'rows {a}..{a + n_each}'] = diff(got, saved[a:a + n_each])
    return out


def chain104(n=16384):
    """Slices of the 2^18 and 2^20 levels of the 103.6M map (c20-18-15) against the saved map/world.npz."""
    z = np.load(N104 / 'map/world.npz'); G = np.load(N104 / 'graphs.npz')
    C = {b: np.load(N104 / f'levels/{b}/centroids.npy') for b in ('15', '18', '20')}
    rng = np.random.default_rng(0); out = {}
    for f, c, par in (('18', '15', 'par18_15'), ('20', '18', 'par20_18')):
        sel = np.sort(np.r_[np.arange(n // 2), rng.choice(len(C[f]) - n // 2, n // 2, replace=False) + n // 2])
        got = step_place(C[f][sel], C[c], z[f'l{c}'], np.ascontiguousarray(G[par][sel]), .45, 15)
        out[f'level 2^{f} ({n} centroids)'] = diff(got, z[f'l{f}'][sel])
    return out


def score104(nq=32):
    """Wider score, B15 and the 0.1% share of 32 of the 4,096 queries on the 103.6M map against scores/chain-exact.npz."""
    R = np.load(N104 / 'map/layer.f32.npy'); qpos = np.load(N104 / 'queries-pos.npy'); true = np.load(N104 / 'true-top.i32.npy', mmap_mode='r')
    saved = np.load(N104 / 'scores/chain-exact.npz'); sel = np.linspace(0, len(qpos) - 1, nq).astype(int)
    t = time.monotonic(); sc = score_map(R, qpos[sel], np.asarray(true[sel]), device='cpu')
    out = {'rows': int(len(R)), 'queries': nq, 'seconds': round(time.monotonic() - t, 1)}
    for k, s in (('wide', 'wide'), ('b15', 'b15'), ('r01', 'r01')):
        out[k] = diff(sc[k], saved[s][sel])
    out['mean_wide_x100_package'] = [round(100 * float(v), 3) for v in sc['wide'].mean(0)]
    out['mean_wide_x100_saved'] = [round(100 * float(v), 3) for v in saved['wide'][sel].mean(0)]
    out['mean_b15_x100'] = [round(100 * float(sc['b15'].mean()), 3), round(100 * float(saved['b15'][sel].mean()), 3)]
    return out


def rooms_t0():
    """The base room cut of the 19.3M map (1,933 rooms), room spheres and spacing against the saved rooms_t0.npz."""
    z = np.load(T0 / 'rooms_t0.npz'); W18 = np.load(T0 / 'w18_t0.npy'); mass = z['c18_mass']
    k = len(z['rcen']); t = time.monotonic(); lab, _ = cut_rooms_kmeans(W18, mass, k, seed=0)
    out = {'kmeans_seconds': round(time.monotonic() - t, 1), 'node_room_equal': bool(np.array_equal(lab, z['node_room'])),
           'node_room_agreement': float((lab == z['node_room']).mean())}
    rm, rc, rr = room_stats(W18, mass, z['node_room'], k)
    out['room_stats'] = {'rmass': diff(rm, z['rmass']), 'rcen': diff(rc, z['rcen']), 'rrad': diff(rr, z['rrad'])}
    out['spacing_numpy'] = diff(space_rooms_numpy(z['rcen'], z['rrad'], scale=1.5, gap=1.3), z['rspaced'])
    return out


def rooms_r5():
    """Round 5's balanced display rooms, their spheres and spacing, recomputed from round 4's saved end state."""
    r4 = SURG / 'r4/d4_final_run/forward_end_state'; r5 = SURG / 'r5/forward_end_state'
    man4 = json.loads((r4 / 'arrival_manifest.json').read_text()); frozen, sha = cfg.load_update_settings(M['frozen_update_settings_r5'], strict=False)
    z = np.load(T0 / 'rooms_t0.npz'); W18 = np.load(T0 / 'w18_t0.npy'); K0 = len(W18); n_r0 = int(man4['n_monet_rooms'])
    pos_arr = np.load(r4 / 'pos_arrivals.f32.npy'); c0 = np.load(r4 / 'c0_arrivals.i32.npy'); nr4 = np.load(r4 / 'node_room.i32.npy'); K = len(nr4)
    mass = np.zeros(K, np.int64); mass[:K0] = z['c18_mass']; np.add.at(mass, c0, 1)
    W = np.zeros((K, 3)); W[:K0] = W18; am = np.bincount(c0, minlength=K).astype(np.float64)
    for j in range(3):
        s = np.bincount(c0, weights=pos_arr[:, j].astype(np.float64), minlength=K); nz = (np.arange(K) >= K0) & (am > 0); W[nz, j] = s[nz] / am[nz]
    nr5 = np.full(K, -1, np.int32); nr5[:K0] = nr4[:K0]; cur = n_r0; info = {}
    for i, ds in enumerate(man4['order'], start=1):
        ra, rb = man4['arrived_rooms'][ds]; c = np.flatnonzero((nr4 >= ra) & (nr4 < rb))
        lab, info[ds] = balance_new_rooms((nr4[c] - ra).astype(np.int32), W[c], mass[c].astype(np.float64), dwarf_min=int(frozen['new_room_balance_dwarf_min_rows']),
                                          giant_max=int(frozen['new_room_balance_giant_max_rows']), giant_part=int(frozen['new_room_balance_giant_part_rows']), seed=i * 17)
        nr5[c] = cur + lab; cur += int(lab.max()) + 1
    saved_nr = np.load(r5 / 'node_room.i32.npy')
    out = {'settings_sha256': sha, 'rooms_total': int(cur), 'saved_rooms_total': int(saved_nr.max()) + 1, 'node_room_equal': bool(np.array_equal(nr5, saved_nr)),
           'rooms_per_dataset': {d: [v['raw_k'], v['final_k']] for d, v in info.items()}}
    rm, rc, rr = room_stats(W, mass, saved_nr, int(saved_nr.max()) + 1)
    out['room_stats'] = {'rmass': diff(rm, np.load(r5 / 'rmass.i64.npy')), 'rcen': diff(rc, np.load(r5 / 'rcen.f64.npy')), 'rrad': diff(rr, np.load(r5 / 'rrad.f64.npy'))}
    init = rc.copy(); init[:n_r0] = z['rspaced']; fm = np.zeros(len(rc), bool); fm[:n_r0] = True
    sp = space_rooms(init, rr, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=1.0, home_targets=init.copy(), device='cpu')
    out['spacing_new_rooms_cpu_vs_saved_cuda'] = diff(sp[n_r0:], np.load(r5 / 'rspaced.f64.npy')[n_r0:])
    out['median_room_radius'] = float(np.median(z['rrad']))
    return out


CHECKS = dict(top=top, chain19=chain19, rows19=rows19, chain104=chain104, score104=score104, rooms_t0=rooms_t0, rooms_r5=rooms_r5)

if __name__ == '__main__':
    names = sys.argv[1:] or list(CHECKS)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for nme in names:
        t = time.monotonic(); r = CHECKS[nme](); res[nme] = {'what': CHECKS[nme].__doc__, 'seconds': round(time.monotonic() - t, 1), 'result': r}
        print(nme, json.dumps(res[nme], indent=1), flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1))
