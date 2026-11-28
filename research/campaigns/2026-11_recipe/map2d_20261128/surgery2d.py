"""map2d surgery: the round 6 local surgery (seven arriving collections) on the 2D base map.

  PY=/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python
  $PY surgery2d.py <cand>          # base from /data2/hunt-lab/map2d/work/base/<cand>/

Same code path as local_surgery_20261123/r6_outskirts_sequence.py (imported, never edited), same frozen settings
(frozen-settings-r6-outskirts.json, sha-verified), same seeds, same queries and truth definition. What changes:
- every position is 2D, carried as 3D with z = 0 so the campaign's functions run unchanged (they compute Euclidean
  distances; a zero third axis leaves them exact 2D). z is asserted to stay exactly 0.
- place_coarse_outskirts is replaced by place_coarse_outskirts_2d (below): the outskirts ring (256 directions on a
  circle at R_out = R_shell_p95 + margin) instead of the Fibonacci shell; local 2D PCA layout instead of 3D; docking
  beside a prior island sweeps the outward half-plane instead of the tangent circle. Thresholds and distances are the
  frozen ones, in 3D map units (the 2D map is scaled to the 3D median room radius in base2d.py).
- rooms are not spaced apart (the 2D map stays continuous), so no spaced-room stability numbers.
Writes /data2/hunt-lab/map2d/work/surgery/<cand>/ (pos_arrivals, c0_arrivals, row_room_arrivals, node_room, rcen,
arrival_manifest.json, sequence_forward_2d.json).
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

os.environ.setdefault('OMP_NUM_THREADS', '20'); os.environ.setdefault('MKL_NUM_THREADS', '20')
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123 import r6_outskirts_sequence as R6  # noqa: E402
from experiments.local_surgery_20261123.common import M1, log  # noqa: E402
from experiments.local_surgery_20261123.surgery_core import KS, cut_rooms_kmeans, push_outside_spheres, room_stats  # noqa: E402
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c  # noqa: E402
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ  # noqa: E402
from experiments.local_surgery_20261123.r4_d1_rerun import load_seq_cache, load_t0_19m_data  # noqa: E402
from experiments.local_surgery_20261123.r4_settings import load_frozen_settings  # noqa: E402
from experiments.local_surgery_20261123.r5_sequence_balanced import balance_new_rooms  # noqa: E402

BASE = Path('/data2/hunt-lab/map2d/work/base'); OUTD = Path('/data2/hunt-lab/map2d/work/surgery')
R6_FROZEN = R6.R6_FROZEN
R6_SHA = '(read at run time)'


def pad3(W):
    W = np.asarray(W, np.float64); return np.c_[W[:, :2], np.zeros(len(W))]


def _ring(m=256):
    a = (np.arange(m) + 0.5) * 2 * np.pi / m; return np.c_[np.cos(a), np.sin(a), np.zeros(m)]


def _local_2d_pca_layout(C_nc, target_nn=0.55, rad_min=1.0, rad_max=2.8):
    k = len(C_nc)
    if k == 1:
        return np.zeros((1, 3)), rad_min
    Cc = np.asarray(C_nc, np.float64) - np.asarray(C_nc, np.float64).mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Cc, full_matrices=False)
    d_use = min(2, U.shape[1]); pts = np.zeros((k, 3)); pts[:, :d_use] = U[:, :d_use] * S[:d_use]
    for ax in range(d_use):
        i = int(np.argmax(np.abs(pts[:, ax])))
        if pts[i, ax] < 0:
            pts[:, ax] *= -1.0
    pts -= pts.mean(0, keepdims=True)
    dm = np.linalg.norm(pts[:, None] - pts[None], axis=2); np.fill_diagonal(dm, np.inf); nn1 = float(np.median(dm.min(1)))
    if nn1 < 1e-9:
        return _ring(k) * rad_min, rad_min
    pts *= target_nn / nn1; r90 = float(np.percentile(np.linalg.norm(pts, axis=1), 90))
    if r90 > rad_max:
        pts *= rad_max / r90; r90 = rad_max
    elif r90 < rad_min:
        pts *= rad_min / max(r90, 1e-6); r90 = rad_min
    return pts, r90


def _rot2d(src, tgt):
    if len(src) < 3:
        return np.eye(3)
    A = src[:, :2] - src[:, :2].mean(0); B = tgt[:, :2] - tgt[:, :2].mean(0)
    if np.linalg.norm(A) < 1e-9 or np.linalg.norm(B) < 1e-9:
        return np.eye(3)
    U, _, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = np.eye(3); R[:2, :2] = Vt.T @ np.diag([1.0, d]) @ U.T; return R


def place_coarse_outskirts_2d(C_nc, par_nc_c15, sim_nc_c15, W15_t0, obs_cen, obs_rad, rcen_t0, rrad_t0, rmass_t0,
                              prior_outskirt_islands, frozen, tag=''):
    """R6.place_coarse_outskirts with the sphere geometry replaced by the plane (see module doc). Same diagnostics."""
    far_ratio_thr = float(frozen['far_novel_ratio_thr']); pair_prev_thr = float(frozen['outskirt_pair_prev_ratio_thr'])
    shell_pct = float(frozen['outskirt_shell_pct']); shell_margin = float(frozen['outskirt_shell_margin'])
    t0_clearance = float(frozen['outskirt_t0_clearance']); target_nn = float(frozen['outskirt_target_nn'])
    rad_min, rad_max = map(float, frozen['outskirt_radius_clamp'])
    k_nc = len(C_nc)
    d1_t0 = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15[:, 0].astype(np.float64), 0.0))
    d15_t0 = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15.astype(np.float64), 0.0)).mean(axis=1)
    if k_nc > 1:
        S_int = np.asarray(C_nc, np.float32) @ np.asarray(C_nc, np.float32).T; np.fill_diagonal(S_int, -1.0)
        int_top1 = S_int.max(1).astype(np.float64); d_int = np.sqrt(np.maximum(2.0 - 2.0 * int_top1, 1e-6))
        far_ratio = float(np.median(d15_t0 / d_int)); d1_over_dint = float(np.median(d1_t0 / d_int))
    else:
        int_top1 = np.zeros(k_nc); far_ratio = 0.0; d1_over_dint = 0.0
    diag: dict[str, Any] = {'k_nc': int(k_nc), 'far_ratio_d15_over_d_int': round(far_ratio, 3), 'd1_t0_over_d_int': round(d1_over_dint, 3),
                            'prior_island_ratios': {}}
    W_1c = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
    if far_ratio < far_ratio_thr:
        W_nc, n_pushed = push_outside_spheres(W_1c, obs_cen, obs_rad, margin=1.2)
        diag.update(placement_mode='interior_1c', paired_with=None, pushed_count=int(n_pushed),
                    landing_center=[round(float(x), 3) for x in W_nc.mean(0)[:2]])
        return W_nc, diag
    com = np.average(rcen_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    r_shell = float(np.percentile(np.linalg.norm(rcen_t0 - com, axis=1), shell_pct)); R_out = r_shell + shell_margin
    best_isl = None; best_ratio = float('inf'); best_cos = -1.0
    for isl in prior_outskirt_islands:
        top1_p = (np.asarray(C_nc, np.float32) @ np.asarray(isl['C_nc'], np.float32).T).max(1).astype(np.float64)
        rat = float(np.median(np.sqrt(np.maximum(2.0 - 2.0 * top1_p, 0.0)) / np.maximum(d1_t0, 1e-6)))
        diag['prior_island_ratios'][isl['tag']] = {'cos_med': round(float(np.median(top1_p)), 4), 'd1_prev_over_d1_t0': round(rat, 3)}
        if rat < best_ratio:
            best_ratio, best_cos, best_isl = rat, float(np.median(top1_p)), isl
    local, isl_rad = _local_2d_pca_layout(C_nc, target_nn, rad_min, rad_max)
    if best_isl is not None and best_ratio < pair_prev_thr:
        S_p = np.asarray(C_nc, np.float32) @ np.asarray(best_isl['C_nc'], np.float32).T
        k_p = min(15, len(best_isl['C_nc'])); par_p = np.argpartition(-S_p, kth=k_p - 1, axis=1)[:, :k_p]
        W_proj = _start_1c(np.take_along_axis(S_p, par_p, axis=1), par_p, best_isl['W_nc'])
        local_rot = local @ _rot2d(local, W_proj).T
        base_c = best_isl['center']; u = base_c - com; u /= max(float(np.linalg.norm(u)), 1e-9)
        t = np.array([-u[1], u[0], 0.0])
        dock = float(best_isl['radius']) + isl_rad + 2.2; best_dock = None; best_clear = -1e9
        for a in np.linspace(0.0, np.pi, 36):          # outward half-plane around the matched island
            v = np.cos(a) * t + np.sin(a) * u
            cand = base_c + dock * v
            cl = float((np.linalg.norm(obs_cen - cand[None], axis=1) - obs_rad).min())
            if cl > best_clear:
                best_clear, best_dock = cl, cand
        W_nc, n_pushed = push_outside_spheres(best_dock[None] + local_rot, obs_cen, obs_rad, margin=1.5)
        prior_outskirt_islands.append(dict(tag=tag, C_nc=np.asarray(C_nc, np.float32).copy(), W_nc=W_nc.copy(), center=W_nc.mean(0).copy(),
                                           radius=float(isl_rad), paired_with=best_isl['tag']))
        diag.update(placement_mode='outskirt_paired', paired_with=best_isl['tag'], best_prev_cos=round(best_cos, 4),
                    best_prev_ratio=round(best_ratio, 3), island_radius=round(isl_rad, 3), dock_clearance=round(best_clear, 3),
                    pushed_count=int(n_pushed), landing_center=[round(float(x), 3) for x in W_nc.mean(0)[:2]],
                    dist_to_com=round(float(np.linalg.norm(W_nc.mean(0) - com)), 2))
        return W_nc, diag
    U = _ring(256); cands = com[None] + R_out * U
    t0_clear = np.array([float((np.linalg.norm(rcen_t0 - c, axis=1) - rrad_t0).min()) for c in cands])
    valid = t0_clear >= t0_clearance
    if not valid.any():
        valid = t0_clear >= float(np.percentile(t0_clear, 75))
    pv = W_1c.mean(0) - com; pn = float(np.linalg.norm(pv)); u_pref = pv / pn if pn > 1e-6 else np.array([-0.7071, -0.7071, 0.0])
    align = U @ u_pref
    if not prior_outskirt_islands:
        sc = np.where(valid, 0.70 * align + 0.30 * np.minimum(t0_clear, 10.0) / 10.0, -1e9)
    else:
        pc = np.array([i['center'] for i in prior_outskirt_islands])
        dp = np.linalg.norm(cands[:, None] - pc[None], axis=2).min(1)
        sc = np.where(valid, dp / R_out + 0.12 * align + 0.08 * np.minimum(t0_clear, 10.0) / 10.0, -1e9)
    b = int(np.argmax(sc))
    W_nc, n_pushed = push_outside_spheres(cands[b][None] + local, obs_cen, obs_rad, margin=1.5)
    prior_outskirt_islands.append(dict(tag=tag, C_nc=np.asarray(C_nc, np.float32).copy(), W_nc=W_nc.copy(), center=W_nc.mean(0).copy(),
                                       radius=float(isl_rad), paired_with=None))
    diag.update(placement_mode='outskirt_new_island', paired_with=None, best_prev_ratio=(round(best_ratio, 3) if best_isl else None),
                island_radius=round(isl_rad, 3), t0_surface_clearance=round(float(t0_clear[b]), 3), pushed_count=int(n_pushed),
                landing_center=[round(float(x), 3) for x in W_nc.mean(0)[:2]], dist_to_com=round(float(np.linalg.norm(W_nc.mean(0) - com)), 2),
                r_shell_p95=round(r_shell, 2), r_out_target=round(R_out, 2))
    return W_nc, diag


def main(cand):
    t_all = time.monotonic(); torch.set_num_threads(R6.CPU_THREADS)
    R6.place_coarse_outskirts = place_coarse_outskirts_2d        # in this process only; the campaign file is untouched
    out = OUTD / cand; out.mkdir(parents=True, exist_ok=True)
    frozen, frozen_sha = load_frozen_settings(R6_FROZEN)
    b = BASE / cand
    # vectors, centroids, radii and queries exactly as the 3D run; positions and rooms from the 2D base
    t0 = load_t0_19m_data(); seq = load_seq_cache(t0)
    pos_t0 = pad3(np.load(b / 'pos.f32.npy')); N0 = len(pos_t0)
    C18_t0, C15_t0, rad_t0 = t0['C18_t0'], t0['C15_t0'], t0['rad_t0']
    W18_t0 = pad3(np.load(b / 'w18.npy')); W15_t0 = pad3(np.load(b / 'w15.npy')); K0 = len(C18_t0)
    rz = np.load(b / 'rooms.npz'); node_room_t0 = rz['node_room'].astype(np.int32); c18_mass_t0 = rz['c18_mass'].astype(np.int64)
    rcen_t0 = pad3(rz['rcen']); rrad_t0 = rz['rrad']; rmass_t0 = rz['rmass']; n_r0 = len(rcen_t0)
    target_room_size = int(frozen['target_room_size']); chain_k = int(frozen['chain_k'])
    scan = {ds: (np.load(R6.R6_DIR / 't0_scan_cache' / f'{ds}_I15.i32.npy'), np.load(R6.R6_DIR / 't0_scan_cache' / f'{ds}_S15.f32.npy')) for ds in FORWARD_SEQ}
    C_cur, W_cur, rad_cur = C18_t0.copy(), W18_t0.copy(), rad_t0.copy()
    node_room_obs = node_room_t0.copy(); c_mass_cur = c18_mass_t0.copy(); rcen_obs, rrad_obs = rcen_t0.copy(), rrad_t0.copy()
    islands: list = []; pos_parts, c0_parts, steps = [], [], []; slices = {}; obs_rooms = {}; cur_g = N0; seed = 0
    for step_i, ds in enumerate(FORWARD_SEQ, start=1):
        ts = time.monotonic(); X_ds = seq['X_by_ds'][ds]; K_prev = len(C_cur); n_rooms_prev = len(rcen_obs)
        a = R6.apply_arrival_r6_cpu(X_arr=X_ds, C_cur=C_cur, W_cur=W_cur, rad_cur=rad_cur, C15_t0=C15_t0, W15_t0=W15_t0,
                                    obs_cen=rcen_obs, obs_rad=rrad_obs, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                                    prior_outskirt_islands=islands, frozen=frozen, seed=seed, tag=ds,
                                    I15_t0_pre=scan[ds][0], S15_t0_pre=scan[ds][1], K0=K0, emeans_epochs=5)
        C_cur, W_cur, rad_cur = a['C_next'], a['W_next'], a['rad_next']
        assert np.all(W_cur[:, 2] == 0) and np.all(a['pos_arr'][:, 2] == 0), 'left the plane'
        cm = np.zeros(len(C_cur), np.int64); cm[:K_prev] = c_mass_cur; np.add.at(cm, a['c0_placed'], 1); c_mass_cur = cm
        nr = np.full(len(C_cur), -1, np.int32); nr[:K_prev] = node_room_obs
        if len(C_cur) > K_prev:
            kn = max(4, int(round(int(c_mass_cur[K_prev:].sum()) / target_room_size)))
            nl, _ = cut_rooms_kmeans(W_cur[K_prev:], np.maximum(c_mass_cur[K_prev:], 1), kn, seed=seed * 100 + step_i)
            nr[K_prev:] = n_rooms_prev + nl; n_next = n_rooms_prev + int(nl.max()) + 1
        else:
            n_next = n_rooms_prev
        node_room_obs = nr; obs_rooms[ds] = (n_rooms_prev, n_next)
        _, rcen_obs, rrad_obs = room_stats(W_cur, c_mass_cur, node_room_obs, n_next)
        slices[ds] = [cur_g, cur_g + len(X_ds)]; cur_g += len(X_ds)
        pos_parts.append(a['pos_arr']); c0_parts.append(a['c0_placed'])
        od = a['outskirt_diag']
        log(f"2D step {step_i}/7 {ds:9s}: {od['placement_mode']:19s} far_ratio={od['far_ratio_d15_over_d_int']:5.2f} paired={od['paired_with']} "
            f"centre={od['landing_center']} k_nf={a['meta']['k_nf_final']} ({time.monotonic() - ts:.0f}s)")
        steps.append(dict(step=step_i, arrived=ds, arrival_meta=a['meta'], outskirt_diag=od, maj_side_stats=a['maj_side_stats'], timings=a['timings']))
    pos_arr = np.concatenate(pos_parts); c0_arr = np.concatenate(c0_parts); K_tot = len(C_cur)
    W_all = W_cur.copy(); W_all[:K0] = W18_t0
    nr_bal = np.full(K_tot, -1, np.int32); nr_bal[:K0] = node_room_t0; cur_room = n_r0; rooms_bal = {}; bal = {}
    for step_i, ds in enumerate(FORWARD_SEQ, start=1):
        ra, rb = obs_rooms[ds]; c_ds = np.flatnonzero((node_room_obs >= ra) & (node_room_obs < rb))
        nl, info = balance_new_rooms((node_room_obs[c_ds] - ra).astype(np.int32), W_all[c_ds], c_mass_cur[c_ds].astype(np.float64),
                                     dwarf_min=int(frozen['new_room_balance_dwarf_min_rows']), giant_max=int(frozen['new_room_balance_giant_max_rows']),
                                     giant_part=int(frozen['new_room_balance_giant_part_rows']), seed=seed * 1000 + step_i * 17)
        k = int(nl.max()) + 1; nr_bal[c_ds] = cur_room + nl; rooms_bal[ds] = [cur_room, cur_room + k]; bal[ds] = info; cur_room += k
    assert (nr_bal >= 0).all()
    row_room = nr_bal[c0_arr].astype(np.int32); n_rooms = cur_room
    rmass, rcen, rrad = room_stats(W_all, c_mass_cur, nr_bal, n_rooms)
    # truth and scores exactly as R6 main
    keys = ['monet'] + list(FORWARD_SEQ); qdi = seq['q_ds_idx']
    qp, qa, qd = [], [], []
    for i, dk in enumerate(keys):
        loc, sa, sb = qdi[dk]; off = 0 if dk == 'monet' else slices[dk][0]
        qp.append(off + loc); qa.append(np.arange(sa, sb, dtype=np.int32)); qd.append(np.full(len(loc), i, np.int32))
    q_pos = np.concatenate(qp).astype(np.int32); q_all = np.concatenate(qa); q_ds = np.concatenate(qd)
    tt_p = OUTD / 'truth_end.i32.npy'
    Xcat = np.concatenate([seq['X_by_ds'][dk] for dk in FORWARD_SEQ], axis=0)
    n_true = max(10000, int((N0 + len(Xcat)) * 0.001)); k_tt = n_true + 1
    if tt_p.exists():
        tt = np.load(tt_p)
    else:
        t = time.monotonic()
        Q = torch.nn.functional.normalize(torch.from_numpy(seq['q_all_vecs'][q_all].astype(np.float32)), dim=1)
        bs = torch.from_numpy(seq['t0_sims'][q_all, :k_tt].astype(np.float32)); bi = torch.from_numpy(seq['t0_ids'][q_all, :k_tt].astype(np.int32))
        for s0 in range(0, len(Xcat), 65536):
            s1 = min(len(Xcat), s0 + 65536)
            xb = torch.nn.functional.normalize(torch.from_numpy(np.asarray(Xcat[s0:s1], np.float32)), dim=1)
            cs, ci = torch.topk(Q @ xb.t(), k=min(k_tt, s1 - s0), dim=1); ci = ci.to(torch.int32) + (N0 + s0)
            bs, ix = torch.topk(torch.cat([bs, cs], 1), k=k_tt, dim=1); bi = torch.gather(torch.cat([bi, ci], 1), 1, ix)
        ids = bi.numpy(); tt = np.empty((len(q_pos), n_true), np.int32)
        for i in range(len(q_pos)):
            r = ids[i][ids[i] != q_pos[i]]; tt[i] = r[:n_true]
        np.save(tt_p, tt); log(f'truth {time.monotonic() - t:.0f}s')
    pos_pres = np.concatenate([pos_t0, pos_arr])[:, :2]
    sc = R6.score_map_cpu(pos_pres.astype(np.float32), q_pos, tt, workers=R6.CPU_THREADS)
    by_ds = {}
    for i, dk in enumerate(keys):
        m = q_ds == i
        by_ds[dk] = {**{f'wide{k}': round(100.0 * float(sc['wide'][m, j].mean()), 2) for j, k in enumerate(KS)},
                     'B15': round(100.0 * float(sc['b15'][m].mean()), 2), 'n_queries': int(m.sum())}
    # per collection: share of arrivals in new rooms, rooms joined
    per = {}
    for ds, c0 in zip(FORWARD_SEQ, c0_parts):
        rr = nr_bal[c0]
        per[ds] = dict(n=int(len(c0)), in_new_rooms_share=round(float((rr >= n_r0).mean()), 4), new_rooms=int(rooms_bal[ds][1] - rooms_bal[ds][0]),
                       base_rooms_joined=int(len(np.unique(rr[rr < n_r0]))), new_centroid_share=round(float((c0 >= K0).mean()), 4))
    np.save(out / 'pos_arrivals.f32.npy', pos_arr[:, :2].astype(np.float32)); np.save(out / 'c0_arrivals.i32.npy', c0_arr)
    np.save(out / 'row_room_arrivals.i32.npy', row_room); np.save(out / 'node_room.i32.npy', nr_bal)
    np.save(out / 'rcen.f64.npy', rcen[:, :2]); np.save(out / 'rmass.i64.npy', rmass.astype(np.int64)); np.save(out / 'w_all.f64.npy', W_all[:, :2])
    man = dict(base=str(b), order=list(FORWARD_SEQ), settings_file=str(R6_FROZEN), settings_sha256=frozen_sha, n_monet_rows=N0, n_monet_rooms=n_r0,
               n_total_rooms=n_rooms, arrived_slices=slices, arrived_rooms=rooms_bal, balance_by_dataset=bal,
               placement_modes={s['arrived']: s['outskirt_diag']['placement_mode'] for s in steps},
               islands=[dict(tag=i['tag'], center=[float(x) for x in i['center'][:2]], radius=i['radius'], paired_with=i['paired_with']) for i in islands])
    (out / 'arrival_manifest.json').write_text(json.dumps(man, indent=1))
    doc = dict(cand=cand, settings_sha256=frozen_sha, steps=steps, end_scores_by_dataset=by_ds, per_collection=per,
               base_rows_unmoved=True, wall_s=round(time.monotonic() - t_all, 1))
    (out / 'sequence_forward_2d.json').write_text(json.dumps(doc, indent=1, default=float))
    log('scores', json.dumps(by_ds)); log('per collection', json.dumps(per)); log(f'DONE {time.monotonic() - t_all:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1])
