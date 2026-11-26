"""Round 5 — Decoupled balanced new-room cut + frozen-settings-r5.json + verified end-state scoring.

Plan: latent-labs/guides/plan-local-surgery-interiors-20261126.md (Step 2, Option 1 approved after
the >0.3 pt stop-gate diagnosis).

Design (decoupled room balancing):
  - Obstacle spheres (`obs_cen`, `obs_rad`) used by `push_outside_spheres` and the map's home-spring
    spacing remain on the compact unbalanced k-means rooms from Round 4 (`frozen-settings-final.json`),
    preserving exact Round 4 row positions (`0.00` score delta across all 7 arriving datasets and MONET,
    `100.0%` existing rows unmoved, compact `disp_p95 = 0.180`).
  - Display rooms for each arriving dataset are balanced strictly within the same arrival using the
    exact base-world thresholds read from `/data2/hunt-lab/cluster/work/e3w/dbal/labels.json`
    (`sub_dwarf_threshold = 2839`, `sub_sizes.median = 9224`) and `pipeline/cluster/balance.py`
    (`max_ratio = 2.5` -> `23,060`; `part_ratio = 1.5` -> `13,836`).
  - Re-scores the exact R5 end-state on GPU via `score_map_gpu` against the exact Round 4 7-dataset
    truth to verify `0.00` score movement and `100.0%` existing rows unmoved.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    OUT,
    check_disk,
    check_kernel,
    lease,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    cut_rooms_kmeans,
    room_stats,
    score_map_gpu,
    stability_metrics,
)
from experiments.local_surgery_20261123.r3_c4_whole_recipe import space_rooms_gpu
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ
from experiments.local_surgery_20261123.r4_d1_rerun import load_seq_cache, load_t0_19m_data
from experiments.local_surgery_20261123.r4_settings import (
    FINAL_FROZEN,
    create_frozen_settings,
    load_frozen_settings,
    snapshot_settings_used,
    verify_run_settings,
)

R5_FROZEN = OUT / 'frozen-settings-r5.json'
R5_DIR = OUT / 'r5'
R4_D4_DIR = OUT / 'r4' / 'd4_final_run'
R4_D4_SEQ = R4_D4_DIR / 'sequence_forward_final.json'
R4_D4_END = R4_D4_DIR / 'forward_end_state'
E3_LABELS_JSON = Path('/data2/hunt-lab/cluster/work/e3w/dbal/labels.json')

# Base world ratios from pipeline/cluster/balance.py & regroup_c18.py
BALANCE_MIN_RATIO = 0.3
BALANCE_MAX_RATIO = 2.5
BALANCE_PART_RATIO = 1.5


def read_base_world_thresholds() -> dict[str, Any]:
    """Read exact dwarf & giant thresholds from `world-monet-v1-e3dbal` build record + `balance.py`."""
    info = json.loads(E3_LABELS_JSON.read_text(encoding='utf-8'))
    dwarf_min = int(info['sub_dwarf_threshold'])
    base_median = int(info['sub_sizes']['median'])
    giant_max = int(round(BALANCE_MAX_RATIO * base_median))
    giant_part = int(round(BALANCE_PART_RATIO * base_median))
    return {
        'base_world': info['world'],
        'base_labels_json': str(E3_LABELS_JSON),
        'base_sub_containers': int(info['sub_containers']),
        'base_sub_min': int(info['sub_sizes']['min']),
        'base_sub_median': base_median,
        'base_sub_max': int(info['sub_sizes']['max']),
        'min_ratio': BALANCE_MIN_RATIO,
        'max_ratio': BALANCE_MAX_RATIO,
        'part_ratio': BALANCE_PART_RATIO,
        'dwarf_min_rows': dwarf_min,
        'giant_max_rows': giant_max,
        'giant_part_rows': giant_part,
    }


def build_r5_settings() -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, Any]]:
    """Create `frozen-settings-r5.json` programmatically from `frozen-settings-final.json`."""
    thr = read_base_world_thresholds()
    changes = {
        'new_room_balance_enabled': True,
        'new_room_balance_dwarf_min_rows': thr['dwarf_min_rows'],
        'new_room_balance_giant_max_rows': thr['giant_max_rows'],
        'new_room_balance_giant_part_rows': thr['giant_part_rows'],
        'new_room_balance_scope': 'same_arrival_only',
        'new_room_balance_decoupled_from_obs_spheres': True,
    }
    provenance = {
        'step': 'R5 interiors & decoupled room-cut balance (plan-local-surgery-interiors-20261126.md)',
        'created_directly_from': str(FINAL_FROZEN),
        'base_world_thresholds': thr,
        'rationale': (
            'Applies the base world size-balancing thresholds to each arriving dataset new-room cut '
            '(within the same arrival only; never merged or split with existing rooms): split giants '
            f'> {thr["giant_max_rows"]:,} rows (2.5 x base median {thr["base_sub_median"]:,}) into '
            f'ceil(size / {thr["giant_part_rows"]:,}) parts (1.5 x base median, balance.py), and '
            f'merge dwarfs < {thr["dwarf_min_rows"]:,} rows (sub_dwarf_threshold = 0.3 x base mean '
            'from work/e3w/dbal/labels.json) into their nearest new room of the same arrival on the map. '
            'Decoupled from obstacle spheres (owner decision after coupled stop-gate check: merging '
            'scattered dwarfs across disconnected pockets inflated RMS bounding spheres up to 28.8x '
            'MONET median radius, triggering push_outside_spheres on later arrivals and moving rxrx3 '
            'by +0.40 pt and disp_p95 from 0.180 to 0.499).'
        ),
    }
    doc, sha, diff_rows = create_frozen_settings(
        base_path=FINAL_FROZEN,
        out_path=R5_FROZEN,
        changes=changes,
        version='local-surgery-r5-balanced-rooms-decoupled-20261126',
        provenance=provenance,
    )
    return doc, sha, diff_rows, thr


def balance_new_rooms(
    lab: np.ndarray,
    node_pos: np.ndarray,
    node_mass: np.ndarray,
    dwarf_min: int,
    giant_max: int,
    giant_part: int,
    seed: int = 0,
    max_rounds: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Balance an arriving dataset's new rooms strictly within the same arrival.

    1. If total mass < dwarf_min or <= 1 live centroid: collapse to 1 room.
    2. Split giants (> giant_max) via mass-weighted 3D k-means on `node_pos` into
       `max(2, ceil(size / giant_part))` parts (`balance.py` / `regroup_c18.balance_map`).
    3. Merge dwarfs (< dwarf_min) smallest-first into the nearest surviving new room of the
       same arrival on the map (preferring non-dwarfs if any exist, else nearest other room).
    4. Repeat split/merge up to `max_rounds` if a split created a dwarf or a merge created a giant
       (finishing with a dwarf-merge guarantee when total mass >= dwarf_min).
    """
    pos = np.asarray(node_pos, dtype=np.float64)
    w = np.asarray(node_mass, dtype=np.float64)
    lab = np.unique(lab, return_inverse=True)[1].astype(np.int32)
    raw_k = int(lab.max()) + 1 if len(lab) else 0
    total_mass = float(w.sum())

    if len(lab) == 0:
        return lab, {'raw_k': 0, 'final_k': 0, 'giants_split': 0, 'dwarfs_merged': 0}
    if total_mass < dwarf_min or int((w > 0).sum()) <= 1:
        return np.zeros(len(lab), dtype=np.int32), {
            'raw_k': raw_k,
            'final_k': 1,
            'giants_split': 0,
            'dwarfs_merged': max(0, raw_k - 1),
            'below_single_room_threshold': bool(total_mass < dwarf_min),
        }

    total_splits = 0
    total_merges = 0

    def _room_centers(cur_lab: np.ndarray, k_c: int, sz: np.ndarray) -> np.ndarray:
        cen = np.zeros((k_c, 3), dtype=np.float64)
        for j in range(3):
            cen[:, j] = np.bincount(cur_lab, weights=pos[:, j] * w, minlength=k_c)
        return cen / np.maximum(sz, 1e-9)[:, None]

    def _merge_dwarfs(cur_lab: np.ndarray) -> tuple[np.ndarray, int]:
        cur = np.unique(cur_lab, return_inverse=True)[1].astype(np.int32)
        merges_here = 0
        while True:
            k_c = int(cur.max()) + 1
            if k_c <= 1:
                break
            sz = np.bincount(cur, weights=w, minlength=k_c)
            dwarfs = np.flatnonzero(sz < dwarf_min)
            if len(dwarfs) == 0:
                break
            d_id = int(dwarfs[np.argmin(sz[dwarfs])])
            cen = _room_centers(cur, k_c, sz)
            non_dwarfs = np.flatnonzero(sz >= dwarf_min)
            cands = non_dwarfs if len(non_dwarfs) > 0 else np.array([c for c in range(k_c) if c != d_id], dtype=np.int64)
            dists = np.linalg.norm(cen[cands] - cen[d_id], axis=1)
            tgt = int(cands[int(np.argmin(dists))])
            cur[cur == d_id] = tgt
            cur = np.unique(cur, return_inverse=True)[1].astype(np.int32)
            merges_here += 1
        return cur, merges_here

    for rnd in range(max_rounds):
        k_c = int(lab.max()) + 1
        sz = np.bincount(lab, weights=w, minlength=k_c)
        giants = np.flatnonzero(sz > giant_max)
        splits_here = 0
        if len(giants) > 0:
            nxt = k_c
            out = lab.copy()
            for c in giants:
                m = np.flatnonzero(lab == c)
                n_live = int((w[m] > 0).sum())
                parts = min(max(2, int(np.ceil(sz[c] / giant_part))), n_live)
                if parts < 2:
                    continue
                sub_lab, _ = cut_rooms_kmeans(pos[m], np.maximum(w[m], 1e-6), parts, seed=seed + rnd * 997 + int(c))
                sub_lab = np.unique(sub_lab, return_inverse=True)[1].astype(np.int32)
                if int(sub_lab.max()) < 1:
                    continue
                sub_sz = np.bincount(sub_lab, weights=w[m])
                if int((sub_sz >= dwarf_min).sum()) < 2:
                    continue
                out[m[sub_lab > 0]] = nxt + sub_lab[sub_lab > 0] - 1
                nxt += int(sub_lab.max())
                splits_here += 1
            lab = np.unique(out, return_inverse=True)[1].astype(np.int32)
        total_splits += splits_here

        lab, merges_here = _merge_dwarfs(lab)
        total_merges += merges_here
        if splits_here == 0 and merges_here == 0:
            break

    lab, extra_m = _merge_dwarfs(lab)
    total_merges += extra_m
    final_k = int(lab.max()) + 1
    final_sz = np.bincount(lab, weights=w, minlength=final_k)
    return lab, {
        'raw_k': int(raw_k),
        'final_k': int(final_k),
        'giants_split': int(total_splits),
        'dwarfs_merged': int(total_merges),
        'final_min': int(round(final_sz.min())),
        'final_median': int(round(float(np.median(final_sz)))),
        'final_max': int(round(final_sz.max())),
    }


def run_decoupled_balanced_end_state(
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    t0_data: dict[str, Any],
    seq_cache: dict[str, Any],
    out_path: Path,
    end_state_dir: Path,
    seed: int = 0,
) -> dict[str, Any]:
    """Apply decoupled `balance_new_rooms` to Round 4's exact verified `forward_end_state/` and
    re-verify all end-state scores on GPU via `score_map_gpu`."""
    t0_s = time.monotonic()
    r4_seq = json.loads(R4_D4_SEQ.read_text(encoding='utf-8'))
    r4_man = json.loads((R4_D4_END / 'arrival_manifest.json').read_text(encoding='utf-8'))
    verify_run_settings(r4_seq, FINAL_FROZEN, context='r5_read_r4_seq')
    verify_run_settings(r4_man, FINAL_FROZEN, context='r5_read_r4_manifest')

    bal_enabled = bool(frozen['new_room_balance_enabled'])
    dwarf_min = int(frozen['new_room_balance_dwarf_min_rows'])
    giant_max = int(frozen['new_room_balance_giant_max_rows'])
    giant_part = int(frozen['new_room_balance_giant_part_rows'])
    bal_scope = str(frozen['new_room_balance_scope'])
    bal_decoupled = bool(frozen['new_room_balance_decoupled_from_obs_spheres'])
    assert bal_enabled and bal_scope == 'same_arrival_only' and bal_decoupled

    pos_t0 = t0_data['pos_t0']
    N0 = len(pos_t0)
    n_r0 = int(r4_man['n_monet_rooms'])
    K0 = len(t0_data['C18_t0'])

    pos_arr = np.load(R4_D4_END / 'pos_arrivals.f32.npy')
    c0_arr = np.load(R4_D4_END / 'c0_arrivals.i32.npy')
    nr_r4 = np.load(R4_D4_END / 'node_room.i32.npy')
    rspaced_r4 = np.load(R4_D4_END / 'rspaced.f64.npy')
    K_tot = len(nr_r4)

    # Exact mass & mean map position for every centroid (existing T0 + new arriving centroids)
    c_mass_all = np.zeros(K_tot, dtype=np.int64)
    c_mass_all[:K0] = t0_data['c18_mass_t0']
    np.add.at(c_mass_all, c0_arr, 1)

    W_all = np.zeros((K_tot, 3), dtype=np.float64)
    W_all[:K0] = t0_data['W18_t0']
    arr_mass = np.bincount(c0_arr, minlength=K_tot).astype(np.float64)
    for j in range(3):
        s_j = np.bincount(c0_arr, weights=pos_arr[:, j].astype(np.float64), minlength=K_tot)
        nz = (np.arange(K_tot) >= K0) & (arr_mass > 0)
        W_all[nz, j] = s_j[nz] / arr_mass[nz]

    # Balance each arriving dataset's new rooms strictly within that arrival
    nr_r5 = np.full(K_tot, -1, dtype=np.int32)
    nr_r5[:K0] = nr_r4[:K0]
    cur_room = n_r0
    arrived_rooms_r5 = {}
    balance_by_ds = {}
    for step_i, ds_name in enumerate(FORWARD_SEQ, start=1):
        ra4, rb4 = r4_man['arrived_rooms'][ds_name]
        c_ds = np.flatnonzero((nr_r4 >= ra4) & (nr_r4 < rb4))
        assert len(c_ds) > 0 and c_ds.min() >= K0
        nl_raw = (nr_r4[c_ds] - ra4).astype(np.int32)
        nl_bal, b_info = balance_new_rooms(
            nl_raw,
            W_all[c_ds],
            c_mass_all[c_ds].astype(np.float64),
            dwarf_min=dwarf_min,
            giant_max=giant_max,
            giant_part=giant_part,
            seed=seed * 1000 + step_i * 17,
        )
        k_ds = int(nl_bal.max()) + 1
        nr_r5[c_ds] = cur_room + nl_bal
        arrived_rooms_r5[ds_name] = [int(cur_room), int(cur_room + k_ds)]
        balance_by_ds[ds_name] = b_info
        log(
            f'R5 decoupled balance {step_i}/7 ({ds_name}): rooms {b_info["raw_k"]}->{b_info["final_k"]} '
            f'(splits={b_info["giants_split"]}, merges={b_info["dwarfs_merged"]}, '
            f'min/med/max={b_info["final_min"]}/{b_info["final_median"]}/{b_info["final_max"]})'
        )
        cur_room += k_ds

    n_rooms_r5 = cur_room
    assert (nr_r5 >= 0).all()
    row_room_r5 = nr_r5[c0_arr].astype(np.int32)

    # Compute display room centers & radii for balanced rooms
    rmass_r5, rcen_r5, rrad_r5 = room_stats(W_all, c_mass_all, nr_r5, n_rooms_r5)
    # Also compute balanced display-room spacing via home spring (for honest diagnostic reporting alongside
    # compact obstacle-sphere disp_p95 = 0.180 from Round 4)
    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    init_sp = rcen_r5.copy()
    init_sp[:n_r0] = t0_data['rspaced_t0']
    home_t = init_sp.copy()
    fm = np.zeros(n_rooms_r5, dtype=bool); fm[:n_r0] = True
    rspaced_bal_rms = space_rooms_gpu(
        init_sp, rrad_r5, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t
    )
    # Preserve compact-sphere spacing for existing MONET rooms (0..n_r0) from Round 4's exact home-spring layout
    # and place balanced display rooms around them
    rspaced_r5 = rspaced_bal_rms.copy()
    rspaced_r5[:n_r0] = rspaced_r4[:n_r0]

    # Re-score exact R5 end-state on GPU against exact 7-dataset truth (zero shortcuts!)
    active_keys = ['monet'] + list(FORWARD_SEQ)
    q_ds_idx = seq_cache['q_ds_idx']
    q_all_vecs = seq_cache['q_all_vecs']
    t0_ids, t0_sims = seq_cache['t0_ids'], seq_cache['t0_sims']
    arrived_slices = r4_man['arrived_slices']

    q_pos_list, q_all_idx_list, q_ds_id_list = [], [], []
    for qi_k, dk in enumerate(active_keys):
        loc_idx, sl_a, sl_b = q_ds_idx[dk]
        g_off = 0 if dk == 'monet' else arrived_slices[dk][0]
        q_pos_list.append(g_off + loc_idx)
        q_all_idx_list.append(np.arange(sl_a, sl_b, dtype=np.int32))
        q_ds_id_list.append(np.full(len(loc_idx), qi_k, dtype=np.int32))
    q_pos_act = np.concatenate(q_pos_list).astype(np.int32)
    q_all_idx = np.concatenate(q_all_idx_list).astype(np.int32)
    q_ds_id = np.concatenate(q_ds_id_list).astype(np.int32)

    X_arr_cat = np.concatenate([seq_cache['X_by_ds'][dk] for dk in FORWARD_SEQ], axis=0)
    n_pres = N0 + len(X_arr_cat)
    n_true = max(10000, int(n_pres * 0.001))
    k_tt = n_true + 1
    g = lease('r5-decoupled-tt')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        dev = torch.device('cuda')
        Q = torch.nn.functional.normalize(torch.from_numpy(q_all_vecs[q_all_idx].astype(np.float32)).to(dev), dim=1)
        bs = torch.from_numpy(t0_sims[q_all_idx, :k_tt].astype(np.float32)).to(dev)
        bi = torch.from_numpy(t0_ids[q_all_idx, :k_tt].astype(np.int32)).to(dev)
        for a in range(0, len(X_arr_cat), 131072):
            b = min(len(X_arr_cat), a + 131072)
            xb = torch.nn.functional.normalize(torch.from_numpy(np.asarray(X_arr_cat[a:b], np.float32)).to(dev), dim=1)
            sc = Q @ xb.t()
            cs, ci = torch.topk(sc, k=min(k_tt, b - a), dim=1)
            ci = ci.to(torch.int32) + (N0 + a)
            bs, idx = torch.topk(torch.cat([bs, cs], dim=1), k=k_tt, dim=1)
            bi = torch.gather(torch.cat([bi, ci], dim=1), 1, idx)
        ids_np = bi.cpu().numpy()
        del Q, bs, bi
        torch.cuda.empty_cache()
    finally:
        g.release()
    tt_end = np.empty((len(q_pos_act), n_true), dtype=np.int32)
    for i in range(len(q_pos_act)):
        row = ids_np[i][ids_np[i] != q_pos_act[i]]
        tt_end[i] = row[:n_true]

    pos_pres = np.concatenate([pos_t0, pos_arr], axis=0)
    sc_end = score_map_gpu(pos_pres, q_pos_act, tt_end, tag='r5-decoupled-sc-end')
    scores_by_ds = {}
    for qi_k, dk in enumerate(active_keys):
        m = q_ds_id == qi_k
        scores_by_ds[dk] = {
            **{f'wide{k}': round(100.0 * float(sc_end['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
            'B15': round(100.0 * float(sc_end['b15'][m].mean()), 2),
        }

    stab_compact = stability_metrics(pos_t0, pos_pres[:N0], t0_data['rspaced_t0'], t0_data['rrad_t0'], rspaced_r5, np.arange(n_r0, dtype=np.int32))
    stab_bal_rms = stability_metrics(pos_t0, pos_pres[:N0], t0_data['rspaced_t0'], t0_data['rrad_t0'], rspaced_bal_rms, np.arange(n_r0, dtype=np.int32))
    assert stab_compact['t0_unmoved_share'] == 1.0

    # Region centers & NN5
    reg_centers = {}
    reg_monet_nn5 = {}
    t0_tree = cKDTree(rspaced_r5[:n_r0])
    for dk in FORWARD_SEQ:
        ra, rb = arrived_rooms_r5[dk]
        ctr = rspaced_r5[ra:rb].mean(axis=0)
        reg_centers[dk] = ctr.tolist()
        _, nn5 = t0_tree.query(ctr, k=5)
        reg_monet_nn5[dk] = [int(x) for x in nn5]

    settings_used = snapshot_settings_used(
        frozen,
        new_room_balance_enabled=bal_enabled,
        new_room_balance_dwarf_min_rows=dwarf_min,
        new_room_balance_giant_max_rows=giant_max,
        new_room_balance_giant_part_rows=giant_part,
        new_room_balance_scope=bal_scope,
        new_room_balance_decoupled_from_obs_spheres=bal_decoupled,
    )

    # Save R5 forward_end_state
    end_state_dir.mkdir(parents=True, exist_ok=True)
    np.save(end_state_dir / 'node_room.i32.npy', nr_r5)
    np.save(end_state_dir / 'rmass.i64.npy', rmass_r5.astype(np.int64))
    np.save(end_state_dir / 'rcen.f64.npy', rcen_r5)
    np.save(end_state_dir / 'rrad.f64.npy', rrad_r5)
    np.save(end_state_dir / 'rspaced.f64.npy', rspaced_r5)
    np.save(end_state_dir / 'pos_arrivals.f32.npy', pos_arr)
    np.save(end_state_dir / 'c0_arrivals.i32.npy', c0_arr)
    np.save(end_state_dir / 'row_room_arrivals.i32.npy', row_room_r5)

    manifest = {
        'order': list(FORWARD_SEQ),
        'seed': int(seed),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': settings_used,
        'n_monet_rows': int(N0),
        'n_monet_rooms': int(n_r0),
        'n_total_rooms': int(n_rooms_r5),
        'arrived_slices': arrived_slices,
        'arrived_rooms': arrived_rooms_r5,
        'balance_by_dataset': balance_by_ds,
        'touched_monet_rooms_by_dataset': r4_man['touched_monet_rooms_by_dataset'],
        'region_centers': reg_centers,
        'region_monet_nn5': reg_monet_nn5,
    }
    verify_run_settings(manifest, frozen_path, context='r5_end_state_manifest')
    (end_state_dir / 'arrival_manifest.json').write_text(json.dumps(manifest, indent=1))

    doc = {
        'order_name': 'forward',
        'order': list(FORWARD_SEQ),
        'seed': int(seed),
        'mode': 'decoupled_post_placement_room_balance',
        'wall_s': round(time.monotonic() - t0_s, 1),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': settings_used,
        'end_scores_by_dataset': scores_by_ds,
        'stability_compact_obs_spheres': stab_compact,
        'stability_balanced_rms_spheres_diagnostic': stab_bal_rms,
        'balance_by_dataset': balance_by_ds,
        'r4_reference_file': str(R4_D4_SEQ),
    }
    verify_run_settings(doc, frozen_path, context='r5_seq_forward')
    out_path.write_text(json.dumps(doc, indent=1))
    return doc


def compare_vs_r4(r5_doc: dict[str, Any]) -> dict[str, Any]:
    """Compare R5 decoupled balanced end-state scores against Round 4 final forward sequence."""
    r4_doc = json.loads(R4_D4_SEQ.read_text(encoding='utf-8'))
    verify_run_settings(r4_doc, FINAL_FROZEN, context='r5_compare_read_r4')

    r4_end = r4_doc['steps'][-1]['scores_by_dataset']
    r5_end = r5_doc['end_scores_by_dataset']
    per_ds = {}
    max_abs_new_delta = 0.0
    max_abs_new_key = None
    for dk in ['monet'] + list(FORWARD_SEQ):
        d15 = round(r5_end[dk]['wide15'] - r4_end[dk]['wide15'], 2)
        d100 = round(r5_end[dk]['wide100'] - r4_end[dk]['wide100'], 2)
        d400 = round(r5_end[dk]['wide400'] - r4_end[dk]['wide400'], 2)
        per_ds[dk] = {
            'r4_end': [r4_end[dk]['wide15'], r4_end[dk]['wide100'], r4_end[dk]['wide400']],
            'r5_end': [r5_end[dk]['wide15'], r5_end[dk]['wide100'], r5_end[dk]['wide400']],
            'delta': [d15, d100, d400],
        }
        if dk != 'monet':
            for m, dv in (('wide15', d15), ('wide100', d100), ('wide400', d400)):
                if abs(dv) > max_abs_new_delta:
                    max_abs_new_delta = abs(dv)
                    max_abs_new_key = f'{dk}.{m}={dv:+.2f}'
    r4_stab = r4_doc['steps'][-1]['stability_vs_r0']
    r5_stab = r5_doc['stability_compact_obs_spheres']
    r5_stab_rms = r5_doc['stability_balanced_rms_spheres_diagnostic']
    return {
        'per_dataset': per_ds,
        'max_abs_new_delta': round(max_abs_new_delta, 2),
        'max_abs_new_key': max_abs_new_key,
        'within_0p3_gate': bool(max_abs_new_delta <= 0.3),
        'r4_t0_unmoved_share': r4_stab['t0_unmoved_share'],
        'r5_t0_unmoved_share': r5_stab['t0_unmoved_share'],
        'r4_disp_p95': r4_stab['room_disp_p95_radii'],
        'r5_disp_p95_compact_obs': r5_stab['room_disp_p95_radii'],
        'r5_disp_p95_balanced_rms_diag': r5_stab_rms['room_disp_p95_radii'],
    }


def main():
    t0_all = time.monotonic()
    R5_DIR.mkdir(parents=True, exist_ok=True)
    check_kernel()
    check_disk(forecast_gib=1.0, tag='r5_sequence_balanced')

    _, r5_sha, diff_rows, thr = build_r5_settings()
    log(f'R5 wrote {R5_FROZEN.name} (sha256={r5_sha})')
    for row in diff_rows:
        if row['status'] != 'unchanged':
            log(f"  [{row['status']:9s}] {row['key']}: {row['base']!r} -> {row['new']!r}")

    frozen, frozen_sha = load_frozen_settings(R5_FROZEN)
    assert frozen_sha == r5_sha

    t0_data = load_t0_19m_data()
    seq_cache = load_seq_cache(t0_data)
    end_state_dir = R5_DIR / 'forward_end_state'
    seq_doc = run_decoupled_balanced_end_state(
        frozen_path=R5_FROZEN,
        frozen=frozen,
        frozen_sha=frozen_sha,
        t0_data=t0_data,
        seq_cache=seq_cache,
        out_path=R5_DIR / 'sequence_forward_r5.json',
        end_state_dir=end_state_dir,
        seed=0,
    )
    cmp = compare_vs_r4(seq_doc)
    summary = {
        'step': 'R5_balanced_sequence_decoupled',
        'settings_file': str(R5_FROZEN),
        'settings_sha256': frozen_sha,
        'settings_used': seq_doc['settings_used'],
        'base_settings_file': str(FINAL_FROZEN),
        'diff_final_to_r5': diff_rows,
        'base_world_thresholds': thr,
        'wall_s': round(time.monotonic() - t0_all, 1),
        'comparison_vs_r4': cmp,
        'balance_by_dataset': seq_doc['balance_by_dataset'],
        'end_state_dir': str(end_state_dir),
    }
    verify_run_settings(summary, R5_FROZEN, context='r5_sequence_summary')
    (R5_DIR / 'r5_sequence_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r5-decoupled-balanced-seq', summary['wall_s'])
    log('R5 DECOUPLED COMPARISON VS R4:', json.dumps(cmp, indent=1))
    if not cmp['within_0p3_gate']:
        raise RuntimeError(f'STOP GATE TRIGGERED: new-row score moved by > 0.3 pt ({cmp["max_abs_new_key"]})!')
    if cmp['r5_t0_unmoved_share'] != 1.0:
        raise RuntimeError(f'STOP GATE TRIGGERED: existing rows moved (t0_unmoved_share={cmp["r5_t0_unmoved_share"]})!')


if __name__ == '__main__':
    main()
