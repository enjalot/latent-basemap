"""Round 2 — B4 steps 2 & 3:
- Step 2 (fairer rebuild): Arm 2 with the top network briefly fine-tuned on the refitted coarse
  centroids (C15_a2) while its outputs for round-0 centroids (C15_t0) are held fixed via a strong
  anchor MSE loss. Run on both Tier 1 (net-t0 -> net-t0-ft) and Tier 2B British Library (H2 N6 -> H2-ft).
- Step 3 (where is the remaining BL gap?): Split British Library's 1,536 queries by whether their
  true 100 nearest neighbors over 19.58M rows are ALL British Library vs MIXED with MONET, and
  score Arm 0, 1b, 1c, 1d, 1e, Arm 2 (frozen H2 N6), and Arm 2 (fine-tuned top net) on each split!

Outputs under /data2/latent-basemap-research/local-surgery-20261123/r2/b4_midrange/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    H2_MODEL,
    M1,
    OUT,
    S0,
    T1,
    T2B,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
    project_net,
    space_rooms,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
)
from experiments.local_surgery_20261123.s1_tier1 import (
    COARSE_GROUPS,
    GROUP_NAMES,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _concat_reader, _concat_slice_reader, _m1_slice_reader
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c, place_1d_by_distance, place_1e_local_layout

R2_B4 = OUT / 'r2' / 'b4_midrange'
R2_B3 = OUT / 'r2' / 'b3_placement'


def finetune_top_network_anchored(
    base_model_path: Path,
    C15_t0: np.ndarray,
    C15_new: np.ndarray,
    out_dir: Path,
    tag: str,
    steps: int = 4000,
    anchor_weight: float = 25.0,
    lr: float = 1e-4,
    batch_edges: int = 8192,
    anchor_batch: int = 2048,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Briefly fine-tune a trained ParametricUMAP top network on C15_new's 15-NN UMAP objective
    while anchoring its outputs on C15_t0 to their original pre-update 3D coordinates!
    Returns (W15_new_ft, diagnostics_dict).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    w_path = out_dir / 'w15_ft.npy'
    diag_path = out_dir / 'ft_diag.json'
    if w_path.exists() and diag_path.exists():
        return np.load(w_path), json.loads(diag_path.read_text())

    import torch
    import torch.nn.functional as F
    from basemap.coarse.models import global_checkpoint

    C15_t0 = np.ascontiguousarray(C15_t0, np.float32)
    C15_new = np.ascontiguousarray(C15_new, np.float32)
    C15_t0 = C15_t0 / np.maximum(np.linalg.norm(C15_t0, axis=1, keepdims=True), 1e-12)
    C15_new = C15_new / np.maximum(np.linalg.norm(C15_new, axis=1, keepdims=True), 1e-12)

    # 1. Exact 15-NN edges of C15_new on GPU
    g = lease(f'ft-{tag}')
    t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        ids, sims = exact_topk_gpu(C15_new, len(C15_new), C15_new, k=16, tag=f'ft-knn-{tag}')
        n = len(C15_new)
        sm = ids[:, 0] == np.arange(n, dtype=np.int32)
        nb = np.where(sm[:, None], ids[:, 1:16], ids[:, :15])
        src_np = np.repeat(np.arange(n, dtype=np.int32), 15)
        dst_np = nb.reshape(-1).astype(np.int32)

        # Load model directly onto GPU
        net, _ = global_checkpoint(str(base_model_path), 'cuda')
        net.train()

        # Precompute frozen anchor targets Y_t0_fixed = net(C15_t0) BEFORE any gradient step!
        X0_t = torch.from_numpy(C15_t0).cuda()
        Xnew_t = torch.from_numpy(C15_new).cuda()
        with torch.no_grad():
            Y0_parts = [net(X0_t[a:a + 8192]) for a in range(0, len(X0_t), 8192)]
            Y0_fixed = torch.cat(Y0_parts, dim=0).detach()

        src_t = torch.from_numpy(src_np).long().cuda()
        dst_t = torch.from_numpy(dst_np).long().cuda()
        n_edges = len(src_t)

        # Standard UMAP (a, b) for min_dist=0.1, spread=1.0
        a_u, b_u = 1.57694, 0.89506
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
        gen = torch.Generator(device='cuda').manual_seed(seed)

        loss_umap_hist, loss_anc_hist = [], []
        for st in range(1, steps + 1):
            # Positive edges
            e_idx = torch.randint(0, n_edges, (batch_edges,), generator=gen, device='cuda')
            u_idx = src_t[e_idx]
            v_idx = dst_t[e_idx]
            # 5 negative samples per positive edge (subsampled for speed: 1:1 balanced negs = 2*batch_edges)
            neg_idx = torch.randint(0, n, (batch_edges,), generator=gen, device='cuda')

            zu = net(Xnew_t[u_idx])
            zv = net(Xnew_t[v_idx])
            zn = net(Xnew_t[neg_idx])

            d2_pos = ((zu - zv) ** 2).sum(dim=1).clamp(min=1e-6)
            d2_neg = ((zu - zn) ** 2).sum(dim=1).clamp(min=1e-6)
            q_pos = 1.0 / (1.0 + a_u * (d2_pos ** b_u))
            q_neg = 1.0 / (1.0 + a_u * (d2_neg ** b_u))
            loss_umap = (-torch.log(q_pos.clamp(min=1e-6)) - torch.log((1.0 - q_neg).clamp(min=1e-6))).mean()

            # Anchor MSE on Round-0 centroids!
            a_idx = torch.randint(0, len(X0_t), (anchor_batch,), generator=gen, device='cuda')
            z0 = net(X0_t[a_idx])
            loss_anc = F.mse_loss(z0, Y0_fixed[a_idx])

            loss = loss_umap + anchor_weight * loss_anc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            if st % 1000 == 0 or st == 1:
                loss_umap_hist.append(round(float(loss_umap.item()), 4))
                loss_anc_hist.append(round(float(loss_anc.item()), 6))
                log(f'ft-{tag} step {st}/{steps}: umap={loss_umap.item():.4f} anc_mse={loss_anc.item():.6f}')

        net.eval()
        with torch.no_grad():
            Y0_after = torch.cat([net(X0_t[a:a + 8192]) for a in range(0, len(X0_t), 8192)], dim=0)
            t0_shift = torch.norm(Y0_after - Y0_fixed, dim=1).cpu().numpy()
            W15_ft = torch.cat([net(Xnew_t[a:a + 8192]) for a in range(0, len(Xnew_t), 8192)], dim=0).cpu().numpy().astype(np.float64)

        wall = time.monotonic() - t0
        del net, X0_t, Xnew_t, Y0_fixed, Y0_after, src_t, dst_t
        torch.cuda.empty_cache()
    finally:
        g.release()

    np.save(w_path, W15_ft)
    diag = {
        'tag': tag, 'steps': steps, 'anchor_weight': anchor_weight, 'lr': lr, 'wall_s': round(wall, 1),
        't0_c15_shift_med': round(float(np.median(t0_shift)), 4),
        't0_c15_shift_p95': round(float(np.percentile(t0_shift, 95)), 4),
        'loss_umap_hist': loss_umap_hist, 'loss_anc_hist': loss_anc_hist,
    }
    diag_path.write_text(json.dumps(diag, indent=1))
    log_ledger('gpu', f'r2-b4-ft-{tag}', wall, steps=steps, t0_shift_p95=diag['t0_c15_shift_p95'])
    return W15_ft, diag


def run_step2_fair_rebuild_t1():
    """Fairer Arm 2 on Tier 1: fine-tune net-t0 on 19.3M M1 C15 while anchoring T0's C15 outputs."""
    out_p = R2_B4 / 't1_arm2_ft.json'
    if out_p.exists():
        return json.loads(out_p.read_text())

    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    n0 = len(t0_pos)
    X_mm, _ = _load_m1_vecs_reader()
    L1 = np.load(M1 / 'labels-l1.i32.npy')
    dom_all = np.concatenate([L1[t0_pos], L1[t1_pos]]).astype(np.int32)

    # Full 19.3M M1 centroids (exact same C15/C18 used by Round 1's arm2_net0!)
    C15_t0 = np.load(t0_dir / 'c15.npy')
    C15_19 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18_19 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    par18_15 = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    I15_19 = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'

    W15_ft, diag = finetune_top_network_anchored(net_p, C15_t0, C15_19, R2_B4 / 'ft_t1', 't1', steps=4000, anchor_weight=25.0)
    W18_ft = chain_step(C18_19, C15_19, W15_ft, par18_15, rfrac=0.45, K=15)
    # Place in [t0_pos, t1_pos] concat order
    all_idx = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    I15_concat = np.asarray(I15_19[all_idx])
    pos_ft = place_rows_ms10(I15_concat, _indexed_slice_reader(X_mm, all_idx), W18_ft, C18_19, threads=12)

    # Rooms & stability
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    c18_m = np.bincount(I15_concat[:, 0], minlength=len(C18_19)).astype(np.int64)
    rng = np.random.default_rng(0)
    k_extra = int(round(len(t1_pos) / TARGET_ROOM_SIZE))
    d_old, _ = cKDTree(rz0['rcen']).query(W18_ft, k=1)
    pr = (d_old ** 2) * np.maximum(c18_m, 1); pr /= pr.sum()
    ic = np.vstack([rz0['rcen'], W18_ft[rng.choice(len(W18_ft), k_extra, replace=False, p=pr)]])
    nr, _ = cut_rooms_kmeans(W18_ft, c18_m, len(ic), seed=0, init_centers=ic)
    _, rcen, rrad = room_stats(W18_ft, c18_m, nr, len(ic))
    rsp = space_rooms(rcen, rrad, scale=1.5, gap=1.3)
    stab = stability_metrics(pos_t0, pos_ft[:n0], rz0['rspaced'], rz0['rrad'], rsp, np.arange(len(rz0['rcen']), dtype=np.int32))

    qz = np.load(T1 / 'queries.npz')
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    sc = score_map_gpu(pos_ft, q_concat_pos, tt_full, tag='r2-b4-t1-a2ft')
    by_c = summarize_scores_by_group(sc, _group_coarse(qz['q_group']), COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
    by_f = summarize_scores_by_group(sc, qz['q_group'], GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)

    res = {'diag': diag, 'scores': by_c, 'scores_fine': by_f, 'stability': stab}
    out_p.write_text(json.dumps(res, indent=1))
    log('B4 Step 2 T1 Arm2-FT:', json.dumps({'nov': by_c['new_novel'], 'old': by_c['old'], 'd95': stab['room_disp_p95_radii'], 'rho': stab['room_dist_spearman']}))
    return res


def run_step2_fair_rebuild_bl():
    """Fairer Arm 2 on Tier 2B (British Library): fine-tune H2 N6 on BL Arm 2's C15_a2 while anchoring MONET 19.3M C15_t0!"""
    out_p = R2_B4 / 'bl_arm2_ft.json'
    sc_p = R2_B4 / 'bl_arm2_ft_scores.npz'
    if out_p.exists() and sc_p.exists():
        return json.loads(out_p.read_text())

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(S0 / 'bl250k' / 'pca768.f16.npy', mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta_bl = pd.read_parquet(S0 / 'bl250k' / 'meta.parquet')

    C15_t0 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C15_a2 = np.load(T2B / 'arms' / 'arm2' / 'c15.npy')
    C18_a2 = np.load(T2B / 'arms' / 'arm2' / 'c18.npy')

    W15_ft, diag = finetune_top_network_anchored(H2_MODEL, C15_t0, C15_a2, R2_B4 / 'ft_bl', 'bl', steps=4000, anchor_weight=25.0)
    g = lease('r2-b4-bl-a2ft-search')
    try:
        I15_a2, _ = exact_topk_gpu(_concat_reader(X0_mm, X1_mm), N_all, C18_a2, k=15, tag='r2-b4-bl-top15', chunk=262144)
        par_a2, _ = exact_topk_gpu(C18_a2, len(C18_a2), C15_a2, k=15, tag='r2-b4-bl-par')
    finally:
        g.release()

    W18_ft = chain_step(C18_a2, C15_a2, W15_ft, par_a2, rfrac=0.45, K=15)
    pos_ft = place_rows_ms10(I15_a2, _concat_slice_reader(X0_mm, X1_mm), W18_ft, C18_a2, threads=12)

    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    c18_m = np.bincount(I15_a2[:, 0], minlength=len(C18_a2)).astype(np.int64)
    rng = np.random.default_rng(0)
    k_extra = max(8, int(round(N1 / TARGET_ROOM_SIZE)))
    d_old, _ = cKDTree(rz0['rcen']).query(W18_ft, k=1)
    pr = (d_old ** 2) * np.maximum(c18_m, 1); pr /= pr.sum()
    ic = np.vstack([rz0['rcen'], W18_ft[rng.choice(len(W18_ft), k_extra, replace=False, p=pr)]])
    nr, _ = cut_rooms_kmeans(W18_ft, c18_m, len(ic), seed=0, init_centers=ic)
    _, rcen, rrad = room_stats(W18_ft, c18_m, nr, len(ic))
    rsp = space_rooms(rcen, rrad, scale=1.5, gap=1.3)
    stab = stability_metrics(pos_t0, pos_ft[:N0], rz0['rspaced'], rz0['rrad'], rsp, np.arange(len(rz0['rcen']), dtype=np.int32))

    qz = np.load(T2B / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(T2B / 'truth_full.i32.npy')
    sc = score_map_gpu(pos_ft, q_pos, tt_full, tag='r2-b4-bl-a2ft')
    np.savez(sc_p, **sc)

    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
    _, sub_codes = np.unique(meta_bl['subset'].astype(str).to_numpy(), return_inverse=True)
    sub_l = np.full(N_all, -1, np.int32); sub_l[N0:] = sub_codes
    nm = q_group == 1
    by_g['new_novel']['purity15_subset'] = round(100.0 * float((sub_l[sc['top15'][nm]] == sub_l[q_pos[nm], None]).mean()), 2)

    res = {'diag': diag, 'scores': by_g, 'stability': stab}
    out_p.write_text(json.dumps(res, indent=1))
    log('B4 Step 2 BL Arm2-FT:', json.dumps({'nov': by_g['new_novel'], 'old': by_g['old'], 'd95': stab['room_disp_p95_radii'], 'rho': stab['room_dist_spearman']}))
    return res


def run_step3_bl_query_split():
    """Step 3: Split British Library's 1,536 queries by whether their true 100 nearest neighbors
    are ALL British Library vs MIXED with MONET (and finer buckets: 0, 1..20, >20 MONET neighbors in top-100).
    Score Arm 0, Arm 1 (1b, 1c, 1d, 1e), Arm 2 (frozen H2 N6), and Arm 2-FT on each group!
    """
    out_p = R2_B4 / 'bl_query_split.json'
    N0 = 19_334_153
    qz = np.load(T2B / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(T2B / 'truth_full.i32.npy')
    nm = q_group == 1
    tt_bl = tt_full[nm, :100]  # (1536, 100)
    monet_cnt_100 = (tt_bl < N0).sum(axis=1)  # 0..100
    monet_cnt_400 = (tt_full[nm, :400] < N0).sum(axis=1)

    m_all_bl = monet_cnt_100 == 0
    m_mixed = monet_cnt_100 >= 1
    m_mix_lo = (monet_cnt_100 >= 1) & (monet_cnt_100 <= 20)
    m_mix_hi = monet_cnt_100 > 20
    log(f'BL query split (n=1536): all_bl_100={int(m_all_bl.sum())} ({100*m_all_bl.mean():.1f}%), '
        f'mixed_100={int(m_mixed.sum())} ({100*m_mixed.mean():.1f}%: 1-20 MONET={int(m_mix_lo.sum())}, >20 MONET={int(m_mix_hi.sum())}); '
        f'median MONET in true-100={float(np.median(monet_cnt_100)):.1f}, true-400={float(np.median(monet_cnt_400)):.1f}')

    # Collect per-query score npz files for every arm (using existing Round 1 saved scores.npz + B4 Arm2-FT + recomputing 1d/1e seed 0 if needed!)
    arms_npz = {
        'arm0': T2B / 'arms' / 'arm0' / 'scores.npz',
        'arm1_1b': T2B / 'arms' / 'arm1_frozen_1b' / 'scores.npz',
        'arm1_1c': T2B / 'arms' / 'arm1_extra_1c' / 'scores.npz',
        'arm2_frozen_h2': T2B / 'arms' / 'arm2' / 'scores.npz',
        'arm2_ft_h2': R2_B4 / 'bl_arm2_ft_scores.npz',
    }
    # Also score B3's 1d and 1e (seed 0) if frozen-settings-r2.json exists!
    if (OUT / 'frozen-settings-r2.json').exists():
        r2f = json.loads((OUT / 'frozen-settings-r2.json').read_text())
        X1_mm = np.load(S0 / 'bl250k' / 'pca768.f16.npy', mmap_mode='r')
        C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
        W15_t0 = np.load(T0_19M / 'w15_t0.npy')
        W18_t0 = np.load(T0_19M / 'w18_t0.npy')
        pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
        rz0 = np.load(T0_19M / 'rooms_t0.npz')
        rcen_t0, rrad_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rmass']
        c15_rad_t0 = np.load(R2_B3 / 'monet19m_c15_radii.f32.npy')
        nz = np.load(T2B / 'nov_cache' / 'novel_centroids.npz')
        I15_app = np.load(T2B / 'nov_cache' / 't1_on_app_top15.i32.npy')
        C_nf, C_nc = nz['C_nov_fine'], nz['C_nov_coarse']
        par_nf_nc, par_nc_c15, sim_nc_c15 = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15']
        C_app = np.concatenate([C18_t0, C_nf], 0)
        for rname in ('1d', '1e'):
            sp = R2_B4 / f'bl_{rname}_scores.npz'
            if not sp.exists():
                if rname == '1d':
                    W_nc, _ = place_1d_by_distance(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0,
                                                   iso_thr=float(r2f['rule_1d_iso_thr']), clear_radii=float(r2f['rule_1d_clear_radii']))
                else:
                    W_nc, _ = place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0,
                                                    iso_gate=float(r2f['rule_1e_iso_gate']), rep_weight=float(r2f['rule_1e_rep_weight']))
                W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
                W_app = np.concatenate([W18_t0, W_nf], 0)
                pos_t1_new = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
                sc = score_map_gpu(np.concatenate([pos_t0, pos_t1_new], 0), q_pos, tt_full, tag=f'b4-bl-{rname}')
                np.savez(sp, **sc)
            arms_npz[f'arm1_{rname}'] = sp

    buckets = {
        'all_bl_queries': np.ones(int(nm.sum()), dtype=bool),
        'all_bl_true100 (0 MONET)': m_all_bl,
        'mixed_true100 (>=1 MONET)': m_mixed,
        'mixed_1_to_20_monet': m_mix_lo,
        'mixed_gt20_monet': m_mix_hi,
    }
    split_res = {
        'counts': {k: int(v.sum()) for k, v in buckets.items()},
        'monet_in_true100_p25_p50_p75_p90': [round(float(x), 1) for x in np.percentile(monet_cnt_100, [25, 50, 75, 90])],
        'monet_in_true400_p25_p50_p75_p90': [round(float(x), 1) for x in np.percentile(monet_cnt_400, [25, 50, 75, 90])],
        'arms': {},
    }
    for aname, p in arms_npz.items():
        if not p.exists():
            continue
        sc = np.load(p)
        w = sc['wide'][nm]  # (1536, 5) for 15, 100, 400, 2000, 10000
        b15 = sc['b15'][nm]
        arm_tbl = {}
        for bname, bm in buckets.items():
            if not bm.any(): continue
            arm_tbl[bname] = {
                'n': int(bm.sum()),
                **{f'wide{k}': round(100.0 * float(w[bm, i].mean()), 2) for i, k in enumerate(KS)},
                'B15': round(100.0 * float(b15[bm].mean()), 2),
            }
        split_res['arms'][aname] = arm_tbl
        log(f'B4 Split {aname:16s} | all_bl_100: {arm_tbl["all_bl_true100 (0 MONET)"]["wide15"]}/{arm_tbl["all_bl_true100 (0 MONET)"]["wide100"]}/{arm_tbl["all_bl_true100 (0 MONET)"]["wide400"]} '
            f'| mixed_100: {arm_tbl["mixed_true100 (>=1 MONET)"]["wide15"]}/{arm_tbl["mixed_true100 (>=1 MONET)"]["wide100"]}/{arm_tbl["mixed_true100 (>=1 MONET)"]["wide400"]}')

    out_p.write_text(json.dumps(split_res, indent=1))
    return split_res


def main():
    R2_B4.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r2_b4')
    t0 = time.monotonic()
    r_t1 = run_step2_fair_rebuild_t1()
    r_bl = run_step2_fair_rebuild_bl()
    r_sp = run_step3_bl_query_split()
    (R2_B4 / 'b4_step23_summary.json').write_text(json.dumps({
        'wall_s': round(time.monotonic() - t0, 1),
        't1_arm2_ft': r_t1, 'bl_arm2_ft': r_bl, 'bl_query_split': r_sp,
    }, indent=1))
    log(f'B4 STEPS 2 & 3 COMPLETE in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
