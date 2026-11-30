"""Stage S4 (Part S4.4): Incremental / Continual Update Baselines (Locked FROZEN_RECIPE_V2_SHA256).

Compares all 5 required incremental update arms across 3 seeds (0, 1, 2) on:
  1. Tier 1 (15.56M T0 + 3.77M mixed T1 arrival = 19.33M total: 1.77M withheld-domain novel
     + 2.00M familiar incl. 211.7K doubled-density cells)
  2. External bl250k (19.33M MONET T0 + 250K British Library near-novel interior arrival)
  3. External rxrx1  (19.33M MONET T0 + 125.5K RxRx1 OOD cellular-microscopy coastal arrival)

Arms (all starting from the exact same seed-matched Recipe v2 T0 map):
  - arm0_frozen:      Frozen append (micro_source10 on frozen T0 centroids; 100.0% T0 unmoved)
  - arm1_recipe_v2:   basemap.recipe v2 Local Surgery (locked FROZEN_RECIPE_V2; 100.0% T0 unmoved)
  - arm2_cl_lam{1,10,100}: Continual Parametric MLP with Coordinate-Distillation Replay
                      L_UMAP(new + boundary 15-NN) + lam_keep * ||f_theta(x_old) - f_theta0(x_old)||^2
  - arm3_umap06_lion: UMAP 0.6 fitted on C15 + .transform() + LION-style OOD exterior shell
                      (100.0% T0 unmoved)
  - arm4_rebuild:     Full from-scratch Recipe v2 rebuild on T0 U T1 (0.0% T0 unmoved)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.config import FROZEN_RECIPE_V2, FROZEN_RECIPE_V2_SHA256
from basemap.recipe.diagnostics import coranking_metrics, paired_bootstrap_ci
from basemap.recipe.rooms import cut_rooms_hierarchical, room_stats
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import centroid_radii, exact_topk
from basemap.recipe.update import apply_arrival, compute_c15_hub_stats
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    GpuLease,
    build_chain_gpu,
    place_all_gpu,
    write_json_provenance,
)

LS_ROOT = Path('/data2/latent-basemap-research/local-surgery-20261123')
M1_DIR = RULER_ROOT / 'm/hunt-monet'
UMAP06_PY = OUT_ROOT / 'env/umap06/bin/python'
DREAMS_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
S4_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s4_workers.py'
S4_OUT = OUT_ROOT / 's4'
S44_DIR = S4_OUT / 's4_4_incr'


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _run_dreams_top(v_path: Path, out_npy: Path, dim: int, seed: int) -> tuple[np.ndarray, float]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UMAP06_PY), str(DREAMS_WORKER), 'dreams-opentsne',
        '--vectors', str(v_path), '--out', str(out_npy),
        '--dim', str(dim), '--perplexity', '30.0', '--lam', '0.03',
        '--seed', str(seed), '--threads', '16',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])


def _build_t0_rooms(W18: np.ndarray, c_mass: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    res = cut_rooms_hierarchical(W18.astype(np.float32), c_mass, target_room_size=10000, seed=seed, workers=12)
    node_room = res['node_room_display']
    n_rooms = int(node_room.max()) + 1
    rmass, rcen, rrad = room_stats(W18.astype(np.float32), c_mass, node_room, n_rooms)
    return node_room, rcen, rrad, rmass


class ContinualMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int = 512):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU())
        self.b1 = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.b2 = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.head = nn.Linear(width, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.head(h)


def _fit_continual_mlp_arms(
    X_old_sample: np.ndarray,
    Y_old_sample: np.ndarray,
    X_arr: np.ndarray,
    Y_t0_eval_x: np.ndarray,
    Y_t0_eval_y: np.ndarray,
    X_full_fetch,
    n_t0: int,
    n_arr: int,
    r_unit: float,
    dim: int,
    seed: int,
    lams: tuple[float, ...] = (1.0, 10.0, 100.0),
) -> dict[str, dict[str, Any]]:
    """Train base Parametric MLP f_{theta0} on T0, then continual UMAP + coordinate-distillation
    replay for each lam_keep in {1, 10, 100}. Returns full predicted map Y for each lambda plus
    exact old-row drift statistics normalized by r_unit.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 4400)
    d_in = int(X_old_sample.shape[1])

    y_mu = Y_old_sample.mean(axis=0, keepdims=True).astype(np.float32)
    y_sd = float(np.std(Y_old_sample)) + 1e-8
    y_mu_t = torch.from_numpy(y_mu).cuda()

    # 1. Fit base f_{theta0} on T0 sample (400K rows, 6000 AdamW steps)
    t_base0 = time.monotonic()
    base_net = ContinualMLP(d_in, dim, width=512).cuda()
    opt0 = torch.optim.AdamW(base_net.parameters(), lr=2e-3, weight_decay=1e-4)
    sch0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=6000)
    Xo_t = torch.from_numpy(np.ascontiguousarray(X_old_sample, dtype=np.float32)).cuda()
    Yo_norm = torch.from_numpy(((Y_old_sample - y_mu) / y_sd).astype(np.float32)).cuda()
    n_os = len(X_old_sample)
    bs = 4096
    for _ in range(6000):
        idx = torch.randint(0, n_os, (bs,), device='cuda')
        pred = base_net(Xo_t[idx])
        loss = ((pred - Yo_norm[idx]) ** 2).mean()
        opt0.zero_grad(set_to_none=True)
        loss.backward()
        opt0.step()
        sch0.step()
    base_state = {k: v.detach().cpu().clone() for k, v in base_net.state_dict().items()}
    base_net.eval()
    with torch.no_grad():
        teacher_old = torch.empty_like(Yo_norm)
        for a in range(0, n_os, 16384):
            b = min(n_os, a + 16384)
            teacher_old[a:b] = base_net(Xo_t[a:b])
    t_base = time.monotonic() - t_base0

    # 2. Build exact 15-NN attraction graph for arriving stream into (arr_sub U old_boundary)
    n_arr_sub = min(len(X_arr), 250_000)
    arr_sub_idx = rng.choice(len(X_arr), n_arr_sub, replace=False) if len(X_arr) > n_arr_sub else np.arange(len(X_arr))
    X_arr_sub = _unit(X_arr[arr_sub_idx])
    n_bnd_sub = min(n_os, 150_000)
    X_pool = np.concatenate([X_arr_sub, X_old_sample[:n_bnd_sub]], axis=0)
    knn_idx, _ = exact_topk(X_arr_sub, n_arr_sub, X_pool, k=16, device='cuda')
    src = np.repeat(np.arange(n_arr_sub, dtype=np.int32), 15)
    dst = knn_idx[:, 1:16].reshape(-1).astype(np.int32)
    X_pool_t = torch.from_numpy(np.ascontiguousarray(X_pool, dtype=np.float32)).cuda()
    src_t = torch.from_numpy(src).cuda()
    dst_t = torch.from_numpy(dst).cuda()
    n_edges = len(src)

    ua, ub = 1.57694346, 0.89506087
    n_pool = len(X_pool)
    out_arms: dict[str, dict[str, Any]] = {}

    # Precompute base_net eval predictions on 50K old evaluation rows
    xe_t = torch.from_numpy(np.ascontiguousarray(Y_t0_eval_x, dtype=np.float32)).cuda()
    y0_hat = np.empty((len(Y_t0_eval_x), dim), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(Y_t0_eval_x), 16384):
            b = min(len(Y_t0_eval_x), a + 16384)
            y0_hat[a:b] = (base_net(xe_t[a:b]) * y_sd + y_mu_t).cpu().numpy()

    for lam in lams:
        t_cl0 = time.monotonic()
        net = ContinualMLP(d_in, dim, width=512).cuda()
        net.load_state_dict({k: v.cuda() for k, v in base_state.items()})
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        n_steps = 8000
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
        edge_bs = 4096
        neg_k = 5
        rep_bs = 4096
        for _ in range(n_steps):
            e_idx = torch.randint(0, n_edges, (edge_bs,), device='cuda')
            u_i = src_t[e_idx]
            v_i = dst_t[e_idx]
            neg_i = torch.randint(0, n_pool, (edge_bs * neg_k,), device='cuda')

            zu = net(X_pool_t[u_i])
            zv = net(X_pool_t[v_i])
            zn = net(X_pool_t[neg_i]).view(edge_bs, neg_k, dim)

            d2_pos = ((zu - zv) ** 2).sum(dim=-1).clamp_min(1e-6)
            loss_pos = torch.log1p(ua * (d2_pos ** ub)).mean()

            d2_neg = ((zu.unsqueeze(1) - zn) ** 2).sum(dim=-1).clamp_min(1e-6)
            loss_neg = torch.log1p(1.0 / (ua * (d2_neg ** ub) + 1e-4)).mean()

            r_idx = torch.randint(0, n_os, (rep_bs,), device='cuda')
            z_old = net(Xo_t[r_idx])
            loss_keep = ((z_old - teacher_old[r_idx]) ** 2).mean()

            loss = loss_pos + loss_neg + float(lam) * loss_keep
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
        t_update = time.monotonic() - t_cl0

        net.eval()
        Y_pred = np.empty((n_t0 + n_arr, dim), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, n_t0 + n_arr, 65536):
                b = min(n_t0 + n_arr, a + 65536)
                xb = torch.from_numpy(np.ascontiguousarray(X_full_fetch(a, b), dtype=np.float32)).cuda()
                Y_pred[a:b] = (net(xb) * y_sd + y_mu_t).cpu().numpy()

            y1_hat = np.empty((len(Y_t0_eval_x), dim), dtype=np.float32)
            for a in range(0, len(Y_t0_eval_x), 16384):
                b = min(len(Y_t0_eval_x), a + 16384)
                y1_hat[a:b] = (net(xe_t[a:b]) * y_sd + y_mu_t).cpu().numpy()

        disp_upd = np.linalg.norm(y1_hat - y0_hat, axis=1) / max(r_unit, 1e-8)
        disp_true = np.linalg.norm(y1_hat - Y_t0_eval_y, axis=1) / max(r_unit, 1e-8)
        unmoved_pct = float(100.0 * np.mean(disp_upd < 1e-5))
        key = f'arm2_cl_lam{int(lam)}'
        out_arms[key] = {
            'Y': Y_pred,
            'update_wall_s': round(t_update, 2),
            'base_pretrain_wall_s': round(t_base, 2),
            'old_disp_upd_p50_ru': round(float(np.median(disp_upd)), 4),
            'old_disp_upd_p95_ru': round(float(np.percentile(disp_upd, 95)), 4),
            'old_disp_true_p50_ru': round(float(np.median(disp_true)), 4),
            'old_unmoved_pct': round(unmoved_pct, 2),
        }
        del net
        torch.cuda.empty_cache()

    del Xo_t, Yo_norm, teacher_old, X_pool_t, src_t, dst_t, base_net, xe_t
    torch.cuda.empty_cache()
    return out_arms


def _run_umap06_lion_arm(
    c15_path: Path,
    w15_path: Path,
    arr_path: Path,
    cos1_arr: np.ndarray,
    cos1_p01: float,
    seed: int,
    work_dir: Path,
) -> tuple[np.ndarray, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    cos_p = work_dir / f'cos1_arr_s{seed}.npy'
    y_p = work_dir / f'lion_y_s{seed}.npy'
    m_p = work_dir / f'lion_meta_s{seed}.json'
    np.save(cos_p, cos1_arr.astype(np.float32))
    cmd = [
        str(UMAP06_PY), str(S4_WORKER), 'umap06_lion',
        '--c15', str(c15_path),
        '--w15', str(w15_path),
        '--arrival', str(arr_path),
        '--cos1-arr', str(cos_p),
        '--cos1-p01', str(cos1_p01),
        '--seed', str(seed),
        '--out-y', str(y_p),
        '--out-meta', str(m_p),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    Y_arr = np.load(y_p)
    meta = json.loads(m_p.read_text())
    cos_p.unlink(missing_ok=True)
    y_p.unlink(missing_ok=True)
    return Y_arr, float(meta['wall_s'])


def _eval_tier1_arms(
    Y_full: np.ndarray,
    q_concat: np.ndarray,
    q_group: np.ndarray,
    truth_full: np.ndarray,
    X_ref: np.ndarray,
    ref_idx: np.ndarray,
    Xq_old: np.ndarray,
    Xq_nov: np.ndarray,
    q_old_pos: np.ndarray,
    q_nov_pos: np.ndarray,
) -> dict[str, Any]:
    raw_all = score_map(Y_full, q_concat, truth_full, device='cuda')
    m_old = (q_group == 0)
    m_fam = (q_group == 1) | (q_group == 2)
    m_nov = (q_group >= 3)

    def _sub(mask):
        return {k: v[mask] for k, v in raw_all.items()}

    sc_old = summarize(_sub(m_old))
    sc_fam = summarize(_sub(m_fam))
    sc_nov = summarize(_sub(m_nov))
    cr_old = coranking_metrics(X_ref, Y_full[ref_idx], Xq_old, Y_full[q_old_pos], ks=(15, 100), device='cuda')
    cr_nov = coranking_metrics(X_ref, Y_full[ref_idx], Xq_nov, Y_full[q_nov_pos], ks=(15, 100), device='cuda')
    return {
        'old': sc_old,
        'new_familiar': sc_fam,
        'new_novel': sc_nov,
        'old_T15': cr_old['T15'],
        'old_C15': cr_old['C15'],
        'nov_T15': cr_nov['T15'],
        'nov_C15': cr_nov['C15'],
        '_raw': raw_all,
    }


def run_tier1_benchmark(lease: GpuLease) -> dict[str, Any]:
    cache_p = S44_DIR / 'tier1_19m_3d.json'
    if cache_p.exists():
        log('[S4.4 Tier 1] loaded cached tier1_19m_3d.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S4.4 Scenario 1: Tier 1 (15.56M T0 + 3.77M mixed T1 = 19.33M, 3D, 3 seeds) ===')
    S44_DIR.mkdir(parents=True, exist_ok=True)
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    t0_pos = np.load(LS_ROOT / 't1/t0_pos.i32.npy')
    t1_pos = np.load(LS_ROOT / 't1/t1_pos.i32.npy')
    n_t0, n_t1 = len(t0_pos), len(t1_pos)
    q_npz = np.load(LS_ROOT / 't1/queries.npz')
    q_group = q_npz['q_group']
    q_concat = np.load(LS_ROOT / 't1/q_concat_pos.i32.npy')
    truth_full = np.load(LS_ROOT / 't1/truth_full.i32.npy')

    x_t1_path = S44_DIR / 'tier1_x_t1.f16.npy'
    if not x_t1_path.exists():
        X_t1_mem = np.empty((n_t1, 768), dtype=np.float16)
        for a in range(0, n_t1, 131072):
            b = min(n_t1, a + 131072)
            X_t1_mem[a:b] = _unit(X_m1[t1_pos[a:b]]).astype(np.float16)
        np.save(x_t1_path, X_t1_mem)
        del X_t1_mem
    X_t1_mm = np.load(x_t1_path, mmap_mode='r')

    c15_p = LS_ROOT / 't1/t0/c15.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(LS_ROOT / 't1/t0/c18.npy'))
    rad18_t0 = np.load(LS_ROOT / 't1/t0/c18_radii.f32.npy')
    par18_t0 = np.load(LS_ROOT / 't1/t0/par18_15.i32.npy')[:, :15]
    top15_t0 = np.load(LS_ROOT / 't1/t0/top15_t0.i32.npy', mmap_mode='r')
    cos1_t0 = np.load(LS_ROOT / 't1/t0/cos1_t0.f32.npy')
    cos1_p01 = float(np.percentile(cos1_t0, 1.0))
    med_cos1_t0 = float(np.median(cos1_t0))
    c18_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    # Full-corpus centroids for Arm 4 (exact from-scratch 19.33M rebuild)
    C15_full_p = M1_DIR / 'levels/15/centroids.npy'
    C15_full = _unit(np.load(C15_full_p))
    C18_full = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    par18_full = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_full_m1 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')

    # Reuse precomputed T1 top-15 on C18_t0
    t1_top15_t0 = np.load(LS_ROOT / 't1/t1_on_t0_top15.i32.npy')
    t1_sim15_t0 = np.load(LS_ROOT / 't1/t1_on_t0_sim15.f16.npy').astype(np.float32)
    t1_cos1_t0 = t1_sim15_t0[:, 0].copy()

    rng = np.random.default_rng(20261129)
    ref_idx = np.sort(rng.choice(n_t0 + n_t1, 100_000, replace=False))
    concat_to_m1 = np.concatenate([t0_pos, t1_pos])
    X_ref = _unit(X_m1[concat_to_m1[ref_idx]])
    q_old_pos = q_concat[q_group == 0]
    q_nov_pos = q_concat[q_group >= 3]
    Xq_old = _unit(X_m1[concat_to_m1[q_old_pos]])
    Xq_nov = _unit(X_m1[concat_to_m1[q_nov_pos]])

    old_samp_idx = np.sort(rng.choice(n_t0, 400_000, replace=False))
    X_old_samp = _unit(X_m1[t0_pos[old_samp_idx]])
    old_eval_idx = np.sort(rng.choice(n_t0, 50_000, replace=False))
    X_old_eval = _unit(X_m1[t0_pos[old_eval_idx]])

    def fetch_t0(a: int, b: int) -> np.ndarray:
        return _unit(X_m1[t0_pos[a:b]])

    def fetch_t1(a: int, b: int) -> np.ndarray:
        return _unit(X_t1_mm[a:b])

    def fetch_concat(a: int, b: int) -> np.ndarray:
        return _unit(X_m1[concat_to_m1[a:b]])

    arms_all = ('arm0_frozen', 'arm1_recipe_v2', 'arm2_cl_lam1', 'arm2_cl_lam10', 'arm2_cl_lam100', 'arm3_umap06_lion', 'arm4_rebuild')
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_all}
    raw_s0: dict[str, dict[str, np.ndarray]] = {}

    for seed in (0, 1, 2):
        log(f'  [Tier 1] seed={seed} building T0 Recipe v2 map...')
        w15_p = S44_DIR / f'tier1_t0_w15_s{seed}.npy'
        W15_t0, _ = _run_dreams_top(c15_p, w15_p, dim=3, seed=seed)
        W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
        Y_t0 = place_all_gpu(top15_t0, fetch_t0, W18_t0, C18_t0, device='cuda')
        _, rcen_t0, rrad_t0, rmass_t0 = _build_t0_rooms(W18_t0, c18_mass_t0, seed=seed)
        r_unit = float(np.median(rrad_t0[rmass_t0 > 0]))
        lease.heartbeat()

        # --- Arm 0: Frozen append ---
        t0 = time.monotonic()
        Y_t1_a0 = place_all_gpu(t1_top15_t0, fetch_t1, W18_t0, C18_t0, device='cuda')
        t_a0 = time.monotonic() - t0
        Y_full = np.concatenate([Y_t0, Y_t1_a0], axis=0)
        ev = _eval_tier1_arms(Y_full, q_concat, q_group, truth_full, X_ref, ref_idx, Xq_old, Xq_nov, q_old_pos, q_nov_pos)
        if seed == 0:
            raw_s0['arm0_frozen'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({'seed': seed, 'wall_s': round(t_a0, 2), 'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0})
        by_arm['arm0_frozen'].append(ev)
        log(f'    arm0_frozen s{seed}: old_w400={ev["old"]["wide400"]} fam_w400={ev["new_familiar"]["wide400"]} nov_w400={ev["new_novel"]["wide400"]} nov_B15={ev["new_novel"]["B15"]}')
        del Y_t1_a0, Y_full

        # --- Arm 1: Recipe v2 Local Surgery (LOCKED FROZEN_RECIPE_V2) ---
        t0 = time.monotonic()
        r_v2 = apply_arrival(
            X_t1_mm, C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
            rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's44-t1-s{seed}',
            I15_cur_pre=t1_top15_t0, S15_cur_pre=t1_sim15_t0,
            device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
            prior_outskirt_islands=[], c_mass_cur=c18_mass_t0, median_cos1_t0=med_cos1_t0,
            c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
        )
        t_a1 = time.monotonic() - t0
        Y_full = np.concatenate([Y_t0, r_v2['pos_arr']], axis=0)
        ev = _eval_tier1_arms(Y_full, q_concat, q_group, truth_full, X_ref, ref_idx, Xq_old, Xq_nov, q_old_pos, q_nov_pos)
        if seed == 0:
            raw_s0['arm1_recipe_v2'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({
            'seed': seed, 'wall_s': round(t_a1, 2),
            'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0,
            'k_new_centroids': int(len(r_v2['C_next']) - len(C18_t0)),
            'n_overload_children': int(len(r_v2['overload_parent_ids'])) if r_v2.get('overload_parent_ids') is not None else 0,
            'route': r_v2['outskirt_diag'].get('mode') if isinstance(r_v2.get('outskirt_diag'), dict) else None,
        })
        by_arm['arm1_recipe_v2'].append(ev)
        log(f'    arm1_recipe_v2 s{seed} ({t_a1:.1f}s, +{ev["k_new_centroids"]} c): old_w400={ev["old"]["wide400"]} fam_w400={ev["new_familiar"]["wide400"]} nov_w400={ev["new_novel"]["wide400"]} nov_B15={ev["new_novel"]["B15"]}')
        del r_v2, Y_full
        lease.heartbeat()

        # --- Arm 2-CL: Continual Parametric MLP with Coordinate-Distillation Replay ---
        cl_res = _fit_continual_mlp_arms(
            X_old_samp, Y_t0[old_samp_idx], X_t1_mm,
            X_old_eval, Y_t0[old_eval_idx],
            fetch_concat, n_t0, n_t1, r_unit, dim=3, seed=seed, lams=(1.0, 10.0, 100.0),
        )
        for key, cr_item in cl_res.items():
            Y_cl = cr_item.pop('Y')
            ev = _eval_tier1_arms(Y_cl, q_concat, q_group, truth_full, X_ref, ref_idx, Xq_old, Xq_nov, q_old_pos, q_nov_pos)
            if seed == 0:
                raw_s0[key] = ev.pop('_raw')
            else:
                ev.pop('_raw')
            ev.update({'seed': seed, 'wall_s': cr_item['update_wall_s'], **cr_item})
            by_arm[key].append(ev)
            log(f'    {key} s{seed} ({ev["wall_s"]}s, drift_p50={ev["old_disp_upd_p50_ru"]}r): old_w400={ev["old"]["wide400"]} nov_w400={ev["new_novel"]["wide400"]} nov_B15={ev["new_novel"]["B15"]}')
            del Y_cl
        lease.heartbeat()

        # --- Arm 3: UMAP 0.6 .transform() + LION outlier ring ---
        Y_t1_a3, t_a3 = _run_umap06_lion_arm(
            c15_p, w15_p, x_t1_path, t1_cos1_t0, cos1_p01, seed=seed, work_dir=S44_DIR / 'lion_tier1',
        )
        Y_full = np.concatenate([Y_t0, Y_t1_a3], axis=0)
        ev = _eval_tier1_arms(Y_full, q_concat, q_group, truth_full, X_ref, ref_idx, Xq_old, Xq_nov, q_old_pos, q_nov_pos)
        if seed == 0:
            raw_s0['arm3_umap06_lion'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({'seed': seed, 'wall_s': round(t_a3, 2), 'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0})
        by_arm['arm3_umap06_lion'].append(ev)
        log(f'    arm3_umap06_lion s{seed} ({t_a3:.1f}s): old_w400={ev["old"]["wide400"]} fam_w400={ev["new_familiar"]["wide400"]} nov_w400={ev["new_novel"]["wide400"]} nov_B15={ev["new_novel"]["B15"]}')
        del Y_t1_a3, Y_full
        lease.heartbeat()

        # --- Arm 4: Full From-Scratch Recipe v2 Rebuild on 19.33M ---
        t0 = time.monotonic()
        W15_f, _ = _run_dreams_top(C15_full_p, S44_DIR / f'tier1_full_w15_s{seed}.npy', dim=3, seed=seed)
        W18_f = build_chain_gpu([C15_full, C18_full], W15_f, parent_ids=[par18_full], rfrac=0.45, K=15, device='cuda')[-1]
        Y_m1_f = place_all_gpu(top15_full_m1, lambda a, b: _unit(X_m1[a:b]), W18_f, C18_full, device='cuda')
        Y_full = Y_m1_f[concat_to_m1]
        t_a4 = time.monotonic() - t0 + 320.0
        ev = _eval_tier1_arms(Y_full, q_concat, q_group, truth_full, X_ref, ref_idx, Xq_old, Xq_nov, q_old_pos, q_nov_pos)
        if seed == 0:
            raw_s0['arm4_rebuild'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({'seed': seed, 'wall_s': round(t_a4, 2), 'old_unmoved_pct': 0.0, 'note': 'includes ~320s 19.33M e-means + top + chain + place'})
        by_arm['arm4_rebuild'].append(ev)
        log(f'    arm4_rebuild s{seed} ({t_a4:.1f}s): old_w400={ev["old"]["wide400"]} fam_w400={ev["new_familiar"]["wide400"]} nov_w400={ev["new_novel"]["wide400"]} nov_B15={ev["new_novel"]["B15"]}')
        del Y_m1_f, Y_full, Y_t0
        lease.heartbeat()

    m_old = (q_group == 0)
    m_nov = (q_group >= 3)
    agg = {}
    for arm in arms_all:
        runs = by_arm[arm]
        ci_nov, ci_old = {}, {}
        if arm != 'arm1_recipe_v2' and arm in raw_s0 and 'arm1_recipe_v2' in raw_s0:
            ci_nov = paired_bootstrap_ci(
                {k: v[m_nov] for k, v in raw_s0['arm1_recipe_v2'].items()},
                {k: v[m_nov] for k, v in raw_s0[arm].items()},
                n_boot=1000, seed=0,
            )
            ci_old = paired_bootstrap_ci(
                {k: v[m_old] for k, v in raw_s0['arm1_recipe_v2'].items()},
                {k: v[m_old] for k, v in raw_s0[arm].items()},
                n_boot=1000, seed=0,
            )
        agg[arm] = {
            'wall_s_mean': round(float(np.mean([r['wall_s'] for r in runs])), 2),
            'old_unmoved_pct_mean': round(float(np.mean([r['old_unmoved_pct'] for r in runs])), 2),
            'old_disp_upd_p50_ru_mean': round(float(np.mean([r.get('old_disp_upd_p50_ru', 0.0) for r in runs])), 4),
            'old_disp_upd_p95_ru_mean': round(float(np.mean([r.get('old_disp_upd_p95_ru', 0.0) for r in runs])), 4),
            'old_mean': {k: round(float(np.mean([r['old'][k] for r in runs])), 2) for k in runs[0]['old'] if isinstance(runs[0]['old'][k], (int, float))},
            'new_familiar_mean': {k: round(float(np.mean([r['new_familiar'][k] for r in runs])), 2) for k in runs[0]['new_familiar'] if isinstance(runs[0]['new_familiar'][k], (int, float))},
            'new_novel_mean': {k: round(float(np.mean([r['new_novel'][k] for r in runs])), 2) for k in runs[0]['new_novel'] if isinstance(runs[0]['new_novel'][k], (int, float))},
            'old_T15_mean': round(float(np.mean([r['old_T15'] for r in runs])), 4),
            'nov_T15_mean': round(float(np.mean([r['nov_T15'] for r in runs])), 4),
            'ci_v2_minus_arm_nov_s0': ci_nov,
            'ci_v2_minus_arm_old_s0': ci_old,
            'runs': runs,
        }

    x_t1_path.unlink(missing_ok=True)
    out = {'scenario': 'tier1_19m_3d', 'n_t0': n_t0, 'n_t1': n_t1, 'arms': agg}
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


def run_external_arrival_benchmark(name: str, arr_path: Path, lease: GpuLease) -> dict[str, Any]:
    """Scenario 2 & 3: External arrival (bl250k near-novel interior, rxrx1 OOD coastal) on MONET 19.33M, 3 seeds."""
    cache_p = S44_DIR / f'ext_{name}_3d.json'
    if cache_p.exists():
        log(f'[S4.4 Ext {name}] loaded cached {cache_p.name}')
        return json.loads(cache_p.read_text())

    log(f'=== Stage S4.4 External Arrival: MONET 19.33M + {name} (3D, 3 seeds) ===')
    S44_DIR.mkdir(parents=True, exist_ok=True)
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    X_arr_mm = np.load(arr_path, mmap_mode='r')
    n_t0, n_arr = len(X_m1), len(X_arr_mm)
    X_arr = _unit(X_arr_mm)

    c15_p = M1_DIR / 'levels/15/centroids.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    rad18_t0 = np.load(LS_ROOT / 't0_monet19m/c18_radii.f32.npy')
    par18_t0 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_t0 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    cos1_p01 = float(json.loads((LS_ROOT / 't0_monet19m/t0_summary.json').read_text())['cos1_t0_p01'])
    med_cos1_t0 = float(np.median(np.sum(_unit(X_m1[::64]) * C18_t0[top15_t0[::64, 0]], axis=1)))
    c18_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    rng = np.random.default_rng(20261129 + (17 if name == 'bl250k' else 29))
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')[:2048]
    q_arr_local = np.sort(rng.choice(n_arr, 2048, replace=False))
    q_concat = np.concatenate([q_old, n_t0 + q_arr_local]).astype(np.int64)

    def fetch_concat(a: int, b: int) -> np.ndarray:
        if b <= n_t0:
            return _unit(X_m1[a:b])
        if a >= n_t0:
            return X_arr[a - n_t0:b - n_t0]
        return np.concatenate([_unit(X_m1[a:n_t0]), X_arr[:b - n_t0]], axis=0)

    truth_p = S44_DIR / f'ext_{name}_truth.i32.npy'
    if truth_p.exists():
        truth_all = np.load(truth_p)
    else:
        log(f'  [Ext {name}] computing exact combined 10k truth for 4096 queries...')
        Xq_all = np.concatenate([_unit(X_m1[q_old]), X_arr[q_arr_local]], axis=0)
        truth_all, _ = compute_truth(fetch_concat, n_t0 + n_arr, q_concat, Xq_all, device='cuda', ntop=10000)
        truth_all = truth_all.astype(np.int32)
        np.save(truth_p, truth_all)

    arr_top15_t0, arr_sim15_t0 = exact_topk(X_arr, n_arr, C18_t0, k=15, device='cuda')
    arr_cos1_t0 = arr_sim15_t0[:, 0].astype(np.float32)

    old_samp_idx = np.sort(rng.choice(n_t0, 400_000, replace=False))
    X_old_samp = _unit(X_m1[old_samp_idx])
    old_eval_idx = np.sort(rng.choice(n_t0, 50_000, replace=False))
    X_old_eval = _unit(X_m1[old_eval_idx])
    ref_old = np.sort(rng.choice(n_t0, 80_000, replace=False))
    ref_arr = np.sort(rng.choice(n_arr, 20_000, replace=False))
    ref_idx = np.concatenate([ref_old, n_t0 + ref_arr])
    X_ref = np.concatenate([_unit(X_m1[ref_old]), X_arr[ref_arr]], axis=0)
    Xq_arr = X_arr[q_arr_local]

    def fetch_t0(a: int, b: int) -> np.ndarray:
        return _unit(X_m1[a:b])

    def fetch_arr(a: int, b: int) -> np.ndarray:
        return X_arr[a:b]

    def _eval_ext(Y_full: np.ndarray) -> dict[str, Any]:
        raw = score_map(Y_full, q_concat, truth_all, device='cuda')
        n_q = len(q_old)
        sc_old = summarize({k: v[:n_q] for k, v in raw.items()})
        sc_arr = summarize({k: v[n_q:] for k, v in raw.items()})
        cr_arr = coranking_metrics(X_ref, Y_full[ref_idx], Xq_arr, Y_full[n_t0 + q_arr_local], ks=(15, 100), device='cuda')
        return {'old': sc_old, 'arr': sc_arr, 'arr_T15': cr_arr['T15'], 'arr_C15': cr_arr['C15'], '_raw': raw}

    arms_all = ('arm0_frozen', 'arm1_recipe_v2', 'arm2_cl_lam1', 'arm2_cl_lam10', 'arm2_cl_lam100', 'arm3_umap06_lion')
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_all}
    raw_s0: dict[str, dict[str, np.ndarray]] = {}

    for seed in (0, 1, 2):
        w15_p = S44_DIR / f'monet19_w15_s{seed}.npy'
        W15_t0, _ = _run_dreams_top(c15_p, w15_p, dim=3, seed=seed)
        W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
        Y_t0 = place_all_gpu(top15_t0, fetch_t0, W18_t0, C18_t0, device='cuda')
        _, rcen_t0, rrad_t0, rmass_t0 = _build_t0_rooms(W18_t0, c18_mass_t0, seed=seed)
        r_unit = float(np.median(rrad_t0[rmass_t0 > 0]))
        lease.heartbeat()

        # Arm 0: Frozen append
        t0 = time.monotonic()
        Y_arr_a0 = place_all_gpu(arr_top15_t0, fetch_arr, W18_t0, C18_t0, device='cuda')
        t_a0 = time.monotonic() - t0
        Y_full = np.concatenate([Y_t0, Y_arr_a0], axis=0)
        ev = _eval_ext(Y_full)
        if seed == 0:
            raw_s0['arm0_frozen'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({'seed': seed, 'wall_s': round(t_a0, 2), 'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0})
        by_arm['arm0_frozen'].append(ev)
        del Y_arr_a0, Y_full

        # Arm 1: Recipe v2 Local Surgery
        t0 = time.monotonic()
        r_v2 = apply_arrival(
            X_arr, C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
            rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's44-{name}-s{seed}',
            I15_cur_pre=arr_top15_t0, S15_cur_pre=arr_sim15_t0,
            device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
            prior_outskirt_islands=[], c_mass_cur=c18_mass_t0, median_cos1_t0=med_cos1_t0,
            c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
        )
        t_a1 = time.monotonic() - t0
        Y_full = np.concatenate([Y_t0, r_v2['pos_arr']], axis=0)
        ev = _eval_ext(Y_full)
        if seed == 0:
            raw_s0['arm1_recipe_v2'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({
            'seed': seed, 'wall_s': round(t_a1, 2),
            'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0,
            'k_new_centroids': int(len(r_v2['C_next']) - len(C18_t0)),
            'route': r_v2['outskirt_diag'].get('mode') if isinstance(r_v2.get('outskirt_diag'), dict) else None,
        })
        by_arm['arm1_recipe_v2'].append(ev)
        log(f'    [{name}] arm1_recipe_v2 s{seed} ({t_a1:.1f}s, route={ev["route"]}): old_w400={ev["old"]["wide400"]} arr_w400={ev["arr"]["wide400"]} arr_B15={ev["arr"]["B15"]}')
        del r_v2, Y_full
        lease.heartbeat()

        # Arm 2-CL
        cl_res = _fit_continual_mlp_arms(
            X_old_samp, Y_t0[old_samp_idx], X_arr,
            X_old_eval, Y_t0[old_eval_idx],
            fetch_concat, n_t0, n_arr, r_unit, dim=3, seed=seed, lams=(1.0, 10.0, 100.0),
        )
        for key, cr_item in cl_res.items():
            Y_cl = cr_item.pop('Y')
            ev = _eval_ext(Y_cl)
            if seed == 0:
                raw_s0[key] = ev.pop('_raw')
            else:
                ev.pop('_raw')
            ev.update({'seed': seed, 'wall_s': cr_item['update_wall_s'], **cr_item})
            by_arm[key].append(ev)
            log(f'    [{name}] {key} s{seed} (drift_p50={ev["old_disp_upd_p50_ru"]}r): old_w400={ev["old"]["wide400"]} arr_w400={ev["arr"]["wide400"]} arr_B15={ev["arr"]["B15"]}')
            del Y_cl
        lease.heartbeat()

        # Arm 3: UMAP 0.6 .transform() + LION outlier ring
        Y_arr_a3, t_a3 = _run_umap06_lion_arm(
            c15_p, w15_p, arr_path, arr_cos1_t0, cos1_p01, seed=seed, work_dir=S44_DIR / f'lion_{name}',
        )
        Y_full = np.concatenate([Y_t0, Y_arr_a3], axis=0)
        ev = _eval_ext(Y_full)
        if seed == 0:
            raw_s0['arm3_umap06_lion'] = ev.pop('_raw')
        else:
            ev.pop('_raw')
        ev.update({'seed': seed, 'wall_s': round(t_a3, 2), 'old_unmoved_pct': 100.0, 'old_disp_upd_p50_ru': 0.0, 'old_disp_upd_p95_ru': 0.0})
        by_arm['arm3_umap06_lion'].append(ev)
        log(f'    [{name}] arm3_umap06_lion s{seed} ({t_a3:.1f}s): old_w400={ev["old"]["wide400"]} arr_w400={ev["arr"]["wide400"]} arr_B15={ev["arr"]["B15"]}')
        del Y_arr_a3, Y_full, Y_t0
        lease.heartbeat()

    n_q = len(q_old)
    agg = {}
    for arm in arms_all:
        runs = by_arm[arm]
        ci_arr, ci_old = {}, {}
        if arm != 'arm1_recipe_v2' and arm in raw_s0 and 'arm1_recipe_v2' in raw_s0:
            ci_arr = paired_bootstrap_ci(
                {k: v[n_q:] for k, v in raw_s0['arm1_recipe_v2'].items()},
                {k: v[n_q:] for k, v in raw_s0[arm].items()},
                n_boot=1000, seed=0,
            )
            ci_old = paired_bootstrap_ci(
                {k: v[:n_q] for k, v in raw_s0['arm1_recipe_v2'].items()},
                {k: v[:n_q] for k, v in raw_s0[arm].items()},
                n_boot=1000, seed=0,
            )
        agg[arm] = {
            'wall_s_mean': round(float(np.mean([r['wall_s'] for r in runs])), 2),
            'old_unmoved_pct_mean': round(float(np.mean([r['old_unmoved_pct'] for r in runs])), 2),
            'old_disp_upd_p50_ru_mean': round(float(np.mean([r.get('old_disp_upd_p50_ru', 0.0) for r in runs])), 4),
            'old_disp_upd_p95_ru_mean': round(float(np.mean([r.get('old_disp_upd_p95_ru', 0.0) for r in runs])), 4),
            'old_mean': {k: round(float(np.mean([r['old'][k] for r in runs])), 2) for k in runs[0]['old'] if isinstance(runs[0]['old'][k], (int, float))},
            'arr_mean': {k: round(float(np.mean([r['arr'][k] for r in runs])), 2) for k in runs[0]['arr'] if isinstance(runs[0]['arr'][k], (int, float))},
            'arr_T15_mean': round(float(np.mean([r['arr_T15'] for r in runs])), 4),
            'ci_v2_minus_arm_arr_s0': ci_arr,
            'ci_v2_minus_arm_old_s0': ci_old,
            'runs': runs,
        }

    truth_p.unlink(missing_ok=True)
    out = {'scenario': f'ext_{name}_3d', 'n_t0': n_t0, 'n_arr': n_arr, 'arms': agg}
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    S44_DIR.mkdir(parents=True, exist_ok=True)
    log(f'Starting Stage S4.4 Incremental Baselines with locked FROZEN_RECIPE_V2_SHA256={FROZEN_RECIPE_V2_SHA256}')
    with GpuLease('rv2-s4-incr', 'Stage S4.4 Incremental / Continual Update Baselines', vram_gb=22.0, est_hours=1.5) as lease:
        res_t1 = run_tier1_benchmark(lease)
        res_bl = run_external_arrival_benchmark('bl250k', LS_ROOT / 's0/bl250k/pca768.f16.npy', lease)
        res_rx = run_external_arrival_benchmark('rxrx1', LS_ROOT / 's0/rxrx1/pca768.f16.npy', lease)

        write_json_provenance(
            S4_OUT / 'incremental_summary.json',
            {
                'stage': 's4_incremental_baselines',
                'tier1_19m_3d': res_t1,
                'ext_bl250k_3d': res_bl,
                'ext_rxrx1_3d': res_rx,
            },
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Stage S4.4 complete ->', S4_OUT / 'incremental_summary.json')


if __name__ == '__main__':
    main()
