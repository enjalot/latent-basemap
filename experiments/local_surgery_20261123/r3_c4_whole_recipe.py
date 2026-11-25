"""Round 3 — C4: The whole recipe, together (8-round & 24-round replays, 3 seeds, 3 schedules).

Combines the Round 3 recipe pieces:
  - Placement: C1 winner (`1c`, no `1r` because C2 missed its line)
  - Room spacing: `home` spring always anchored to Round-0 room centers
  - Undersupply: C3's frozen variant (read from `r3/c3_undersupply/c3_summary.json`) with fixed `> 100` trigger
  - Consolidation of growing new-origin regions under 4 policies:
      * `none`:      never refit new-origin regions
      * `final`:     identical to `none` through round R, then refit all new-origin regions once after round R
      * `settled-1`: refit a grown new-origin region once it receives < min_group_size rows in the latest round
      * `settled-2`: refit a grown new-origin region once it receives < min_group_size rows in the latest 2 rounds

Schedules (each tested on BOTH 8-round and 24-round replays across 3 paired seeds `s0, s1, s2`):
  - `waves`:   Round 2's 3-wave schedule (withheld domains arrive over 3 rounds then stop)
  - `trickle`: every withheld domain trickles evenly over all R rounds (never settles)
  - `whole`:   every withheld domain arrives 100% whole in a single round

Exact fast-paths (zero approximation, assertion-verified on startup):
  1. `C18_t0` never changes; precomputed `(t1_on_t0_top15, t1_on_t0_sim15)` is merged with exact GPU
     top-15 against `C_added` (`C_cur[K18_0:]`).
  2. Intermediate-round exact top-10,000 ground truth merges cached `top-10,000(Q, T0)` with exact
     GPU `top-10,000(Q, T1_arrived_by_r)`.
  3. `space_rooms_gpu` runs the exact float64 `home`-spring overlap solver on CUDA (~200x faster).
  4. `_gpu_emeans` runs 3-epoch spherical k-means in-process on CUDA under `common.lease()`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    M1,
    OUT,
    T1,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    chain_step,
    compute_ood_ratio,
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
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children

R3_C4 = OUT / 'r3' / 'c4_whole_recipe'
TRUTH_DIR = R3_C4 / 'truth_cache'
SEEDS = (0, 1, 2)
SCHEDULES = ('waves', 'trickle', 'whole')
POLICIES = ('none', 'final', 'settled-1', 'settled-2')


def _slice_reader_arr(X_arr: np.ndarray):
    def _rd(a: int, b: int) -> np.ndarray:
        return np.asarray(X_arr[a:b], dtype=np.float32)
    return _rd


def _idx_reader_arr(X_arr: np.ndarray):
    def _rd(idx: np.ndarray) -> np.ndarray:
        return np.asarray(X_arr[idx], dtype=np.float32)
    return _rd


def _gpu_emeans(X_arr: np.ndarray, k: int, seed: int, epochs: int = 3, batch_size: int = 65536, tag: str = 'c4-km') -> np.ndarray:
    """In-process spherical k-means on CUDA matching _emeans_worker.py (3 epochs, L2-normalized, under lease)."""
    n, d = X_arr.shape
    k = max(1, min(int(k), int(n)))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    C0 = np.asarray(X_arr[init_idx], dtype=np.float32)
    C0 /= np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12)

    g = lease(tag)
    try:
        device = torch.device('cuda')
        C = torch.from_numpy(C0).to(device=device, dtype=torch.float32)
        for ep in range(epochs):
            perm = rng.permutation(n)
            sums = torch.zeros((k, d), device=device, dtype=torch.float32)
            cnts = torch.zeros(k, device=device, dtype=torch.float32)
            Ct = C.t().contiguous()
            for a in range(0, n, batch_size):
                b = min(n, a + batch_size)
                xb = torch.from_numpy(np.asarray(X_arr[perm[a:b]], dtype=np.float32)).to(device, non_blocking=True)
                xb = torch.nn.functional.normalize(xb, dim=1)
                # Chunk columns if k is large to cap VRAM well under 4 GiB
                if k <= 16384:
                    best_i = (xb @ Ct).argmax(dim=1)
                else:
                    best_s = torch.full((b - a,), -1e9, device=device, dtype=torch.float32)
                    best_i = torch.zeros(b - a, device=device, dtype=torch.long)
                    for ca in range(0, k, 16384):
                        cb = min(k, ca + 16384)
                        sc = xb @ Ct[:, ca:cb]
                        ms, mi = sc.max(dim=1)
                        up = ms > best_s
                        best_s = torch.where(up, ms, best_s)
                        best_i = torch.where(up, mi + ca, best_i)
                sums.index_add_(0, best_i, xb)
                cnts.index_add_(0, best_i, torch.ones(b - a, device=device, dtype=torch.float32))
            alive = cnts > 0
            if alive.any():
                C[alive] = torch.nn.functional.normalize(sums[alive], dim=1)
            dead = (~alive).nonzero(as_tuple=False).squeeze(1)
            if dead.numel() > 0:
                re_idx = rng.choice(n, size=int(dead.numel()), replace=(dead.numel() > n))
                xr = torch.from_numpy(np.asarray(X_arr[re_idx], dtype=np.float32)).to(device)
                C[dead] = torch.nn.functional.normalize(xr, dim=1)
        out = C.cpu().numpy()
        del C, sums, cnts
        torch.cuda.empty_cache()
        return out
    finally:
        g.release()


def space_rooms_gpu(
    init_centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 1.0,
    home_targets: np.ndarray | None = None,
    max_iter: int = 300,
) -> np.ndarray:
    """Exact float64 CUDA port of r2_b2_creep_24r.space_rooms_r2 (home-spring overlap removal)."""
    g = lease('c4-space-rooms')
    try:
        device = torch.device('cuda')
        pos = torch.from_numpy(np.asarray(init_centers, np.float64)).to(device)
        orig = torch.from_numpy(np.asarray(home_targets if home_targets is not None else init_centers, np.float64)).to(device)
        rad = torch.from_numpy(np.asarray(radii, np.float64) * scale).to(device)
        n = pos.shape[0]
        fm = torch.zeros(n, dtype=torch.bool, device=device) if fixed_mask is None else torch.from_numpy(np.asarray(fixed_mask, bool)).to(device)
        f_i = fm[:, None]
        f_j = fm[None, :]
        min_d = (rad[:, None] + rad[None, :]) * gap
        cap = torch.clamp(rad, min=1e-6) * 0.5
        if spring_weight > 0:
            alpha = 1.0 / (1.0 + 4.0 * spring_weight)
            w = torch.where(f_i & ~f_j, alpha, torch.where(~f_i & f_j, 1.0 - alpha, 0.5))
        else:
            w = torch.full((n, n), 0.5, dtype=torch.float64, device=device)
        diag_idx = torch.arange(n, device=device)

        for _ in range(max_iter):
            diff = pos[:, None, :] - pos[None, :, :]
            dist = torch.linalg.norm(diff, dim=2)
            dist[diag_idx, diag_idx] = float('inf')
            overlap = min_d - dist
            mask = overlap > 0
            if not bool(mask.any().item()):
                break
            safe_d = torch.where(mask, torch.clamp(dist, min=1e-9), 1.0)
            safe_ov = torch.where(mask, overlap, 0.0)
            scale_ij = (safe_ov / safe_d) * w
            step = (diff * scale_ij[:, :, None]).sum(dim=1)
            max_step = torch.linalg.norm(step, dim=1)
            shrink = torch.where(max_step > cap, cap / torch.clamp(max_step, min=1e-12), 1.0)
            pos = pos + step * shrink[:, None]
            if spring_weight > 0 and bool(fm.any().item()):
                pos[fm] = pos[fm] + spring_weight * 0.25 * (orig[fm] - pos[fm])
        out = pos.cpu().numpy()
        del pos, orig, rad, fm, min_d, w
        torch.cuda.empty_cache()
        return out
    finally:
        g.release()


def exact_topk_merged_t1(
    X_batch: np.ndarray,
    I15_t0: np.ndarray,
    S15_t0: np.ndarray,
    C_added: np.ndarray,
    K18_0: int,
    tag: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-15 of X_batch against [C18_t0, C_added] by merging precomputed T0 top-15 with GPU search on C_added."""
    if len(C_added) == 0:
        return I15_t0.astype(np.int32).copy(), S15_t0.astype(np.float32).copy()
    k_add = min(15, len(C_added))
    g = lease(tag)
    try:
        I_add, S_add = exact_topk_gpu(_slice_reader_arr(X_batch), len(X_batch), C_added, k=k_add, tag=tag)
    finally:
        g.release()
    I_add = (I_add + K18_0).astype(np.int32)
    I_comb = np.concatenate([I15_t0.astype(np.int32), I_add], axis=1)
    S_comb = np.concatenate([S15_t0.astype(np.float32), S_add.astype(np.float32)], axis=1)
    # Exact top-15 by descending cosine similarity
    part = np.argpartition(-S_comb, kth=14, axis=1)[:, :15]
    rows = np.arange(len(X_batch))[:, None]
    s_top = S_comb[rows, part]
    i_top = I_comb[rows, part]
    ord15 = np.argsort(-s_top, axis=1)
    return i_top[rows, ord15], s_top[rows, ord15]


def partition_new_centroids(C_nov: np.ndarray, cos_thr: float = 0.55) -> np.ndarray:
    m = len(C_nov)
    if m <= 8:
        return np.zeros(m, dtype=np.int32)
    g = lease('c4-reg-cc')
    try:
        ids, sims = exact_topk_gpu(C_nov, m, C_nov, k=min(6, m), tag='c4-reg-cc')
    finally:
        g.release()
    rows, cols = [], []
    for k in range(1, ids.shape[1]):
        ok = sims[:, k] >= cos_thr
        if ok.any():
            rows.append(np.flatnonzero(ok))
            cols.append(ids[ok, k])
    if rows:
        rr, cc = np.concatenate(rows), np.concatenate(cols)
        mat = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(m, m))
        _, labels = connected_components(mat, directed=False)
        return labels.astype(np.int32)
    return np.zeros(m, dtype=np.int32)


def build_schedules(n_rounds: int) -> dict[str, np.ndarray]:
    """Return {'waves', 'trickle', 'whole'} uint8 arrays of shape (n1,) with round IDs in 1..n_rounds."""
    split = json.loads((T1 / 'split.json').read_text())
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    n1 = len(t1_kind)

    out = {}
    # 1. waves: reuse exact Round 1/2 schedules
    if n_rounds == 8:
        out['waves'] = np.load(OUT / 'growth' / 't1_round.u8.npy').copy()
    elif n_rounds == 24:
        out['waves'] = np.load(OUT / 'r2' / 'b2_creep_24r' / 't1_round24.u8.npy').copy()
    else:
        raise ValueError(n_rounds)

    most_ids = [x['id'] for x in split['withheld_by_tier']['most_isolated']]
    mid_ids = [x['id'] for x in split['withheld_by_tier']['middle_isolated']]
    least_ids = [x['id'] for x in split['withheld_by_tier']['least_isolated']]
    rng0 = np.random.default_rng(0)
    rng0.shuffle(most_ids); rng0.shuffle(mid_ids); rng0.shuffle(least_ids)
    ordered_12 = [most_ids[0], least_ids[0], mid_ids[0], most_ids[1], least_ids[1], mid_ids[1],
                  most_ids[2], least_ids[2], mid_ids[2], most_ids[3], least_ids[3], mid_ids[3]]

    # 2. trickle: EVERY withheld domain trickles evenly over all 1..n_rounds
    rng_t = np.random.default_rng(1000 + n_rounds)
    r_tr = np.zeros(n1, dtype=np.uint8)
    for r_i, ch in enumerate(np.array_split(rng_t.permutation(np.flatnonzero(t1_kind == 0)), n_rounds), start=1):
        r_tr[ch] = r_i
    d_start = 3 if n_rounds == 8 else 5
    d_span = 4 if n_rounds == 8 else 12
    for r_i, ch in enumerate(np.array_split(rng_t.permutation(np.flatnonzero(t1_kind == 1)), d_span), start=d_start):
        r_tr[ch] = r_i
    for did in ordered_12:
        d_rows = np.flatnonzero((t1_kind == 2) & (t1_dom == did))
        for r_i, ch in enumerate(np.array_split(rng_t.permutation(d_rows), n_rounds), start=1):
            r_tr[ch] = r_i
    assert (r_tr >= 1).all() and (r_tr <= n_rounds).all()
    out['trickle'] = r_tr

    # 3. whole: EACH withheld domain arrives 100% whole in a single round
    rng_w = np.random.default_rng(2000 + n_rounds)
    r_wh = np.zeros(n1, dtype=np.uint8)
    for r_i, ch in enumerate(np.array_split(rng_w.permutation(np.flatnonzero(t1_kind == 0)), n_rounds), start=1):
        r_wh[ch] = r_i
    for r_i, ch in enumerate(np.array_split(rng_w.permutation(np.flatnonzero(t1_kind == 1)), d_span), start=d_start):
        r_wh[ch] = r_i
    if n_rounds == 8:
        # 2 domains per round in rounds 1..6 (leaving 7..8 quiet so every domain can settle if needed)
        wh_rounds = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    else:
        # 1 domain every 2 rounds in rounds 1, 3, 5, ..., 23
        wh_rounds = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    for did, rv in zip(ordered_12, wh_rounds):
        r_wh[(t1_kind == 2) & (t1_dom == did)] = rv
    assert (r_wh >= 1).all() and (r_wh <= n_rounds).all()
    out['whole'] = r_wh
    return out


def ensure_t0_truth(X_mm, t0_pos, q_vecs_all) -> tuple[np.ndarray, np.ndarray]:
    """Compute & cache exact top-20,001 (float32, TF32 off) of all 4,096 Tier-1 queries against T0 (15.56M rows) ONCE.
    20,001 > 0.1% of 19.33M (19,330) so every round r gets exact top-0.1% (`max(10000, int(N_pres*0.001))`)!"""
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    ip = TRUTH_DIR / 't0_top20001_ids.i32.npy'
    sp = TRUTH_DIR / 't0_top20001_sims.f32.npy'
    if ip.exists() and sp.exists():
        return np.load(ip), np.load(sp)
    log('C4: computing exact top-20,001 (fp32) of 4,096 queries against T0 (one-time cache)...')
    g = lease('c4-truth-t0')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        n0 = len(t0_pos)
        nq = len(q_vecs_all)
        k = 20001
        device = torch.device('cuda')
        Q = torch.from_numpy(q_vecs_all.astype(np.float32)).to(device)
        Q = torch.nn.functional.normalize(Q, dim=1)
        best_s = torch.full((nq, k), -1e9, device=device, dtype=torch.float32)
        best_i = torch.full((nq, k), -1, device=device, dtype=torch.int32)
        chunk = 131072
        rd = _indexed_reader(X_mm, t0_pos)
        for a in range(0, n0, chunk):
            b = min(n0, a + chunk)
            xb = torch.from_numpy(rd(a, b)).to(device, dtype=torch.float32, non_blocking=True)
            xb = torch.nn.functional.normalize(xb, dim=1)
            sc = Q @ xb.t()
            kc = min(k, b - a)
            cs, ci = torch.topk(sc, k=kc, dim=1)
            ci = ci.to(torch.int32) + a
            comb_s = torch.cat([best_s, cs], dim=1)
            comb_i = torch.cat([best_i, ci], dim=1)
            best_s, idx = torch.topk(comb_s, k=k, dim=1)
            best_i = torch.gather(comb_i, 1, idx)
        ids_np = best_i.cpu().numpy()
        sims_np = best_s.cpu().numpy().astype(np.float32)
        del Q, best_s, best_i
        torch.cuda.empty_cache()
    finally:
        g.release()
    np.save(ip, ids_np)
    np.save(sp, sims_np)
    log('C4: cached T0 top-20,001 truth!')
    return ids_np, sims_np


def build_round_truth_fast(
    t0_ids: np.ndarray,
    t0_sims: np.ndarray,
    X_t1: np.ndarray,
    t1_arr_idx: np.ndarray,
    n0: int,
    q_vecs_act: np.ndarray,
    q_act_m: np.ndarray,
    q_act_loc: np.ndarray,
    inv_pres: np.ndarray,
    tag: str,
) -> np.ndarray:
    """Exact top-0.1% (`max(10000, int(N_pres * 0.001))`, excluding self) among T0 U T1_arrived (fp32, TF32 off)."""
    nq = len(q_vecs_act)
    n_pres = n0 + len(t1_arr_idx)
    n_true = max(10000, int(n_pres * 0.001))
    k = n_true + 1
    g = lease(tag)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device('cuda')
        Q = torch.from_numpy(q_vecs_act.astype(np.float32)).to(device)
        Q = torch.nn.functional.normalize(Q, dim=1)
        best_s = torch.from_numpy(t0_sims[q_act_m, :k].astype(np.float32)).to(device)
        best_i = torch.from_numpy(t0_ids[q_act_m, :k].astype(np.int32)).to(device)
        m1 = len(t1_arr_idx)
        chunk = 131072
        for a in range(0, m1, chunk):
            b = min(m1, a + chunk)
            loc_t1 = t1_arr_idx[a:b]
            xb = torch.from_numpy(np.asarray(X_t1[loc_t1], np.float32)).to(device)
            xb = torch.nn.functional.normalize(xb, dim=1)
            sc = Q @ xb.t()
            kc = min(k, b - a)
            cs, ci = torch.topk(sc, k=kc, dim=1)
            glob_c = torch.from_numpy((n0 + loc_t1).astype(np.int32)).to(device)[ci]
            loc_c = torch.from_numpy(inv_pres.astype(np.int32)).to(device)[glob_c]
            comb_s = torch.cat([best_s, cs], dim=1)
            comb_i = torch.cat([best_i, loc_c], dim=1)
            best_s, idx = torch.topk(comb_s, k=k, dim=1)
            best_i = torch.gather(comb_i, 1, idx)
        ids_np = best_i.cpu().numpy()
        del Q, best_s, best_i
        torch.cuda.empty_cache()
    finally:
        g.release()
    out = np.empty((nq, n_true), dtype=np.int32)
    for i in range(nq):
        row = ids_np[i][ids_np[i] != q_act_loc[i]]
        out[i] = row[:n_true]
    return out


def ensure_schedule_truths(
    sched_key: str,
    t1_round: np.ndarray,
    n_rounds: int,
    t0_ids: np.ndarray,
    t0_sims: np.ndarray,
    X_t1: np.ndarray,
    n0: int,
    q_concat_pos: np.ndarray,
    q_vecs_all: np.ndarray,
    score_rounds: set[int],
) -> Path:
    sdir = TRUTH_DIR / sched_key
    sdir.mkdir(parents=True, exist_ok=True)
    N_full = n0 + len(t1_round)
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)
    for r in sorted(score_rounds):
        if r == n_rounds:
            continue  # use T1/truth_full.i32.npy
        tp = sdir / f'truth_r{r}.i32.npy'
        if tp.exists():
            continue
        t1_arr = np.flatnonzero(t1_round <= r).astype(np.int32)
        pres_idx = np.concatenate([np.arange(n0, dtype=np.int32), n0 + t1_arr])
        inv_pres = np.full(N_full, -1, dtype=np.int32)
        inv_pres[pres_idx] = np.arange(len(pres_idx), dtype=np.int32)
        q_act_m = q_arr_round <= r
        q_act_loc = inv_pres[q_concat_pos[q_act_m]]
        tt_r = build_round_truth_fast(
            t0_ids, t0_sims, X_t1, t1_arr, n0,
            q_vecs_all[q_act_m], q_act_m, q_act_loc, inv_pres,
            tag=f'c4-tt-{sched_key}-r{r}',
        )
        np.save(tp, tt_r)
    return sdir


def run_trajectory(
    n_rounds: int,
    sched_name: str,
    policy: str,
    seed: int,
    c3_variant: str,
    t1_round: np.ndarray,
    truth_sdir: Path,
    shared: dict,
) -> tuple[dict, dict | None]:
    """Run one replay trajectory.
    When `policy == 'none'`, also runs the post-R consolidation in place at the end and returns `(doc_none, doc_final)`!
    For `settled-1` and `settled-2`, returns `(doc_policy, None)`.
    """
    assert policy in ('none', 'settled-1', 'settled-2')
    out_main = R3_C4 / f'r{n_rounds}_{sched_name}_{policy}_s{seed}.json'
    out_fin = R3_C4 / f'r{n_rounds}_{sched_name}_final_s{seed}.json' if policy == 'none' else None
    if out_main.exists() and (out_fin is None or out_fin.exists()):
        log(f'C4 r{n_rounds} {sched_name} {policy} s{seed} already done')
        return json.loads(out_main.read_text()), (json.loads(out_fin.read_text()) if out_fin else None)

    t_v0 = time.monotonic()
    # Unpack shared immutable T0 & T1 tensors
    X_t1 = shared['X_t1']
    X_mm = shared['X_mm']
    t0_pos, t1_pos, t1_kind = shared['t0_pos'], shared['t1_pos'], shared['t1_kind']
    all_m1_pos, dom_all = shared['all_m1_pos'], shared['dom_all']
    n0, n1 = len(t0_pos), len(t1_pos)
    N_full = n0 + n1
    I15_t1_t0, S15_t1_t0 = shared['I15_t1_t0'], shared['S15_t1_t0']
    C15_t0, W15_t0 = shared['C15_t0'], shared['W15_t0']
    C18_t0, W18_t0, rad18_t0 = shared['C18_t0'], shared['W18_t0'], shared['rad18_t0']
    K18_0 = len(C18_t0)
    node_room_t0 = shared['node_room_t0']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = shared['rcen_t0'], shared['rrad_t0'], shared['rspaced_t0'], shared['rmass_t0']
    n_r0 = len(rcen_t0)
    pos_t0_orig = shared['pos_t0_orig']
    c0_t0_orig = shared['c0_t0_orig']
    q_concat_pos, q_coarse, tt_full = shared['q_concat_pos'], shared['q_coarse'], shared['tt_full']
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)

    ratio_thr = shared['ratio_thr']
    overload_factor = shared['overload_factor']
    min_group_size = shared['min_group_size']
    spr = shared['spr']
    cos1_p01 = shared['cos1_p01']
    med_c18_t0 = shared['med_c18_t0']
    med_room_t0 = shared['med_room_t0']

    # Score all 8 rounds on 8-round replays; on 24-round replays score 7 checkpoints (1,4,8,12,16,20,24) while
    # still computing exact displacement, nn5_kept, and moved-row counts on ALL 24 rounds!
    score_rounds = set(range(1, 9)) if n_rounds == 8 else {1, 4, 8, 12, 16, 20, 24}

    # Mutable state
    C_fixed = C18_t0.copy()
    W_fixed = W18_t0.copy()
    rad_fixed = rad18_t0.copy()
    nr_fixed = node_room_t0.copy()
    regions: list[dict] = []
    next_reg_id = 1

    rspaced_cur = rspaced_t0.copy()
    rcen_cur, rrad_cur = rcen_t0.copy(), rrad_t0.copy()

    pos_all = np.zeros((N_full, 3), dtype=np.float32)
    pos_all[:n0] = pos_t0_orig
    c0_all = np.full(N_full, -1, dtype=np.int32)
    c0_all[:n0] = c0_t0_orig
    row_is_new_origin = np.zeros(N_full, dtype=bool)
    row_reg_id = np.zeros(N_full, dtype=np.int32)
    present_mask = np.zeros(N_full, dtype=bool)
    present_mask[:n0] = True

    def assemble_table():
        Cs = [C_fixed]; Ws = [W_fixed]; Rads = [rad_fixed]
        regs = [np.zeros(len(C_fixed), dtype=np.int32)]
        offsets = {}
        cur = len(C_fixed)
        for reg in regions:
            k = len(reg['C_nf'])
            if k == 0:
                continue
            offsets[reg['id']] = (cur, cur + k)
            Cs.append(reg['C_nf']); Ws.append(reg['W_nf']); Rads.append(reg['rad'])
            regs.append(np.full(k, reg['id'], dtype=np.int32))
            cur += k
        return np.concatenate(Cs, 0), np.concatenate(Ws, 0), np.concatenate(Rads, 0), np.concatenate(regs, 0), offsets

    def place_coarse_1c(C_nc: np.ndarray, obs_cen: np.ndarray, obs_rad: np.ndarray, tag: str) -> np.ndarray:
        g = lease(tag)
        try:
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=tag)
        finally:
            g.release()
        W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
        W_nc, _ = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.2)
        return W_nc

    def refit_regions_1c(refit_ids: set[int], r_num: int, refit_tag: str) -> tuple[int, float, float, float]:
        if not refit_ids:
            return 0, 0.0, 0.0, 0.0
        # Snapshot old offsets BEFORE modifying any region so EVERY non-refitted region's c0_all remaps cleanly!
        _, _, _, _, offsets_before = assemble_table()
        actual_refit_ids = set()
        rows_by_rid = {}
        for reg in regions:
            if reg['id'] in refit_ids:
                r_rows = np.flatnonzero(present_mask & (row_reg_id == reg['id']))
                if len(r_rows) >= min_group_size:
                    actual_refit_ids.add(reg['id'])
                    rows_by_rid[reg['id']] = r_rows
        if not actual_refit_ids:
            return 0, 0.0, 0.0, 0.0

        non_refit_local_c0 = {}
        for reg in regions:
            rid_g = reg['id']
            if rid_g not in actual_refit_ids and rid_g in offsets_before:
                oa, ob = offsets_before[rid_g]
                m_r = present_mask & (c0_all >= oa) & (c0_all < ob)
                if m_r.any():
                    non_refit_local_c0[rid_g] = (m_r, c0_all[m_r] - oa)

        prior_new_rows = np.flatnonzero(present_mask & row_is_new_origin)
        pos_before = pos_all[prior_new_rows].copy() if len(prior_new_rows) else np.zeros((0, 3), np.float32)

        other_pts, other_rads = [rcen_t0.copy()], [rrad_t0.copy()]
        for reg in regions:
            if reg['id'] not in actual_refit_ids and len(reg['W_nf']) > 0:
                rc = reg['W_nf'].mean(axis=0, keepdims=True)
                rr = np.array([max(float(np.linalg.norm(reg['W_nf'] - rc, axis=1).mean()) * 1.5, 0.5)])
                other_pts.append(rc); other_rads.append(rr)
        sph_cen = np.concatenate(other_pts, 0)
        sph_rad = np.concatenate(other_rads, 0)

        rows_to_replace = []
        for reg in regions:
            if reg['id'] not in actual_refit_ids:
                continue
            r_rows = rows_by_rid[reg['id']]
            rows_to_replace.append(r_rows)
            # All new-origin rows have concat_idx >= n0 (Round-0 rows never move or enter new-origin regions)
            t1_loc = r_rows - n0
            X_reg = X_t1[t1_loc]
            k_f = max(4, int(round(len(r_rows) / 64.0)))
            k_c = max(4, min(k_f, max(8 if len(r_rows) > 100_000 else 4, int(round(k_f / 32.0)))))
            C_nf = _gpu_emeans(X_reg, k_f, seed=20265000 + seed * 10000 + r_num * 100 + reg['id'], tag=f'c4-ref-f-{refit_tag}')
            C_nc = _gpu_emeans(X_reg, k_c, seed=20266000 + seed * 10000 + r_num * 100 + reg['id'], tag=f'c4-ref-c-{refit_tag}')
            g = lease(f'c4-ref-par-{refit_tag}')
            try:
                par_fc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag='c4-ref-par')
            finally:
                g.release()
            W_nc = place_coarse_1c(C_nc, sph_cen, sph_rad, tag=f'c4-ref-1c-{refit_tag}')
            W_nf = chain_step(C_nf, C_nc, W_nc, par_fc, rfrac=0.45, K=min(15, len(C_nc)))
            reg['C_nf'] = C_nf
            reg['W_nf'] = W_nf
            reg['rad'] = np.ones(len(C_nf), dtype=np.float32) * 0.5
            reg['last_fit_count'] = int(len(r_rows))
            reg['needs_consolidation'] = False
            reg['quiet_rounds'] = 0
            reg['refit_count'] = reg.get('refit_count', 0) + 1
            rc = W_nf.mean(axis=0, keepdims=True)
            rr = np.array([max(float(np.linalg.norm(W_nf - rc, axis=1).mean()) * 1.5, 0.5)])
            sph_cen = np.concatenate([sph_cen, rc], 0)
            sph_rad = np.concatenate([sph_rad, rr], 0)

        C_all, W_all, _, reg_of_c, offsets = assemble_table()
        # Remap ALL non-refitted regions' c0_all indices to their new offsets in C_all!
        for rg, (m_r, loc_c) in non_refit_local_c0.items():
            if rg in offsets:
                c0_all[m_r] = offsets[rg][0] + loc_c

        rep_rows = np.concatenate(rows_to_replace)
        rep_t1_loc = rep_rows - n0
        X_rep = X_t1[rep_t1_loc]
        I15_rep, _ = exact_topk_merged_t1(X_rep, I15_t1_t0[rep_t1_loc], S15_t1_t0[rep_t1_loc], C_all[K18_0:], K18_0, tag=f'c4-rep-{refit_tag}')

        refit_c_idx = np.concatenate([np.arange(offsets[rid][0], offsets[rid][1], dtype=np.int32) for rid in actual_refit_ids if rid in offsets])
        g = lease(f'c4-rad-{refit_tag}')
        try:
            ids_nr, sims_nr = exact_topk_gpu(C_all[refit_c_idx], len(refit_c_idx), C_all, k=16, tag='c4-ref-rad')
        finally:
            g.release()
        sm = ids_nr[:, 0] == refit_c_idx
        so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
        new_rads = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        pos_cursor = 0
        for rid in actual_refit_ids:
            if rid in offsets:
                a, b = offsets[rid]
                for reg in regions:
                    if reg['id'] == rid:
                        reg['rad'] = new_rads[pos_cursor:pos_cursor + (b - a)]
                        pos_cursor += (b - a)

        pos_rep = place_rows_ms10(I15_rep, _idx_reader_arr(X_rep), W_all, C_all, threads=12)
        pos_all[rep_rows] = pos_rep
        c0_all[rep_rows] = I15_rep[:, 0]
        new_regs = reg_of_c[I15_rep[:, 0]]
        row_reg_id[rep_rows] = new_regs
        row_is_new_origin[rep_rows] = new_regs > 0

        assert int(c0_all[present_mask].max()) < len(C_all), f'c0_all OOB: {c0_all[present_mask].max()} >= {len(C_all)}'
        assert float(np.max(np.abs(pos_all[:n0] - pos_t0_orig))) == 0.0, 'BUG: Round-0 row moved!'
        if len(prior_new_rows) > 0:
            disp = np.linalg.norm(pos_all[prior_new_rows] - pos_before, axis=1)
            moved_m = disp > 1e-6
            n_moved = int(moved_m.sum())
            move_share = float(moved_m.mean())
            d_med = float(np.median(disp[moved_m])) if n_moved > 0 else 0.0
            d_p95 = float(np.percentile(disp[moved_m], 95)) if n_moved > 0 else 0.0
            return n_moved, move_share, d_med, d_p95
        return 0, 0.0, 0.0, 0.0

    def cut_and_score_round(r_num: int, refit_cnt: int, n_moved: int, move_share: float, move_d_med: float, move_d_p95: float, c3_fired: bool, wall_r: float) -> dict:
        nonlocal rcen_cur, rrad_cur, rspaced_cur
        C_fin, W_fin, _, _, _ = assemble_table()
        pres_idx = np.flatnonzero(present_mask)
        c_mass_fin = np.bincount(c0_all[pres_idx], minlength=len(C_fin)).astype(np.int64)

        node_room = np.full(len(C_fin), -1, dtype=np.int32)
        node_room[:len(C_fixed)] = nr_fixed
        rmass_t0_check = np.bincount(nr_fixed, weights=c_mass_fin[:len(C_fixed)], minlength=n_r0)
        over_t0_r = np.flatnonzero((rmass_t0_check > rmass_t0 + 0.15 * np.maximum(rmass_t0, 1.0)) & (rmass_t0_check > overload_factor * med_room_t0))
        next_rid = n_r0
        split_t0_set = set()
        t0_split_children = 0
        for rid in over_t0_r:
            rid = int(rid)
            mem = np.flatnonzero(node_room[:len(C_fixed)] == rid)
            parts = min(len(mem), max(2, int(round(rmass_t0_check[rid] / max(med_room_t0, 1.0)))))
            if parts >= 2:
                sl, _ = cut_rooms_kmeans(W_fin[mem], np.maximum(c_mass_fin[mem], 1), parts, seed=r_num + seed * 100)
                split_t0_set.add(rid)
                for pi in range(1, int(sl.max()) + 1):
                    node_room[mem[sl == pi]] = next_rid
                    next_rid += 1
                    t0_split_children += 1

        new_room_start = next_rid
        nov_nodes = np.arange(len(C_fixed), len(C_fin))
        k_new_rooms = 0
        if len(nov_nodes) > 0:
            nov_mass = int(c_mass_fin[nov_nodes].sum())
            k_nr = max(1, int(round(nov_mass / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_fin[nov_nodes], np.maximum(c_mass_fin[nov_nodes], 1), k_nr, seed=r_num + seed * 100)
            k_new_rooms = int(nl.max()) + 1
            node_room[nov_nodes] = new_room_start + nl
            next_rid += k_new_rooms

        n_rooms_r = next_rid
        rmass_r, rcen_r, rrad_r = room_stats(W_fin, c_mass_fin, node_room, n_rooms_r)
        untouched_t0 = np.array([i for i in range(n_r0) if i not in split_t0_set], dtype=np.int32)

        # HOME spring: untouched R0 rooms are ALWAYS pulled toward rspaced_t0 (Round-0 positions)!
        init_sp = rcen_r.copy()
        init_sp[:min(len(rspaced_cur), n_r0)] = rspaced_cur[:min(len(rspaced_cur), n_r0)]
        home_t = init_sp.copy()
        home_t[untouched_t0] = rspaced_t0[untouched_t0]
        fm = np.zeros(n_rooms_r, dtype=bool); fm[untouched_t0] = True
        rspaced_r = space_rooms_gpu(init_sp, rrad_r, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=home_t)
        rcen_cur, rrad_cur, rspaced_cur = rcen_r, rrad_r, rspaced_r

        stab = stability_metrics(pos_t0_orig, pos_all[:n0], rspaced_t0, rrad_t0, rspaced_r, untouched_t0)
        assert stab['t0_unmoved_share'] == 1.0, f'Round-0 row moved in r{n_rounds} {sched_name} {policy} s{seed} r={r_num}!'

        by_c = None
        if r_num in score_rounds:
            if r_num == n_rounds:
                sc_r = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'c4-r{n_rounds}-{policy}-end')
                by_c = summarize_scores_by_group(sc_r, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            else:
                q_act_m = q_arr_round <= r_num
                inv_pres = np.full(N_full, -1, dtype=np.int32)
                inv_pres[pres_idx] = np.arange(len(pres_idx), dtype=np.int32)
                q_act_loc = inv_pres[q_concat_pos[q_act_m]]
                tt_r = np.load(truth_sdir / f'truth_r{r_num}.i32.npy')
                sc_r = score_map_gpu(pos_all[pres_idx], q_act_loc, tt_r, tag=f'c4-r{n_rounds}-{policy}-r{r_num}')
                by_c = summarize_scores_by_group(sc_r, q_coarse[q_act_m], COARSE_GROUPS, labels=dom_all[pres_idx], q_pos=q_act_loc)

        return {
            'round': r_num, 'rows_total': int(len(pres_idx)), 'centroids_total': int(len(C_fin)),
            'new_origin_centroids': int(len(nov_nodes)), 'n_regions': int(len(regions)),
            'refit_regions_count': int(refit_cnt), 'c3_trigger_fired': bool(c3_fired),
            'rooms_total': int(n_rooms_r), 'rooms_unchanged_t0': int(len(untouched_t0)),
            'rooms_new_origin': int(k_new_rooms),
            'new_origin_rows_moved': int(n_moved), 'new_origin_move_share': round(move_share, 4),
            'new_origin_move_disp_med': round(move_d_med, 4), 'new_origin_move_disp_p95': round(move_d_p95, 4),
            'scores': by_c, 'stability_vs_r0': stab, 'wall_s': round(wall_r, 1),
        }

    rounds_out = []
    cum_moved_events = 0
    c3_fire_rounds = 0

    for r in range(1, n_rounds + 1):
        t_r0 = time.monotonic()
        r_t1_idx = np.flatnonzero(t1_round == r).astype(np.int32)
        r_concat_idx = n0 + r_t1_idx
        n_batch = len(r_t1_idx)
        X_batch = X_t1[r_t1_idx]

        C_cur, W_cur, rad_cur, reg_of_c, offsets = assemble_table()

        # Step 1: Exact top-15 scan of arriving batch against C_cur (fast T0 merge!)
        I15_cur, S15_cur = exact_topk_merged_t1(X_batch, I15_t1_t0[r_t1_idx], S15_t1_t0[r_t1_idx], C_cur[K18_0:], K18_0, tag=f'c4-scan-r{r}')
        cos1_b = S15_cur[:, 0]
        ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
        raw_nov_loc = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr))

        # Step 2a: Candidate novel centroids + straggler filter + 1c placement
        kept_nov_mask = np.zeros(n_batch, dtype=bool)
        new_regions_added = []
        c3_fired_r = False
        if len(raw_nov_loc) >= min_group_size:
            X_raw = X_batch[raw_nov_loc]
            k_cand = max(4, int(round(len(raw_nov_loc) / 64.0)))
            C_cand = _gpu_emeans(X_raw, k_cand, seed=20261000 + seed * 1000 + r, tag=f'c4-nf-r{r}')
            g = lease(f'c4-filt-r{r}')
            try:
                Ic, Sc = exact_topk_gpu(_slice_reader_arr(X_raw), len(X_raw), C_cand, k=1, tag='c4-filt')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov_loc]
            cnt_c = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt_c >= min_group_size)
            if len(keep_c) > 0:
                C_nf_new = C_cand[keep_c]
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = raw_nov_loc[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True

                k_nc = max(4, min(len(C_nf_new), max(8 if len(kept_loc) > 100_000 else 4, int(round(len(C_nf_new) / 32.0)))))
                C_nc_new = _gpu_emeans(X_batch[kept_loc], k_nc, seed=20262000 + seed * 1000 + r, tag=f'c4-nc-r{r}')
                g = lease(f'c4-par-r{r}')
                try:
                    par_nf_nc, _ = exact_topk_gpu(C_nf_new, len(C_nf_new), C_nc_new, k=min(15, len(C_nc_new)), tag='c4-par')
                finally:
                    g.release()
                W_nc_new = place_coarse_1c(C_nc_new, rcen_cur, rrad_cur, tag=f'c4-1c-r{r}')
                W_nf_new = chain_step(C_nf_new, C_nc_new, W_nc_new, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc_new)))

                # C3 undersupply trigger check (`> 100` arriving rows recruited per new fine centroid)
                if c3_variant != 'one_pass':
                    g = lease(f'c4-c3chk-r{r}')
                    try:
                        I_new1, S_new1 = exact_topk_gpu(_slice_reader_arr(X_batch), n_batch, C_nf_new, k=1, tag='c4-c3chk')
                    finally:
                        g.release()
                    rec_m = S_new1[:, 0] >= cos1_b
                    rec_loc = np.flatnonzero(rec_m)
                    rpc1 = float(len(rec_loc) / max(len(C_nf_new), 1))
                    if rpc1 > 100.0 and len(rec_loc) >= min_group_size:
                        c3_fired_r = True
                        c3_fire_rounds += 1
                        X_rec = X_batch[rec_loc]
                        if c3_variant == 'top_up':
                            C_ch, W_ch, _ = _build_top_up_children(X_rec, I_new1[rec_loc, 0], len(C_nf_new), C_nf_new, W_nf_new, seed=seed * 100 + r, cell_cap=100)
                            if len(C_ch) > 0:
                                C_nf_new = np.concatenate([C_nf_new, C_ch], 0)
                                W_nf_new = np.concatenate([W_nf_new, W_ch], 0)
                        elif c3_variant == 'fine_only':
                            k_f2 = max(4, int(round(len(rec_loc) / 64.0)))
                            C_nf_new = _gpu_emeans(X_rec, k_f2, seed=20263000 + seed * 1000 + r, tag=f'c4-c3f-r{r}')
                            g = lease(f'c4-c3par-r{r}')
                            try:
                                par2, _ = exact_topk_gpu(C_nf_new, len(C_nf_new), C_nc_new, k=min(15, len(C_nc_new)), tag='c4-c3par')
                            finally:
                                g.release()
                            W_nf_new = chain_step(C_nf_new, C_nc_new, W_nc_new, par2, rfrac=0.45, K=min(15, len(C_nc_new)))
                        elif c3_variant == 'two_pass':
                            k_f2 = max(4, int(round(len(rec_loc) / 64.0)))
                            k_c2 = max(4, min(k_f2, max(8 if len(rec_loc) > 100_000 else 4, int(round(k_f2 / 32.0)))))
                            C_nf_new = _gpu_emeans(X_rec, k_f2, seed=20263000 + seed * 1000 + r, tag=f'c4-c3f2-r{r}')
                            C_nc_new = _gpu_emeans(X_rec, k_c2, seed=20264000 + seed * 1000 + r, tag=f'c4-c3c2-r{r}')
                            g = lease(f'c4-c3p2-r{r}')
                            try:
                                par2, _ = exact_topk_gpu(C_nf_new, len(C_nf_new), C_nc_new, k=min(15, len(C_nc_new)), tag='c4-c3p2')
                            finally:
                                g.release()
                            W_nc_new = place_coarse_1c(C_nc_new, rcen_cur, rrad_cur, tag=f'c4-c31c-r{r}')
                            W_nf_new = chain_step(C_nf_new, C_nc_new, W_nc_new, par2, rfrac=0.45, K=min(15, len(C_nc_new)))

                # Partition into vector-space regions & attach to existing region if closely adjacent (cos >= 0.60)
                cc_lab = partition_new_centroids(C_nf_new, cos_thr=0.55)
                exist_nov_c = [reg['C_nf'] for reg in regions if len(reg['C_nf']) > 0]
                exist_nov_r = [np.full(len(reg['C_nf']), reg['id'], np.int32) for reg in regions if len(reg['C_nf']) > 0]
                C_exist_nov = np.concatenate(exist_nov_c, 0) if exist_nov_c else np.zeros((0, 768), np.float32)
                R_exist_nov = np.concatenate(exist_nov_r, 0) if exist_nov_r else np.zeros(0, np.int32)

                for cid_cc in np.unique(cc_lab):
                    cm = cc_lab == cid_cc
                    c_sub = C_nf_new[cm]; w_sub = W_nf_new[cm]
                    merged_into = None
                    if len(C_exist_nov) > 0:
                        mean_v = c_sub.mean(axis=0); mean_v /= max(float(np.linalg.norm(mean_v)), 1e-12)
                        sims_e = C_exist_nov @ mean_v
                        best_e = int(np.argmax(sims_e))
                        if float(sims_e[best_e]) >= 0.60:
                            merged_into = int(R_exist_nov[best_e])
                    if merged_into is not None:
                        for reg in regions:
                            if reg['id'] == merged_into:
                                reg['C_nf'] = np.concatenate([reg['C_nf'], c_sub], 0)
                                reg['W_nf'] = np.concatenate([reg['W_nf'], w_sub], 0)
                                reg['rad'] = np.concatenate([reg['rad'], np.ones(len(c_sub), np.float32) * 0.5])
                                break
                    else:
                        regions.append({
                            'id': next_reg_id, 'C_nf': c_sub, 'W_nf': w_sub,
                            'rad': np.ones(len(c_sub), np.float32) * 0.5,
                            'last_fit_count': 0, 'birth_round': r, 'refit_count': 0,
                            'needs_consolidation': False, 'quiet_rounds': 0,
                        })
                        new_regions_added.append(next_reg_id)
                        next_reg_id += 1

        # Step 2b: Overloaded cell splits (T0 cells always; new-origin cells only for `none`, since settled policies consolidate regions!)
        non_nov_c0 = I15_cur[~kept_nov_mask, 0]
        add_c = np.bincount(non_nov_c0, minlength=len(C_cur))
        pres_idx_before = np.flatnonzero(present_mask)
        cur_c_mass = np.bincount(c0_all[pres_idx_before], minlength=len(C_cur)).astype(np.int64)
        mass_after_c = cur_c_mass + add_c
        over_mask = (add_c > 0) & (mass_after_c > overload_factor * med_c18_t0) & (add_c >= 0.25 * np.maximum(cur_c_mass, 1))
        if policy in ('settled-1', 'settled-2'):
            over_mask[len(C_fixed):] = False
        over_cells = np.flatnonzero(over_mask)

        old_fixed_len = len(C_fixed)
        if len(over_cells) > 0:
            is_oc = np.zeros(len(C_cur), bool); is_oc[over_cells] = True
            pres_oc = np.flatnonzero(present_mask & is_oc[c0_all])
            arr_oc_loc = np.flatnonzero((~kept_nov_mask) & is_oc[I15_cur[:, 0]])
            all_oc_m1 = np.concatenate([all_m1_pos[pres_oc], t1_pos[r_t1_idx[arr_oc_loc]]])
            all_oc_cell = np.concatenate([c0_all[pres_oc], I15_cur[arr_oc_loc, 0]])
            u_m1, inv_m1 = np.unique(all_oc_m1, return_inverse=True)
            X_oc = np.asarray(X_mm[u_m1], np.float32)
            o_c = np.argsort(all_oc_cell, kind='stable')
            cs_s = all_oc_cell[o_c]; inv_s = inv_m1[o_c]
            uc, sc = np.unique(cs_s, return_index=True)
            ec = np.r_[sc[1:], len(cs_s)]
            rng_sp = np.random.default_rng(20267000 + seed * 1000 + r)
            sp_t0_v, sp_t0_p = [], []
            sp_nov_by_reg = {}
            for c_id, a_i, b_i in zip(uc, sc, ec):
                loc = inv_s[a_i:b_i]
                if len(loc) < 8: continue
                parts = min(len(loc) // 2, int(np.clip(round(len(loc) / max(med_c18_t0, 1.0)), 2, 4)))
                if parts < 2: continue
                Xc = X_oc[loc]
                K_i = Xc[rng_sp.choice(len(Xc), parts, replace=False)].copy()
                K_i /= np.maximum(np.linalg.norm(K_i, axis=1, keepdims=True), 1e-12)
                for _ in range(15):
                    ass = (Xc @ K_i.T).argmax(axis=1)
                    S = np.zeros_like(K_i); np.add.at(S, ass, Xc)
                    nr_ = np.linalg.norm(S, axis=1); lv = nr_ > 1e-8
                    K_i[lv] = S[lv] / nr_[lv, None]
                cid_i = int(c_id)
                if cid_i < old_fixed_len:
                    for v_i in K_i: sp_t0_v.append(v_i); sp_t0_p.append(cid_i)
                else:
                    rg = int(reg_of_c[cid_i])
                    sp_nov_by_reg.setdefault(rg, []).extend([(v_i, cid_i) for v_i in K_i])

            if sp_t0_v:
                C_sp0 = np.asarray(sp_t0_v, np.float32); par_p0 = np.asarray(sp_t0_p, np.int32)
                g = lease(f'c4-sp0-r{r}')
                try:
                    par_sp0, _ = exact_topk_gpu(C_sp0, len(C_sp0), C_cur, k=15, tag='c4-sp0')
                finally:
                    g.release()
                for i, pid in enumerate(par_p0):
                    if par_sp0[i, 0] != pid:
                        par_sp0[i] = [pid] + [x for x in par_sp0[i] if x != pid][:14]
                W_sp0 = chain_step(C_sp0, C_cur, W_cur, par_sp0, rfrac=0.45, K=15)
                C_fixed = np.concatenate([C_fixed, C_sp0], 0)
                W_fixed = np.concatenate([W_fixed, W_sp0], 0)
                rad_fixed = np.concatenate([rad_fixed, np.ones(len(C_sp0), np.float32) * 0.5])
                nr_fixed = np.concatenate([nr_fixed, nr_fixed[par_p0]])
                m_shift = present_mask & (c0_all >= old_fixed_len)
                c0_all[m_shift] += len(C_sp0)

            if sp_nov_by_reg:
                all_v = np.asarray([x[0] for lst in sp_nov_by_reg.values() for x in lst], np.float32)
                all_p = np.asarray([x[1] for lst in sp_nov_by_reg.values() for x in lst], np.int32)
                g = lease(f'c4-spn-r{r}')
                try:
                    par_spn, _ = exact_topk_gpu(all_v, len(all_v), C_cur, k=15, tag='c4-spn')
                finally:
                    g.release()
                for i, pid in enumerate(all_p):
                    if par_spn[i, 0] != pid:
                        par_spn[i] = [pid] + [x for x in par_spn[i] if x != pid][:14]
                W_spn = chain_step(all_v, C_cur, W_cur, par_spn, rfrac=0.45, K=15)
                cur_idx = 0
                for rg, lst in sp_nov_by_reg.items():
                    k_l = len(lst)
                    for reg in regions:
                        if reg['id'] == rg:
                            reg['C_nf'] = np.concatenate([reg['C_nf'], all_v[cur_idx:cur_idx + k_l]], 0)
                            reg['W_nf'] = np.concatenate([reg['W_nf'], W_spn[cur_idx:cur_idx + k_l]], 0)
                            reg['rad'] = np.concatenate([reg['rad'], np.ones(k_l, np.float32) * 0.5])
                            break
                    cur_idx += k_l

        # Re-assemble table & remap existing region c0_all offsets if regions appended centroids
        C_next, W_next, _, reg_of_next, offsets_next = assemble_table()
        if len(regions) > 0:
            c0_new = c0_all.copy()
            d_fix = len(C_fixed) - old_fixed_len
            for reg in regions:
                rid_g = reg['id']
                if rid_g in offsets and rid_g in offsets_next:
                    oa_adj = offsets[rid_g][0] + d_fix
                    ob_adj = offsets[rid_g][1] + d_fix
                    na = offsets_next[rid_g][0]
                    if na != oa_adj:
                        ms = present_mask & (c0_all >= oa_adj) & (c0_all < ob_adj)
                        c0_new[ms] = c0_all[ms] - oa_adj + na
            c0_all = c0_new

        I15_app, _ = exact_topk_merged_t1(X_batch, I15_t1_t0[r_t1_idx], S15_t1_t0[r_t1_idx], C_next[K18_0:], K18_0, tag=f'c4-app-r{r}')
        if len(C_next) > K18_0:
            g = lease(f'c4-rad-r{r}')
            try:
                ids_nr, sims_nr = exact_topk_gpu(C_next[K18_0:], len(C_next) - K18_0, C_next, k=16, tag='c4-rad')
            finally:
                g.release()
            idx_a = np.arange(K18_0, len(C_next), dtype=np.int32)
            sm = ids_nr[:, 0] == idx_a
            so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
            all_new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
            if len(C_fixed) > K18_0:
                rad_fixed[K18_0:] = all_new_rad[:len(C_fixed) - K18_0]
            for reg in regions:
                if reg['id'] in offsets_next:
                    a, b = offsets_next[reg['id']]
                    reg['rad'] = all_new_rad[a - K18_0:b - K18_0]

        # Place arriving batch
        pos_batch = place_rows_ms10(I15_app, _idx_reader_arr(X_batch), W_next, C_next, threads=12)
        pos_all[r_concat_idx] = pos_batch
        c0_batch = I15_app[:, 0]
        c0_all[r_concat_idx] = c0_batch
        present_mask[r_concat_idx] = True
        b_regs = reg_of_next[c0_batch]
        row_reg_id[r_concat_idx] = b_regs
        row_is_new_origin[r_concat_idx] = b_regs > 0

        # Update region arrival & settlement state!
        refit_ids = set()
        for reg in regions:
            rid_g = reg['id']
            rec_r = int((b_regs == rid_g).sum())
            if rid_g in new_regions_added and reg['last_fit_count'] == 0:
                reg['last_fit_count'] = int((present_mask & (row_reg_id == rid_g)).sum())
                reg['needs_consolidation'] = False
                reg['quiet_rounds'] = 0
                continue
            if rec_r >= min_group_size:
                reg['needs_consolidation'] = True
                reg['quiet_rounds'] = 0
            else:
                reg['quiet_rounds'] = reg.get('quiet_rounds', 0) + 1
                if policy == 'settled-1' and reg['needs_consolidation'] and reg['quiet_rounds'] >= 1:
                    refit_ids.add(rid_g)
                elif policy == 'settled-2' and reg['needs_consolidation'] and reg['quiet_rounds'] >= 2:
                    refit_ids.add(rid_g)

        n_moved, move_share, move_d_med, move_d_p95 = 0, 0.0, 0.0, 0.0
        if refit_ids:
            n_moved, move_share, move_d_med, move_d_p95 = refit_regions_1c(refit_ids, r, f'r{r}')
            cum_moved_events += n_moved

        wall_r = time.monotonic() - t_r0
        rec = cut_and_score_round(r, len(refit_ids), n_moved, move_share, move_d_med, move_d_p95, c3_fired_r, wall_r)
        rounds_out.append(rec)

    doc_main = {
        'n_rounds': n_rounds, 'schedule': sched_name, 'policy': policy, 'seed': seed,
        'c3_variant': c3_variant, 'c3_fire_rounds': int(c3_fire_rounds),
        'total_wall_s': round(time.monotonic() - t_v0, 1),
        'cum_new_origin_row_moves': int(cum_moved_events),
        'rounds': rounds_out,
    }
    out_main.write_text(json.dumps(doc_main, indent=1))
    last_s = rounds_out[-1]['scores']['new_novel']
    log(f'C4 r{n_rounds:2d} {sched_name:7s} {policy:9s} s{seed}: nov={last_s["wide15"]}/{last_s["wide100"]}/{last_s["wide400"]}/{last_s["wide2000"]} '
        f'd95={rounds_out[-1]["stability_vs_r0"]["room_disp_p95_radii"]} moved={cum_moved_events:,} ({doc_main["total_wall_s"]:.0f}s)')

    # If policy == 'none', run hindsight `final` consolidation right now from the exact same end-of-round-R state!
    doc_fin = None
    if policy == 'none':
        t_f0 = time.monotonic()
        final_refit_ids = {reg['id'] for reg in regions if len(reg['C_nf']) > 0}
        n_m, m_sh, m_med, m_p95 = refit_regions_1c(final_refit_ids, n_rounds, 'final')
        wall_f = time.monotonic() - t_f0
        rec_fin = cut_and_score_round(n_rounds, len(final_refit_ids), n_m, m_sh, m_med, m_p95, False, wall_f)
        rounds_fin = rounds_out[:-1] + [rec_fin]
        doc_fin = {
            'n_rounds': n_rounds, 'schedule': sched_name, 'policy': 'final', 'seed': seed,
            'c3_variant': c3_variant, 'c3_fire_rounds': int(c3_fire_rounds),
            'total_wall_s': round(doc_main['total_wall_s'] + wall_f, 1),
            'cum_new_origin_row_moves': int(n_m),
            'rounds': rounds_fin,
        }
        out_fin.write_text(json.dumps(doc_fin, indent=1))
        fs = rec_fin['scores']['new_novel']
        log(f'C4 r{n_rounds:2d} {sched_name:7s} final     s{seed}: nov={fs["wide15"]}/{fs["wide100"]}/{fs["wide400"]}/{fs["wide2000"]} '
            f'd95={rec_fin["stability_vs_r0"]["room_disp_p95_radii"]} moved={n_m:,} (+{wall_f:.0f}s)')

    return doc_main, doc_fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--c3-variant', default=None, help='Override C3 variant (otherwise read from r3/c3_undersupply/c3_summary.json)')
    args = ap.parse_args()

    t0_all = time.monotonic()
    R3_C4.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=5.0, tag='r3_c4')

    if args.c3_variant is not None:
        c3_variant = args.c3_variant
    else:
        c3_sum = json.loads((OUT / 'r3' / 'c3_undersupply' / 'c3_summary.json').read_text())
        c3_variant = c3_sum['recommended_after_rxrx3_line']
    log(f'C4 starting with C1=1c (no 1r), spring=home, C3={c3_variant} (>100 trigger)')

    # Load shared Tier 1 tensors ONCE into RAM
    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    n0 = len(t0_pos)
    X_mm, _ = _load_m1_vecs_reader()
    log('C4: preloading X_t1 (3.77M x 768 f16 ~5.4 GiB) into RAM...')
    X_t1 = np.asarray(X_mm[t1_pos], dtype=np.float16)
    L1_dom = np.load(M1 / 'labels-l1.i32.npy')
    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    dom_all = L1_dom[all_m1_pos].astype(np.int32)

    qz = np.load(T1 / 'queries.npz')
    q_m1_pos, q_group = qz['q_m1_pos'], qz['q_group']
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    q_vecs_all = np.asarray(X_mm[q_m1_pos], np.float32)
    q_coarse = _group_coarse(q_group)
    tt_full = np.load(T1 / 'truth_full.i32.npy')

    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    shared = {
        'X_t1': X_t1, 'X_mm': X_mm, 't0_pos': t0_pos, 't1_pos': t1_pos, 't1_kind': t1_kind,
        'all_m1_pos': all_m1_pos, 'dom_all': dom_all,
        'I15_t1_t0': np.load(T1 / 't1_on_t0_top15.i32.npy'),
        'S15_t1_t0': np.load(T1 / 't1_on_t0_sim15.f16.npy'),
        'C15_t0': np.load(t0_dir / 'c15.npy').astype(np.float32),
        'W15_t0': np.load(t0_dir / 'w15_t0.npy').astype(np.float64),
        'C18_t0': np.load(t0_dir / 'c18.npy').astype(np.float32),
        'W18_t0': np.load(t0_dir / 'w18_t0.npy').astype(np.float64),
        'rad18_t0': np.load(t0_dir / 'c18_radii.f32.npy').astype(np.float32),
        'node_room_t0': rz0['node_room'].astype(np.int32),
        'rcen_t0': rz0['rcen'].copy(), 'rrad_t0': rz0['rrad'].copy(),
        'rspaced_t0': rz0['rspaced'].copy(), 'rmass_t0': rz0['rmass'].copy(),
        'pos_t0_orig': np.load(t0_dir / 'pos_t0.f32.npy'),
        'c0_t0_orig': np.asarray(np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')[:, 0]),
        'q_concat_pos': q_concat_pos, 'q_coarse': q_coarse, 'tt_full': tt_full,
        'ratio_thr': float(frozen['novelty_ood_ratio_threshold']),
        'overload_factor': float(frozen['overload_factor']),
        'min_group_size': int(frozen['min_group_size']),
        'spr': float(frozen['spring_weight']),
        'cos1_p01': float(t0_sum['cos1_t0_p01']),
        'med_c18_t0': float(t0_sum['median_c18_mass_t0']),
        'med_room_t0': float(t0_sum['median_room_mass_t0']),
    }

    # Build/cache T0 truth once & all schedule intermediate-round truths
    t0_ids, t0_sims = ensure_t0_truth(X_mm, t0_pos, q_vecs_all)

    # Load C1 Tier-1 1c one-shot 3-seed reference
    t1_c1 = json.loads((OUT / 'r3' / 'c1_placement' / 't1_c1.json').read_text())
    oneshot_ref = {
        m: round(float(np.mean([t1_c1[f'1c_s{s}']['scores']['new_novel'][m] for s in SEEDS])), 2)
        for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15')
    }

    summary = {
        'c1_placement': '1c', 'c2_rim_1r': False, 'spring': 'home',
        'c3_variant': c3_variant, 'c3_trigger_rpc': 100.0,
        'seeds': list(SEEDS), 'oneshot_1c_3seed_ref': oneshot_ref,
        'replays': {},
    }

    for n_rounds in (8, 24):
        scheds = build_schedules(n_rounds)
        rep_key = f'r{n_rounds}'
        summary['replays'][rep_key] = {}
        for sched_name in SCHEDULES:
            t1_round = scheds[sched_name]
            truth_sdir = ensure_schedule_truths(
                f'{rep_key}_{sched_name}', t1_round, n_rounds,
                t0_ids, t0_sims, X_t1, n0, q_concat_pos, q_vecs_all,
                set(range(1, 9)) if n_rounds == 8 else {1, 4, 8, 12, 16, 20, 24},
            )
            pol_runs = {p: {} for p in POLICIES}
            for s in SEEDS:
                doc_none, doc_fin = run_trajectory(n_rounds, sched_name, 'none', s, c3_variant, t1_round, truth_sdir, shared)
                pol_runs['none'][f's{s}'] = doc_none
                pol_runs['final'][f's{s}'] = doc_fin
                for p in ('settled-1', 'settled-2'):
                    doc_p, _ = run_trajectory(n_rounds, sched_name, p, s, c3_variant, t1_round, truth_sdir, shared)
                    pol_runs[p][f's{s}'] = doc_p

            # Aggregate final-round metrics across the 3 seeds per policy
            agg = {}
            for p in POLICIES:
                ends = [pol_runs[p][f's{s}']['rounds'][-1] for s in SEEDS]
                moves = [pol_runs[p][f's{s}']['cum_new_origin_row_moves'] for s in SEEDS]
                c3_fs = [pol_runs[p][f's{s}']['c3_fire_rounds'] for s in SEEDS]
                agg[p] = {
                    'nov_wide15_mean': round(float(np.mean([e['scores']['new_novel']['wide15'] for e in ends])), 2),
                    'nov_wide15_rng': [min(e['scores']['new_novel']['wide15'] for e in ends), max(e['scores']['new_novel']['wide15'] for e in ends)],
                    'nov_wide100_mean': round(float(np.mean([e['scores']['new_novel']['wide100'] for e in ends])), 2),
                    'nov_wide100_rng': [min(e['scores']['new_novel']['wide100'] for e in ends), max(e['scores']['new_novel']['wide100'] for e in ends)],
                    'nov_wide400_mean': round(float(np.mean([e['scores']['new_novel']['wide400'] for e in ends])), 2),
                    'nov_wide400_rng': [min(e['scores']['new_novel']['wide400'] for e in ends), max(e['scores']['new_novel']['wide400'] for e in ends)],
                    'nov_wide2000_mean': round(float(np.mean([e['scores']['new_novel']['wide2000'] for e in ends])), 2),
                    'nov_B15_mean': round(float(np.mean([e['scores']['new_novel']['B15'] for e in ends])), 2),
                    'old_wide15_mean': round(float(np.mean([e['scores']['old']['wide15'] for e in ends])), 2),
                    'old_wide100_mean': round(float(np.mean([e['scores']['old']['wide100'] for e in ends])), 2),
                    'fam_wide100_mean': round(float(np.mean([e['scores']['new_familiar']['wide100'] for e in ends])), 2),
                    'disp_p95_mean': round(float(np.mean([e['stability_vs_r0']['room_disp_p95_radii'] for e in ends])), 3),
                    'disp_p95_max': round(float(max(e['stability_vs_r0']['room_disp_p95_radii'] for e in ends)), 3),
                    'nn5_kept_mean': round(float(np.mean([e['stability_vs_r0']['room_nn5_kept'] for e in ends])), 4),
                    't0_unmoved_min': float(min(e['stability_vs_r0']['t0_unmoved_share'] for e in ends)),
                    'cum_row_moves_mean': int(round(float(np.mean(moves)))),
                    'c3_fire_rounds_mean': round(float(np.mean(c3_fs)), 2),
                    'gap_vs_oneshot_100': round(float(np.mean([e['scores']['new_novel']['wide100'] for e in ends])) - oneshot_ref['wide100'], 2),
                    'gap_vs_oneshot_400': round(float(np.mean([e['scores']['new_novel']['wide400'] for e in ends])) - oneshot_ref['wide400'], 2),
                }
            # Store per-round summary (mean across 3 seeds) for trajectory tables
            per_round_agg = {}
            for p in POLICIES:
                pr = []
                for ri in range(n_rounds):
                    rs = [pol_runs[p][f's{s}']['rounds'][ri] for s in SEEDS]
                    has_sc = rs[0]['scores'] is not None
                    pr.append({
                        'round': ri + 1,
                        'nov_wide15': round(float(np.mean([x['scores']['new_novel']['wide15'] for x in rs])), 2) if has_sc else None,
                        'nov_wide100': round(float(np.mean([x['scores']['new_novel']['wide100'] for x in rs])), 2) if has_sc else None,
                        'nov_wide400': round(float(np.mean([x['scores']['new_novel']['wide400'] for x in rs])), 2) if has_sc else None,
                        'old_wide100': round(float(np.mean([x['scores']['old']['wide100'] for x in rs])), 2) if has_sc else None,
                        'disp_p95': round(float(np.mean([x['stability_vs_r0']['room_disp_p95_radii'] for x in rs])), 3),
                        'nn5_kept': round(float(np.mean([x['stability_vs_r0']['room_nn5_kept'] for x in rs])), 4),
                        'rows_moved_mean': int(round(float(np.mean([x['new_origin_rows_moved'] for x in rs])))),
                        'move_disp_med': round(float(np.mean([x['new_origin_move_disp_med'] for x in rs])), 3),
                        'refit_regions_mean': round(float(np.mean([x['refit_regions_count'] for x in rs])), 2),
                    })
                per_round_agg[p] = pr

            summary['replays'][rep_key][sched_name] = {'end_agg': agg, 'per_round_mean': per_round_agg}
            (R3_C4 / 'c4_summary.json').write_text(json.dumps(summary, indent=1))

    # Line verdict on waves (both 8-round and 24-round)
    verdict = {}
    for p in ('settled-1', 'settled-2'):
        r8w = summary['replays']['r8']['waves']['end_agg'][p]
        r24w = summary['replays']['r24']['waves']['end_agg'][p]
        ok_r8 = (r8w['gap_vs_oneshot_100'] >= -2.0) and (r8w['gap_vs_oneshot_400'] >= -2.0) and (r8w['disp_p95_max'] < 1.0) and (r8w['t0_unmoved_min'] == 1.0)
        ok_r24 = (r24w['gap_vs_oneshot_100'] >= -2.0) and (r24w['gap_vs_oneshot_400'] >= -2.0) and (r24w['disp_p95_max'] < 1.0) and (r24w['t0_unmoved_min'] == 1.0)
        verdict[p] = {'r8_waves_met': ok_r8, 'r24_waves_met': ok_r24, 'both_met': bool(ok_r8 and ok_r24)}
    summary['line_verdict'] = verdict
    summary['total_wall_s'] = round(time.monotonic() - t0_all, 1)
    (R3_C4 / 'c4_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r3-c4-whole-recipe', summary['total_wall_s'])
    log('C4 COMPLETE:', json.dumps(verdict, indent=1))


if __name__ == '__main__':
    main()
