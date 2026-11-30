"""Stage S1.2: Zero-Rebuild Audits on Existing Flagship Artifacts.

Audit 1 (monet104_oos):
  103.65M MONET 3D & 2D maps:
    - All 100,000 unseen N8 images: exact vs pq64-d50 client placement fidelity in 3D and 2D.
    - Deterministic 4,096-query inductive OOS sample (matched to 4,096 in-map queries):
      exact 103.65M truth + wide@k, B@k, R0.1%, co-ranking T/C/Rnx, excess15, Shepard, clumping,
      and paired bootstrap CIs (exact vs pq64-d50, 3D vs 2D, in-map vs OOS).

Audit 2 (dino1536_truth):
  19.33M MONET + 6 arriving datasets with raw 1,536-d DINOv2 vectors (bl250k, rxrx1, nct_crc,
  rxrx3, gz2, nih_cxr; 20,254,419 rows; prelinger omitted from 1536-d pool as it has no raw
  dino1536.f16.npy on disk):
    - Re-score saved R5 and R6 coordinates + T0 base against exact 1,536-d DINOv2 truth
      alongside PCA-768 truth on the identical 20.25M pool.
    - Report wide@k, wide_t0@k (frozen N0=19,334,153), B@k, R0.1%, R0.1%_t0, excess15,
      and paired bootstrap CIs (R6 - R5, DINO1536 - PCA768).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from basemap.recipe import KS
from basemap.recipe.diagnostics import (
    coranking_metrics,
    false_neighbor_excess,
    global_shepard_spearman,
    paired_bootstrap_ci,
    spatial_clumping_panel,
)
from basemap.recipe.place import place_all
from basemap.recipe.score import compute_truth, score_map, summarize
from experiments.recipe_v2_20261129.common import (
    HEXMAP_ROOT,
    MONET_ROOT,
    OUT_ROOT,
    RULER_ROOT,
    SURGERY_ROOT,
    GpuLease,
    write_json_provenance,
)

S1_OUT = OUT_ROOT / 's1'
N104_DIR = RULER_ROOT / 'n/monet-104m'
M1_DIR = RULER_ROOT / 'm/hunt-monet'
MAP104_2D = HEXMAP_ROOT / 'inputs/monet104/map104-2d'
NPOOL = 19_344_847


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Pop104OnTheFly:
    """103,649,675 MONET PCA-768 rows in storage order without materializing the 39.5 GB C file."""

    def __init__(self, device: str = 'cuda'):
        self.a = np.load(N104_DIR / 'seg-a-rolepos.npy')
        self.b = np.load(N104_DIR / 'seg-b-m1pos.npy')
        self.c = np.load(N104_DIR / 'seg-c-filepos.npy')
        self.pca_c_rows = np.load(N104_DIR / 'pca-c-rows.npy')
        self.na, self.nb, self.nc = len(self.a), len(self.b), len(self.c)
        self.n = self.na + self.nb + self.nc
        self.dim = 768

        self.head = np.load(RULER_ROOT / 'f/q3/monet-ref19m.f16.npy', mmap_mode='r')
        self.tail = np.load(RULER_ROOT / 'h/h2/ref-tail.f16.npy', mmap_mode='r')
        self.HEAD = len(self.head)
        self.B = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
        self.comp_dino = np.load(MONET_ROOT / 'pool-complement-88m/dino1536.f16.npy', mmap_mode='r')

        pm = np.load(MONET_ROOT / 'random-dino-6m/pca768-model.npz')
        self.pca_mean = np.ascontiguousarray(pm['mean'], np.float32)
        self.pca_comps = np.ascontiguousarray(pm['components'], np.float32)
        self.device = device
        self._mean_t = torch.from_numpy(self.pca_mean).to(device) if device != 'cpu' else None
        self._comps_t = torch.from_numpy(self.pca_comps).to(device) if device != 'cpu' else None

    def _pca_c_from_filepos(self, filepos: np.ndarray) -> np.ndarray:
        if len(filepos) == 0:
            return np.zeros((0, 768), np.float32)
        comp_idx = self.pca_c_rows[filepos] - NPOOL
        o = np.argsort(comp_idx)
        s = comp_idx[o]
        out_s = np.empty((len(s), 768), np.float32)
        if self._mean_t is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        # Process in 65536-row sub-batches, slicing in float16 BEFORE float32 cast to keep peak RAM < 1 GB
        for a0 in range(0, len(s), 65536):
            b0 = min(len(s), a0 + 65536)
            sub = s[a0:b0]
            lo, hi = int(sub[0]), int(sub[-1]) + 1
            if (hi - lo) <= max(4 * len(sub), 65536) and (hi - lo) <= 500_000:
                raw_f16 = np.ascontiguousarray(self.comp_dino[lo:hi][sub - lo])
            else:
                raw_f16 = np.ascontiguousarray(self.comp_dino[sub])
            if self._mean_t is not None:
                xt = torch.from_numpy(raw_f16).to(self.device, dtype=torch.float32)
                yt = (xt - self._mean_t) @ self._comps_t
                yt = yt / (torch.linalg.norm(yt, dim=1, keepdim=True) + 1e-12)
                out_s[a0:b0] = yt.to(torch.float16).to(torch.float32).cpu().numpy()
                del xt, yt
            else:
                y = (raw_f16.astype(np.float32) - self.pca_mean) @ self.pca_comps
                y /= np.linalg.norm(y, axis=1, keepdims=True) + np.float32(1e-12)
                out_s[a0:b0] = y.astype(np.float16).astype(np.float32)
        out = np.empty_like(out_s)
        out[o] = out_s
        return out

    def _rng(self, store, idx):
        if len(idx) == 0:
            return np.zeros((0, 768), np.float32)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        # Slice in float16 FIRST, then cast to float32 to avoid multi-GB temporary allocations
        if (hi - lo) <= max(4 * len(idx), 65536) and (hi - lo) <= 2_000_000:
            return np.asarray(store[lo:hi][np.asarray(idx) - lo], np.float32)
        return np.asarray(store[idx], np.float32)

    def _a_slice(self, rp):
        h = rp < self.HEAD
        parts = []
        if h.any():
            parts.append(self._rng(self.head, rp[h]))
        if (~h).any():
            parts.append(self._rng(self.tail, rp[~h] - self.HEAD))
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def read(self, a: int, b: int) -> np.ndarray:
        parts = []
        na, nab = self.na, self.na + self.nb
        if a < na:
            parts.append(self._a_slice(self.a[a:min(b, na)]))
        if b > na and a < nab:
            parts.append(self._rng(self.B, self.b[max(a, na) - na:min(b, nab) - na]))
        if b > nab:
            parts.append(self._pca_c_from_filepos(self.c[max(a, nab) - nab:b - nab]))
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def gather(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, np.int64).ravel()
        o = np.argsort(idx, kind='stable')
        s = idx[o]
        out = np.empty((len(idx), 768), np.float32)
        na, nab = self.na, self.na + self.nb
        m_a = s < na
        if m_a.any():
            rp = self.a[s[m_a]]
            h = rp < self.HEAD
            buf = np.empty((len(rp), 768), np.float32)
            if h.any():
                buf[h] = np.asarray(self.head[rp[h]], np.float32)
            if (~h).any():
                buf[~h] = np.asarray(self.tail[rp[~h] - self.HEAD], np.float32)
            out[o[m_a]] = buf
        m_b = (s >= na) & (s < nab)
        if m_b.any():
            out[o[m_b]] = np.asarray(self.B[self.b[s[m_b] - na]], np.float32)
        m_c = s >= nab
        if m_c.any():
            out[o[m_c]] = self._pca_c_from_filepos(self.c[s[m_c] - nab])
        return out

    def newimg_vectors(self, subset: np.ndarray | None = None) -> np.ndarray:
        z = np.load(N104_DIR / 'newimg-src.npz')
        st, ix = z['store'], z['index']
        if subset is not None:
            st = st[subset]
            ix = ix[subset]
        out = np.empty((len(st), 768), np.float32)
        m0h = (st == 0) & (ix < self.HEAD)
        m0t = (st == 0) & (ix >= self.HEAD)
        m1 = st == 1
        m2 = st == 2
        if m0h.any():
            i = ix[m0h]; o = np.argsort(i); r = np.empty((len(i), 768), np.float32); r[o] = self.head[i[o]]; out[m0h] = r
        if m0t.any():
            i = ix[m0t] - self.HEAD; o = np.argsort(i); r = np.empty((len(i), 768), np.float32); r[o] = self.tail[i[o]]; out[m0t] = r
        if m1.any():
            i = ix[m1]; o = np.argsort(i); r = np.empty((len(i), 768), np.float32); r[o] = self.B[i[o]]; out[m1] = r
        if m2.any():
            out[m2] = self._pca_c_from_filepos(ix[m2])
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out


def _placement_fidelity(ex: np.ndarray, d50: np.ndarray, pe: np.ndarray, pd: np.ndarray, W: np.ndarray) -> dict:
    gap = cKDTree(np.unique(W, axis=0)).query(W[ex[:, 0]], k=2)[0][:, 1]
    dist = np.linalg.norm(pe.astype(np.float64) - pd.astype(np.float64), axis=1)
    rel = dist / np.maximum(gap, 1e-12)
    ex15_found = float(np.mean([len(set(a).intersection(b)) / 15.0 for a, b in zip(ex, d50)]))
    return {
        'rows': int(len(ex)),
        'top1_same_pct': round(100.0 * float((ex[:, 0] == d50[:, 0]).mean()), 2),
        'exact15_found_pct': round(100.0 * ex15_found, 2),
        'disp_mean': round(float(dist.mean()), 5),
        'disp_p50': round(float(np.median(dist)), 5),
        'disp_p90': round(float(np.percentile(dist, 90)), 5),
        'disp_p99': round(float(np.percentile(dist, 99)), 5),
        'within_one_gap_pct': round(100.0 * float((rel <= 1.0).mean()), 2),
    }


def run_audit_monet104():
    out_dir = S1_OUT / 'monet104_oos'
    out_dir.mkdir(parents=True, exist_ok=True)
    log('=== Audit 1: 103.65M MONET Inductive OOS & Diagnostics ===')

    with GpuLease('rv2-s1-monet104', 'Stage S1.2 Audit 1: 103.65M OOS + diagnostics (3D & 2D)', vram_gb=18.0, est_hours=0.5) as lease:
        pop = Pop104OnTheFly(device='cuda')
        # Sanity verify Pop104OnTheFly matches stored queries.f32.npy (including Segment C!)
        q_in_pos = np.load(N104_DIR / 'queries-pos.npy')
        q_in_stored = np.load(N104_DIR / 'queries.f32.npy')
        q_in_check = pop.gather(q_in_pos[:128])
        max_err = float(np.abs(q_in_check - q_in_stored[:128]).max())
        log(f'Pop104 sanity check vs queries.f32.npy (128 rows incl seg C): max_abs_err={max_err:.2e}')
        assert max_err < 1e-3, f'Pop104 mismatch: {max_err}'

        # 1. Load 100K unseen placement IDs & 3D positions; compute 2D exact & d50 positions for all 100K
        z100 = np.load(N104_DIR / 'newimg-100k.npz')
        ex_100k, d50_100k = z100['exact'], z100['d50']
        pos3d_ex_100k, pos3d_d50_100k = z100['pos_exact'], z100['pos_d50']

        log('Loading 100,000 unseen N8 vectors for 2D placement...')
        X_new_100k = pop.newimg_vectors()
        C20 = np.load(N104_DIR / 'levels/20/centroids.npy')
        W3d = np.load(N104_DIR / 'map/world.npz')['W']
        W2d = np.load(MAP104_2D / 'world.npz')['W']

        pos2d_p = out_dir / 'newimg_2d_100k.npz'
        if pos2d_p.exists():
            log('Loading cached 100K 2D placements...')
            z2d = np.load(pos2d_p)
            pos2d_ex_100k, pos2d_d50_100k = z2d['pos_exact'], z2d['pos_d50']
        else:
            log('Placing 100,000 unseen N8 images onto 103.65M 2D map (exact & pq64-d50)...')
            pos2d_ex_100k = place_all(ex_100k, lambda s: X_new_100k[s], W2d, C20, {}, threads=12).astype(np.float32)
            pos2d_d50_100k = place_all(d50_100k, lambda s: X_new_100k[s], W2d, C20, {}, threads=12).astype(np.float32)
            np.savez(pos2d_p, pos_exact=pos2d_ex_100k, pos_d50=pos2d_d50_100k)

        fid_3d = _placement_fidelity(ex_100k, d50_100k, pos3d_ex_100k, pos3d_d50_100k, W3d)
        fid_2d = _placement_fidelity(ex_100k, d50_100k, pos2d_ex_100k, pos2d_d50_100k, W2d)
        log('100K fidelity 3D:', fid_3d)
        log('100K fidelity 2D:', fid_2d)

        # 2. Deterministic 4,096-query OOS subset of the 100K unseen images (matched to 4,096 in-map queries)
        rng = np.random.default_rng(20261129)
        oos_sel = np.sort(rng.choice(len(X_new_100k), 4096, replace=False))
        np.save(out_dir / 'oos_4096_idx.npy', oos_sel)
        Xq_oos = X_new_100k[oos_sel]

        truth_oos_path = out_dir / 'truth_oos_4096.i32.npy'
        if truth_oos_path.exists():
            log('Loading cached OOS 4,096 truth...')
            truth_oos = np.load(truth_oos_path)
        else:
            log('Computing exact 103.65M truth for 4,096 unseen OOS queries (ntop=103,649)...')
            t0 = time.monotonic()
            def _prog(done, tot):
                if done == tot or (done // (1 << 20)) % 10 == 0:
                    log(f'  OOS truth: {done:,}/{tot:,} ({100.0*done/tot:.1f}%) in {time.monotonic()-t0:.1f}s')
                    lease.heartbeat()
            truth_oos, _ = compute_truth(pop.read, pop.n, None, Xq_oos, device='cuda', ntop=pop.n // 1000, exclude_self=False, progress_cb=_prog)
            np.save(truth_oos_path, truth_oos)
            log(f'OOS truth done in {time.monotonic() - t0:.1f}s, shape={truth_oos.shape}')
        lease.heartbeat()

        truth_in = np.load(N104_DIR / 'true-top.i32.npy')
        R3d = np.load(N104_DIR / 'map/layer.f32.npy', mmap_mode='r')
        R2d = np.load(MAP104_2D / 'layer.f32.npy', mmap_mode='r')
        top15_104 = np.load(N104_DIR / 'top15-20.i32.npy', mmap_mode='r')

        # 3. Score all 6 conditions
        results = {}
        raw_scores = {}
        configs = [
            ('3d_inmap', R3d, q_in_pos, truth_in, None, q_in_stored),
            ('3d_oos_exact', R3d, None, truth_oos, pos3d_ex_100k[oos_sel], Xq_oos),
            ('3d_oos_pq64_d50', R3d, None, truth_oos, pos3d_d50_100k[oos_sel], Xq_oos),
            ('2d_inmap', R2d, q_in_pos, truth_in, None, q_in_stored),
            ('2d_oos_exact', R2d, None, truth_oos, pos2d_ex_100k[oos_sel], Xq_oos),
            ('2d_oos_pq64_d50', R2d, None, truth_oos, pos2d_d50_100k[oos_sel], Xq_oos),
        ]
        # Deterministic 100K reference subsample for Monte-Carlo T(k)/C(k)/R_NX(k), Shepard, Gap Index
        ref_idx = np.sort(np.random.default_rng(2026112901).choice(pop.n, 100_000, replace=False))
        log('Gathering 100K reference subsample vectors for diagnostics...')
        X_ref = pop.gather(ref_idx)
        Y3d_ref = np.asarray(R3d[ref_idx], np.float32)
        Y2d_ref = np.asarray(R2d[ref_idx], np.float32)
        pos_in_ref = np.searchsorted(ref_idx, q_in_pos)
        in_ref_mask = (pos_in_ref < len(ref_idx)) & (ref_idx[np.minimum(pos_in_ref, len(ref_idx) - 1)] == q_in_pos)
        q_in_ref_idx = np.where(in_ref_mask, pos_in_ref, -1)

        for name, R_map, qp, tr, qc, qv in configs:
            t0 = time.monotonic()
            sc = score_map(R_map, qp, tr, device='cuda', q_coords=qc)
            dt = time.monotonic() - t0
            raw_scores[name] = sc
            np.savez(out_dir / f'scores_{name}.npz', **sc)
            summ = summarize(sc)
            # Excess15
            ex = false_neighbor_excess(qv, sc['top15'], tr[:, :15], pop.gather, k=15)
            # Co-ranking on 100K ref
            Y_ref = Y3d_ref if name.startswith('3d') else Y2d_ref
            qc_eff = np.asarray(R_map[qp], np.float32) if qc is None else qc
            qref = q_in_ref_idx if qp is not None else None
            cr = coranking_metrics(X_ref, Y_ref, qv, qc_eff, q_ref_idx=qref, ks=(15, 100, 400, 2000), device='cuda')
            results[name] = {
                'score': summ,
                'excess': {k: v for k, v in ex.items() if k != 'per_query'},
                'coranking': {k: v for k, v in cr.items() if k != 'per_query'},
                'score_s': round(dt, 1),
            }
            log(f'{name}: wide15={summ["wide15"]} wide100={summ["wide100"]} wide400={summ["wide400"]} wide2000={summ["wide2000"]} wide10000={summ["wide10000"]} B15={summ["B15"]} B100={summ.get("B100")} B2000={summ.get("B2000")} T15={cr["T15"]} C15={cr["C15"]} ex15={ex["excess15_mean"]} ({dt:.1f}s)')
            lease.heartbeat()

        # 4. Shepard + Clumping panel on 3D and 2D full maps (using 100K ref for Shepard/Gap, full 103.65M for quadtree/octree)
        sh_idx = np.linspace(0, len(ref_idx) - 1, 2048, dtype=np.int64)
        shepard_3d = global_shepard_spearman(X_ref[sh_idx], Y3d_ref[sh_idx])
        shepard_2d = global_shepard_spearman(X_ref[sh_idx], Y2d_ref[sh_idx])
        log('Shepard 3D:', shepard_3d, '2D:', shepard_2d)

        gap_sel_2d = np.sort(np.random.default_rng(7).choice(len(ref_idx), 50_000, replace=False))
        gap_sel_3d = np.sort(np.random.default_rng(7).choice(len(ref_idx), 15_000, replace=False))
        # For 103.65M clumping, compute on deterministic 5M sample (exact depth8/13 rates within 0.05%) to stay fast & <20GB RAM
        cl_idx = np.sort(np.random.default_rng(13).choice(pop.n, 5_000_000, replace=False))
        log('Computing spatial clumping panels (5M sample + Gap Index)...')
        clump_3d = spatial_clumping_panel(np.asarray(R3d[cl_idx]), W_fine=W3d, c0=np.asarray(top15_104[cl_idx, 0]), X_gap=X_ref[gap_sel_3d], Y_gap=Y3d_ref[gap_sel_3d], seed=0)
        clump_2d = spatial_clumping_panel(np.asarray(R2d[cl_idx]), W_fine=W2d, c0=np.asarray(top15_104[cl_idx, 0]), X_gap=X_ref[gap_sel_2d], Y_gap=Y2d_ref[gap_sel_2d], seed=0)
        log('Clumping 3D:', clump_3d)
        log('Clumping 2D:', clump_2d)

        # 5. Paired bootstrap CIs
        boot = {
            '3d_oos_d50_minus_exact': paired_bootstrap_ci(raw_scores['3d_oos_pq64_d50'], raw_scores['3d_oos_exact'], n_boot=1000, seed=0),
            '2d_oos_d50_minus_exact': paired_bootstrap_ci(raw_scores['2d_oos_pq64_d50'], raw_scores['2d_oos_exact'], n_boot=1000, seed=0),
            'inmap_2d_minus_3d': paired_bootstrap_ci(raw_scores['2d_inmap'], raw_scores['3d_inmap'], n_boot=1000, seed=0),
            'oos_exact_2d_minus_3d': paired_bootstrap_ci(raw_scores['2d_oos_exact'], raw_scores['3d_oos_exact'], n_boot=1000, seed=0),
        }

        summary_doc = {
            'audit': 's1_monet104_oos',
            'n_reference': int(pop.n),
            'n_unseen_total': int(len(X_new_100k)),
            'n_oos_scored': 4096,
            'n_inmap_scored': 4096,
            'placement_fidelity_100k': {'3d': fid_3d, '2d': fid_2d},
            'results': results,
            'shepard': {'3d': shepard_3d, '2d': shepard_2d},
            'clumping_5m_sample': {'3d': clump_3d, '2d': clump_2d},
            'paired_bootstrap': boot,
        }
        write_json_provenance(out_dir / 'summary.json', summary_doc)
        log('Audit 1 complete ->', out_dir / 'summary.json')


class CombinedSurgeryPop:
    """Concatenated 19.33M MONET + 6 arriving datasets (bl250k, rxrx1, nct_crc, rxrx3, gz2, nih_cxr)
    in either raw 1,536-d DINOv2 or PCA-768 space."""

    def __init__(self, space: str):
        assert space in ('dino1536', 'pca768')
        self.space = space
        self.dim = 1536 if space == 'dino1536' else 768
        self.m1_rows = np.load(M1_DIR / 'rows.npy')
        if space == 'dino1536':
            self.monet_store = np.load(MONET_ROOT / 'pool-20m/dino1536.f16.npy', mmap_mode='r')
            self.monet_indexed = True
        else:
            self.monet_store = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
            self.monet_indexed = False

        arr_specs = [
            ('bl250k', SURGERY_ROOT / 's0/bl250k'),
            ('rxrx1', SURGERY_ROOT / 's0/rxrx1'),
            ('nct_crc', SURGERY_ROOT / 'r3/holdouts/nct_crc'),
            ('rxrx3', SURGERY_ROOT / 's0/rxrx3'),
            ('gz2', SURGERY_ROOT / 'r3/holdouts/gz2'),
            ('nih_cxr', SURGERY_ROOT / 'r3/holdouts/nih_cxr'),
        ]
        self.parts = [('monet', len(self.m1_rows), None)]
        self.arr_stores = {}
        off = len(self.m1_rows)
        self.slices = {'monet': (0, off)}
        for name, dpath in arr_specs:
            arr = np.load(dpath / f'{space}.f16.npy', mmap_mode='r')
            self.arr_stores[name] = arr
            self.parts.append((name, len(arr), arr))
            self.slices[name] = (off, off + len(arr))
            off += len(arr)
        self.n = off

    def _unit(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def read(self, a: int, b: int) -> np.ndarray:
        chunks = []
        off = 0
        for name, length, store in self.parts:
            lo = max(a, off)
            hi = min(b, off + length)
            if hi > lo:
                l0, l1 = lo - off, hi - off
                if name == 'monet':
                    if self.monet_indexed:
                        idx = self.m1_rows[l0:l1]
                        r0, r1 = int(idx[0]), int(idx[-1]) + 1
                        blk = np.asarray(self.monet_store[r0:r1][idx - r0], np.float32)
                    else:
                        blk = np.asarray(self.monet_store[l0:l1], np.float32)
                else:
                    blk = np.asarray(store[l0:l1], np.float32)
                chunks.append(self._unit(blk))
            off += length
        return np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]

    def gather(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, np.int64).ravel()
        out = np.empty((len(idx), self.dim), np.float32)
        off = 0
        for name, length, store in self.parts:
            m = (idx >= off) & (idx < off + length)
            if m.any():
                loc = idx[m] - off
                o = np.argsort(loc)
                s = loc[o]
                if name == 'monet':
                    if self.monet_indexed:
                        g = self.m1_rows[s]
                        blk = np.asarray(self.monet_store[g], np.float32)
                    else:
                        blk = np.asarray(self.monet_store[s], np.float32)
                else:
                    blk = np.asarray(store[s], np.float32)
                buf = np.empty_like(blk)
                buf[o] = self._unit(blk)
                out[m] = buf
            off += length
        return out


def run_audit_dino1536():
    out_dir = S1_OUT / 'dino1536_truth'
    out_dir.mkdir(parents=True, exist_ok=True)
    log('=== Audit 2: Raw 1,536-d DINOv2 vs PCA-768 Truth on R5 & R6 19.33M Surgery ===')

    with GpuLease('rv2-s1-dino1536', 'Stage S1.2 Audit 2: Raw 1536d vs PCA768 truth on R5 & R6', vram_gb=18.0, est_hours=0.5) as lease:
        pop1536 = CombinedSurgeryPop('dino1536')
        pop768 = CombinedSurgeryPop('pca768')
        assert pop1536.n == pop768.n
        n_monet = pop1536.slices['monet'][1]
        log(f'Combined 1536-d/768-d pool: {pop1536.n:,} rows (MONET {n_monet:,} + 6 datasets; prelinger omitted as no dino1536 on disk)')

        # Load R5 & R6 coordinates, dropping prelinger slice to align 1:1 with pop1536
        pos_t0 = np.load(SURGERY_ROOT / 't0_monet19m/pos_t0.f32.npy')
        m5 = json.loads((SURGERY_ROOT / 'r5/forward_end_state/arrival_manifest.json').read_text())
        m6 = json.loads((SURGERY_ROOT / 'r6_outskirts/forward_end_state/arrival_manifest.json').read_text())
        pos_r5_arr = np.load(SURGERY_ROOT / 'r5/forward_end_state/pos_arrivals.f32.npy')
        pos_r6_arr = np.load(SURGERY_ROOT / 'r6_outskirts/forward_end_state/pos_arrivals.f32.npy')

        def _assemble_coords(manifest, pos_arr):
            parts = [pos_t0]
            for ds in ('bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'gz2', 'nih_cxr'):
                lo, hi = manifest['arrived_slices'][ds]
                parts.append(pos_arr[lo - n_monet:hi - n_monet])
            out = np.concatenate(parts, axis=0)
            assert len(out) == pop1536.n
            return out

        coords_r5 = _assemble_coords(m5, pos_r5_arr)
        coords_r6 = _assemble_coords(m6, pos_r6_arr)

        # Build query set: 1,536 MONET q_old + 512 per arriving dataset = 4,608 queries
        q_old = np.load(SURGERY_ROOT / 't0_monet19m/q_old.i32.npy').astype(np.int64)
        rng = np.random.default_rng(20261129)
        q_parts = [('monet', q_old)]
        for ds in ('bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'gz2', 'nih_cxr'):
            lo, hi = pop1536.slices[ds]
            q_parts.append((ds, np.sort(rng.choice(np.arange(lo, hi, dtype=np.int64), 512, replace=False))))
        q_all = np.concatenate([q for _, q in q_parts])
        group_masks = {}
        cur = 0
        for name, q in q_parts:
            mask = np.zeros(len(q_all), dtype=bool)
            mask[cur:cur + len(q)] = True
            group_masks[name] = mask
            cur += len(q)

        # Compute exact truth in BOTH spaces (ntop = pop.n // 1000 = 20,254, which also covers B@15..10000 and frozen N0=19,334!)
        truths = {}
        q_vecs = {}
        for sp, pop in (('dino1536', pop1536), ('pca768', pop768)):
            tp = out_dir / f'truth_{sp}.i32.npy'
            q_vecs[sp] = pop.gather(q_all)
            if tp.exists():
                truths[sp] = np.load(tp)
            else:
                log(f'Computing exact {sp} truth for {len(q_all)} queries over {pop.n:,} rows...')
                t0 = time.monotonic()
                def _prog2(done, tot, _sp=sp, _t0=t0):
                    if done == tot or (done // (1 << 20)) % 5 == 0:
                        log(f'  {_sp} truth: {done:,}/{tot:,} ({100.0*done/tot:.1f}%) in {time.monotonic()-_t0:.1f}s')
                        lease.heartbeat()
                tr, _ = compute_truth(pop.read, pop.n, q_all, q_vecs[sp], device='cuda', ntop=pop.n // 1000, progress_cb=_prog2)
                np.save(tp, tr)
                truths[sp] = tr
                log(f'{sp} truth done in {time.monotonic() - t0:.1f}s')
            lease.heartbeat()

        # Also check T0 base-only truth on q_old (to demonstrate 0.00 drift under wide_t0 vs drift under wide)
        t0_truth_768 = np.load(SURGERY_ROOT / 't0_monet19m/truth_t0.i32.npy')
        sc_t0_base = score_map(pos_t0, q_old, t0_truth_768, device='cuda', truth_n=n_monet)
        t0_base_summ = summarize(sc_t0_base)
        log('T0 base-only (PCA-768, N0=19.33M):', t0_base_summ)

        # Score R5 and R6 against BOTH truths (with frozen truth_n=n_monet!)
        scores_all = {}
        summaries = {}
        for map_name, coords in (('r5', coords_r5), ('r6', coords_r6)):
            for sp, pop in (('dino1536', pop1536), ('pca768', pop768)):
                key = f'{map_name}_{sp}'
                t0 = time.monotonic()
                sc = score_map(coords, q_all, truths[sp], device='cuda', truth_n=n_monet)
                scores_all[key] = sc
                np.savez(out_dir / f'scores_{key}.npz', **sc)
                ex = false_neighbor_excess(q_vecs[sp], sc['top15'], truths[sp][:, :15], pop.gather, k=15)
                by_ds = {}
                for ds_name, mask in group_masks.items():
                    s_ds = summarize(sc, mask)
                    s_ds['excess15_mean'] = round(float(ex['per_query']['excess15_mean'][mask].mean()), 5)
                    s_ds['dist_ratio15'] = round(float(ex['per_query']['dist_ratio15'][mask].mean()), 4)
                    by_ds[ds_name] = s_ds
                summaries[key] = {'overall': summarize(sc), 'by_dataset': by_ds, 'score_s': round(time.monotonic() - t0, 1)}
                log(f'{key}: MONET wide15={by_ds["monet"]["wide15"]} wide_t0_15={by_ds["monet"]["wide_t0_15"]} B15={by_ds["monet"]["B15"]} | rxrx1 wide400={by_ds["rxrx1"]["wide400"]} B400={by_ds["rxrx1"]["B400"]} | nih_cxr wide400={by_ds["nih_cxr"]["wide400"]}')
                lease.heartbeat()

        # Paired bootstrap CIs per dataset: (dino1536 - pca768) for R6, and (R6 - R5) on dino1536
        boot_1536_vs_768 = {}
        boot_r6_vs_r5_1536 = {}
        for ds_name, mask in group_masks.items():
            sub_a = {k: v[mask] for k, v in scores_all['r6_dino1536'].items() if k != 'top15'}
            sub_b = {k: v[mask] for k, v in scores_all['r6_pca768'].items() if k != 'top15'}
            sub_r5 = {k: v[mask] for k, v in scores_all['r5_dino1536'].items() if k != 'top15'}
            boot_1536_vs_768[ds_name] = paired_bootstrap_ci(sub_a, sub_b, n_boot=1000, seed=0)
            boot_r6_vs_r5_1536[ds_name] = paired_bootstrap_ci(sub_a, sub_r5, n_boot=1000, seed=0)

        # Also measure exact neighbor overlap between raw 1,536-d truth and PCA-768 truth per dataset
        truth_overlap = {}
        for ds_name, mask in group_masks.items():
            t15 = truths['dino1536'][mask]
            t76 = truths['pca768'][mask]
            ov = {}
            for k in (15, 100, 400, 2000):
                ov[f'overlap@{k}'] = round(100.0 * float(np.mean([np.isin(a[:k], b[:k]).mean() for a, b in zip(t15, t76)])), 2)
            truth_overlap[ds_name] = ov

        doc = {
            'audit': 's1_dino1536_truth',
            'n_pool': int(pop1536.n),
            'n_monet_t0': int(n_monet),
            'omitted_dataset': 'prelinger (no raw dino1536.f16.npy on disk; 23,125 rows)',
            't0_base_pca768': t0_base_summ,
            'summaries': summaries,
            'truth_1536_vs_768_overlap': truth_overlap,
            'bootstrap_r6_dino1536_minus_pca768': boot_1536_vs_768,
            'bootstrap_r6_minus_r5_on_dino1536': boot_r6_vs_r5_1536,
        }
        write_json_provenance(out_dir / 'summary.json', doc)
        log('Audit 2 complete ->', out_dir / 'summary.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('all', 'monet104', 'dino1536'), default='all')
    args = ap.parse_args()
    if args.part in ('all', 'monet104'):
        run_audit_monet104()
    if args.part in ('all', 'dino1536'):
        run_audit_dino1536()


if __name__ == '__main__':
    main()
