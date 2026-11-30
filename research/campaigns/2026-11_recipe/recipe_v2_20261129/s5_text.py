"""Stage S5.2: Native-Encoder Text Local Surgery Confirmation (Locked FROZEN_RECIPE_V2_SHA256).

Strictly uses locked FROZEN_RECIPE_V2 with ZERO tuning across 3 seeds (0, 1, 2):
  - S5.2a: OpenAlex 18.27M (openalex-search-20261122/lance/works + q19.STORE 768-d):
      1) Chronological growth: pre-2023 base (14.99M) + 2023 (853K) + 2024 (917K) + 2025-2026 (1.28M)
      2) 3-Subfield withheld arrival: Astronomy & Astrophysics, Aerospace Engineering, Organic Chemistry (~665K)
      Reports B@k, wide@k, wide_t0@k, field/subfield/topic 15-NN purity vs. full 18.27M rebuild,
      and 100.0% T0 bitwise unmoved share.
  - S5.2b: MiniLM 42M (wiki-minilm 41.96M base + 5 sequential /data/embeddings/ arrivals):
      common-corpus-code (50K), bluesky-5m (500K), common-corpus-danish (23.1K),
      common-corpus-latin (50K), common-corpus-cebuano (3.5K).
      Reports old & per-domain B@15, wide@15..10k, wide_t0@k, route, and 100.0% T0 unmoved share.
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

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))

from basemap.recipe.config import FROZEN_RECIPE_V2, FROZEN_RECIPE_V2_SHA256
from basemap.recipe.rooms import cut_rooms_hierarchical, room_stats
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import centroid_radii, exact_topk
from basemap.recipe.update import apply_arrival, compute_c15_hub_stats, update_rooms
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    GpuLease,
    build_chain_gpu,
    place_all_gpu,
    write_json_provenance,
)

OA_ROOT = Path('/data2/latent-basemap-research/openalex-search-20261122')
UMAP06_PY = OUT_ROOT / 'env/umap06/bin/python'
EMEANS_PY = RULER_ROOT / 'env/emeans/bin/python'
DREAMS_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
S5_OUT = OUT_ROOT / 's5'
S5T_DIR = S5_OUT / 'text'

WITHHELD_SUBFIELDS = (
    'Astronomy and Astrophysics',
    'Aerospace Engineering',
    'Organic Chemistry',
)

MINILM_ARRIVALS = [
    ('code', Path('/data/embeddings/common-corpus-code-chunked-120-all-MiniLM-L6-v2/train/data-00000-of-00001.npy')),
    ('bluesky', Path('/data/embeddings/bluesky-5m-chunked-120-all-MiniLM-L6-v2/train/000_000500000.npy')),
    ('danish', Path('/data/embeddings/common-corpus-danish-chunked-120-all-MiniLM-L6-v2/train/data-00000-of-00001.npy')),
    ('latin', Path('/data/embeddings/common-corpus-latin-chunked-120-all-MiniLM-L6-v2/train/data-00000-of-00001.npy')),
    ('cebuano', Path('/data/embeddings/common-corpus-cebuano-chunked-120-all-MiniLM-L6-v2/train/data-00000-of-00001.npy')),
]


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


def _fit_emeans_indexed(store_npy: Path, row_idx_npy: Path, k: int, seed: int, out_npy: Path) -> np.ndarray:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    code = f"""
import json, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, {str(WORKTREE)!r})
from basemap.recipe.centroids import fit_spherical_emeans
mm = np.load({str(store_npy)!r}, mmap_mode='r')
idx = np.load({str(row_idx_npy)!r})
n = len(idx)
d = int(mm.shape[1])
def rb(a, b):
    x = np.asarray(mm[idx[a:b]], np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def ga(rows):
    rows = np.asarray(rows, np.int64)
    sel = idx[rows]
    o = np.argsort(sel)
    x = np.asarray(mm[sel[o]], np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    out = np.empty((len(rows), d), np.float32)
    out[o] = x
    return out
C, rec = fit_spherical_emeans(rb, ga, n, d, {int(k)}, seed={int(seed)}, epochs=3, device='cuda', in_memory_max_bytes=0)
np.save({str(out_npy)!r}, C)
Path({str(meta_p)!r}).write_text(json.dumps(rec, indent=2) + '\\n')
"""
    subprocess.run([str(EMEANS_PY), '-c', code], check=True)
    return np.load(out_npy)


def _build_t0_rooms(W18: np.ndarray, c_mass: np.ndarray, seed: int):
    res = cut_rooms_hierarchical(W18.astype(np.float32), c_mass, target_room_size=10000, seed=seed, workers=12)
    nr = res['node_room_display']
    n_rooms = int(nr.max()) + 1
    rmass, rcen, rrad = room_stats(W18.astype(np.float32), c_mass, nr, n_rooms)
    return nr, rcen, rrad, rmass


def _knn_label_purity_gpu(
    Y: np.ndarray,
    q_pos: np.ndarray,
    labels: dict[str, np.ndarray],
    k: int = 15,
) -> dict[str, float]:
    """Compute exact map-space k-NN label agreement (field/subfield/topic purity) on GPU."""
    n = len(Y)
    nq = len(q_pos)
    Yq = torch.from_numpy(np.ascontiguousarray(Y[q_pos], np.float32)).cuda()
    q_pos_t = torch.from_numpy(q_pos.astype(np.int64)).cuda()
    best_d = torch.full((nq, k), float('inf'), device='cuda', dtype=torch.float32)
    best_i = torch.zeros((nq, k), device='cuda', dtype=torch.int64)
    for a in range(0, n, 262144):
        b = min(n, a + 262144)
        Yb = torch.from_numpy(np.ascontiguousarray(Y[a:b], np.float32)).cuda()
        d = torch.cdist(Yq, Yb, compute_mode='donot_use_mm_for_euclid_dist')
        # Mask self
        m_self = (q_pos_t >= a) & (q_pos_t < b)
        if m_self.any():
            qi = torch.nonzero(m_self, as_tuple=False).squeeze(1)
            d[qi, q_pos_t[qi] - a] = float('inf')
        td, ti = torch.topk(d, k=k, dim=1, largest=False)
        ti = ti + a
        cd = torch.cat([best_d, td], dim=1)
        ci = torch.cat([best_i, ti], dim=1)
        best_d, pos = torch.topk(cd, k=k, dim=1, largest=False)
        best_i = torch.gather(ci, 1, pos)
        del Yb, d, td, ti, cd, ci, pos
    nn_idx = best_i.cpu().numpy()
    del Yq, q_pos_t, best_d, best_i
    torch.cuda.empty_cache()

    out = {}
    for lname, arr in labels.items():
        ql = arr[q_pos][:, None]
        nl = arr[nn_idx]
        valid = (ql[:, 0] >= 0)
        if valid.any():
            out[f'agree_{lname}_{k}'] = round(float(100.0 * np.mean(nl[valid] == ql[valid])), 2)
        else:
            out[f'agree_{lname}_{k}'] = 0.0
    return out


# ----------------------------------------------------------------- S5.2a: OpenAlex 18.27M
def run_s5_2a_openalex(lease: GpuLease) -> dict[str, Any]:
    cache_p = S5T_DIR / 's5_2a_openalex.json'
    if cache_p.exists():
        log('[S5.2a OpenAlex] loaded cached s5_2a_openalex.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S5.2a: OpenAlex 18.27M Chronological & 3-Subfield Withheld (3 seeds, 3D) ===')
    S5T_DIR.mkdir(parents=True, exist_ok=True)
    import lancedb
    import q19

    store_p = Path(q19.STORE)
    mm_store = np.load(store_p, mmap_mode='r')
    rows_oa = np.load(OA_ROOT / 's0/chain/rows.i64.npy')
    n_oa = len(rows_oa)
    lbl = np.load(OA_ROOT / 's0/chain/labels.npz')
    r_field = lbl['r_field']
    r_subfield = lbl['r_subfield']
    r_topic = lbl['r_topic']

    # Read years & subfield names from Lance once and cache compactly
    meta_cache = S5T_DIR / 'oa_years_withheld.npz'
    if meta_cache.exists():
        mc = np.load(meta_cache)
        years = mc['years']
        is_withheld_sub = mc['is_withheld_sub']
    else:
        log('  [OpenAlex] reading years & subfield labels from works.lance...')
        db = lancedb.connect(str(OA_ROOT / 'lance'))
        tbl = db.open_table('works')
        pa_tbl = tbl.search().select(['year', 'subfield']).limit(20_000_000).to_arrow()
        years = pa_tbl['year'].to_numpy().astype(np.int16)
        sf_list = pa_tbl['subfield'].to_pylist()
        wh_set = set(WITHHELD_SUBFIELDS)
        is_withheld_sub = np.fromiter((s in wh_set for s in sf_list), dtype=bool, count=len(sf_list))
        np.savez(meta_cache, years=years, is_withheld_sub=is_withheld_sub)

    log(f'  [OpenAlex] n={n_oa:,}: <2023={int((years < 2023).sum()):,}, 2023={int((years == 2023).sum()):,}, 2024={int((years == 2024).sum()):,}, >=2025={int((years >= 2025).sum()):,}, withheld_3sub={int(is_withheld_sub.sum()):,}')

    # Precompute full-rebuild 18.27M Recipe v2 centroids & top15 (reusing q25/openalex-chain if present, else fitting once)
    oa_full_c15_p = S5T_DIR / 'oa_full_c15.npy'
    oa_full_c18_p = S5T_DIR / 'oa_full_c18.npy'
    oa_all_rows_p = S5T_DIR / 'oa_all_store_rows.i64.npy'
    if not oa_all_rows_p.exists():
        np.save(oa_all_rows_p, rows_oa)
    C15_full = _unit(_fit_emeans_indexed(store_p, oa_all_rows_p, 32768, seed=0, out_npy=oa_full_c15_p))
    C18_full = _unit(_fit_emeans_indexed(store_p, oa_all_rows_p, 262144, seed=0, out_npy=oa_full_c18_p))
    par18_full, _ = exact_topk(C18_full, len(C18_full), C15_full, k=15, device='cuda')
    top15_full_p = S5T_DIR / 'oa_full_top15_c18.i32.npy'
    if not top15_full_p.exists():
        t15, _ = exact_topk(lambda a, b: _unit(mm_store[rows_oa[a:b]]), n_oa, C18_full, k=15, device='cuda')
        np.save(top15_full_p, t15.astype(np.int32))
        del t15
    top15_full = np.load(top15_full_p, mmap_mode='r')
    lease.heartbeat()

    def _run_oa_scenario(
        scen_name: str,
        t0_local_idx: np.ndarray,
        waves_local_idx: list[tuple[str, np.ndarray]],
    ) -> dict[str, Any]:
        sc_cache = S5T_DIR / f'oa_{scen_name}.json'
        if sc_cache.exists():
            log(f'  [OpenAlex {scen_name}] loaded cached {sc_cache.name}')
            return json.loads(sc_cache.read_text())

        log(f'  [OpenAlex {scen_name}] T0={len(t0_local_idx):,}, waves={[(w, len(ix)) for w, ix in waves_local_idx]}')
        n_t0 = len(t0_local_idx)
        t0_store_rows = rows_oa[t0_local_idx]
        t0_sr_p = S5T_DIR / f'oa_{scen_name}_t0_rows.i64.npy'
        np.save(t0_sr_p, t0_store_rows)

        # Fit T0 C15 & C18 strictly on T0
        c15_t0_p = S5T_DIR / f'oa_{scen_name}_c15.npy'
        c18_t0_p = S5T_DIR / f'oa_{scen_name}_c18.npy'
        C15_t0 = _unit(_fit_emeans_indexed(store_p, t0_sr_p, 32768, seed=0, out_npy=c15_t0_p))
        C18_t0 = _unit(_fit_emeans_indexed(store_p, t0_sr_p, 262144, seed=0, out_npy=c18_t0_p))
        par18_t0, _ = exact_topk(C18_t0, len(C18_t0), C15_t0, k=15, device='cuda')
        rad18_t0 = centroid_radii(C18_t0, k=15, device='cuda')
        c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')
        top15_t0_p = S5T_DIR / f'oa_{scen_name}_top15_t0.i32.npy'
        cos1_t0_p = S5T_DIR / f'oa_{scen_name}_cos1_t0.f32.npy'
        if not top15_t0_p.exists():
            t15, s15 = exact_topk(lambda a, b: _unit(mm_store[t0_store_rows[a:b]]), n_t0, C18_t0, k=15, device='cuda')
            np.save(top15_t0_p, t15.astype(np.int32))
            np.save(cos1_t0_p, s15[:, 0].astype(np.float32))
            del t15, s15
        top15_t0 = np.load(top15_t0_p, mmap_mode='r')
        cos1_t0 = np.load(cos1_t0_p)
        cos1_p01 = float(np.percentile(cos1_t0, 1.0))
        med_cos1_t0 = float(np.median(cos1_t0))
        c_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
        lease.heartbeat()

        # Concatenated permutation ordering: [T0, wave1, wave2, ...]
        concat_oa_idx = np.concatenate([t0_local_idx] + [ix for _, ix in waves_local_idx])
        n_cat = len(concat_oa_idx)
        concat_store_rows = rows_oa[concat_oa_idx]
        lbl_cat = {
            'field': r_field[concat_oa_idx],
            'subfield': r_subfield[concat_oa_idx],
            'topic': r_topic[concat_oa_idx],
        }

        # Sample queries: 2048 old + 2048 across arriving waves
        rng = np.random.default_rng(20261129 + (11 if scen_name == 'chronological' else 22))
        q_old_pos = np.sort(rng.choice(n_t0, 2048, replace=False))
        q_new_pos = np.sort(rng.choice(n_cat - n_t0, 2048, replace=False)) + n_t0
        q_all_pos = np.concatenate([q_old_pos, q_new_pos]).astype(np.int64)
        Xq_all = _unit(mm_store[concat_store_rows[q_all_pos]])

        tr_comb, _ = compute_truth(lambda a, b: _unit(mm_store[concat_store_rows[a:b]]), n_cat, q_all_pos, Xq_all, device='cuda', ntop=10000)
        tr_comb = tr_comb.astype(np.int32)
        tr_new_t0, _ = compute_truth(lambda a, b: _unit(mm_store[t0_store_rows[a:b]]), n_t0, np.full(len(q_new_pos), -1, dtype=np.int64), Xq_all[2048:], device='cuda', ntop=10000)
        tr_new_t0 = tr_new_t0.astype(np.int32)
        lease.heartbeat()

        surg_runs, reb_runs = [], []
        for seed in (0, 1, 2):
            # 1. Local Surgery
            W15_t0, _ = _run_dreams_top(c15_t0_p, S5T_DIR / f'oa_{scen_name}_w15_s{seed}.npy', dim=3, seed=seed)
            W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
            Y_t0 = place_all_gpu(top15_t0, lambda a, b: _unit(mm_store[t0_store_rows[a:b]]), W18_t0, C18_t0, device='cuda')
            nr_c, rcen_c, rrad_c, rmass_t0 = _build_t0_rooms(W18_t0, c_mass_t0, seed=seed)
            rcen_t0, rrad_t0, rsp_t0 = rcen_c.copy(), rrad_c.copy(), rcen_c.copy()
            rsp_c = rsp_t0.copy()
            C_c, W_c, rad_c, cm_c = C18_t0, W18_t0, rad18_t0, c_mass_t0.copy()
            islands: list[dict[str, Any]] = []

            Y_surg = np.empty((n_cat, 3), dtype=np.float32)
            Y_surg[:n_t0] = Y_t0
            cur = n_t0
            t_s0 = time.monotonic()
            wave_diags = {}
            for wi, (wname, w_oa_idx) in enumerate(waves_local_idx, 1):
                X_w = _unit(mm_store[rows_oa[w_oa_idx]]).astype(np.float16)
                rw = apply_arrival(
                    X_w, C_c, W_c, rad_c, C15_t0, W15_t0,
                    rcen_c, rrad_c, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's5-oa-{scen_name}-{wname}-s{seed}',
                    device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                    prior_outskirt_islands=islands, c_mass_cur=cm_c, median_cos1_t0=med_cos1_t0,
                    c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
                )
                rmw = update_rooms(
                    rw['W_next'], rw['I15_app'][:, 0], len(C_c), cm_c, nr_c,
                    rsp_c, rsp_t0, dict(FROZEN_RECIPE_V2), seed=seed, step=wi, device='cuda',
                    pos_arr=rw['pos_arr'], overload_parent_ids=rw['overload_parent_ids'],
                )
                Y_surg[cur:cur + len(X_w)] = rw['pos_arr']
                cur += len(X_w)
                if rw.get('outskirt_diag') and isinstance(rw['outskirt_diag'], dict) and rw['outskirt_diag'].get('new_islands'):
                    islands.extend(rw['outskirt_diag']['new_islands'])
                wave_diags[wname] = {
                    'n': int(len(X_w)),
                    'k_added': int(len(rw['C_next']) - len(C_c)),
                    'n_overload': int(len(rw['overload_parent_ids'])) if rw.get('overload_parent_ids') is not None else 0,
                    'route': rw['outskirt_diag'].get('mode') if isinstance(rw.get('outskirt_diag'), dict) else None,
                }
                C_c, W_c, rad_c = rw['C_next'], rw['W_next'], rw['rad_next']
                cm_c, nr_c, rcen_c, rrad_c, rsp_c = rmw['c_mass'], rmw['node_room'], rmw['rcen'], rmw['rrad'], rmw['rspaced']
                del X_w, rw, rmw
            t_surg = time.monotonic() - t_s0
            t0_unmoved = bool(np.array_equal(Y_surg[:n_t0], Y_t0))

            raw_s = score_map(Y_surg, q_all_pos, tr_comb, device='cuda')
            sc_s_old = summarize({k: v[:2048] for k, v in raw_s.items()})
            sc_s_new = summarize({k: v[2048:] for k, v in raw_s.items()})
            sc_s_t0 = summarize(score_map(Y_t0, None, tr_new_t0, device='cuda', q_coords=Y_surg[q_new_pos]))
            pur_s_old = _knn_label_purity_gpu(Y_surg, q_old_pos, lbl_cat, k=15)
            pur_s_new = _knn_label_purity_gpu(Y_surg, q_new_pos, lbl_cat, k=15)
            surg_runs.append({
                'seed': seed, 'wall_s': round(t_surg, 2), 't0_bitwise_unmoved': t0_unmoved,
                'max_cell_occupancy': int(cm_c.max()), 'wave_diags': wave_diags,
                'old': sc_s_old, 'new': sc_s_new,
                'new_wide_t0': {k: sc_s_t0[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000') if k in sc_s_t0},
                'old_purity': pur_s_old, 'new_purity': pur_s_new,
            })
            log(f'    [OA {scen_name} surg s{seed}] ({t_surg:.1f}s) old_w400={sc_s_old["wide400"]} new_w400={sc_s_new["wide400"]} new_B15={sc_s_new["B15"]} new_field15={pur_s_new["agree_field_15"]} new_sub15={pur_s_new["agree_subfield_15"]} t0_unmoved={t0_unmoved}')
            del Y_surg, Y_t0
            lease.heartbeat()

            # 2. Full 18.27M Rebuild Comparator
            W15_f, _ = _run_dreams_top(oa_full_c15_p, S5T_DIR / f'oa_full_w15_s{seed}.npy', dim=3, seed=seed)
            W18_f = build_chain_gpu([C15_full, C18_full], W15_f, parent_ids=[par18_full], rfrac=0.45, K=15, device='cuda')[-1]
            Y_full_oa = place_all_gpu(top15_full, lambda a, b: _unit(mm_store[rows_oa[a:b]]), W18_f, C18_full, device='cuda')
            Y_reb = Y_full_oa[concat_oa_idx]
            raw_r = score_map(Y_reb, q_all_pos, tr_comb, device='cuda')
            sc_r_old = summarize({k: v[:2048] for k, v in raw_r.items()})
            sc_r_new = summarize({k: v[2048:] for k, v in raw_r.items()})
            pur_r_old = _knn_label_purity_gpu(Y_reb, q_old_pos, lbl_cat, k=15)
            pur_r_new = _knn_label_purity_gpu(Y_reb, q_new_pos, lbl_cat, k=15)
            reb_runs.append({
                'seed': seed, 'old': sc_r_old, 'new': sc_r_new,
                'old_purity': pur_r_old, 'new_purity': pur_r_new,
            })
            log(f'    [OA {scen_name} rebuild s{seed}] old_w400={sc_r_old["wide400"]} new_w400={sc_r_new["wide400"]} new_B15={sc_r_new["B15"]} new_field15={pur_r_new["agree_field_15"]} new_sub15={pur_r_new["agree_subfield_15"]}')
            del Y_full_oa, Y_reb
            lease.heartbeat()

        def _agg(runs):
            return {
                'old_mean': {k: round(float(np.mean([r['old'][k] for r in runs])), 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B100', 'B400', 'B10000') if k in runs[0]['old']},
                'new_mean': {k: round(float(np.mean([r['new'][k] for r in runs])), 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B100', 'B400', 'B10000') if k in runs[0]['new']},
                'old_purity_mean': {k: round(float(np.mean([r['old_purity'][k] for r in runs])), 2) for k in runs[0]['old_purity']},
                'new_purity_mean': {k: round(float(np.mean([r['new_purity'][k] for r in runs])), 2) for k in runs[0]['new_purity']},
                'runs': runs,
            }

        res_sc = {
            'scenario': scen_name, 'n_t0': int(n_t0), 'n_total': int(n_cat),
            'surgery': _agg(surg_runs),
            'full_rebuild': _agg(reb_runs),
        }
        res_sc['surgery']['wall_s_mean'] = round(float(np.mean([r['wall_s'] for r in surg_runs])), 2)
        res_sc['surgery']['t0_bitwise_unmoved_all'] = bool(all(r['t0_bitwise_unmoved'] for r in surg_runs))
        res_sc['surgery']['new_wide_t0_w400_mean'] = round(float(np.mean([r['new_wide_t0']['wide400'] for r in surg_runs])), 2)
        top15_t0_p.unlink(missing_ok=True)
        sc_cache.write_text(json.dumps(res_sc, indent=2) + '\n')
        return res_sc

    # 1. Chronological: <2023 base -> 2023 -> 2024 -> 2025-2026
    idx_pre23 = np.flatnonzero(years < 2023).astype(np.int64)
    idx_2023 = np.flatnonzero(years == 2023).astype(np.int64)
    idx_2024 = np.flatnonzero(years == 2024).astype(np.int64)
    idx_2526 = np.flatnonzero(years >= 2025).astype(np.int64)
    res_chrono = _run_oa_scenario('chronological', idx_pre23, [('2023', idx_2023), ('2024', idx_2024), ('2025_2026', idx_2526)])

    # 2. 3-Subfield Withheld
    idx_base_sub = np.flatnonzero(~is_withheld_sub).astype(np.int64)
    idx_wh_sub = np.flatnonzero(is_withheld_sub).astype(np.int64)
    res_sub = _run_oa_scenario('withheld_3subfields', idx_base_sub, [('withheld_3subfields', idx_wh_sub)])

    top15_full_p.unlink(missing_ok=True)
    out = {'chronological': res_chrono, 'withheld_3subfields': res_sub, 'withheld_subfield_names': list(WITHHELD_SUBFIELDS)}
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


# ----------------------------------------------------------------- S5.2b: MiniLM 42M
def run_s5_2b_minilm42m(lease: GpuLease) -> dict[str, Any]:
    cache_p = S5T_DIR / 's5_2b_minilm42m.json'
    if cache_p.exists():
        log('[S5.2b MiniLM 42M] loaded cached s5_2b_minilm42m.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S5.2b: MiniLM 42M (wiki-minilm 41.96M + 5 sequential /data/embeddings/ arrivals, 3 seeds, 3D) ===')
    S5T_DIR.mkdir(parents=True, exist_ok=True)
    import l2fresh

    sdir = RULER_ROOT / 'l/l2/wiki-minilm'
    pop = l2fresh.Pop('wiki-minilm')
    n_t0 = int(pop.n)
    c15_p = sdir / 'level15/centroids.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(sdir / 'level18/centroids.npy'))
    par18_t0 = np.load(sdir / 'par-18-15.i32.npy')[:, :15]
    rad18_t0 = centroid_radii(C18_t0, k=15, device='cuda')
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    # Compute exact top-15 on C18 for 41.96M wiki-minilm (~30s on RTX 5090, 384-d)
    top15_p = S5T_DIR / 'wiki42m_top15_c18.i32.npy'
    cos1_p = S5T_DIR / 'wiki42m_cos1_c18.f32.npy'
    if not top15_p.exists():
        log(f'  [MiniLM 42M] computing exact top-15 on C18 for {n_t0:,} rows (384-d)...')
        t15, s15 = exact_topk(lambda a, b: _unit(pop.read(a, b)), n_t0, C18_t0, k=15, device='cuda')
        np.save(top15_p, t15.astype(np.int32))
        np.save(cos1_p, s15[:, 0].astype(np.float32))
        del t15, s15
    top15_t0 = np.load(top15_p, mmap_mode='r')
    cos1_t0 = np.load(cos1_p)
    cos1_p01 = float(np.percentile(cos1_t0, 1.0))
    med_cos1_t0 = float(np.median(cos1_t0))
    c_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    lease.heartbeat()

    # Load all 5 arriving MiniLM corpora
    arr_vecs: dict[str, np.ndarray] = {}
    offsets: dict[str, tuple[int, int]] = {}
    cur = n_t0
    for name, path in MINILM_ARRIVALS:
        x = _unit(np.load(path, mmap_mode='r')).astype(np.float16)
        arr_vecs[name] = x
        offsets[name] = (cur, cur + len(x))
        cur += len(x)
    n_total = cur
    arr_names = [n for n, _ in MINILM_ARRIVALS]
    X_arr_cat = np.concatenate([arr_vecs[n] for n in arr_names], axis=0)
    log(f'  [MiniLM 42M] base={n_t0:,}, total_after_5_arrivals={n_total:,}')

    # Queries: 2048 old + up to 512 per arriving corpus
    rng = np.random.default_rng(20261129 + 384)
    q_old = np.sort(rng.choice(n_t0, 2048, replace=False))
    q_arr_local = {n: np.sort(rng.choice(len(arr_vecs[n]), min(512, len(arr_vecs[n])), replace=False)) for n in arr_names}
    q_all = np.concatenate([q_old] + [offsets[n][0] + q_arr_local[n] for n in arr_names]).astype(np.int64)
    # Read Xq_old safely via sorted index blocks
    Xq_old = np.empty((len(q_old), 384), dtype=np.float32)
    for i, r in enumerate(q_old):
        Xq_old[i] = _unit(pop.read(int(r), int(r) + 1))[0]
    Xq_all = np.concatenate([Xq_old] + [_unit(arr_vecs[n][q_arr_local[n]]) for n in arr_names], axis=0)

    def fetch_all(a: int, b: int) -> np.ndarray:
        if b <= n_t0:
            return _unit(pop.read(a, b))
        if a >= n_t0:
            return _unit(X_arr_cat[a - n_t0:b - n_t0])
        return np.concatenate([_unit(pop.read(a, n_t0)), _unit(X_arr_cat[:b - n_t0])], axis=0)

    log(f'  [MiniLM 42M] computing exact combined ({n_total:,}) & T0-only 10k truth for {len(q_all)} queries...')
    tr_comb, _ = compute_truth(fetch_all, n_total, q_all, Xq_all, device='cuda', ntop=10000)
    tr_comb = tr_comb.astype(np.int32)
    tr_t0, _ = compute_truth(lambda a, b: _unit(pop.read(a, b)), n_t0, np.concatenate([q_old, np.full(len(q_all) - len(q_old), -1, dtype=np.int64)]), Xq_all, device='cuda', ntop=10000)
    tr_t0 = tr_t0.astype(np.int32)
    lease.heartbeat()

    runs = []
    for seed in (0, 1, 2):
        # Reuse cached S2.3 DREAMS-3D wiki-minilm W15 if available!
        w15_cached = OUT_ROOT / f's2/dreams3d/wiki-minilm_s{seed}.npy'
        if w15_cached.exists():
            W15_t0 = np.load(w15_cached)
        else:
            W15_t0, _ = _run_dreams_top(c15_p, S5T_DIR / f'wiki42m_w15_s{seed}.npy', dim=3, seed=seed)
        W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
        Y_t0 = place_all_gpu(top15_t0, lambda a, b: _unit(pop.read(a, b)), W18_t0, C18_t0, device='cuda')
        nr_c, rcen_c, rrad_c, rmass_t0 = _build_t0_rooms(W18_t0, c_mass_t0, seed=seed)
        rcen_t0, rrad_t0, rsp_t0 = rcen_c.copy(), rrad_c.copy(), rcen_c.copy()
        rsp_c = rsp_t0.copy()
        C_c, W_c, rad_c, cm_c = C18_t0, W18_t0, rad18_t0, c_mass_t0.copy()
        islands: list[dict[str, Any]] = []

        Y_all = np.empty((n_total, 3), dtype=np.float32)
        Y_all[:n_t0] = Y_t0
        step_diags = {}
        t0 = time.monotonic()
        for wi, name in enumerate(arr_names, 1):
            rw = apply_arrival(
                arr_vecs[name], C_c, W_c, rad_c, C15_t0, W15_t0,
                rcen_c, rrad_c, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's5-minilm42m-{name}-s{seed}',
                device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                prior_outskirt_islands=islands, c_mass_cur=cm_c, median_cos1_t0=med_cos1_t0,
                c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
            )
            rmw = update_rooms(
                rw['W_next'], rw['I15_app'][:, 0], len(C_c), cm_c, nr_c,
                rsp_c, rsp_t0, dict(FROZEN_RECIPE_V2), seed=seed, step=wi, device='cuda',
                pos_arr=rw['pos_arr'], overload_parent_ids=rw['overload_parent_ids'],
            )
            a_o, b_o = offsets[name]
            Y_all[a_o:b_o] = rw['pos_arr']
            if rw.get('outskirt_diag') and isinstance(rw['outskirt_diag'], dict) and rw['outskirt_diag'].get('new_islands'):
                islands.extend(rw['outskirt_diag']['new_islands'])
            step_diags[name] = {
                'n': int(len(arr_vecs[name])),
                'k_added': int(len(rw['C_next']) - len(C_c)),
                'route': rw['outskirt_diag'].get('mode') if isinstance(rw.get('outskirt_diag'), dict) else None,
            }
            C_c, W_c, rad_c = rw['C_next'], rw['W_next'], rw['rad_next']
            cm_c, nr_c, rcen_c, rrad_c, rsp_c = rmw['c_mass'], rmw['node_room'], rmw['rcen'], rmw['rrad'], rmw['rspaced']
            del rw, rmw
        t_seq = time.monotonic() - t0
        t0_unmoved = bool(np.array_equal(Y_all[:n_t0], Y_t0))

        raw_c = score_map(Y_all, q_all, tr_comb, device='cuda')
        raw_t0 = score_map(Y_t0, None, tr_t0, device='cuda', q_coords=Y_all[q_all])
        per_dom = {'old': summarize({k: v[:2048] for k, v in raw_c.items()})}
        q_off = 2048
        for name in arr_names:
            nq_d = len(q_arr_local[name])
            sl = slice(q_off, q_off + nq_d)
            per_dom[name] = {
                'combined': summarize({k: v[sl] for k, v in raw_c.items()}),
                'wide_t0': {k: summarize({mk: mv[sl] for mk, mv in raw_t0.items()})[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000')},
                'diag': step_diags[name],
            }
            q_off += nq_d
        runs.append({
            'seed': seed, 'wall_s': round(t_seq, 2), 't0_bitwise_unmoved': t0_unmoved,
            'max_cell_occupancy': int(cm_c.max()), 'per_domain': per_dom,
        })
        log(f'  [MiniLM 42M s{seed}] ({t_seq:.1f}s) old_w400={per_dom["old"]["wide400"]} code_w400={per_dom["code"]["combined"]["wide400"]} bluesky_w400={per_dom["bluesky"]["combined"]["wide400"]} danish_w400={per_dom["danish"]["combined"]["wide400"]} latin_w400={per_dom["latin"]["combined"]["wide400"]} ceb_w400={per_dom["cebuano"]["combined"]["wide400"]}')
        del Y_t0, Y_all
        lease.heartbeat()

    agg = {
        'n_t0': n_t0, 'n_total': n_total,
        'wall_s_mean': round(float(np.mean([r['wall_s'] for r in runs])), 2),
        't0_bitwise_unmoved_all': bool(all(r['t0_bitwise_unmoved'] for r in runs)),
        'old_w400_mean': round(float(np.mean([r['per_domain']['old']['wide400'] for r in runs])), 2),
        'old_w10k_mean': round(float(np.mean([r['per_domain']['old']['wide10000'] for r in runs])), 2),
        'per_domain': {
            n: {
                'n': int(len(arr_vecs[n])),
                'w15_mean': round(float(np.mean([r['per_domain'][n]['combined']['wide15'] for r in runs])), 2),
                'w400_mean': round(float(np.mean([r['per_domain'][n]['combined']['wide400'] for r in runs])), 2),
                'w10k_mean': round(float(np.mean([r['per_domain'][n]['combined']['wide10000'] for r in runs])), 2),
                'B15_mean': round(float(np.mean([r['per_domain'][n]['combined']['B15'] for r in runs])), 2),
                'wide_t0_w400_mean': round(float(np.mean([r['per_domain'][n]['wide_t0']['wide400'] for r in runs])), 2),
                'route_s0': runs[0]['per_domain'][n]['diag']['route'],
            }
            for n in arr_names
        },
        'runs': runs,
    }
    top15_p.unlink(missing_ok=True)
    cache_p.write_text(json.dumps(agg, indent=2) + '\n')
    return agg


def main():
    S5T_DIR.mkdir(parents=True, exist_ok=True)
    log(f'Starting Stage S5.2 Text Confirmation with locked FROZEN_RECIPE_V2_SHA256={FROZEN_RECIPE_V2_SHA256}')
    with GpuLease('rv2-s5-text', 'Stage S5.2 Sealed Native-Encoder Text Confirmation', vram_gb=22.0, est_hours=2.5) as lease:
        r_oa = run_s5_2a_openalex(lease)
        r_ml = run_s5_2b_minilm42m(lease)
        write_json_provenance(
            S5_OUT / 'text_summary.json',
            {'stage': 's5_2_text', 'openalex_18m': r_oa, 'minilm_42m': r_ml},
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Stage S5.2 Text complete ->', S5_OUT / 'text_summary.json')


if __name__ == '__main__':
    main()
