"""Tier 1 (S1): Withheld MONET 15.56M -> 19.33M.

Subcommands:
  t0         Fit T0 2^15 / 2^18 centroids, train T0's own top network (net-t0, width 1024, 100k updates),
             compare net-t0 vs H2 N6 on T0 rows, build T0 map & rooms, compute exact truth (T0 and T0+T1).
  t1_search  Score all T1 rows against T0's 2^18 centroids (exact top-15 cosines + OOD ratio).
  arm0       Frozen append baseline + full scorecard.
  arm1       Novelty threshold sweep (1.15 / 1.30 / 1.50), placement rules (1a / 1b / 1c),
             1-pin vs 1-resplit, spacing spring comparison (0.0 / 0.25 / 1.0), seeds 1 & 2,
             plus H2-N6 leakage side reading.
  arm2       Anchored rebuild (net-t0 on 19.3M refitted centroids) + H2-N6 leakage side reading.
  arm3       Unanchored rebuild (cuML UMAP top on 19.3M refitted centroids, seeds 0, 1, 2).
  freeze     Select and freeze frozen-settings.json (with sha256) and write Tier 1 summary json.
  all        Run all subcommands in order.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    H2_MODEL,
    M1,
    OUT,
    T1,
    check_disk,
    check_gpu_free_min,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
    project_net,
    sha256_file,
    space_rooms,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    apply_lab_frame,
    chain_step,
    compute_centroid_radii_gpu,
    compute_lab_frame,
    compute_ood_ratio,
    compute_truth_gpu,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    run_cuml_umap_subproc,
    run_emeans_subproc,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
    voxel_purity_512,
)

GROUP_NAMES = {
    0: 'old',
    1: 'new_familiar_regular',
    2: 'new_familiar_doubled',
    3: 'new_novel_most_isolated',
    4: 'new_novel_middle_isolated',
    5: 'new_novel_least_isolated',
}
COARSE_GROUPS = {
    0: 'old',
    1: 'new_familiar',
    2: 'new_novel',
}
TARGET_ROOM_SIZE = 10_000  # ~1,556 rooms at 15.6M / ~1,933 rooms at 19.3M (flat-world scale like e3dbal-flat)


def _group_coarse(q_group: np.ndarray) -> np.ndarray:
    return np.where(q_group == 0, 0, np.where(q_group <= 2, 1, 2)).astype(np.uint8)


def _load_m1_vecs_reader():
    X = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    def read(a, b):
        return np.asarray(X[a:b], np.float32)
    return X, read


def _indexed_reader(X_mm, idx_arr):
    d = X_mm.shape[1]
    def read(a, b):
        sel = idx_arr[a:b]
        o = np.argsort(sel)
        out = np.empty((len(sel), d), np.float32)
        out[o] = np.asarray(X_mm[sel[o]], np.float32)
        return out
    return read


def _indexed_slice_reader(X_mm, idx_arr):
    d = X_mm.shape[1]
    def get_fn(s):
        sel = idx_arr[np.asarray(s)]
        o = np.argsort(sel)
        out = np.empty((len(sel), d), np.float32)
        out[o] = np.asarray(X_mm[sel[o]], np.float32)
        return out
    return get_fn


def train_top_network(C15: np.ndarray, out_dir: Path, tag: str = 't1-net0', width: int = 1024, updates: int = 100_000, seed: int = 42) -> Path:
    """Train a T2-recipe top network on T0's 2^15 centroids ONLY (width 1024, 100k updates -> ~12-15 min GPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f'model-u{updates}.pt'
    if (out_dir / 'fit.json').exists() and model_path.exists():
        log(f'top network {tag} already trained: {model_path}')
        return model_path

    n, d = C15.shape
    C15 = np.ascontiguousarray(C15, np.float32)
    C15 /= np.maximum(np.linalg.norm(C15, axis=1, keepdims=True), 1e-12)

    # 1. Exact 15-NN fuzzy graph of C15
    edges_path = out_dir / 'fuzzy_edges.npz'
    manifest_path = out_dir / 'fuzzy_edges.manifest.json'
    fuzzy_json = out_dir / 'fuzzy.json'
    if not fuzzy_json.exists():
        g = lease(f'graph-{tag}')
        t0 = time.monotonic()
        try:
            ids, sims = exact_topk_gpu(C15, n, C15, k=16, tag=f'graph-{tag}')
            knn_s = time.monotonic() - t0
        finally:
            g.release()
        self_m = ids[:, 0] == np.arange(n, dtype=np.int32)
        ki_no_self = np.where(self_m[:, None], ids[:, 1:16], ids[:, :15])
        ks_no_self = np.where(self_m[:, None], sims[:, 1:16], sims[:, :15])
        kd_no_self = (1.0 - np.clip(ks_no_self, -1.0, 1.0)).astype(np.float32)

        sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
        from umap.umap_ import fuzzy_simplicial_set
        from basemap.graph_validation import data_fingerprint

        ki = np.empty((n, 16), dtype=np.int64)
        kd = np.empty((n, 16), dtype=np.float32)
        ki[:, 0] = np.arange(n)
        ki[:, 1:] = ki_no_self
        kd[:, 0] = 0.0
        kd[:, 1:] = kd_no_self
        t1 = time.monotonic()
        f, _, _ = fuzzy_simplicial_set(
            X=np.empty((n, 1), np.float32), n_neighbors=16, random_state=seed,
            metric='euclidean', knn_indices=ki, knn_dists=kd,
        )
        coo = f.tocoo()
        assert coo.nnz > 0 and np.isfinite(coo.data).all()
        np.savez(edges_path, sources=coo.row.astype(np.int32), targets=coo.col.astype(np.int32), weights=coo.data.astype(np.float32), n_nodes=np.int64(n))
        fp_ids, fp = data_fingerprint(C15)
        input_sha = hashlib.sha256(memoryview(C15).cast('B')).hexdigest()
        manifest = {
            'schema': 'graph_manifest.v1', 'n_nodes': int(n), 'n_edges': int(coo.nnz),
            'data_len': int(n), 'data_fingerprint': fp, 'data_fingerprint_n': len(fp_ids),
            'normalized_input_full_sha256': input_sha, 'graph_sha256': sha256_file(edges_path),
            'graph_bytes': edges_path.stat().st_size, 'role_binding': {'role': f'local-surgery {tag}'},
        }
        manifest_path.write_text(json.dumps(manifest, indent=1))
        fuzzy_json.write_text(json.dumps({
            'edge_count': int(coo.nnz), 'knn_gpu_s': round(knn_s, 2),
            'fuzzy_s': round(time.monotonic() - t1, 2), 'input_sha256': input_sha,
            'edges': str(edges_path), 'manifest': str(manifest_path),
        }, indent=1))
        log_ledger('gpu', f'graph-{tag}', knn_s, n=n, edges=int(coo.nnz))

    # 2. T2-recipe ParametricUMAP fit
    fr = json.loads(fuzzy_json.read_text())
    for k, v in dict(GROUPED_NEGATIVES='0', ENDPOINT_REUSE='0', PER_BATCH_EDGE_THRESHOLD='400000000').items():
        os.environ[k] = v
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config, model_state_sha
    from experiments.universality_capacity_20261028 import observed_training
    from basemap.pumap.parametric_umap.core import ParametricUMAP

    g = lease(f'fit-{tag}')
    t0 = time.monotonic()
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(26 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        check_gpu_free_min(1024, f'fit-{tag}')

        recipe = controlled_config(n, fr['edge_count'], 3, d, seed=seed, target_updates=updates)
        kwargs = dict(
            recipe['kwargs'], hidden_dim=width, gpu_resident_data=True, gpu_resident_vram_budget_gb=26,
            require_graph_manifest=True, graph_manifest_path=fr['manifest'], graph_manifest_sha256=sha256_file(fr['manifest']),
        )
        policy = dict(clock='successful_updates', refresh_period=29813, rank_seed_base=271028, repulsion_scale=0.5**0.75, checkpoint_period=50000)
        identity = dict(experiment='local-surgery', cell=tag, seed=seed, dimension=3, input_sha256=fr['input_sha256'], fuzzy_graph=fr['edges'])
        observation = dict(curve_updates=[], export_updates=[updates], checkpoint_dir=str(out_dir), model_dir=str(out_dir))
        Model = observed_training.factory(policy, identity, observation)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = Model(**kwargs)
        resume = sorted(out_dir.glob('ckpt-step*.pt'), key=lambda p: int(p.stem.split('step')[1]))
        model.fit(
            C15, precomputed_edges_path=fr['edges'], random_state=seed,
            checkpoint_every_epochs=0, checkpoint_dir=str(out_dir),
            resume_from=str(resume[-1]) if resume else None, verbose=False,
        )
        torch.cuda.synchronize()
        fit_s = time.monotonic() - t0
        stats = model._train_stats
        assert int(stats['positive_lr_optimizer_steps']) == updates, stats
        loaded = ParametricUMAP.load(str(model_path), device='cuda')
        assert model_state_sha(loaded.model) == model_state_sha(model.model)
        peak = int(torch.cuda.max_memory_allocated())
        del loaded, model
        torch.cuda.empty_cache()
    finally:
        torch.use_deterministic_algorithms(False)
        g.release()

    for p in out_dir.glob('ckpt-step*.pt'):
        p.unlink()
    rec = {
        'tag': tag, 'n': int(n), 'd': int(d), 'width': int(width), 'updates': int(updates),
        'seed': int(seed), 'fit_s': round(fit_s, 2), 'peak_bytes': peak, 'model': str(model_path),
    }
    (out_dir / 'fit.json').write_text(json.dumps(rec, indent=1))
    log_ledger('gpu', f'fit-{tag}', fit_s, width=width, updates=updates)
    log(f'top network {tag} DONE:', json.dumps(rec))
    return model_path


# ------------------------------------------------------------------ Step t0
def cmd_t0():
    check_disk(forecast_gib=12.0, tag='s1_t0')
    t0_dir = T1 / 't0'
    t0_dir.mkdir(parents=True, exist_ok=True)
    if (t0_dir / 't0_summary.json').exists():
        log('s1 t0 already done')
        return

    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    qz = np.load(T1 / 'queries.npz')
    q_m1_pos, q_group, q_domain = qz['q_m1_pos'], qz['q_group'], qz['q_domain']
    X_mm, read_all = _load_m1_vecs_reader()
    n0 = len(t0_pos)

    # 1. Fit T0 2^15 and 2^18 centroids on T0 rows ONLY
    spec_t0 = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(T1 / 't0_pos.i32.npy')}
    C15 = run_emeans_subproc(spec_t0, 1 << 15, t0_dir / 'c15.npy', seed=20261123, epochs=3, tag='t1-t0-15')
    C18 = run_emeans_subproc(spec_t0, 1 << 18, t0_dir / 'c18.npy', seed=20261124, epochs=3, tag='t1-t0-18')

    # 2. Train T0's own top network on C15 ONLY (width 1024, 100k updates)
    net_t0_path = train_top_network(C15, t0_dir / 'net-t0', tag='t1-net0', width=1024, updates=100_000, seed=42)

    # 3. Search T0 rows -> top-15 in C18, par18_15, and centroid radii
    top15_t0_path = t0_dir / 'top15_t0.i32.npy'
    cos1_t0_path = t0_dir / 'cos1_t0.f32.npy'
    par_path = t0_dir / 'par18_15.i32.npy'
    radii_path = t0_dir / 'c18_radii.f32.npy'
    if not top15_t0_path.exists():
        g = lease('t1-t0-search')
        ts = time.monotonic()
        try:
            I15, S15 = exact_topk_gpu(_indexed_reader(X_mm, t0_pos), n0, C18, k=15, tag='t1-t0-c18', chunk=262144)
            par18_15, _ = exact_topk_gpu(C18, len(C18), C15, k=15, tag='t1-t0-par')
            wall = time.monotonic() - ts
        finally:
            g.release()
        np.save(top15_t0_path, I15)
        np.save(cos1_t0_path, S15[:, 0].astype(np.float32))
        np.save(par_path, par18_15)
        log_ledger('gpu', 't1-t0-search', wall, n0=n0)
    if not radii_path.exists():
        cr = compute_centroid_radii_gpu(C18, k=15, tag='t1-t0-cradii')
        np.save(radii_path, cr)

    I15_t0 = np.load(top15_t0_path, mmap_mode='r')
    cos1_t0 = np.load(cos1_t0_path)
    par18_15 = np.load(par_path)

    # 4. Build T0 map with net-t0 (and also build H2 N6 T0 map for comparison!)
    t_map = time.monotonic()
    W15_t0 = project_net(net_t0_path, C15)
    W18_t0 = chain_step(C18, C15, W15_t0, par18_15, rfrac=0.45, K=15)
    np.save(t0_dir / 'w15_t0.npy', W15_t0)
    np.save(t0_dir / 'w18_t0.npy', W18_t0)
    pos_t0 = place_rows_ms10(I15_t0, _indexed_slice_reader(X_mm, t0_pos), W18_t0, C18, threads=12)
    np.save(t0_dir / 'pos_t0.f32.npy', pos_t0)
    U_t0, frame_t0 = compute_lab_frame(pos_t0)
    (t0_dir / 'frame_t0.json').write_text(json.dumps(frame_t0, indent=1))
    log_ledger('cpu', 't1-t0-place', time.monotonic() - t_map, n0=n0)

    # Also build H2 N6 T0 map (only for comparing net-t0 vs H2 N6 on T0 rows!)
    W15_h2 = project_net(H2_MODEL, C15)
    W18_h2 = chain_step(C18, C15, W15_h2, par18_15, rfrac=0.45, K=15)
    pos_t0_h2 = place_rows_ms10(I15_t0, _indexed_slice_reader(X_mm, t0_pos), W18_h2, C18, threads=12)

    # 5. Cut T0 rooms (~1,556 rooms at target 10,000 rows/room) and space them
    c18_mass_t0 = np.bincount(np.asarray(I15_t0[:, 0]), minlength=len(C18)).astype(np.int64)
    k_rooms_t0 = int(round(n0 / TARGET_ROOM_SIZE))
    node_room_t0, _ = cut_rooms_kmeans(W18_t0, c18_mass_t0, k_rooms_t0, seed=0)
    rmass_t0, rcen_t0, rrad_t0 = room_stats(W18_t0, c18_mass_t0, node_room_t0, k_rooms_t0)
    rspaced_t0 = space_rooms(rcen_t0, rrad_t0, scale=1.5, gap=1.3, fixed_mask=None, spring_weight=0.0)
    row_room_t0 = node_room_t0[np.asarray(I15_t0[:, 0])].astype(np.int32)
    vp512_t0 = voxel_purity_512(U_t0, row_room_t0)

    np.savez(
        t0_dir / 'rooms_t0.npz',
        c18_mass=c18_mass_t0, node_room=node_room_t0, rmass=rmass_t0,
        rcen=rcen_t0, rrad=rrad_t0, rspaced=rspaced_t0,
    )
    np.save(t0_dir / 'row_room_t0.i32.npy', row_room_t0)

    # 6. Exact truth for T0 alone (old queries only) AND full T0+T1 (all 4,096 queries in T0+T1 concat order!)
    # Note: we standardize row indexing across ALL Tier 1 arms as: [T0 rows (0..n0-1), T1 rows (n0..N-1)]!
    # Map q_m1_pos -> concat index!
    inv_pos = np.empty(len(X_mm), dtype=np.int32)
    inv_pos[t0_pos] = np.arange(n0, dtype=np.int32)
    inv_pos[t1_pos] = np.arange(n0, n0 + len(t1_pos), dtype=np.int32)
    q_concat_pos = inv_pos[q_m1_pos]
    np.save(T1 / 'q_concat_pos.i32.npy', q_concat_pos)

    q_vecs = np.asarray(X_mm[q_m1_pos], np.float32)  # small (4096, 768)
    old_mask = q_group == 0
    q_t0_local = q_concat_pos[old_mask]
    assert (q_t0_local < n0).all()

    if not (t0_dir / 'truth_t0.i32.npy').exists():
        tt0, _ = compute_truth_gpu(_indexed_reader(X_mm, t0_pos), n0, q_t0_local, q_vecs[old_mask], tag='t1-t0')
        np.save(t0_dir / 'truth_t0.i32.npy', tt0)
    else:
        tt0 = np.load(t0_dir / 'truth_t0.i32.npy')

    if not (T1 / 'truth_full.i32.npy').exists():
        all_idx = np.concatenate([t0_pos, t1_pos])
        tt_full, _ = compute_truth_gpu(_indexed_reader(X_mm, all_idx), len(all_idx), q_concat_pos, q_vecs, tag='t1-full')
        np.save(T1 / 'truth_full.i32.npy', tt_full)

    # Score T0 alone under net-t0 vs H2 N6
    sc_t0 = score_map_gpu(pos_t0, q_t0_local, tt0, tag='t1-t0-net0')
    sc_t0_h2 = score_map_gpu(pos_t0_h2, q_t0_local, tt0, tag='t1-t0-h2')
    np.savez(t0_dir / 'score_t0_net0.npz', **sc_t0)
    np.savez(t0_dir / 'score_t0_h2.npz', **sc_t0_h2)

    s_net0 = summarize_scores_by_group(sc_t0, np.zeros(len(q_t0_local), np.uint8), {0: 'old'})['old']
    s_h2 = summarize_scores_by_group(sc_t0_h2, np.zeros(len(q_t0_local), np.uint8), {0: 'old'})['old']
    gap_vs_h2 = {k: round(s_net0[k] - s_h2[k], 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'R01')}

    summary = {
        'n_t0': int(n0),
        'k15': int(len(C15)),
        'k18': int(len(C18)),
        'k_rooms_t0': int(k_rooms_t0),
        'cos1_t0_p01': round(float(np.percentile(cos1_t0, 1.0)), 5),
        'cos1_t0_p05_p50': [round(float(x), 5) for x in np.percentile(cos1_t0, [5.0, 50.0])],
        'median_c18_mass_t0': float(np.median(c18_mass_t0[c18_mass_t0 > 0])),
        'median_room_mass_t0': float(np.median(rmass_t0[rmass_t0 > 0])),
        'voxel_purity_512_t0': round(vp512_t0, 4),
        'score_t0_net0': s_net0,
        'score_t0_h2_n6': s_h2,
        'net0_minus_h2_n6': gap_vs_h2,
        'net0_within_2pts_of_h2': bool(min(gap_vs_h2[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000')) >= -2.0),
    }
    (t0_dir / 't0_summary.json').write_text(json.dumps(summary, indent=1))
    log('S1 T0 DONE:', json.dumps(summary, indent=1))


# ------------------------------------------------------------------ Step t1_search
def cmd_t1_search():
    t0_dir = T1 / 't0'
    out_ids = T1 / 't1_on_t0_top15.i32.npy'
    out_sims = T1 / 't1_on_t0_sim15.f16.npy'
    out_ood = T1 / 't1_ood_ratio.f32.npy'
    if out_ood.exists():
        log('s1 t1_search already done')
        return
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    X_mm, _ = _load_m1_vecs_reader()
    C18 = np.load(t0_dir / 'c18.npy')
    c18_radii = np.load(t0_dir / 'c18_radii.f32.npy')

    g = lease('t1-search-on-t0')
    ts = time.monotonic()
    try:
        I15, S15 = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), len(t1_pos), C18, k=15, tag='t1-on-t0', chunk=262144)
        wall = time.monotonic() - ts
    finally:
        g.release()
    np.save(out_ids, I15)
    np.save(out_sims, S15.astype(np.float16))
    ood = compute_ood_ratio(S15, I15, c18_radii)
    np.save(out_ood, ood)
    log_ledger('gpu', 't1-search-on-t0', wall, n1=len(t1_pos))

    # Log novelty diagnostics across familiar vs novel (and 4 least isolated!)
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    split = json.loads((T1 / 'split.json').read_text())
    least_ids = [d['id'] for d in split['withheld_by_tier']['least_isolated']]
    cos1_p01 = json.loads((t0_dir / 't0_summary.json').read_text())['cos1_t0_p01']
    cos1_t1 = S15[:, 0]

    diag = {'cos1_t0_p01': cos1_p01, 'sweeps': {}}
    for thr in (1.15, 1.30, 1.50):
        flag = (cos1_t1 < cos1_p01) | (ood > thr)
        m_fam = t1_kind < 2
        m_nov = t1_kind == 2
        m_least = np.isin(t1_dom, least_ids)
        diag['sweeps'][str(thr)] = {
            'total_flagged': int(flag.sum()),
            'novel_capture': round(float(flag[m_nov].mean()), 4),
            'least_isolated_capture': round(float(flag[m_least].mean()), 4),
            'familiar_false_flag': round(float(flag[m_fam].mean()), 4),
            'cos1_only_novel': round(float((cos1_t1[m_nov] < cos1_p01).mean()), 4),
            'ood_only_novel': round(float((ood[m_nov] > thr).mean()), 4),
        }
    (T1 / 'novelty_diag.json').write_text(json.dumps(diag, indent=1))
    log('T1 novelty diag:', json.dumps(diag, indent=1))


# ------------------------------------------------------------------ Shared Tier 1 evaluation helper
def eval_tier1_arm(
    arm_name: str,
    pos_all: np.ndarray,
    row_room_all: np.ndarray,
    rooms_after_spaced: np.ndarray,
    untouched_room_ids: np.ndarray,
    n_t0_rooms: int,
    new_room_start_id: int,
    extra: dict,
    align_procrustes: bool = False,
) -> dict:
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    n0 = len(t0_pos)

    L1 = np.load(M1 / 'labels-l1.i32.npy')
    dom_all = np.concatenate([L1[t0_pos], L1[t1_pos]]).astype(np.int32)
    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    split = json.loads((T1 / 'split.json').read_text())
    least_ids = [d['id'] for d in split['withheld_by_tier']['least_isolated']]

    # 1. Neighborhood scores (GPU)
    sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f't1-{arm_name}')
    arm_dir = T1 / 'arms' / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    np.savez(arm_dir / 'scores.npz', **sc)

    by_fine = summarize_scores_by_group(sc, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
    by_coarse = summarize_scores_by_group(sc, _group_coarse(q_group), COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)

    # 2. Stability
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    stab = stability_metrics(
        pos_t0, pos_all[:n0], rz0['rspaced'], rz0['rrad'],
        rooms_after_spaced, untouched_room_ids, align_procrustes=align_procrustes,
    )

    # 3. Containment & voxel purity
    U_all, _ = compute_lab_frame(pos_all)
    vp512 = voxel_purity_512(U_all, row_room_all)
    t1_rooms = row_room_all[n0:]
    m_nov = t1_kind == 2
    m_least = np.isin(t1_dom, least_ids)
    nov_in_new = float((t1_rooms[m_nov] >= new_room_start_id).mean()) if new_room_start_id <= int(row_room_all.max()) else 0.0
    least_in_new = float((t1_rooms[m_least] >= new_room_start_id).mean()) if new_room_start_id <= int(row_room_all.max()) else 0.0

    res = {
        'arm': arm_name,
        'scores_coarse': by_coarse,
        'scores_fine': by_fine,
        'stability': stab,
        'containment': {
            'novel_in_new_rooms': round(nov_in_new, 4),
            'least_isolated_in_new_rooms': round(least_in_new, 4),
            'voxel_purity_512': round(vp512, 4),
            'far_gt30_all_queries_pct': round(100.0 * float((sc['far_dist'] > 30.0).mean()), 4),
            'far_gt30_novel_pct': round(100.0 * float((sc['far_dist'][q_group >= 3] > 30.0).mean()), 4),
            **extra.get('containment', {}),
        },
        'visitor': {
            't0_rooms_total': int(n_t0_rooms),
            't0_rooms_untouched': int(len(untouched_room_ids)),
            't0_rooms_untouched_share': round(len(untouched_room_ids) / max(n_t0_rooms, 1), 4),
            'total_rooms_after': int(len(rooms_after_spaced)),
            **extra.get('visitor', {}),
        },
        'cost': extra.get('cost', {}),
    }
    (arm_dir / 'summary.json').write_text(json.dumps(res, indent=1))
    log(f'ARM {arm_name} DONE:', json.dumps({
        'old_w15_w100_w400': [by_coarse['old']['wide15'], by_coarse['old']['wide100'], by_coarse['old']['wide400']],
        'fam_w15_w100_w400': [by_coarse['new_familiar']['wide15'], by_coarse['new_familiar']['wide100'], by_coarse['new_familiar']['wide400']],
        'nov_w15_w100_w400': [by_coarse['new_novel']['wide15'], by_coarse['new_novel']['wide100'], by_coarse['new_novel']['wide400']],
        'nov_pur15': by_coarse['new_novel'].get('purity15'),
        't0_unmoved': stab['t0_unmoved_share'],
        'nov_in_new': res['containment']['novel_in_new_rooms'],
        'vp512': res['containment']['voxel_purity_512'],
    }))
    return res


# ------------------------------------------------------------------ Arm 0: Frozen append
def cmd_arm0():
    arm_dir = T1 / 'arms' / 'arm0'
    if (arm_dir / 'summary.json').exists():
        log('s1 arm0 already done')
        return
    t0_start = time.monotonic()
    t0_dir = T1 / 't0'
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    X_mm, _ = _load_m1_vecs_reader()
    C18 = np.load(t0_dir / 'c18.npy')
    W18 = np.load(t0_dir / 'w18_t0.npy')
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    row_room_t0 = np.load(t0_dir / 'row_room_t0.i32.npy')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    I15_t1 = np.load(T1 / 't1_on_t0_top15.i32.npy', mmap_mode='r')

    pos_t1 = place_rows_ms10(I15_t1, _indexed_slice_reader(X_mm, t1_pos), W18, C18, threads=12)
    pos_all = np.concatenate([pos_t0, pos_t1], axis=0)
    row_room_t1 = rz0['node_room'][np.asarray(I15_t1[:, 0])].astype(np.int32)
    row_room_all = np.concatenate([row_room_t0, row_room_t1], axis=0)
    wall = time.monotonic() - t0_start
    log_ledger('cpu', 't1-arm0-place', wall, n1=len(t1_pos))

    n_r0 = len(rz0['rspaced'])
    eval_tier1_arm(
        'arm0', pos_all, row_room_all, rz0['rspaced'], np.arange(n_r0, dtype=np.int32),
        n_r0, n_r0 + 1,
        extra={'containment': {'familiar_false_flag': 0.0}, 'cost': {'cpu_wall_s': round(wall, 1)}},
    )


# ------------------------------------------------------------------ Arm 1: Local surgery
def run_arm1_variant(
    ratio_thr: float,
    rule: str,
    seed: int = 0,
    overload_factor: float = 2.0,
    min_group_size: int = 30,
    spring_weight: float = 0.0,
    resplit_old: bool = False,
    net_override: Path | None = None,
    save_full_arrays: bool = False,
    tag_suffix: str = '',
) -> dict:
    """Execute Arm 1 (Local surgery) in 5 steps on Tier 1."""
    name = f'arm1_{rule}_thr{ratio_thr:.2f}_spr{spring_weight:.2f}_s{seed}' + ('_resplit' if resplit_old else '') + tag_suffix
    arm_dir = T1 / 'arms' / name
    if (arm_dir / 'summary.json').exists():
        log(f's1 {name} already done')
        return json.loads((arm_dir / 'summary.json').read_text())

    check_disk(forecast_gib=3.0, tag=f's1_{name}')
    t_wall0 = time.monotonic()
    gpu_s_total = 0.0

    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    n0, n1 = len(t0_pos), len(t1_pos)
    X_mm, _ = _load_m1_vecs_reader()

    C15_t0 = np.load(t0_dir / 'c15.npy')
    W15_t0 = np.load(t0_dir / 'w15_t0.npy')
    C18_t0 = np.load(t0_dir / 'c18.npy')
    W18_t0 = np.load(t0_dir / 'w18_t0.npy')
    K18_0 = len(C18_t0)
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    I15_t0 = np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')
    row_room_t0 = np.load(t0_dir / 'row_room_t0.i32.npy')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_t0 = rz0['node_room'].copy()
    c18_mass_t0 = rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)

    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    cos1_p01 = t0_sum['cos1_t0_p01']
    med_c18 = t0_sum['median_c18_mass_t0']
    med_room = t0_sum['median_room_mass_t0']

    I15_t1_0 = np.load(T1 / 't1_on_t0_top15.i32.npy', mmap_mode='r')
    S15_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy', mmap_mode='r')
    ood_t1 = np.load(T1 / 't1_ood_ratio.f32.npy')
    cos1_t1 = np.asarray(S15_t1_0[:, 0], np.float32)

    # ---- Step 1: Novelty & Overload Test ----
    raw_nov_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_nov_mask)  # indices into T1 (0..n1-1)
    log(f'{name}: raw flagged novel = {len(raw_nov_idx):,} ({100*len(raw_nov_idx)/n1:.1f}% of T1)')

    # ---- Step 2: New centroids on novel pool (cached by ratio_thr & seed!) ----
    pool_dir = T1 / 'surgery_cache' / f'nov_thr{ratio_thr:.2f}_s{seed}'
    pool_dir.mkdir(parents=True, exist_ok=True)
    if not (pool_dir / 'novel_centroids.npz').exists():
        nov_m1_idx = t1_pos[raw_nov_idx]
        np.save(pool_dir / 'raw_nov_m1_idx.i32.npy', nov_m1_idx)
        k_cand_fine = max(8, int(round(len(raw_nov_idx) / 64.0)))
        spec_nov = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(pool_dir / 'raw_nov_m1_idx.i32.npy')}
        C_nov_cand = run_emeans_subproc(spec_nov, k_cand_fine, pool_dir / 'c_nov_cand.npy', seed=20261130 + seed, epochs=3, tag=f't1-nov-f-s{seed}')

        # Straggler filter: assign flagged rows to candidate new centroids; keep only clusters with >= min_group_size
        # AND where new centroid beats T0's nearest centroid (so isolated familiar outliers fall back to frozen append!)
        g = lease(f't1-nov-filter-s{seed}')
        ts = time.monotonic()
        try:
            I_cand, S_cand = exact_topk_gpu(_indexed_reader(X_mm, nov_m1_idx), len(nov_m1_idx), C_nov_cand, k=1, tag=f't1-nov-fassign')
            gpu_s_total += time.monotonic() - ts
        finally:
            g.release()
        c_ass = I_cand[:, 0]
        c_sim = S_cand[:, 0]
        beats_t0 = c_sim >= cos1_t1[raw_nov_idx]
        cnt_cand = np.bincount(c_ass[beats_t0], minlength=len(C_nov_cand))
        keep_c = np.flatnonzero(cnt_cand >= min_group_size)
        C_nov_fine = C_nov_cand[keep_c]

        # Re-check which flagged rows belong to a kept new centroid
        keep_mask_in_cand = np.zeros(len(C_nov_cand), dtype=bool)
        keep_mask_in_cand[keep_c] = True
        kept_nov_local = beats_t0 & keep_mask_in_cand[c_ass]
        kept_nov_t1_idx = raw_nov_idx[kept_nov_local]
        kept_nov_m1_idx = t1_pos[kept_nov_t1_idx]
        np.save(pool_dir / 'kept_nov_m1_idx.i32.npy', kept_nov_m1_idx)

        # Coarse anchors for novel pool: 1 per 32 fine centroids (at least 8)
        k_nov_coarse = max(8, int(round(len(C_nov_fine) / 32.0)))
        spec_nov_kept = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(pool_dir / 'kept_nov_m1_idx.i32.npy')}
        C_nov_coarse = run_emeans_subproc(spec_nov_kept, k_nov_coarse, pool_dir / 'c_nov_coarse.npy', seed=20261140 + seed, epochs=3, tag=f't1-nov-c-s{seed}')

        # Parent links: C_nov_fine -> 15 nearest C_nov_coarse, and C_nov_coarse -> 15 nearest C15_t0 (for rule 1c!)
        g = lease(f't1-nov-par-s{seed}')
        ts = time.monotonic()
        try:
            par_nf_nc, _ = exact_topk_gpu(C_nov_fine, len(C_nov_fine), C_nov_coarse, k=min(15, len(C_nov_coarse)), tag='t1-nf-nc')
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nov_coarse, len(C_nov_coarse), C15_t0, k=15, tag='t1-nc-c15')
            gpu_s_total += time.monotonic() - ts
        finally:
            g.release()

        np.savez(
            pool_dir / 'novel_centroids.npz',
            C_nov_fine=C_nov_fine, C_nov_coarse=C_nov_coarse,
            par_nf_nc=par_nf_nc, par_nc_c15=par_nc_c15, sim_nc_c15=sim_nc_c15,
            kept_nov_t1_idx=kept_nov_t1_idx, raw_flagged_n=len(raw_nov_idx),
            cand_fine_n=len(C_nov_cand),
        )

    nz = np.load(pool_dir / 'novel_centroids.npz')
    C_nov_fine = nz['C_nov_fine']
    C_nov_coarse = nz['C_nov_coarse']
    par_nf_nc = nz['par_nf_nc']
    par_nc_c15 = nz['par_nc_c15']
    sim_nc_c15 = nz['sim_nc_c15']
    kept_nov_t1_idx = nz['kept_nov_t1_idx']

    is_kept_nov = np.zeros(n1, dtype=bool)
    is_kept_nov[kept_nov_t1_idx] = True
    fam_false_flag = float(is_kept_nov[t1_kind < 2].mean())
    nov_flagged = float(is_kept_nov[t1_kind == 2].mean())
    log(f'{name}: kept novel={len(kept_nov_t1_idx):,}, k_fine={len(C_nov_fine)}, k_coarse={len(C_nov_coarse)}, nov_flag={nov_flagged:.4f}, fam_false_flag={fam_false_flag:.4f}')

    # ---- Step 2b: Overloaded T0 cells -> split into 2..4 children (cached by ratio_thr & seed!) ----
    split_cache = pool_dir / f'splits_of{overload_factor:.1f}.npz'
    if not split_cache.exists():
        non_nov_t1_c0 = np.asarray(I15_t1_0[~is_kept_nov, 0])
        add_c18 = np.bincount(non_nov_t1_c0, minlength=K18_0)
        mass_after_c18 = c18_mass_t0 + add_c18
        # Overloaded: arrived new non-novel rows AND mass_after > overload_factor * median_c18 AND grew >= 25%
        over_cells = np.flatnonzero((add_c18 > 0) & (mass_after_c18 > overload_factor * med_c18) & (add_c18 >= 0.25 * np.maximum(c18_mass_t0, 1)))
        log(f'{name}: overloaded T0 fine cells = {len(over_cells):,}')

        # Group member indices for overloaded cells only
        t0_c0 = np.asarray(I15_t0[:, 0])
        t1_c0 = np.asarray(I15_t1_0[:, 0])
        is_over_cell = np.zeros(K18_0, dtype=bool)
        is_over_cell[over_cells] = True
        m_t0_over = is_over_cell[t0_c0]
        m_t1_over = (~is_kept_nov) & is_over_cell[t1_c0]

        # Collect M1 positions per overloaded cell
        over_t0_idx = np.flatnonzero(m_t0_over)
        over_t1_idx = np.flatnonzero(m_t1_over)
        cell_t0 = t0_c0[over_t0_idx]
        cell_t1 = t1_c0[over_t1_idx]
        # Sort by cell id
        o0 = np.argsort(cell_t0, kind='stable')
        o1 = np.argsort(cell_t1, kind='stable')
        c0_s, idx0_s = cell_t0[o0], over_t0_idx[o0]
        c1_s, idx1_s = cell_t1[o1], over_t1_idx[o1]
        u0, s0 = np.unique(c0_s, return_index=True)
        e0 = np.r_[s0[1:], len(c0_s)]
        map0 = {int(c): idx0_s[a:b] for c, a, b in zip(u0, s0, e0)}
        u1, s1 = np.unique(c1_s, return_index=True)
        e1 = np.r_[s1[1:], len(c1_s)]
        map1 = {int(c): idx1_s[a:b] for c, a, b in zip(u1, s1, e1)}

        rng = np.random.default_rng(20261150 + seed)
        split_vecs = []
        split_parents = []
        # Gather all vectors for overloaded cells in sorted M1 order once (fast sequential read!)
        all_m1_needed = np.concatenate([t0_pos[over_t0_idx], t1_pos[over_t1_idx]])
        u_m1, inv_m1 = np.unique(all_m1_needed, return_inverse=True)
        X_over = np.asarray(X_mm[u_m1], np.float32) if len(u_m1) else np.zeros((0, 768), np.float32)
        inv0 = inv_m1[:len(over_t0_idx)]
        inv1 = inv_m1[len(over_t0_idx):]
        # Map local index inside over_t0_idx -> X_over
        pos_in_over0 = np.full(n0, -1, np.int32)
        pos_in_over0[over_t0_idx] = inv0
        pos_in_over1 = np.full(n1, -1, np.int32)
        pos_in_over1[over_t1_idx] = inv1

        for c in over_cells:
            c = int(c)
            p0_loc = pos_in_over0[map0[c]] if c in map0 else np.empty(0, np.int32)
            p1_loc = pos_in_over1[map1[c]] if c in map1 else np.empty(0, np.int32)
            loc = np.concatenate([p0_loc, p1_loc])
            if len(loc) < 8:
                continue
            Xc = X_over[loc]
            parts = int(np.clip(round(len(loc) / max(med_c18, 1.0)), 2, 4))
            parts = min(parts, len(loc) // 2)
            if parts < 2:
                continue
            # Spherical k-means (15 iters)
            K_init = Xc[rng.choice(len(Xc), parts, replace=False)].copy()
            K_init /= np.maximum(np.linalg.norm(K_init, axis=1, keepdims=True), 1e-12)
            for _ in range(15):
                ass = (Xc @ K_init.T).argmax(axis=1)
                S = np.zeros_like(K_init)
                np.add.at(S, ass, Xc)
                nr = np.linalg.norm(S, axis=1)
                lv = nr > 1e-8
                K_init[lv] = S[lv] / nr[lv, None]
            for ch_v in K_init:
                split_vecs.append(ch_v)
                split_parents.append(c)

        C_split = np.asarray(split_vecs, np.float32) if split_vecs else np.zeros((0, 768), np.float32)
        split_par = np.asarray(split_parents, np.int32)
        # Find 15 nearest T0 centroids for each split child so micro_source10 places it under its parent
        if len(C_split) > 0:
            g = lease(f't1-split-par-s{seed}')
            ts = time.monotonic()
            try:
                par_sp_t0, _ = exact_topk_gpu(C_split, len(C_split), C18_t0, k=15, tag='t1-split-par')
                gpu_s_total += time.monotonic() - ts
            finally:
                g.release()
            # Ensure parent cell is column 0 (keeps split child strictly inside parent's local ball!)
            for i, p_id in enumerate(split_par):
                if par_sp_t0[i, 0] != p_id:
                    rest = [x for x in par_sp_t0[i] if x != p_id][:14]
                    par_sp_t0[i] = [p_id] + rest
        else:
            par_sp_t0 = np.zeros((0, 15), np.int32)
        np.savez(
            split_cache,
            over_cells=over_cells, C_split=C_split, split_par=split_par, par_sp_t0=par_sp_t0,
            over_t0_idx=over_t0_idx,
        )

    sz = np.load(split_cache)
    over_cells = sz['over_cells']
    C_split = sz['C_split']
    split_par = sz['split_par']
    par_sp_t0 = sz['par_sp_t0']
    over_t0_idx = sz['over_t0_idx']

    # Appended centroid table: [C18_t0 (0..K18_0-1), C_nov_fine, C_split]
    C_app = np.concatenate([C18_t0, C_nov_fine, C_split], axis=0)
    nov_start = K18_0
    split_start = K18_0 + len(C_nov_fine)

    # Exact top-15 of T1 rows (and overloaded T0 rows for 1-resplit) against C_app (cached per pool+splits!)
    app_search_path = pool_dir / f't1_on_app_of{overload_factor:.1f}.i32.npy'
    app_resplit_path = pool_dir / f't0over_on_app_of{overload_factor:.1f}.i32.npy'
    if not app_search_path.exists():
        g = lease(f't1-app-search-s{seed}')
        ts = time.monotonic()
        try:
            I15_t1_app, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app, k=15, tag='t1-on-app', chunk=262144)
            if len(over_t0_idx) > 0:
                I15_t0over_app, _ = exact_topk_gpu(_indexed_reader(X_mm, t0_pos[over_t0_idx]), len(over_t0_idx), C_app, k=15, tag='t0over-on-app', chunk=262144)
            else:
                I15_t0over_app = np.zeros((0, 15), np.int32)
            gpu_s_total += time.monotonic() - ts
        finally:
            g.release()
        np.save(app_search_path, I15_t1_app)
        np.save(app_resplit_path, I15_t0over_app)
    I15_t1_app = np.load(app_search_path, mmap_mode='r')
    I15_t0over_app = np.load(app_resplit_path, mmap_mode='r')

    # ---- Step 3: Place new centroids (rules 1a, 1b, 1c) ----
    net_path = net_override if net_override is not None else (t0_dir / 'net-t0' / 'model-u100000.pt')
    pushed_anchors = 0
    if rule in ('1a', '1b'):
        W_nc = project_net(net_path, C_nov_coarse)
        if rule == '1b':
            W_nc, pushed_anchors = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
    elif rule == '1c':
        # Similarity-weighted mean of 15 nearest T0 coarse centroids (C15_t0, W15_t0), then push as 1b
        w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
        w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
        W_nc = np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])
        W_nc, pushed_anchors = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
    else:
        raise ValueError(f'Unknown placement rule: {rule}')

    W_nf = chain_step(C_nov_fine, C_nov_coarse, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nov_coarse)))
    if len(C_split) > 0:
        W_sp = chain_step(C_split, C18_t0, W18_t0, par_sp_t0, rfrac=0.45, K=15)
    else:
        W_sp = np.zeros((0, 3), np.float64)
    W_app = np.concatenate([W18_t0, W_nf, W_sp], axis=0)

    # Row placement
    pos_t1_new = place_rows_ms10(I15_t1_app, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
    if resplit_old and len(over_t0_idx) > 0:
        pos_t0_after = pos_t0.copy()
        pos_t0_after[over_t0_idx] = place_rows_ms10(I15_t0over_app, _indexed_slice_reader(X_mm, t0_pos[over_t0_idx]), W_app, C_app, threads=12)
    else:
        pos_t0_after = pos_t0  # 1-pin: zero old rows move!
    pos_all = np.concatenate([pos_t0_after, pos_t1_new], axis=0)

    # ---- Step 4: Rooms and spacing ----
    # Assign every row to its nearest centroid in C_app (for T0 rows under 1-pin, keep T0 centroid id!)
    c0_t0_after = np.asarray(I15_t0[:, 0]).copy()
    if resplit_old and len(over_t0_idx) > 0:
        c0_t0_after[over_t0_idx] = np.asarray(I15_t0over_app[:, 0])
    c0_t1_after = np.asarray(I15_t1_app[:, 0])
    c0_all = np.concatenate([c0_t0_after, c0_t1_after])
    app_mass = np.bincount(c0_all, minlength=len(C_app)).astype(np.int64)

    # Start with T0 room assignments for T0 centroids + split children inherit parent's T0 room
    node_room_after = np.full(len(C_app), -1, dtype=np.int32)
    node_room_after[:K18_0] = node_room_t0
    if len(split_par) > 0:
        node_room_after[split_start:] = node_room_t0[split_par]

    # Check overloaded T0 rooms (among T0 + split centroids)
    t0_and_sp_mask = np.zeros(len(C_app), dtype=bool)
    t0_and_sp_mask[:K18_0] = True
    t0_and_sp_mask[split_start:] = True
    rmass_after_old = np.bincount(node_room_after[t0_and_sp_mask], weights=app_mass[t0_and_sp_mask], minlength=n_r0)
    grew_room = rmass_after_old > rmass_t0 + 0.25 * np.maximum(rmass_t0, 1.0)
    over_rooms = np.flatnonzero(grew_room & (rmass_after_old > overload_factor * med_room))
    over_rooms_set = set(int(x) for x in over_rooms)
    untouched_rooms = np.array([r for r in range(n_r0) if r not in over_rooms_set], dtype=np.int32)

    # Split overloaded rooms cleanly: first part keeps original room id, extra parts get appended ids
    next_room_id = n_r0
    split_room_ids = list(over_rooms.astype(int))
    for r_id in over_rooms:
        r_id = int(r_id)
        mem_nodes = np.flatnonzero(node_room_after == r_id)
        parts = max(2, int(round(rmass_after_old[r_id] / max(med_room, 1.0))))
        parts = min(parts, len(mem_nodes))
        if parts >= 2:
            sub_lab, _ = cut_rooms_kmeans(W_app[mem_nodes], np.maximum(app_mass[mem_nodes], 1), parts, seed=seed)
            # Part 0 keeps r_id; parts 1.. get new ids
            for p_i in range(1, int(sub_lab.max()) + 1):
                node_room_after[mem_nodes[sub_lab == p_i]] = next_room_id
                split_room_ids.append(next_room_id)
                next_room_id += 1

    # Cut new rooms on novel centroids C_nov_fine
    new_room_start = next_room_id
    nov_mass_total = int(app_mass[nov_start:split_start].sum())
    k_new_rooms = max(2, int(round(nov_mass_total / TARGET_ROOM_SIZE)))
    nov_nodes = np.arange(nov_start, split_start)
    nov_lab, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), k_new_rooms, seed=seed)
    node_room_after[nov_nodes] = new_room_start + nov_lab
    n_rooms_after = int(node_room_after.max()) + 1

    rmass_after, rcen_after, rrad_after = room_stats(W_app, app_mass, node_room_after, n_rooms_after)
    # Warm-start spacing from T0's spaced centers for untouched rooms!
    init_pos = rcen_after.copy()
    init_pos[untouched_rooms] = rspaced_t0[untouched_rooms]
    fixed_mask = np.zeros(n_rooms_after, dtype=bool)
    fixed_mask[untouched_rooms] = True
    rspaced_after = space_rooms(init_pos, rrad_after, scale=1.5, gap=1.3, fixed_mask=fixed_mask, spring_weight=spring_weight)

    row_room_all = node_room_after[c0_all].astype(np.int32)
    wall_total = time.monotonic() - t_wall0
    log_ledger('cpu', f't1-{name}', wall_total - gpu_s_total, gpu_s=round(gpu_s_total, 2), new_rooms=n_rooms_after - new_room_start, split_rooms=len(over_rooms))

    res = eval_tier1_arm(
        name, pos_all, row_room_all, rspaced_after, untouched_rooms,
        n_r0, new_room_start,
        extra={
            'containment': {
                'ratio_thr': ratio_thr, 'rule': rule, 'seed': seed, 'spring_weight': spring_weight,
                'resplit_old': resplit_old, 'pushed_coarse_anchors': int(pushed_anchors),
                'k_new_coarse': int(len(C_nov_coarse)), 'k_new_fine': int(len(C_nov_fine)),
                'overloaded_cells': int(len(over_cells)), 'split_children': int(len(C_split)),
                'familiar_false_flag': round(fam_false_flag, 5),
                'novel_flagged_kept': round(nov_flagged, 4),
            },
            'visitor': {
                'split_rooms_t0': int(len(over_rooms)),
                'split_rooms_after': int(len(split_room_ids)),
                'new_rooms': int(n_rooms_after - new_room_start),
            },
            'cost': {
                'wall_s': round(wall_total, 1),
                'gpu_s': round(gpu_s_total, 1),
                'tiles_rebuilt_share': round((len(split_room_ids) + (n_rooms_after - new_room_start)) / max(n_rooms_after, 1), 4),
            },
        },
    )

    if save_full_arrays:
        arm_dir = T1 / 'arms' / name
        np.save(arm_dir / 'pos_all.f32.npy', pos_all)
        np.save(arm_dir / 'row_room_all.i32.npy', row_room_all)
        np.savez(
            arm_dir / 'rooms_after.npz',
            node_room=node_room_after, rmass=rmass_after, rcen=rcen_after, rrad=rrad_after,
            rspaced=rspaced_after, untouched_rooms=untouched_rooms,
            split_room_ids=np.array(split_room_ids, np.int32),
            new_room_start=np.int32(new_room_start),
        )
    return res


def cmd_arm1():
    # 1. Sweep novelty ratio_thr over (1.15, 1.30, 1.50) with rule 1b (default)
    sweep_res = {}
    for thr in (1.15, 1.30, 1.50):
        sweep_res[thr] = run_arm1_variant(thr, '1b', seed=0, spring_weight=0.25)

    # Pick best threshold: highest novel_in_new_rooms + wide100_novel among those with fam_false_flag < 0.05 (else lowest false flag)
    valid_thrs = [t for t, r in sweep_res.items() if r['containment']['familiar_false_flag'] < 0.05]
    cands = valid_thrs if valid_thrs else list(sweep_res.keys())
    best_thr = max(cands, key=lambda t: (
        sweep_res[t]['scores_coarse']['new_novel']['wide100'] + 20.0 * sweep_res[t]['containment']['novel_in_new_rooms']
    ))
    log(f'Best novelty ratio_thr on Tier 1: {best_thr} (valid <5% FF: {valid_thrs})')

    # 2. Compare all 3 placement rules (1a, 1b, 1c) at best_thr
    r_1a = run_arm1_variant(best_thr, '1a', seed=0, spring_weight=0.25)
    r_1b = sweep_res[best_thr]
    r_1c = run_arm1_variant(best_thr, '1c', seed=0, spring_weight=0.25)

    # Pick best placement rule by novel wide100 + wide400 - 10 * far_gt30_novel
    rules = {'1a': r_1a, '1b': r_1b, '1c': r_1c}
    best_rule = max(rules, key=lambda rl: (
        rules[rl]['scores_coarse']['new_novel']['wide15']
        + rules[rl]['scores_coarse']['new_novel']['wide100']
        + rules[rl]['scores_coarse']['new_novel']['wide400']
        - 5.0 * rules[rl]['containment']['far_gt30_novel_pct']
    ))
    log(f'Best placement rule on Tier 1: {best_rule}')

    # 3. Spring comparison (0.0 vs 0.25 vs 1.0) + 1-resplit comparison + save full arrays for winner (for S4!)
    run_arm1_variant(best_thr, best_rule, seed=0, spring_weight=0.0)
    run_arm1_variant(best_thr, best_rule, seed=0, spring_weight=1.0)
    run_arm1_variant(best_thr, best_rule, seed=0, spring_weight=0.25, resplit_old=True)

    # Save full arrays for the winner (re-run with save_full_arrays=True under canonical tag 'winner')
    run_arm1_variant(best_thr, best_rule, seed=0, spring_weight=0.25, save_full_arrays=True, tag_suffix='_winner')

    # 4. Seeds 1 & 2 on the winning configuration (spread check!)
    run_arm1_variant(best_thr, best_rule, seed=1, spring_weight=0.25)
    run_arm1_variant(best_thr, best_rule, seed=2, spring_weight=0.25)

    # 5. Labelled side reading: place new centroids with existing H2 N6 network (shows what leakage is worth)
    run_arm1_variant(best_thr, best_rule, seed=0, spring_weight=0.25, net_override=H2_MODEL, tag_suffix='_leak_h2n6')


# ------------------------------------------------------------------ Arm 2: Anchored rebuild
def cmd_arm2():
    """Anchored rebuild: refitted 19.3M centroids (reusing m/hunt-monet's exact 2^15 & 2^18 centroids + top15-18!),
    positioned with net-t0 (and labelled side reading with H2 N6)."""
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    all_idx = np.concatenate([t0_pos, t1_pos])
    n0 = len(t0_pos)
    X_mm, _ = _load_m1_vecs_reader()

    C15_full = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18_full = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    par18_15_full = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    I15_full_m1 = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    n_r0 = len(rz0['rcen'])

    for tag, model_p in (('arm2_net0', t0_dir / 'net-t0' / 'model-u100000.pt'), ('arm2_leak_h2n6', H2_MODEL)):
        arm_dir = T1 / 'arms' / tag
        if (arm_dir / 'summary.json').exists():
            log(f's1 {tag} already done')
            continue
        t_s = time.monotonic()
        W15 = project_net(model_p, C15_full)
        W18 = chain_step(C18_full, C15_full, W15, par18_15_full, rfrac=0.45, K=15)
        # Re-order I15 into concat order [t0_pos, t1_pos]
        I15_concat = np.empty((len(all_idx), 15), dtype=np.int32)
        I15_concat[:n0] = I15_full_m1[t0_pos]
        I15_concat[n0:] = I15_full_m1[t1_pos]
        pos_all = place_rows_ms10(I15_concat, _indexed_slice_reader(X_mm, all_idx), W18, C18_full, threads=12)

        # Rooms seeded from T0's room centers + k-means++ seeds for the new mass
        c18_mass = np.bincount(I15_concat[:, 0], minlength=len(C18_full)).astype(np.int64)
        k_total_rooms = int(round(len(all_idx) / TARGET_ROOM_SIZE))
        k_extra = max(1, k_total_rooms - n_r0)
        rng = np.random.default_rng(0)
        # Pick extra seeds weighted by distance from T0 room centers
        from scipy.spatial import cKDTree
        d_to_old, _ = cKDTree(rz0['rcen']).query(W18, k=1)
        probs = (d_to_old ** 2) * np.maximum(c18_mass, 1)
        probs /= probs.sum()
        extra_seeds = W18[rng.choice(len(W18), size=k_extra, replace=False, p=probs)]
        init_c = np.vstack([rz0['rcen'], extra_seeds])
        node_room, _ = cut_rooms_kmeans(W18, c18_mass, len(init_c), seed=0, init_centers=init_c)
        rmass, rcen, rrad = room_stats(W18, c18_mass, node_room, len(init_c))
        rspaced = space_rooms(rcen, rrad, scale=1.5, gap=1.3)
        row_room_all = node_room[I15_concat[:, 0]].astype(np.int32)
        wall = time.monotonic() - t_s
        log_ledger('cpu', f't1-{tag}', wall, n=len(all_idx))

        eval_tier1_arm(
            tag, pos_all, row_room_all, rspaced, np.arange(n_r0, dtype=np.int32),
            n_r0, n_r0,
            extra={'cost': {'cpu_wall_s': round(wall, 1), 'tiles_rebuilt_share': 1.0}},
        )


# ------------------------------------------------------------------ Arm 3: Unanchored rebuild
def cmd_arm3():
    """Unanchored rebuild: refitted 19.3M centroids, fresh cuML 3D UMAP top (seeds 0, 1, 2)."""
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    all_idx = np.concatenate([t0_pos, t1_pos])
    n0 = len(t0_pos)
    X_mm, _ = _load_m1_vecs_reader()

    C15_path = M1 / 'levels' / '15' / 'centroids.npy'
    C15_full = np.load(C15_path)
    C18_full = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    par18_15_full = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    I15_full_m1 = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    n_r0 = len(rz0['rcen'])

    I15_concat = np.empty((len(all_idx), 15), dtype=np.int32)
    I15_concat[:n0] = I15_full_m1[t0_pos]
    I15_concat[n0:] = I15_full_m1[t1_pos]
    c18_mass = np.bincount(I15_concat[:, 0], minlength=len(C18_full)).astype(np.int64)

    for seed in (0, 1, 2):
        tag = f'arm3_umap_s{seed}'
        arm_dir = T1 / 'arms' / tag
        if (arm_dir / 'summary.json').exists():
            log(f's1 {tag} already done')
            continue
        t_s = time.monotonic()
        W15 = run_cuml_umap_subproc(C15_path, arm_dir / 'w15_umap.npy', seed=seed, n_neighbors=15, tag='t1-arm3')
        W18 = chain_step(C18_full, C15_full, W15, par18_15_full, rfrac=0.45, K=15)
        pos_all = place_rows_ms10(I15_concat, _indexed_slice_reader(X_mm, all_idx), W18, C18_full, threads=12)

        k_total_rooms = int(round(len(all_idx) / TARGET_ROOM_SIZE))
        node_room, _ = cut_rooms_kmeans(W18, c18_mass, k_total_rooms, seed=seed)
        rmass, rcen, rrad = room_stats(W18, c18_mass, node_room, k_total_rooms)
        rspaced = space_rooms(rcen, rrad, scale=1.5, gap=1.3)
        row_room_all = node_room[I15_concat[:, 0]].astype(np.int32)
        wall = time.monotonic() - t_s
        log_ledger('cpu', f't1-{tag}', wall, seed=seed)

        # Match each T0 room to its majority-overlap room in Arm 3 so stability metrics are meaningful
        row_room_t0 = np.load(t0_dir / 'row_room_t0.i32.npy')
        # Fast majority match: sample 500k T0 rows
        sub = np.arange(0, n0, max(1, n0 // 500_000))
        a0, a3 = row_room_t0[sub], row_room_all[sub]
        pairs = a0.astype(np.int64) * k_total_rooms + a3.astype(np.int64)
        up, uc = np.unique(pairs, return_counts=True)
        o = np.argsort(-uc)
        matched = np.zeros(n_r0, dtype=np.int32)
        seen = np.zeros(n_r0, dtype=bool)
        for p_val in up[o]:
            r0_i, r3_i = divmod(int(p_val), k_total_rooms)
            if not seen[r0_i]:
                matched[r0_i] = r3_i
                seen[r0_i] = True
        rspaced_matched = rspaced[matched]

        eval_tier1_arm(
            tag, pos_all, row_room_all, rspaced_matched, np.arange(n_r0, dtype=np.int32),
            n_r0, k_total_rooms + 1,
            extra={'cost': {'wall_s': round(wall, 1), 'tiles_rebuilt_share': 1.0}},
            align_procrustes=True,
        )


# ------------------------------------------------------------------ Freeze settings after Tier 1
def cmd_freeze():
    arms_dir = T1 / 'arms'
    all_summaries = {}
    for p in sorted(arms_dir.glob('*/summary.json')):
        all_summaries[p.parent.name] = json.loads(p.read_text())

    # Identify winning Arm 1 config
    winner_name = [k for k in all_summaries if k.endswith('_winner')][0]
    w = all_summaries[winner_name]
    c = w['containment']

    # Check spring comparison (0.0 vs 0.25 vs 1.0)
    spr_opts = {}
    for spr in (0.0, 0.25, 1.0):
        k = f"arm1_{c['rule']}_thr{c['ratio_thr']:.2f}_spr{spr:.2f}_s0"
        if k in all_summaries:
            spr_opts[spr] = all_summaries[k]['stability']
    # Pick spring with lowest p95 room displacement (ties -> 0.25)
    best_spring = min(spr_opts, key=lambda s: spr_opts[s]['room_disp_p95_radii']) if spr_opts else 0.25

    frozen = {
        'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'chosen_from': winner_name,
        'novelty_cos1_percentile': 1.0,
        'novelty_ood_ratio_threshold': float(c['ratio_thr']),
        'overload_factor': 2.0,
        'min_group_size': 30,
        'placement_rule': str(c['rule']),
        'spring_weight': float(best_spring),
        'target_room_size': int(TARGET_ROOM_SIZE),
        'chain_radius_frac': 0.45,
        'chain_k': 15,
        'spacing_scale': 1.5,
        'spacing_gap': 1.3,
        'resplit_old_default': False,
    }
    raw_bytes = json.dumps(frozen, indent=1, sort_keys=True).encode('utf-8')
    frozen['settings_sha256'] = hashlib.sha256(raw_bytes).hexdigest()
    (OUT / 'frozen-settings.json').write_text(json.dumps(frozen, indent=1, sort_keys=True))
    (T1 / 'all_summaries.json').write_text(json.dumps(all_summaries, indent=1))
    log('FROZEN SETTINGS:', json.dumps(frozen, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('t0', 'all'):
        cmd_t0()
    if cmd in ('t1_search', 'all'):
        cmd_t1_search()
    if cmd in ('arm0', 'all'):
        cmd_arm0()
    if cmd in ('arm1', 'all'):
        cmd_arm1()
    if cmd in ('arm2', 'all'):
        cmd_arm2()
    if cmd in ('arm3', 'all'):
        cmd_arm3()
    if cmd in ('freeze', 'all'):
        cmd_freeze()
