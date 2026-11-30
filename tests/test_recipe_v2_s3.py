"""Stage S3.1 unit tests: bitwise CUDA determinism, scale invariance (2D & 3D),
per-component mutual-kNN mixed-batch routing, overload child splitting, and direct float64 placement."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from basemap.recipe.centroids import spherical_kmeans_minibatch
from basemap.recipe.config import FROZEN_UPDATE_SETTINGS
from basemap.recipe.place import place
from basemap.recipe.rooms import cut_rooms_kmeans, room_stats
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import centroid_radii, exact_topk
from basemap.recipe.update import apply_arrival, update_rooms


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for GPU determinism test')
def test_cuda_spherical_kmeans_bitwise_determinism():
    rng = np.random.default_rng(42)
    X = _unit(rng.standard_normal((8192, 128)).astype(np.float32))
    C1 = spherical_kmeans_minibatch(X, k=128, seed=7, epochs=5, device='cuda')
    C2 = spherical_kmeans_minibatch(X, k=128, seed=7, epochs=5, device='cuda')
    C3 = spherical_kmeans_minibatch(X, k=128, seed=7, epochs=5, device='cuda')
    assert np.array_equal(C1, C2), 'CUDA spherical_kmeans_minibatch must be 100% bitwise deterministic'
    assert np.array_equal(C1, C3), 'CUDA spherical_kmeans_minibatch must be 100% bitwise deterministic'


@pytest.mark.parametrize('dim', [2, 3])
def test_direct_f64_and_clump_modes_scale_and_voronoi(dim: int):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(100 + dim)
    D = _unit(rng.standard_normal((128, 32)).astype(np.float32))
    W = rng.standard_normal((128, dim)).astype(np.float64) * 5.0
    X = _unit(D[rng.integers(0, 128, size=256)] + 0.1 * rng.standard_normal((256, 32)).astype(np.float32))
    I15, _ = exact_topk(X, len(X), D, k=15, device='cpu')

    tree1 = cKDTree(W)
    p_dir = place(I15, X, W, D, tree1, K=15, rfrac=0.45, direct_f64=True, clump_mode='none')
    p_leg = place(I15, X, W, D, tree1, K=15, rfrac=0.45, direct_f64=False, clump_mode='none')
    assert np.allclose(p_dir, p_leg, atol=1e-4, rtol=1e-4)

    for mode in ('none', 'radial_power', 'voronoi_power'):
        y1 = place(I15, X, W, D, tree1, K=15, rfrac=0.45, direct_f64=True, clump_mode=mode, W_uniq=W)
        # Voronoi invariant: every placed point stays strictly closer to its assigned anchor than any other!
        nearest_placed = tree1.query(y1, k=1)[1]
        assert np.array_equal(nearest_placed, I15[:, 0]), f'clump_mode={mode} crossed Voronoi boundary!'
        # Scale invariance across s in {0.01, 100.0}
        for s in (0.01, 100.0):
            Ws = W * s
            ts = cKDTree(Ws)
            ys = place(I15, X, Ws, D, ts, K=15, rfrac=0.45, direct_f64=True, clump_mode=mode, W_uniq=Ws)
            assert np.allclose(ys, y1 * s, rtol=1e-5, atol=1e-9), f'scale invariance failed for mode={mode}, s={s}'


def _make_synthetic_map(dim: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    # Build a synthetic base map in subspace dims 0..23
    d = 48
    n_base = 2000
    k_c15 = 32
    k_fine = 64
    centers = _unit(np.hstack([rng.standard_normal((k_c15, 24)), np.zeros((k_c15, 24))]).astype(np.float32))
    W15 = rng.standard_normal((k_c15, dim)).astype(np.float64) * 3.0
    X_base = _unit(centers[rng.integers(0, k_c15, size=n_base)] + np.hstack([0.12 * rng.standard_normal((n_base, 24)), np.zeros((n_base, 24))]).astype(np.float32))
    C_fine = spherical_kmeans_minibatch(X_base, k=k_fine, seed=0, epochs=5, device='cpu')
    par_f_15, _ = exact_topk(C_fine, k_fine, centers, k=15, device='cpu')
    from basemap.recipe.place import chain_step, place_rows
    W_fine = chain_step(C_fine, centers, W15, par_f_15, rfrac=0.45, K=15)
    I15_base, S15_base = exact_topk(X_base, n_base, C_fine, k=15, device='cpu')
    pos_base = place_rows(I15_base, lambda idx: X_base[idx], W_fine, C_fine, threads=1)
    c_mass = np.bincount(I15_base[:, 0], minlength=k_fine).astype(np.int64)
    node_room, _ = cut_rooms_kmeans(W_fine, np.maximum(c_mass, 1), 8, seed=0)
    rmass, rcen, rrad = room_stats(W_fine, c_mass, node_room, int(node_room.max()) + 1)
    rad_fine = centroid_radii(C_fine, k=15, device='cpu')
    cos1_p01 = float(np.percentile(S15_base[:, 0], 1.0))

    # Build a far-novel OOD arrival clustered tightly around an orthogonal pole in dims 24..35
    # (mirrors real OOD domains like RxRx1/GZ2: tight internal cosine ~0.92 vs ~0.0 to T0 -> far_ratio > 2.5)
    pole1 = np.zeros(d, dtype=np.float32); pole1[24] = 1.0
    ood_c = _unit(pole1[None, :] + np.hstack([np.zeros((8, 24)), 0.14 * rng.standard_normal((8, 12)), np.zeros((8, 12))]).astype(np.float32))
    X_ood1 = _unit(ood_c[rng.integers(0, 8, size=600)] + np.hstack([np.zeros((600, 24)), 0.03 * rng.standard_normal((600, 12)), np.zeros((600, 12))]).astype(np.float32))
    # Build a related sibling OOD arrival (like RxRx3 after RxRx1: novel vs ood1, yet closer to ood1 than to T0 -> triggers outskirt_paired!)
    pole2 = np.zeros(d, dtype=np.float32); pole2[24] = 0.70; pole2[25] = 0.71414
    ood_c2 = _unit(pole2[None, :] + np.hstack([np.zeros((8, 24)), 0.14 * rng.standard_normal((8, 12)), np.zeros((8, 12))]).astype(np.float32))
    X_ood2 = _unit(ood_c2[rng.integers(0, 8, size=600)] + np.hstack([np.zeros((600, 24)), 0.03 * rng.standard_normal((600, 12)), np.zeros((600, 12))]).astype(np.float32))
    return dict(
        X_base=X_base, C15=centers, W15=W15, C_fine=C_fine, W_fine=W_fine, pos_base=pos_base,
        c_mass=c_mass, node_room=node_room, rmass=rmass, rcen=rcen, rrad=rrad,
        rad_fine=rad_fine, cos1_p01=cos1_p01, X_ood1=X_ood1, X_ood2=X_ood2,
    )


@pytest.mark.parametrize('dim', [2, 3])
def test_update_scale_invariance(dim: int):
    """Coordinates, routing, cluster IDs, and B@k/wide@k must be strictly invariant across s in {0.01, 1.0, 100.0}."""
    m = _make_synthetic_map(dim=dim, seed=202 + dim)
    frozen = dict(FROZEN_UPDATE_SETTINGS)
    frozen.update({
        'outskirt_scale_invariant': True,
        'per_component_routing': True,
        'hubness_aware_outskirts': True,
        'interior_anchor_relax_steps': 20,
        'min_group_size': 15,
        'target_room_size': 200,
        'new_room_balance_dwarf_min_rows': 50,
        'new_room_balance_giant_max_rows': 600,
        'new_room_balance_giant_part_rows': 300,
    })

    def _run_at_scale(s: float):
        W15 = m['W15'] * s
        Wf = m['W_fine'] * s
        rcen = m['rcen'] * s
        rrad = m['rrad'] * s
        rsp = rcen.copy()
        islands = []
        r1 = apply_arrival(
            m['X_ood1'], m['C_fine'], Wf, m['rad_fine'], m['C15'], W15,
            rcen, rrad, frozen, m['cos1_p01'], seed=0, tag='ood1',
            device='cpu', threads=1, rcen_t0=rcen, rrad_t0=rrad, rmass_t0=m['rmass'],
            prior_outskirt_islands=islands, c_mass_cur=m['c_mass'],
        )
        rm1 = update_rooms(
            r1['W_next'], r1['I15_app'][:, 0], len(Wf), m['c_mass'], m['node_room'],
            rsp, rsp, frozen, seed=0, step=1, device='cpu', pos_arr=r1['pos_arr'],
            overload_parent_ids=r1['overload_parent_ids'],
        )
        # Second arrival pairs with first outskirt island (tests Case B scale invariance too!)
        r2 = apply_arrival(
            m['X_ood2'], r1['C_next'], r1['W_next'], r1['rad_next'], m['C15'], W15,
            rm1['rcen'], rm1['rrad'], frozen, m['cos1_p01'], seed=0, tag='ood2',
            device='cpu', threads=1, rcen_t0=rcen, rrad_t0=rrad, rmass_t0=m['rmass'],
            prior_outskirt_islands=islands, c_mass_cur=rm1['c_mass'],
        )
        pos_all = np.concatenate([m['pos_base'] * s, r1['pos_arr'], r2['pos_arr']], axis=0)
        return r1, r2, rm1, pos_all

    r1_1, r2_1, rm1_1, pos_1 = _run_at_scale(1.0)
    assert 'outskirt_new_island' in r1_1['outskirt_diag']['placement_mode']
    assert 'outskirt_paired' in r2_1['outskirt_diag']['placement_mode']

    X_all = np.concatenate([m['X_base'], m['X_ood1'], m['X_ood2']], axis=0)
    # Pad synthetic reference to >10,000 rows so full score_map(KS=15..10000) runs cleanly
    from basemap.recipe.diagnostics import coranking_metrics
    q_pos = np.arange(0, len(X_all), 20, dtype=np.int64)
    cr_1 = coranking_metrics(X_all, pos_1, X_all[q_pos], pos_1[q_pos], q_ref_idx=q_pos, ks=(15, 100, 400), device='cpu')

    for s in (0.01, 100.0):
        r1_s, r2_s, rm1_s, pos_s = _run_at_scale(s)
        assert r1_s['outskirt_diag']['placement_mode'] == r1_1['outskirt_diag']['placement_mode']
        assert r2_s['outskirt_diag']['placement_mode'] == r2_1['outskirt_diag']['placement_mode']
        assert np.array_equal(r1_s['I15_app'], r1_1['I15_app'])
        assert np.array_equal(r2_s['I15_app'], r2_1['I15_app'])
        assert np.array_equal(rm1_s['node_room'], rm1_1['node_room'])
        assert np.allclose(r1_s['W_next'], r1_1['W_next'] * s, rtol=1e-5, atol=1e-8)
        assert np.allclose(r2_s['W_next'], r2_1['W_next'] * s, rtol=1e-5, atol=1e-8)
        assert np.allclose(pos_s, pos_1 * s, rtol=1e-5, atol=1e-5)
        cr_s = coranking_metrics(X_all, pos_s, X_all[q_pos], pos_s[q_pos], q_ref_idx=q_pos, ks=(15, 100, 400), device='cpu')
        for k in ('Qnx15', 'Qnx100', 'Qnx400', 'T15', 'C15'):
            assert abs(cr_s[k] - cr_1[k]) < 1e-4, f'Metric {k} differed at s={s}: {cr_s[k]} vs {cr_1[k]}'


def test_mutual_knn_mixed_batch_routing():
    """Mixed batch (familiar + 2 distinct orthogonal OOD domains) routes each component independently."""
    m = _make_synthetic_map(dim=3, seed=303)
    rng = np.random.default_rng(304)
    # Two distinct tight OOD domains (enough rows so k_nc >= 16 -> >=8 coarse anchors per domain)
    pole1 = np.zeros(48, dtype=np.float32); pole1[24] = 1.0
    ood_a = _unit(pole1[None, :] + np.hstack([np.zeros((16, 24)), 0.14 * rng.standard_normal((16, 12)), np.zeros((16, 12))]).astype(np.float32))
    X_ood_a = _unit(ood_a[rng.integers(0, 16, size=3200)] + np.hstack([np.zeros((3200, 24)), 0.03 * rng.standard_normal((3200, 12)), np.zeros((3200, 12))]).astype(np.float32))
    pole2 = np.zeros(48, dtype=np.float32); pole2[36] = 1.0
    ood_b = _unit(pole2[None, :] + np.hstack([np.zeros((16, 36)), 0.14 * rng.standard_normal((16, 12))]).astype(np.float32))
    X_ood_b = _unit(ood_b[rng.integers(0, 16, size=3200)] + np.hstack([np.zeros((3200, 36)), 0.03 * rng.standard_normal((3200, 12))]).astype(np.float32))
    X_fam = m['X_base'][:400].copy()
    X_mix = np.concatenate([X_fam, X_ood_a, X_ood_b], axis=0)

    frozen = dict(FROZEN_UPDATE_SETTINGS)
    frozen.update({
        'outskirt_scale_invariant': True,
        'per_component_routing': True,
        'hubness_aware_outskirts': True,
        'min_group_size': 15,
    })
    islands = []
    res = apply_arrival(
        X_mix, m['C_fine'], m['W_fine'], m['rad_fine'], m['C15'], m['W15'],
        m['rcen'], m['rrad'], frozen, m['cos1_p01'], seed=0, tag='mixed',
        device='cpu', threads=1, rcen_t0=m['rcen'], rrad_t0=m['rrad'], rmass_t0=m['rmass'],
        prior_outskirt_islands=islands, c_mass_cur=m['c_mass'],
    )
    od = res['outskirt_diag']
    assert od['n_components'] >= 2, f'Expected >=2 components in mixed batch, got {od}'
    assert len(islands) >= 2, f'Expected 2 distinct coastal islands for orthogonal OOD domains, got {len(islands)}'
    # Centers of the two islands must be well separated
    d_isl = float(np.linalg.norm(islands[0]['center'] - islands[1]['center']))
    assert d_isl > 2.0 * float(np.median(m['rrad']))


def test_overload_child_split_keeps_t0_untouched():
    """Heavy familiar arrival triggers overload child splitting while keeping T0 centroids/positions bitwise untouched."""
    m = _make_synthetic_map(dim=3, seed=404)
    rng = np.random.default_rng(405)
    # Flood existing centroid 0 with 800 near-identical familiar rows
    c0_vec = m['C_fine'][0:1]
    X_flood = _unit(np.repeat(c0_vec, 800, axis=0) + 0.03 * rng.standard_normal((800, 48)).astype(np.float32))
    frozen = dict(FROZEN_UPDATE_SETTINGS)
    frozen.update({
        'overload_child_split': True,
        'overload_factor': 2.0,
        'overload_min_abs_mass': 200,
        'overload_min_added_ratio': 0.5,
        'fit_all_margin': 0.50,  # force familiar path so overload splitter handles it
    })
    C_before = m['C_fine'].copy()
    W_before = m['W_fine'].copy()
    res = apply_arrival(
        X_flood, m['C_fine'], m['W_fine'], m['rad_fine'], m['C15'], m['W15'],
        m['rcen'], m['rrad'], frozen, m['cos1_p01'], seed=0, tag='flood',
        device='cpu', threads=1, c_mass_cur=m['c_mass'],
    )
    assert res['meta']['k_nf_overload'] >= 2, f'Expected overload children, got {res["meta"]}'
    assert np.all(res['overload_parent_ids'] == 0)
    # Existing T0 centroids & positions are 100.0% bitwise untouched
    assert np.array_equal(res['C_next'][:len(C_before)], C_before)
    assert np.array_equal(res['W_next'][:len(W_before)], W_before)
    # Arriving rows spread across the new overload children (reducing max occupancy)
    occ = np.bincount(res['I15_app'][:, 0], minlength=len(res['C_next']))
    assert occ.max() < 600, f'Expected overload split to reduce max occupancy below 600, got {occ.max()}'
