"""End-to-end smoke test of basemap.recipe on a small synthetic collection, CPU only.

build (levels -> top -> chain -> rows) -> score -> rooms -> update -> score, through the command
line entry point, plus direct checks of the score against a brute-force computation.

The levels step needs faiss.contrib.e_means. When this interpreter does not have it, the test runs
that one step with the interpreter named by BASEMAP_EMEANS_PYTHON (default: the workstation's
env/emeans), forced onto the CPU. When neither exists, the levels are fitted with the package's plain
spherical k-means instead and the test says so; every later step is the same.

Run (repository root):  PYTHONPATH=. python -m pytest -q tests/test_recipe_smoke.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from basemap.recipe import KS, config as cfg
from basemap.recipe.__main__ import main as cli

ROOT = Path(__file__).resolve().parents[1]
D = 32
N_BASE = 30_000
SIZES = (64, 512, 2048)


def _mixture(rng, centers, n, noise):
    lab = rng.integers(0, len(centers), n)
    x = centers[lab] + noise * rng.standard_normal((n, centers.shape[1]))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), lab


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp('recipe-smoke')
    rng = np.random.default_rng(20261127)
    centers = rng.standard_normal((40, D))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    base, _ = _mixture(rng, centers, N_BASE, 0.12)
    familiar, _ = _mixture(rng, centers, 3000, 0.12)
    new_centers = rng.standard_normal((5, D))
    new_centers /= np.linalg.norm(new_centers, axis=1, keepdims=True)
    novel, _ = _mixture(rng, new_centers, 3000, 0.12)
    arrive = np.concatenate([familiar, novel])
    np.save(d / 'base.f32.npy', base)
    np.save(d / 'arrive.f16.npy', arrive.astype(np.float16))
    return {'dir': d, 'base': d / 'base.f32.npy', 'arrive': d / 'arrive.f16.npy', 'n_familiar': 3000, 'n_novel': 3000}


def _fit_levels(data, mapdir):
    """Returns the name of the trainer that fitted the levels."""
    args = ['levels', '--map', str(mapdir), '--vectors', str(data['base']), '--sizes', ','.join(map(str, SIZES)), '--device', 'cpu']
    if importlib.util.find_spec('faiss') and importlib.util.find_spec('faiss.contrib.e_means'):
        cli(args)
        return 'faiss e-means (this interpreter)'
    other = os.environ.get('BASEMAP_EMEANS_PYTHON', str(cfg.MACHINE_DEFAULTS['python_emeans']))
    if Path(other).exists():
        env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='')
        subprocess.run([other, '-m', 'basemap.recipe', *args], check=True, env=env, cwd=str(ROOT))
        return f'faiss e-means ({other})'
    from basemap.recipe.centroids import spherical_kmeans_minibatch
    X = np.load(data['base'])
    for i, k in enumerate(SIZES):
        (mapdir / 'levels' / str(k)).mkdir(parents=True, exist_ok=True)
        np.save(mapdir / 'levels' / str(k) / 'centroids.npy', spherical_kmeans_minibatch(X, k, seed=i, epochs=5, device='cpu'))
    (mapdir / 'recipe.json').write_text(json.dumps({'sizes_coarse_to_fine': list(SIZES), 'rows': len(X), 'dim': D}))
    return 'plain spherical k-means (faiss.contrib.e_means not available)'


@pytest.fixture(scope='module')
def built(data):
    mapdir = data['dir'] / 'map'
    trainer = _fit_levels(data, mapdir)
    print('levels fitted by:', trainer)
    cli(['top', '--map', str(mapdir), '--pca3'])
    cli(['chain', '--map', str(mapdir), '--device', 'cpu'])
    cli(['rows', '--map', str(mapdir), '--vectors', str(data['base']), '--device', 'cpu', '--threads', '4'])
    return mapdir


def test_build_outputs(built):
    world = np.load(built / 'world.npz')
    for s in SIZES:
        C = np.load(built / 'levels' / str(s) / 'centroids.npy')
        assert C.shape == (s, D) and C.dtype == np.float32
        assert np.allclose(np.linalg.norm(C, axis=1), 1.0, atol=1e-4)
        assert world[f'l{s}'].shape == (s, 3) and np.isfinite(world[f'l{s}']).all()
    assert np.array_equal(world['W'], world[f'l{SIZES[-1]}'])
    layer = np.load(built / 'layer.f32.npy')
    assert layer.shape == (N_BASE, 3) and layer.dtype == np.float32 and np.isfinite(layer).all()
    I15 = np.load(built / 'top15.i32.npy')
    assert I15.shape == (N_BASE, 15) and I15.max() < SIZES[-1]
    # a row sits within the placement radius of its nearest centroid: 0.45 x that centroid's nearest-neighbour gap
    from scipy.spatial import cKDTree
    W = world['W']
    gap = cKDTree(np.unique(W, axis=0)).query(W[I15[:, 0]], k=2)[0][:, 1]
    dist = np.linalg.norm(layer - W[I15[:, 0]], axis=1)
    assert (dist <= cfg.CHAIN_RADIUS_FRAC * gap * (1 + 1e-4) + 1e-6).all()


def test_score_matches_brute_force(built, data):
    cli(['score', '--map', str(built), '--vectors', str(data['base']), '--queries', '64', '--device', 'cpu'])
    out = json.loads((built / 'scores.json').read_text())
    assert out['n_queries'] == 64 and out['truth_size'] == N_BASE // 1000
    sc = np.load(built / 'scores.npz')
    q = np.load(built / 'queries-pos.npy')
    X = np.load(data['base'])
    R = np.load(built / 'layer.f32.npy')
    ntop = N_BASE // 1000
    for j in range(0, 64, 7):
        sims = X @ X[q[j]]
        sims[q[j]] = -9
        truth = np.argsort(-sims, kind='stable')[:ntop]
        d2 = ((R - R[q[j]]) ** 2).sum(1)
        d2[q[j]] = np.inf
        near = np.argsort(d2, kind='stable')
        for i, k in enumerate(KS):
            assert abs(np.isin(near[:k], truth).mean() - sc['wide'][j, i]) <= 2 / k  # ties at the k-th place
        assert abs(np.isin(near[:15], truth[:15]).mean() - sc['b15'][j]) <= 2 / 15
    # the map carries neighbourhood structure: far above positions shuffled among rows
    from basemap.recipe.score import score_map, summarize
    truth_all = np.load(built / 'truth-top.i32.npy')
    shuffled = R[np.random.default_rng(0).permutation(len(R))]
    rnd = summarize(score_map(shuffled, q, truth_all, device='cpu'))
    print('map', out['wide15'], out['B15'], 'shuffled', rnd['wide15'], rnd['B15'])
    assert out['wide15'] > 10 * max(rnd['wide15'], 0.5)
    assert out['B15'] > 5 * max(rnd['B15'], 0.5)


def test_update_keeps_existing_rows_and_finds_new_material(built, data):
    cli(['rooms', '--map', str(built), '--device', 'cpu', '--target-room-size', '1500'])
    rooms0 = np.load(built / 'rooms.npz')
    n_rooms0 = len(rooms0['rcen'])
    assert 'node_container' in rooms0 and 'balance_thresholds' in rooms0
    assert int(rooms0['node_container'].max()) + 1 >= 2
    assert n_rooms0 >= 10
    assert int(rooms0['node_room_display'].max()) + 1 <= n_rooms0

    out = data['dir'] / 'map-updated'
    before = {f: (built / f).read_bytes() for f in ('layer.f32.npy', 'world.npz', 'rooms.npz')}
    cli(['update', '--map', str(built), '--vectors', str(data['arrive']), '--out', str(out), '--device', 'cpu', '--threads', '4'])
    assert all((built / f).read_bytes() == b for f, b in before.items()), 'the source map was modified'

    doc = json.loads((out / 'update.json').read_text())
    assert doc['settings_sha256'] == cfg.FROZEN_UPDATE_SETTINGS_SHA256
    assert doc['settings_used']['novelty_mode'] == 'fit_all' and doc['settings_used']['fit_all_margin'] == 0.033
    assert doc['settings_used']['placement_rule'] == '1c' and doc['settings_used']['majority_side_placement'] is True
    assert doc['settings_used']['far_novel_outskirts'] is True
    assert doc['outskirt_diag'] is not None and doc['outskirt_diag']['placement_mode'] in (
        'interior_1c', 'outskirt_new_island', 'outskirt_paired',
    )

    old_layer = np.load(built / 'layer.f32.npy')
    new_layer = np.load(out / 'layer.f32.npy')
    n_arr = data['n_familiar'] + data['n_novel']
    assert new_layer.shape == (N_BASE + n_arr, 3) and np.isfinite(new_layer).all()
    assert np.array_equal(new_layer[:N_BASE], old_layer), 'existing rows moved'
    assert doc['stability']['t0_unmoved_share'] == 1.0

    C_old = np.load(built / 'levels' / str(SIZES[-1]) / 'centroids.npy')
    C_new = np.load(out / 'levels' / str(SIZES[-1]) / 'centroids.npy')
    W_old = np.load(built / 'world.npz')['W']
    W_new = np.load(out / 'world.npz')['W']
    assert np.array_equal(C_new[:len(C_old)], C_old) and np.array_equal(W_new[:len(W_old)], W_old), 'existing centroids changed'
    assert doc['centroids_added'] == len(C_new) - len(C_old) > 0

    top1 = np.load(out / 'top15.i32.npy')[N_BASE:, 0]
    on_new = top1 >= len(C_old)
    assert on_new[data['n_familiar']:].mean() > 0.9, 'novel rows were not given new centroids'
    assert on_new[:data['n_familiar']].mean() < 0.05, 'familiar rows were moved onto new centroids'

    rooms1 = np.load(out / 'rooms.npz')
    assert doc['rooms_added'] == len(rooms1['rcen']) - n_rooms0 >= 1
    assert np.array_equal(rooms1['node_room'][:len(C_old)], rooms0['node_room'])
    assert np.array_equal(rooms1['node_container'][:len(C_old)], rooms0['node_container'])
    assert np.array_equal(rooms1['rspaced_home'], rooms0['rspaced_home'])
    assert np.array_equal(rooms1['rcen_home'], rooms0['rcen_home'])
    assert np.array_equal(rooms1['rmass_home'], rooms0['rmass_home'])
    assert rooms1['c_mass'].sum() == N_BASE + n_arr
    # new coarse anchors were pushed out of the existing rooms' spheres
    new_fine_room = rooms1['node_room'][len(C_old):]
    assert new_fine_room.min() >= n_rooms0

    # score the grown map; rows that arrived are scored as their own group
    both = [str(data['base']), str(data['arrive'])]
    cli(['score', '--map', str(out), '--vectors', *both, '--queries', '256', '--device', 'cpu', '--groups', f'{N_BASE},{N_BASE + data["n_familiar"]}'])
    sc = json.loads((out / 'scores.json').read_text())
    groups = list(sc['groups'].values())
    print('after update', sc['groups'])
    assert len(groups) == 3 and all(g['wide15'] > 5 for g in groups), sc['groups']


def test_frozen_settings_guard(tmp_path):
    good = dict(cfg.FROZEN_UPDATE_SETTINGS, version='x')
    p = tmp_path / 's.json'
    p.write_text(json.dumps(good))
    doc, sha = cfg.load_update_settings(p)
    assert doc['fit_all_margin'] == 0.033 and len(sha) == 64
    p.write_text(json.dumps(dict(good, novelty_ood_ratio_threshold=1.35)))
    with pytest.raises(ValueError, match='novelty_ood_ratio_threshold'):
        cfg.load_update_settings(p)
    assert cfg.load_update_settings(p, strict=False)[0]['novelty_ood_ratio_threshold'] == 1.35
    real = cfg.MACHINE_DEFAULTS['frozen_update_settings']
    if real.exists():
        doc, sha = cfg.load_update_settings(real)
        assert sha == cfg.FROZEN_UPDATE_SETTINGS_SHA256


def test_recipe_is_self_contained_and_models_roundtrip(tmp_path):
    """basemap.recipe has zero imports from basemap.legacy, research, or experiments; models round-trip."""
    import ast
    import torch
    from basemap.recipe.models import MLP, ResidualBottleneckMLP, forward_global, global_checkpoint

    recipe_dir = ROOT / 'basemap' / 'recipe'
    for py in sorted(recipe_dir.glob('*.py')):
        tree = ast.parse(py.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(('basemap.legacy', 'experiments', 'research')), f'{py.name} imports {alias.name}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(('basemap.legacy', 'experiments', 'research')), f'{py.name} imports {node.module}'

    # ResidualBottleneckMLP and MLP checkpoint round-trip
    rng = np.random.default_rng(19)
    X = rng.standard_normal((16, 32)).astype(np.float32)
    for name, mod in (('res', ResidualBottleneckMLP(32, 64, 3, num_layers=3, neck_fraction=0.75)), ('mlp', MLP(32, 64, 3, num_layers=2))):
        ckpt = tmp_path / f'{name}.pt'
        torch.save({'model_state_dict': mod.state_dict()}, ckpt)
        loaded, info = global_checkpoint(str(ckpt), 'cpu')
        assert info['input_dim'] == 32 and info['dimension'] == 3
        out = forward_global(loaded, X, batch=8)
        assert out.shape == (16, 3) and np.isfinite(out).all()


def test_hierarchical_rooms_nesting_and_micro_cells(tmp_path):
    """cut_rooms_hierarchical nests rooms inside containers, handles zero-mass nodes, and works with micro-cells."""
    from basemap.recipe.rooms import cut_rooms_hierarchical
    rng = np.random.default_rng(23)
    pos = rng.standard_normal((600, 3)).astype(np.float64)
    mass = rng.integers(5, 80, size=600).astype(np.float64)
    mass[:15] = 0.0  # zero-mass centroids must still get valid non-negative ids
    # Exercise both direct path and micro-cell path
    for mc in (0, 128):
        res = cut_rooms_hierarchical(pos, mass, target_rooms=40, target_containers=6, micro_cells=mc, seed=0, workers=1)
        nc, nr, nd = res['node_container'], res['node_room_raw'], res['node_room_display']
        assert nc.shape == (600,) and nr.shape == (600,) and nd.shape == (600,)
        assert nc.min() >= 0 and nr.min() >= 0 and nd.min() >= 0
        # Every display room belongs to exactly one container (strict nesting)
        for r in range(res['n_rooms_display']):
            c_ids = np.unique(nc[nd == r])
            assert len(c_ids) == 1
        assert res['thresholds']['dwarf_min_rows'] > 0 and res['thresholds']['giant_max_rows'] > res['thresholds']['dwarf_min_rows']


def test_majority_side_with_fewer_than_15_new_centroids():
    """place_rows_majority_side must work when 7..14 new centroids exist (fewer than K=15)."""
    from basemap.recipe.update import place_rows_majority_side
    rng = np.random.default_rng(7)
    C_old = rng.standard_normal((50, D)).astype(np.float32)
    C_old /= np.linalg.norm(C_old, axis=1, keepdims=True)
    C_new = rng.standard_normal((10, D)).astype(np.float32)
    C_new /= np.linalg.norm(C_new, axis=1, keepdims=True)
    C_next = np.concatenate([C_old, C_new], axis=0)
    W_next = rng.standard_normal((60, 3)).astype(np.float64)
    X_arr = C_new[rng.integers(0, 10, 40)] + 0.05 * rng.standard_normal((40, D)).astype(np.float32)
    X_arr /= np.linalg.norm(X_arr, axis=1, keepdims=True)
    I15_app = np.tile(np.concatenate([np.arange(50, 60), np.arange(0, 5)]), (40, 1)).astype(np.int32)
    I15_old = np.tile(np.arange(0, 15), (40, 1)).astype(np.int32)
    is_new = np.arange(60) >= 50
    pos, stats = place_rows_majority_side(I15_app, I15_old, X_arr, C_next, W_next, is_new, tag='small-new', threads=1, device='cpu')
    assert pos.shape == (40, 3) and np.isfinite(pos).all()
    assert stats['choose_new_share'] == 1.0


def test_place_all_single_thread_and_clears_globals():
    """threads=1 runs in-process and matches forked execution bitwise; _G is cleared after fork."""
    import basemap.recipe.place as rp
    rng = np.random.default_rng(11)
    C = rng.standard_normal((30, D)).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    W = rng.standard_normal((30, 3)).astype(np.float64)
    X = rng.standard_normal((128, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    I15 = np.argsort(-(X @ C.T), axis=1)[:, :15].astype(np.int32)
    p1 = rp.place_all(I15, lambda s: X[s], W, C, {}, threads=1)
    p2 = rp.place_all(I15, lambda s: X[s], W, C, {}, threads=2)
    assert np.array_equal(p1, p2)
    assert rp._G == {}


def test_score_and_topk_and_vectors_guards(tmp_path):
    """Input validation guards fail loudly instead of silently returning corrupt results."""
    from basemap.recipe.__main__ import Vectors
    from basemap.recipe.rooms import push_outside_spheres, stability_metrics
    from basemap.recipe.score import compute_truth, score_map
    from basemap.recipe.topk import centroid_radii, exact_topk

    rng = np.random.default_rng(13)
    X = rng.standard_normal((20, 8)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    with pytest.raises(ValueError, match='n_total > ntop'):
        compute_truth(lambda a, b: X[a:b], 15, np.arange(3), X[:3], device='cpu')
    truth, _ = compute_truth(lambda a, b: X[a:b], 20, np.arange(3), X[:3], device='cpu')
    with pytest.raises(ValueError, match='score_map requires n >'):
        score_map(rng.standard_normal((20, 3)).astype(np.float32), np.arange(3), truth, device='cpu')
    with pytest.raises(ValueError, match='exact_topk requires'):
        exact_topk(X, 20, X[:5], k=6, device='cpu')
    with pytest.raises(ValueError, match='centroid_radii requires'):
        centroid_radii(X[:5], k=5, device='cpu')

    # push_outside_spheres handles empty inputs
    pts_out, pushed = push_outside_spheres(np.zeros((0, 3)), np.zeros((2, 3)), np.ones(2))
    assert pts_out.shape == (0, 3) and pushed == 0
    pts_out, pushed = push_outside_spheres(np.ones((2, 3)), np.zeros((0, 3)), np.zeros(0))
    assert pts_out.shape == (2, 3) and pushed == 0

    # Procrustes alignment must stay a proper rotation (det > 0), never a reflection
    A = rng.standard_normal((12, 3))
    B = A.copy(); B[:, 0] *= -1  # pure reflection
    m_refl = stability_metrics(np.zeros((5, 3)), np.zeros((5, 3)), A, np.ones(12), B, np.arange(12), align_procrustes=True)
    assert m_refl['room_disp_med_radii'] > 0.1

    # Vectors preserves mixed dtypes and rejects mismatched widths or out-of-bounds indices
    p1 = tmp_path / 'a.f16.npy'; p2 = tmp_path / 'b.f32.npy'; p_bad = tmp_path / 'bad.f32.npy'
    a = np.full((4, 8), 0.123456, dtype=np.float16)
    b = np.full((4, 8), 0.123456, dtype=np.float32)
    np.save(p1, a); np.save(p2, b); np.save(p_bad, np.zeros((4, 6), dtype=np.float32))
    v = Vectors([p1, p2])
    assert v.dtype == np.float32
    got = v[np.array([0, 5, -1])]
    assert got.dtype == np.float32 and np.allclose(got[1], b[1], atol=0) and np.allclose(got[2], b[-1], atol=0)
    with pytest.raises(ValueError, match='width'):
        Vectors([p1, p_bad])
    with pytest.raises(IndexError):
        _ = v[np.array([8])]


def test_round6_outskirts_three_way_and_island_persistence(tmp_path):
    """Round 6 place_coarse_outskirts routes near-novel interior, new far-novel island, paired island, and persists via CLI helpers."""
    from basemap.recipe.__main__ import _load_outskirt_islands, _save_outskirt_islands
    from basemap.recipe.update import place_coarse_outskirts

    rng = np.random.default_rng(20261126)
    dim = 64
    # T0 map lives in the first 32 dims; its 3D rooms lie in a ball of radius ~10 around origin
    C15 = np.zeros((128, dim), dtype=np.float32)
    C15[:, :32] = rng.standard_normal((128, 32))
    C15 /= np.linalg.norm(C15, axis=1, keepdims=True)
    W15 = rng.standard_normal((128, 3)).astype(np.float64) * 3.5
    rcen_t0 = rng.standard_normal((40, 3)).astype(np.float64) * 4.0
    rrad_t0 = np.full(40, 0.8, dtype=np.float64)
    rmass_t0 = np.full(40, 1000.0, dtype=np.float64)
    com = np.average(rcen_t0, axis=0, weights=rmass_t0)
    r_shell = float(np.percentile(np.linalg.norm(rcen_t0 - com, axis=1), 95.0))
    frozen = dict(cfg.FROZEN_UPDATE_SETTINGS)
    islands: list[dict] = []

    def _topk15(Q):
        S = Q @ C15.T
        I = np.argsort(-S, axis=1)[:, :15].astype(np.int32)
        V = np.take_along_axis(S, I, axis=1).astype(np.float32)
        return I, V

    # Case A: Near-novel batch spread across T0 subspace -> interior_1c
    C_near = C15[:12] + 0.15 * rng.standard_normal((12, dim)).astype(np.float32)
    C_near /= np.linalg.norm(C_near, axis=1, keepdims=True)
    par, sim = _topk15(C_near)
    W_near, diag_near = place_coarse_outskirts(C_near, par, sim, W15, rcen_t0, rrad_t0, rcen_t0, rrad_t0, rmass_t0, islands, frozen, tag='near')
    assert diag_near['placement_mode'] == 'interior_1c'
    assert len(islands) == 0 and W_near.shape == (12, 3)

    # Case C1: Far-novel tight domain orthogonal to T0 -> outskirt_new_island
    axis1 = np.zeros(dim, dtype=np.float32); axis1[32] = 1.0
    C_far1 = axis1[None, :] + 0.04 * rng.standard_normal((16, dim)).astype(np.float32)
    C_far1 /= np.linalg.norm(C_far1, axis=1, keepdims=True)
    par, sim = _topk15(C_far1)
    W_far1, diag_far1 = place_coarse_outskirts(C_far1, par, sim, W15, rcen_t0, rrad_t0, rcen_t0, rrad_t0, rmass_t0, islands, frozen, tag='far1')
    assert diag_far1['placement_mode'] == 'outskirt_new_island'
    assert diag_far1['far_ratio_d15_over_d_int'] >= frozen['far_novel_ratio_thr']
    assert len(islands) == 1
    assert np.linalg.norm(W_far1.mean(axis=0) - com) > r_shell + 3.0

    # Round-trip island persistence (simulating a second sequential CLI `update` run)
    _save_outskirt_islands(tmp_path, islands)
    islands_reloaded = _load_outskirt_islands(tmp_path)
    assert len(islands_reloaded) == 1 and islands_reloaded[0]['tag'] == 'far1'
    assert np.array_equal(islands_reloaded[0]['C_nc'], islands[0]['C_nc'])
    assert np.array_equal(islands_reloaded[0]['W_nc'], islands[0]['W_nc'])

    # Case B: Related far-novel batch close to far1 -> outskirt_paired beside far1
    axis1b = np.zeros(dim, dtype=np.float32); axis1b[32] = 0.96; axis1b[33] = 0.28
    C_pair = axis1b[None, :] + 0.04 * rng.standard_normal((14, dim)).astype(np.float32)
    C_pair /= np.linalg.norm(C_pair, axis=1, keepdims=True)
    par, sim = _topk15(C_pair)
    W_pair, diag_pair = place_coarse_outskirts(C_pair, par, sim, W15, rcen_t0, rrad_t0, rcen_t0, rrad_t0, rmass_t0, islands_reloaded, frozen, tag='far1b')
    assert diag_pair['placement_mode'] == 'outskirt_paired'
    assert diag_pair['paired_with'] == 'far1'

    # Case C2: Second unrelated far-novel domain -> separate outskirt_new_island far from far1
    axis2 = np.zeros(dim, dtype=np.float32); axis2[48] = 1.0
    C_far2 = axis2[None, :] + 0.04 * rng.standard_normal((16, dim)).astype(np.float32)
    C_far2 /= np.linalg.norm(C_far2, axis=1, keepdims=True)
    par, sim = _topk15(C_far2)
    W_far2, diag_far2 = place_coarse_outskirts(C_far2, par, sim, W15, rcen_t0, rrad_t0, rcen_t0, rrad_t0, rmass_t0, islands_reloaded, frozen, tag='far2')
    assert diag_far2['placement_mode'] == 'outskirt_new_island'
    assert len(islands_reloaded) == 3
    d_paired = float(np.linalg.norm(W_pair.mean(axis=0) - W_far1.mean(axis=0)))
    d_unrel = float(np.linalg.norm(W_far2.mean(axis=0) - W_far1.mean(axis=0)))
    assert d_unrel > 2.0 * d_paired, f'unrelated island ({d_unrel:.2f}) should sit far from paired island ({d_paired:.2f})'
