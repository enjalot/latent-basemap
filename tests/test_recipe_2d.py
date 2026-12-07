"""The recipe in 2D and 3D on synthetic vectors, CPU only, through the command line.

build (levels by plain spherical k-means, top, chain, rows) -> score -> rooms -> update with a familiar batch
(docks inside the map) -> update with a far-novel batch (an island outside it) -> score; plus init (a new map from
existing levels and row search reproduces the positions), center, and the 2D outskirt placement on its own.

Run (repository root):  PYTHONPATH=. python -m pytest -q tests/test_recipe_2d.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from basemap.recipe import config as cfg
from basemap.recipe.__main__ import main as cli

D = 64
N_BASE = 20_000
SIZES = (64, 512, 2048)


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp('recipe-2d')
    rng = np.random.default_rng(20261129)
    centers = np.zeros((40, D)); centers[:, :32] = rng.standard_normal((40, 32)); centers = _unit(centers)
    lab = rng.integers(0, 40, N_BASE + 3000)
    x = centers[lab] + 0.12 * rng.standard_normal((len(lab), D)) * (np.arange(D) < 32)
    x = _unit(x)
    base, familiar = x[:N_BASE], x[N_BASE:]
    axis = np.zeros(D); axis[40] = 1.0
    far = _unit(axis[None, :] + 0.05 * rng.standard_normal((3000, D)))
    np.save(d / 'base.f32.npy', base); np.save(d / 'familiar.f16.npy', familiar.astype(np.float16)); np.save(d / 'far.f16.npy', far.astype(np.float16))
    # levels once: the recipe's levels step (faiss-cpu >= 1.16 ships faiss.contrib.e_means); plain spherical
    # k-means only where faiss is missing
    lv = d / 'levels-only'
    import importlib.util
    if importlib.util.find_spec('faiss') and importlib.util.find_spec('faiss.contrib.e_means'):
        cli(['levels', '--map', str(lv), '--vectors', str(d / 'base.f32.npy'), '--sizes', ','.join(map(str, SIZES)), '--device', 'cpu'])
        assert json.loads((lv / 'levels' / str(SIZES[-1]) / 'fit.json').read_text())['k'] == SIZES[-1]
    else:
        from basemap.recipe.centroids import spherical_kmeans_minibatch
        for i, k in enumerate(SIZES):
            (lv / 'levels' / str(k)).mkdir(parents=True, exist_ok=True)
            np.save(lv / 'levels' / str(k) / 'centroids.npy', spherical_kmeans_minibatch(base, k, seed=i, epochs=5, device='cpu'))
    return d


def _build(data, dim):
    m = data / f'map{dim}d'
    if (m / 'layer.f32.npy').exists():
        return m
    cli(['init', '--map', str(m), '--from', str(data / 'levels-only'), '--dim', str(dim), '--copy'])
    cli(['top', '--map', str(m), '--umap' if dim == 2 else '--pca'])
    cli(['chain', '--map', str(m), '--device', 'cpu'])
    cli(['rows', '--map', str(m), '--vectors', str(data / 'base.f32.npy'), '--device', 'cpu', '--threads', '4'])
    return m


@pytest.mark.parametrize('dim', [2, 3])
def test_build_update_dock_and_island(data, dim):
    m = _build(data, dim)
    rec = json.loads((m / 'recipe.json').read_text())
    assert rec['map_dim'] == dim and rec['sizes_coarse_to_fine'] == list(SIZES)
    world = np.load(m / 'world.npz'); layer = np.load(m / 'layer.f32.npy')
    assert all(world[f'l{s}'].shape == (s, dim) for s in SIZES) and layer.shape == (N_BASE, dim) and np.isfinite(layer).all()
    if dim == 2:
        assert rec['top_umap']['n_components'] == 2 and rec['top_umap']['random_state'] == cfg.UMAP_TOP['seed']
    cli(['score', '--map', str(m), '--vectors', str(data / 'base.f32.npy'), '--queries', '128', '--device', 'cpu'])
    sc = json.loads((m / 'scores.json').read_text())
    assert sc['wide15'] > 20 and sc['n_queries'] == 128
    cli(['rooms', '--map', str(m), '--device', 'cpu', '--target-room-size', '1000'])
    assert np.load(m / 'rooms.npz')['rcen'].shape[1] == dim

    # a familiar batch docks: rows sit inside the map, nothing that existed moves
    m1 = data / f'map{dim}d-fam'
    cli(['update', '--map', str(m), '--vectors', str(data / 'familiar.f16.npy'), '--out', str(m1), '--device', 'cpu', '--threads', '4'])
    u1 = json.loads((m1 / 'update.json').read_text()); l1 = np.load(m1 / 'layer.f32.npy')
    assert u1['stability']['t0_unmoved_share'] == 1.0 and np.array_equal(l1[:N_BASE], layer) and l1.shape == (N_BASE + 3000, dim)
    assert u1['outskirt_diag'] is None or u1['outskirt_diag']['placement_mode'] == 'interior_1c'
    lo, hi = layer.min(0), layer.max(0)
    assert ((l1[N_BASE:] >= lo - 1e-6) & (l1[N_BASE:] <= hi + 1e-6)).all(1).mean() > 0.99

    # a far-novel batch becomes an island on the ring / shell outside the map
    m2 = data / f'map{dim}d-far'
    cli(['update', '--map', str(m1), '--vectors', str(data / 'far.f16.npy'), '--out', str(m2), '--device', 'cpu', '--threads', '4'])
    u2 = json.loads((m2 / 'update.json').read_text()); l2 = np.load(m2 / 'layer.f32.npy')
    od = u2['outskirt_diag']
    assert od['placement_mode'] == 'outskirt_new_island', od
    assert np.array_equal(l2[:len(l1)], l1) and u2['stability']['t0_unmoved_share'] == 1.0
    assert len(od['landing_center']) == dim and od['dist_to_com'] > od['r_shell_p95']
    isl = json.loads((m2 / 'outskirt_islands.json').read_text())
    assert len(isl) == 1 and np.load(m2 / 'outskirt_islands.npz')['W_0'].shape[1] == dim
    new = l2[len(l1):]
    com = np.load(m / 'rooms.npz')['rcen'].mean(0)
    assert np.median(np.linalg.norm(new - com, axis=1)) > np.percentile(np.linalg.norm(layer - com, axis=1), 99)
    cli(['score', '--map', str(m2), '--vectors', str(data / 'base.f32.npy'), str(data / 'familiar.f16.npy'), str(data / 'far.f16.npy'),
         '--queries', '256', '--device', 'cpu', '--groups', f'{N_BASE},{N_BASE + 3000}'])
    s2 = json.loads((m2 / 'scores.json').read_text())
    assert len(s2['groups']) == 3 and all('wide100' in g for g in s2['groups'].values())


def test_init_reuses_levels_and_search(data):
    """A second map from the first one's levels, top15, cos1 and top: same positions, no search."""
    m = _build(data, 2); m2 = data / 'map2d-again'
    cli(['init', '--map', str(m2), '--from', str(m), '--dim', '2', '--top15', str(m / 'top15.i32.npy'), '--cos1', str(m / 'cos1.f32.npy')])
    assert (m2 / 'levels' / str(SIZES[-1]) / 'centroids.npy').is_symlink()
    cli(['top', '--map', str(m2), '--positions', str(m / 'top.npy')])
    cli(['chain', '--map', str(m2), '--device', 'cpu'])
    cli(['rows', '--map', str(m2), '--vectors', str(data / 'base.f32.npy'), '--device', 'cpu', '--threads', '2'])
    assert np.load(m2 / 'layer.f32.npy').tobytes() == np.load(m / 'layer.f32.npy').tobytes()
    # the same through a storage-order index: vectors stored reversed, mapped back by '@index'
    X = np.load(data / 'base.f32.npy'); np.save(data / 'rev.f32.npy', X[::-1].copy()); np.save(data / 'rev-idx.npy', np.arange(len(X))[::-1].copy())
    m3 = data / 'map2d-indexed'
    cli(['init', '--map', str(m3), '--from', str(m), '--dim', '2', '--top15', str(m / 'top15.i32.npy')])
    cli(['top', '--map', str(m3), '--positions', str(m / 'top.npy')]); cli(['chain', '--map', str(m3), '--device', 'cpu'])
    cli(['rows', '--map', str(m3), '--vectors', f"{data / 'rev.f32.npy'}@{data / 'rev-idx.npy'}", '--device', 'cpu', '--threads', '2'])
    assert np.load(m3 / 'layer.f32.npy').tobytes() == np.load(m / 'layer.f32.npy').tobytes()


def test_center_and_cone_warning(data, tmp_path, capsys):
    from basemap.recipe.__main__ import Vectors, cone_score
    rng = np.random.default_rng(3)
    x = _unit(rng.standard_normal((4000, 16)) * 0.2 + 1.0)                 # a narrow cone
    np.save(tmp_path / 'cone.f32.npy', x)
    assert cone_score(Vectors([str(tmp_path / 'cone.f32.npy')])) > 0.9
    from basemap.recipe.__main__ import _vectors
    _vectors(tmp_path / 'm', [str(tmp_path / 'cone.f32.npy')])
    assert 'WARNING: cone score' in capsys.readouterr().out
    cli(['center', '--map', str(tmp_path / 'm'), '--vectors', str(tmp_path / 'cone.f32.npy')])
    doc = json.loads((tmp_path / 'm' / 'center.json').read_text())
    assert doc['cone_score_before'] > 0.9 and doc['cone_score_after'] < 0.05
    Xc = _vectors(tmp_path / 'm', [str(tmp_path / 'cone.f32.npy')])
    assert 'WARNING' not in capsys.readouterr().out
    assert np.allclose(np.linalg.norm(Xc[0:100], axis=1), 1, atol=1e-5) and np.allclose(Xc[np.arange(5)], Xc[0:5])


def test_outskirts_in_the_plane():
    """Round 6 outskirt routing with a 2D top: interior dock, new island on the ring, paired island beside it."""
    from basemap.recipe.update import place_coarse_outskirts
    rng = np.random.default_rng(20261126)
    C15 = np.zeros((128, D), np.float32); C15[:, :32] = rng.standard_normal((128, 32)); C15 = _unit(C15)
    W15 = rng.standard_normal((128, 2)) * 3.5; rcen = rng.standard_normal((40, 2)) * 4.0; rrad = np.full(40, 0.8); rmass = np.full(40, 1000.0)
    frozen = dict(cfg.FROZEN_UPDATE_SETTINGS); islands = []

    def top15(Q):
        S = Q @ C15.T; I = np.argsort(-S, 1)[:, :15].astype(np.int32); return I, np.take_along_axis(S, I, 1).astype(np.float32)
    near = _unit(C15[:12] + 0.15 * rng.standard_normal((12, D)))
    W, dg = place_coarse_outskirts(near, *top15(near), W15, rcen, rrad, rcen, rrad, rmass, islands, frozen, tag='near')
    assert dg['placement_mode'] == 'interior_1c' and W.shape == (12, 2)
    ax = np.zeros(D); ax[32] = 1
    far = _unit(ax + 0.04 * rng.standard_normal((16, D)))
    W, dg = place_coarse_outskirts(far, *top15(far), W15, rcen, rrad, rcen, rrad, rmass, islands, frozen, tag='far')
    assert dg['placement_mode'] == 'outskirt_new_island' and W.shape == (16, 2) and dg['dist_to_com'] > dg['r_shell_p95'] + 3
    ax2 = np.zeros(D); ax2[32] = 0.96; ax2[33] = 0.28
    pair = _unit(ax2 + 0.04 * rng.standard_normal((14, D)))
    W2, dg = place_coarse_outskirts(pair, *top15(pair), W15, rcen, rrad, rcen, rrad, rmass, islands, frozen, tag='pair')
    assert dg['placement_mode'] == 'outskirt_paired' and dg['paired_with'] == 'far' and W2.shape == (14, 2)


def test_balance_new_rooms_max_merge_dist():
    """max_merge_dist prevents bridging distant dwarf rooms across the map while still merging nearby ones."""
    from basemap.recipe.rooms import balance_new_rooms

    # Three dwarf rooms (each < dwarf_min=2839): room 0 & 1 are 0.5 apart, room 2 is 15.0 away.
    pos = np.array([
        [0.0, 0.0], [0.1, 0.0],
        [0.5, 0.0], [0.6, 0.0],
        [15.0, 0.0], [15.1, 0.0],
    ], dtype=np.float64)
    lab = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    mass = np.array([600.0, 600.0, 600.0, 600.0, 600.0, 600.0], dtype=np.float64)

    # Legacy (max_merge_dist=None) merges all 3 into 1 display room.
    l_legacy, info_legacy = balance_new_rooms(lab, pos, mass, dwarf_min=2839, giant_max=23060, giant_part=13836, seed=0)
    assert info_legacy['final_k'] == 1 and len(np.unique(l_legacy)) == 1

    # Distance-capped (max_merge_dist=2.0) merges nearby rooms 0 & 1 but keeps distant room 2 separate.
    l_cap, info_cap = balance_new_rooms(lab, pos, mass, dwarf_min=2839, giant_max=23060, giant_part=13836, seed=0, max_merge_dist=2.0)
    assert info_cap['final_k'] == 2
    assert l_cap[0] == l_cap[2] and l_cap[0] != l_cap[4]

    # Even when total_mass < dwarf_min, max_merge_dist still refuses to merge distant rooms.
    tiny_mass = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    l_tiny, info_tiny = balance_new_rooms(lab, pos, tiny_mass, dwarf_min=2839, giant_max=23060, giant_part=13836, seed=0, max_merge_dist=2.0)
    assert info_tiny['final_k'] == 2
    assert l_tiny[0] == l_tiny[2] and l_tiny[0] != l_tiny[4]
