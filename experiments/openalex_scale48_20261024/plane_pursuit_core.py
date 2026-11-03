"""Finite reference-only projection pursuit inside a frozen rectangular owner."""
import numpy as np
from .reference_voxel_core import pca_plane
from .adaptive_reference_core import recall, pack_cell


ARMS = ['plane32', 'hybrid8', 'hybrid32']


def planes(points):
    """PCA first, two other principal planes, then 29 fixed hemisphere normals."""
    points = np.asarray(points, np.float64)
    pca, metadata = pca_plane(points)
    center = np.asarray(metadata['center'])
    first = np.asarray(metadata['basis'])
    frame = np.column_stack([first, np.cross(first[:, 0], first[:, 1])])
    np.testing.assert_allclose(frame.T@frame, np.eye(3), rtol=0, atol=2e-12)
    bases = [first, frame[:, [0, 2]], frame[:, [1, 2]]]
    descriptions = ['pca', 'principal-0-2', 'principal-1-2']
    golden = np.pi*(3-np.sqrt(5.))
    for i in range(29):
        z = (i+.5)/29; radius = np.sqrt(1-z*z); angle = golden*i
        normal = np.asarray([radius*np.cos(angle), radius*np.sin(angle), z])
        axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u = np.cross(normal, axis); u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        basis = frame@np.column_stack([u, v])
        bases.append(basis); descriptions.append(f'hemisphere-{i:02d}')
    result = []
    for index, (basis, description) in enumerate(zip(bases, descriptions)):
        value = pca if index == 0 else ((points-center)@basis).astype(np.float32)
        result.append((value, dict(index=index, description=description,
            basis=basis.tolist(), center=center.tolist())))
    assert len(result) == 32
    return result


def search(points3d, native_local, native_world, source15, lower, upper):
    points3d = np.asarray(points3d)
    native_local = np.asarray(native_local)
    native_world = np.asarray(native_world)
    source15 = np.asarray(source15)
    n = len(points3d)
    assert points3d.shape == (n, 3) and native_local.shape == native_world.shape == (n, 2)
    assert source15.shape == (n, 15) and n > 15
    assert np.all((source15 >= 0) & (source15 < n))
    np.testing.assert_array_equal(pack_cell(native_local, lower, upper), native_world)
    original = float(recall(native_world, source15).sum())
    candidates = planes(points3d); scores = []; worlds = []
    for value, _ in candidates:
        world = pack_cell(value, lower, upper)
        worlds.append(world); scores.append(float(recall(world, source15).sum()))
    assert np.isfinite(scores).all()
    choice8 = int(np.argmax(scores[:8])); choice32 = int(np.argmax(scores))
    choices = dict(plane32=choice32,
        hybrid8=choice8 if scores[choice8] > original else -1,
        hybrid32=choice32 if scores[choice32] > original else -1)
    selected = {}
    for arm, index in choices.items():
        local, world, score = (native_local.copy(), native_world.copy(), original) if index < 0 else (
            candidates[index][0].copy(), worlds[index], scores[index])
        selected[arm] = dict(local=local, world=world, score_sum=score, selected_index=index)
    assert selected['hybrid32']['score_sum'] >= selected['hybrid8']['score_sum'] >= original
    assert selected['plane32']['score_sum'] >= scores[0]
    return selected, dict(population=n, native_score_sum=original, candidate_score_sums=scores,
        candidate_planes=[m for _, m in candidates], choices=choices,
        reference_only_selection=True, ties_prefer_native_then_earliest_plane=True)
