"""Original training-anchored parent/child navigation for all R3 head exports."""
from pathlib import Path
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_r4_assets_v1 import save_array
from .owner_p1r3_profiles_v1 import distribution, number


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def centroid(points):
    return np.asarray([math.fsum(points[:, col].tolist()) / len(points) for col in range(3)])


def radius(points):
    centered = points - centroid(points)
    return math.sqrt(math.fsum(np.sum(centered * centered, axis=1, dtype=np.float64).tolist()) / len(points))


def proper_similarity(child, parent):
    x, y = np.asarray(child, np.float64), np.asarray(parent, np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite paired3D anchor arrays required')
    if len(x) < 8:
        return dict(available=False, reason='Original minimum8 shared training anchors unmet', anchors=len(x))
    cx, cy = centroid(x), centroid(y)
    xx, yy = x - cx, y - cy
    eigensystems = [np.linalg.eigvalsh(v.T @ v / len(v)) for v in (xx, yy)]
    ranks = [int(np.linalg.matrix_rank(v.T @ v / len(v))) for v in (xx, yy)]
    conditions = [float(v[-1] / v[0]) if v[0] > 0 else np.inf for v in eigensystems]
    record = dict(anchors=len(x), child_covariance_eigenvalues=eigensystems[0].tolist(),
        parent_covariance_eigenvalues=eigensystems[1].tolist(), centered_covariance_ranks=ranks,
        child_covariance_condition=number(conditions[0]), parent_covariance_condition=number(conditions[1]))
    if ranks != [3, 3] or max(conditions) >= 1e8:
        return dict(record, available=False, reason='Original rank3/centered-covariance condition<1e8 requirement unmet')
    u, singular, vt = np.linalg.svd(xx.T @ yy, full_matrices=False)
    sign = np.ones(3)
    sign[-1] = 1. if np.linalg.det(u @ vt) >= 0 else -1.
    rotation = (u * sign[None, :]) @ vt
    scale = float(np.sum(singular * sign, dtype=np.float64) / np.sum(xx * xx, dtype=np.float64))
    if not np.isfinite(scale) or scale <= 0:
        return dict(record, available=False, reason='No finite positive similarity scale', scale=number(scale))
    translation = cy - scale * (cx @ rotation)
    return dict(record, available=True, scale=scale, rotation=rotation.tolist(), translation=translation.tolist(),
        determinant=float(np.linalg.det(rotation)), cross_covariance_singular_values=singular.tolist())


def qualification():
    x = np.asarray([[a, b, c] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
    rotation = np.asarray([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    y = 2.5 * (x @ rotation) + np.asarray([3., -2., 4.])
    fit = proper_similarity(x, y)
    predicted = fit['scale'] * (x @ np.asarray(fit['rotation'])) + np.asarray(fit['translation'])
    assert fit['available'] and np.max(np.abs(predicted - y)) < 1e-12 and fit['determinant'] > 0
    flat = x.copy()
    flat[:, 2] = 0
    assert not proper_similarity(flat, y)['available']
    assert not proper_similarity(x[:7], y[:7])['available']
    reflected = x.copy()
    reflected[:, 0] *= -1
    restricted = proper_similarity(x, reflected)
    assert restricted['available'] and restricted['determinant'] > 0
    transformed = restricted['scale'] * (x @ np.asarray(restricted['rotation'])) + np.asarray(restricted['translation'])
    assert np.mean(np.square(transformed - reflected)) > .1
    return dict(known_rotation_translation_scale=True, rank_and_anchor_limits=True,
                reflection_cannot_be_exactly_fitted=True, scope='Analytical synthetic3D fixtures only.')


def run(spec, out):
    fixture = qualification()
    base = read(checked(spec['base_result']))['result']
    route = read(checked(spec['route_result']))['result']['arms'][spec['arm']]
    heads = read(checked(spec['head_result']))['result']
    if 'endpoints' not in heads:
        return dict(status='undefined_original_head_prerequisite', reason=heads, fixture=fixture,
                    scientific_rejection=False)
    roles = ('train_A_1000000', 'reference_clean', 'dev')
    paths = {role: array(route['roles'][role]['path'], 'r') for role in roles}
    ids = array(base['roles']['train_A_1000000']['ids'])
    if len(ids) != 1000000 or len(paths['dev']) != 2048:
        raise ValueError('Original complete training1M and clean2048 populations required')
    hashes = np.empty(len(ids), dtype='V32')
    for row, ident in enumerate(ids):
        hashes[row] = hashlib.sha256(b'P1R3-transition-v1' + int(ident).to_bytes(8, 'little', signed=False)).digest()
    order = np.lexsort((ids, hashes))
    anchors = {}
    for node in range(1, 31):
        depth = int(math.log2(node + 1))
        selected = order[paths['train_A_1000000'][order, depth - 1] == node][:256]
        anchors[str(node)] = dict(positions=selected, ids=ids[selected], depth=depth, parent=(node - 1) // 2)
    saved_anchors = {}
    for node, value in anchors.items():
        saved_anchors[node] = dict(depth=value['depth'], parent=value['parent'],
            training_positions=save_array(out / 'retained' / ('node' + node + '-anchor-positions.npy'), value['positions']),
            training_ids=save_array(out / 'retained' / ('node' + node + '-anchor-ids.npy'), value['ids']))
    roots = {role: array(base['roles'][role]['root'], 'r') for role in roles}
    records = {}
    try:
        for endpoint in ('40960', '81920'):
            for graph in ('raw', 'compiled'):
                item = heads['endpoints'][endpoint]
                coordinates = {role: array(item['roles'][role][graph], 'r') for role in roles}
                name = 'u' + endpoint + '-' + graph
                folder = out / 'retained' / name
                folder.mkdir()
                error = np.full((2048, 4), np.nan)
                normalized = np.full((2048, 4), np.nan)
                frames = {}
                for node, chosen in anchors.items():
                    depth, parent, positions = chosen['depth'], chosen['parent'], chosen['positions']
                    x = np.asarray(coordinates['train_A_1000000'][positions, depth - 1], np.float64)
                    y = np.asarray(roots['train_A_1000000'][positions] if depth == 1 else
                                   coordinates['train_A_1000000'][positions, depth - 2], np.float64)
                    frame = proper_similarity(x, y)
                    query_positions = np.flatnonzero(paths['dev'][:, depth - 1] == int(node))
                    reference_child = int(np.sum(paths['reference_clean'][:, depth - 1] == int(node)))
                    reference_parent = 1000000 if depth == 1 else int(np.sum(paths['reference_clean'][:, depth - 2] == parent))
                    frame.update(node=int(node), parent=parent, depth=depth, heldout_queries=len(query_positions),
                        reference_child_members=reference_child, reference_parent_members=reference_parent,
                        reference_members_disappearing=reference_parent - reference_child,
                        reference_members_appearing=0,
                        membership_scope='Full clean-reference membership before per-query self/family exclusions; exact legal payload/coverage is recorded by original profiles.')
                    if reference_child > reference_parent:
                        raise AssertionError('Actual child membership is not nested')
                    if frame['available'] and len(query_positions):
                        qx = np.asarray(coordinates['dev'][query_positions, depth - 1], np.float64)
                        qy = np.asarray(roots['dev'][query_positions] if depth == 1 else
                                        coordinates['dev'][query_positions, depth - 2], np.float64)
                        predicted = frame['scale'] * (qx @ np.asarray(frame['rotation'])) + np.asarray(frame['translation'])
                        lengths = np.sqrt(np.sum(np.square(predicted - qy), axis=1, dtype=np.float64))
                        rms = math.sqrt(math.fsum(np.square(lengths).tolist()) / len(lengths))
                        pr, cr = radius(qy), radius(qx)
                        error[query_positions, depth - 1] = lengths
                        if pr > 0:
                            normalized[query_positions, depth - 1] = lengths / pr
                        frame.update(heldout_alignment_RMS=rms, heldout_parent_RMS_radius=pr,
                            heldout_child_RMS_radius=cr, child_over_parent_radius=cr / pr if pr > 0 else None,
                            normalized_heldout_alignment_RMS=rms / pr if pr > 0 else None,
                            heldout_score_status='defined' if pr > 0 else 'undefined_zero_parent_radius')
                    else:
                        frame.update(heldout_score_status='undefined_invalid_frame' if not frame['available'] else 'undefined_empty_child_query_cohort')
                    frames[node] = frame
                records[name] = dict(frames=frames,
                    selected_query_absolute_error=save_array(folder / 'query-residual.npy', error),
                    selected_query_parent_radius_normalized_error=save_array(folder / 'query-normalized-residual.npy', normalized),
                    by_depth=[distribution(normalized[:, depth]) for depth in range(4)],
                    compiled_qualified=item['compiled_qualified'] if graph == 'compiled' else None,
                    graph_scope='Qualified serving graph' if graph == 'compiled' and item['compiled_qualified'] else 'Geometry-only diagnostic; no serving-efficiency claim')
                for values in coordinates.values():
                    values._mmap.close()
                write(out / 'progress.json', dict(completed=list(records), arm=spec['arm']))
    finally:
        for values in list(paths.values()) + list(roots.values()):
            values._mmap.close()
    return dict(arm=spec['arm'], fixture=fixture, training_only_anchors=saved_anchors, products=records,
        scientific=spec['scientific'], head=spec['head_result'], routes=spec['route_result'],
        sibling_seams='Not applicable: original sibling views have no overlap correspondence.',
        camera_motion='Not applicable: no common camera/display frame declared.',
        viewport_region_selection='Unsupported by the original point-selected API.',
        interpretation='Thirty child-to-parent proper similarities per saved graph/checkpoint, fitted only on fixed-hash shared trainingIDs, then evaluated on actual heldout clean child members. Alignment is distinct from coverage, membership changes and source-faithful map geometry; small residual does not prove seamless zoom.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
