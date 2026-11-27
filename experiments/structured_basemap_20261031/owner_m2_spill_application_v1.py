"""Original M2 R3 discrete movement, visibility, turnover and file accounting."""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_m2_navigation_v1 import describe
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .architecture_rank_v1 import _expanded_radius


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def intersections(core, auxiliary):
    """Full-population membership intersections, including root slot256."""
    n = len(core)
    matrix = np.zeros((257, 257), np.int64)
    for view in (core, auxiliary):
        valid = view >= 0
        counts = np.bincount(view[valid], minlength=256)
        matrix[np.arange(256), np.arange(256)] += counts
    both = (core >= 0) & (auxiliary >= 0)
    if np.any(core[both] == auxiliary[both]):
        raise ValueError('Core and auxiliary views must be distinct')
    np.add.at(matrix, (core[both], auxiliary[both]), 1)
    np.add.at(matrix, (auxiliary[both], core[both]), 1)
    matrix[:256, 256] = matrix[256, :256] = np.diag(matrix)[:256]
    matrix[256, 256] = n
    return matrix


def turnover(left, right):
    values = np.empty(len(left), np.float64)
    for row, (a, b) in enumerate(zip(left, right)):
        a, b = a[a >= 0], b[b >= 0]
        values[row] = 1. - len(np.intersect1d(a, b)) / 15
    return values


def auxiliary_top15(qplaced, rplaced, query_aux, reference_core, reference_aux, reference_ids):
    result = np.full((len(query_aux), 15), -1, np.int64)
    for view in np.unique(query_aux[query_aux >= 0]):
        positions = np.flatnonzero((reference_core == view) | (reference_aux == view))
        if not len(positions):
            continue
        points = rplaced[positions, 0].astype(np.float64)
        spilled = reference_aux[positions] == view
        points[spilled] = rplaced[positions[spilled], 1]
        tree = cKDTree(points, leafsize=16, compact_nodes=True, balanced_tree=True)
        for row in np.flatnonzero(query_aux == view):
            point = qplaced[row, 1].astype(np.float64)
            count = min(15, len(positions))
            distances, _ = tree.query(point, k=count, workers=1)
            local = np.asarray(tree.query_ball_point(point,
                _expanded_radius(float(np.atleast_1d(distances)[-1]), 2), workers=1), np.int64)
            delta = points[local] - point
            squared = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
            order = np.lexsort((reference_ids[positions[local]], squared))[:count]
            result[row, :count] = reference_ids[positions[local[order]]]
    return result


def inventory(bindings):
    paths, contents = {}, {}
    for binding in bindings:
        path = Path(checked(binding))
        record = dict(**bind(path), bytes=path.stat().st_size)
        paths[str(path)] = record
        contents.setdefault(record['sha256'], dict(bytes=record['bytes'], paths=[]))['paths'].append(str(path))
    return dict(files=list(paths.values()), distinct_path_bytes=sum(v['bytes'] for v in paths.values()),
        unique_content_bytes=sum(v['bytes'] for v in contents.values()), content_groups=contents)


def run(spec, out):
    science = read(checked(spec['scientific']))
    prepared = read(checked(spec['preparation_result']))['result']
    source = read(checked(prepared['source']))['result']
    projection = read(checked(spec['projection_result']))['result']
    if projection['pilot'] or projection['preparation'] != spec['preparation_result']:
        raise ValueError('Original production projection required')
    profiles = {u: read(checked(spec[f'profiles_{u}']))['result'] for u in (16384, 65536)}
    indexes = {u: read(checked(spec[f'index_{u}']))['result'] for u in (16384, 65536)}
    serving = read(checked(spec['serving_result']))['result']
    roles = ('train', 'reference', 'query')
    roots = {role: array(prepared['normalized'][role]['root']) for role in roles}
    core = {role: array(prepared['routes'][role]['core']).astype(np.int64) for role in roles}
    auxiliary = {role: array(prepared['routes'][role]['auxiliary_TON']).astype(np.int64) for role in roles}
    qi, qf = [array(source['roles']['query'][key]) for key in ('ids', 'families')]
    ri, rf = [array(source['roles']['reference'][key]) for key in ('ids', 'families')]
    if len(qi) != 4096 or len(ri) != 1000000 or len(np.intersect1d(qi, ri)) or len(np.intersect1d(qf, rf)):
        raise ValueError('Original clean disjoint4096/1M populations required')
    radius = prepared['root_radius']['radius']
    if radius <= 0 or any(prepared['root_radius']['population'][k] != prepared['normalized']['reference']['root'][k]
                          for k in ('path', 'sha256')):
        raise ValueError('Original fixed reference-root radius required')
    proof = intersections(np.array([0, 0, 1, -1]), np.array([1, -1, 0, 1]))
    if proof[0, 0] != 3 or proof[1, 1] != 3 or proof[0, 1] != 2 or proof[256, 1] != 3:
        raise AssertionError('Independent root/core/aux visibility fixture failed')
    test_reference = np.zeros((6, 2, 2), np.float32)
    test_reference[:, 0, 0] = np.arange(6)
    test_reference[:, 1, 0] = [7, 8, 1, 10, 0, 12]
    test_query = np.zeros((3, 2, 2), np.float32)
    test_query[:, 1, 0] = [1, 7, 0]
    proof = auxiliary_top15(test_query, test_reference, np.array([0, 1, -1]),
        np.array([0, 0, 1, 1, 2, 2]), np.array([1, -1, 0, -1, 0, -1]), np.arange(10, 16))
    if proof[0, :4].tolist() != [11, 12, 10, 14] or proof[1, :3].tolist() != [10, 13, 12] or np.any(proof[2] != -1):
        raise AssertionError('Independent auxiliary-frame/tied-ID top15 fixture failed')

    footprints, visibility = {}, {}
    for arm in ('B', 'T', 'O', 'N'):
        aux = {role: np.full(len(core[role]), -1, np.int64) if arm == 'B'
               else auxiliary[role][:, ('T', 'O', 'N').index(arm)] for role in roles}
        matrix = intersections(core['reference'], aux['reference'])
        selected = np.where(core['query'] >= 0, core['query'], 256)
        active_aux = aux['query'] >= 0
        target = np.where(active_aux, aux['query'], selected)
        retained = matrix[selected, target]
        arrays = dict(before_view=core['query'], after_auxiliary_view=aux['query'],
            reference_default_members=matrix[selected, selected],
            root_to_default_disappeared=len(ri) - matrix[selected, selected],
            root_to_default_appeared=np.zeros(len(qi), np.int64),
            auxiliary_switch_available=active_aux,
            default_to_auxiliary_appeared=matrix[target, target] - retained,
            default_to_auxiliary_disappeared=matrix[selected, selected] - retained,
            reference_membership_intersections=matrix)
        path = out / 'retained' / (arm + '-visibility.json')
        write(path, bundle(path.with_suffix('.npz'), arrays))
        visibility[arm] = dict(arrays=bind(path), root_to_default_disappeared=describe(arrays['root_to_default_disappeared']),
            default_to_auxiliary_appeared=describe(arrays['default_to_auxiliary_appeared'][active_aux]),
            default_to_auxiliary_disappeared=describe(arrays['default_to_auxiliary_disappeared'][active_aux]),
            auxiliary_available_queries=int(active_aux.sum()),
            scope='Actual full reference set sizes and intersections. Query/reference IDs and families are disjoint; no dynamic selection or refit. Inactive default stays root even if an auxiliary exists.')
        lower, upper = np.full((256, 2), np.inf), np.full((256, 2), -np.inf)
        counts = np.zeros(256, np.int64)
        for view in (core['train'], aux['train']):
            valid = view >= 0
            counts += np.bincount(view[valid], minlength=256)
            for dim in range(2):
                np.minimum.at(lower[:, dim], view[valid], roots['train'][valid, dim])
                np.maximum.at(upper[:, dim], view[valid], roots['train'][valid, dim])
        observed = []
        for view in np.flatnonzero(counts):
            member = (core['query'] == view) | (aux['query'] == view)
            inside = np.all((roots['query'] >= lower[view]) & (roots['query'] <= upper[view]), axis=1)
            observed.append(dict(view=int(view), training_members=int(counts[view]), lower=lower[view].tolist(),
                upper=upper[view].tolist(), query_members=int(member.sum()),
                members_outside_box=int((member & ~inside).sum()), unrelated_queries_inside_box=int((~member & inside).sum())))
        path = out / 'retained' / (arm + '-training-footprints.json')
        write(path, dict(views=observed, scope='Closed training-only overview AABBs, fixed before observing query positions. Descriptive footprints only; arbitrary-region selection unsupported.'))
        footprints[arm] = bind(path)

    common = [spec['scientific'], spec['preparation_result'], prepared['books'], prepared['center_norms'], prepared['active']]
    common += [prepared['statistics'][key] for key in ('mean_h', 'denom_h', 'mean_y')]
    common += [science['parents'][key]['reported_final_model'] for key in ('f0_2', 'g16')]
    serving_spec = read(checked(spec['serving_spec']))
    runtime_sources = list(serving_spec['sources'].values())
    source_code = inventory(runtime_sources)
    records = {}
    for update in (16384, 65536):
        profile_set = profiles[update]
        if profile_set['preparation'] != spec['preparation_result']:
            raise ValueError('Saved profile preparation differs')
        full_root = unbundle(profile_set['profiles']['root-all']['profile'])
        for arm in ('B', 'T', 'O'):
            name = f'{arm}-u{update}'
            folder = out / 'retained' / name
            folder.mkdir()
            motion = {}
            for role in ('query', 'reference'):
                values = array(projection['coordinates'][name][role])
                root_move = np.linalg.norm(values[:, 0].astype(np.float64) - roots[role].astype(np.float64), axis=1)
                if np.any(root_move[core[role] < 0] != 0):
                    raise AssertionError('Inactive default changed root output')
                aux = np.full(len(core[role]), -1) if arm == 'B' else auxiliary[role][:, ('T', 'O').index(arm)]
                available = aux >= 0
                switches = np.full(len(values), np.nan)
                if arm != 'B':
                    switches[available] = np.linalg.norm(values[available, 1].astype(np.float64) - values[available, 0].astype(np.float64), axis=1)
                path = folder / (role + '-movement.json')
                write(path, bundle(path.with_suffix('.npz'), dict(root_to_default=root_move,
                    root_to_default_normalized=root_move / radius, default_to_auxiliary=switches,
                    default_to_auxiliary_normalized=switches / radius, auxiliary_available=available)))
                motion[role] = dict(arrays=bind(path), root_to_default=describe(root_move),
                    root_to_default_normalized=describe(root_move / radius),
                    default_to_auxiliary=describe(switches[available]),
                    default_to_auxiliary_normalized=describe(switches[available] / radius),
                    absent_auxiliary_rows=int((~available).sum()))
                del values
            head = unbundle(profile_set['profiles'][arm + '-head']['profile'])
            own_root = unbundle(profile_set['profiles'][arm + '-restricted-root']['profile'])
            changes = dict(full_root_to_head=turnover(full_root['map_top15_reference_ids'], head['map_top15_reference_ids']),
                own_restricted_root_to_head=turnover(own_root['map_top15_reference_ids'], head['map_top15_reference_ids']))
            aux_top = np.full((len(qi), 15), -1, np.int64)
            aux_changes = np.full(len(qi), np.nan)
            if arm != 'B':
                qaux = auxiliary['query'][:, ('T', 'O').index(arm)]
                raux = auxiliary['reference'][:, ('T', 'O').index(arm)]
                aux_top = auxiliary_top15(array(projection['coordinates'][name]['query']),
                    array(projection['coordinates'][name]['reference']), qaux, core['reference'], raux, ri)
                available = qaux >= 0
                aux_changes[available] = turnover(head['map_top15_reference_ids'][available], aux_top[available])
            changes['default_to_auxiliary'] = aux_changes
            path = folder / 'neighbor-turnover.json'
            write(path, bundle(path.with_suffix('.npz'), dict(**changes, auxiliary_top15_ids=aux_top)))
            model_files = inventory(common + [projection['models'][name]])
            reference_files = [source['roles']['reference'][key] for key in ('ids', 'families')]
            reference_files += [prepared['normalized']['reference']['root'], prepared['routes']['reference']['core'],
                prepared['routes']['reference']['auxiliary_TON'], projection['coordinates'][name]['reference']]
            complete_files = inventory(common + [projection['models'][name]] + reference_files)
            measured_index = indexes[update]['cases'][arm + '-head']
            served = read(checked(serving['models'][name]))
            if served['model'] != projection['models'][name] or measured_index['model'] != projection['models'][name]:
                raise ValueError('Serving/index/model identity differs')
            records[name] = dict(movement=motion, visibility=visibility[arm], training_footprints=footprints[arm],
                neighbor_turnover=dict(arrays=bind(path), summaries={k: describe(v) for k, v in changes.items()},
                    definition='1 - common stable IDs/15 in the saved canonical top15 lists. A discrete set-change observation; not source quality or smooth navigation.'),
                placement_files=model_files, placement_and_reference_files=complete_files,
                measured_serialized_index=measured_index['serialized_index'],
                placement_reference_index_snapshot_bytes=complete_files['distinct_path_bytes'] + measured_index['serialized_index']['bytes'],
                serving=serving['models'][name], index=spec[f'index_{update}'],
                file_scope='Actual parent/head/book/statistic/control files plus reference ID/family/core/aux/coordinate caches. Serialized index bytes are from the measured built-and-loaded artifact, now retired with hash/reconstruction evidence. Source allowlist is reported separately; installed libraries, embedding delivery and upstream encoder are excluded, not zero.')
            write(out / 'progress.json', dict(completed_models=list(records)))
            gc.collect()
    inherited = read(checked(spec['inherited_deployment']))['result']
    inherited_science = read(checked(inherited['scientific']))
    for key in ('f0_2', 'g16'):
        if inherited_science['parents'][key]['reported_final_model'] != science['parents'][key]['reported_final_model']:
            raise ValueError('Inherited information proof has different parents')
    if any(inherited['known_training_identity_union']['new_role'][key] != source['roles']['train']['ids'][key]
           for key in ('path', 'sha256')):
        raise ValueError('Inherited information proof has different direct training identities')
    return dict(models=records, visibility=visibility, training_footprints=footprints,
        scientific=spec['scientific'], preparation=spec['preparation_result'], projection=spec['projection_result'],
        declared_serving_source_allowlist=source_code, inherited_information_proof=spec['inherited_deployment'],
        known_training_identity_union=inherited['known_training_identity_union'],
        information_scope=science['information'], inherited_cost_attribution=inherited['inherited_production'],
        scope='Both original saved head endpoints. Discrete root/default/eligible-auxiliary motion, exact reference appearance/disappearance, same-list turnover, frozen footprints and concrete artifact bytes. No fitted seam alignment, camera interpolation, dynamic neighborhood placement, new role or promotion claim. Measured serving/index costs are linked without recharging their execution.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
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
