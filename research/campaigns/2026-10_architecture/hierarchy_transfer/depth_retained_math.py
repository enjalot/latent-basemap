"""Fixed common-reference OpenAlex comparison; no new placement or source search."""
import copy
import numpy as np
from common import H, guard, read, sha
from depth_context_math import Inputs, N, Q, BUDGETS
from depth_wide_math import allocated
from audit_depth_resolution import stage

PREFIX = 'depth-retained-'
NREF = 217782
SEED = 202610197000
PAIRS = [(c, 'retained_incumbent') for c in ['policy16', 'policy64', 'policy_three', 'overlap_policy', 'overlap_three', 'flat563']]
PAIRS += [('fine64', 'fine16'), ('overlap', 'fine64')]
TRUTH = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']


def columns():
    return [dict(candidate=c, control=k, budget=b) for c, k in PAIRS for b in BUDGETS]


def bytes_guard(admission=False):
    guard(); used = allocated([p for p in H.glob(PREFIX+'*') if p.is_dir()])
    assert used < .06*2**30, 'Depth-retained 0.06GiB artifact cap'
    if admission:
        reserved = 100*2**20
        for prefix, cap in [('depth-wide-', .4), ('depth-context-', .2)]:
            allocated_bytes = allocated([p for p in H.glob(prefix+'*') if p.is_dir()])
            reserved += max(0, cap*2**30-allocated_bytes)
        total = allocated([H]); assert total+max(0, .06*2**30-used)+reserved < 80*2**30
        return dict(campaign_bytes=total, retained_bytes=used, remaining_other_studies_and_closure_reserve_bytes=int(reserved))
    return used


def identity(a):
    roles = H/'incumbent-roles-v2/openalex'; r = a.receipt(roles)
    original = H/'evaluation-panels-v1/openalex'; old = a.receipt(original)
    assert r['original_role_receipt_sha256'] == a.bind(original/'complete.json')
    refs = a.array(roles, 'original-reference-positions.i32.npy', r)
    assert len(refs) == len(np.unique(refs)) == NREF and refs.min() >= 0 and refs.max() < N
    for field in ['reference-vector-digest.v16.npy', 'reference-rows.u32.npy', 'reference-family.npy', 'reference-shard.u16.npy']:
        np.testing.assert_array_equal(a.array(roles, field, r), a.array(original, field, old)[refs])
    for field in ['query-vector-digest.v16.npy', 'query-rows.u32.npy', 'query-family.npy']:
        np.testing.assert_array_equal(a.array(roles, field, r), a.array(original, field, old))
    families = a.array(roles, 'query-family.npy', r); assert len(np.unique(families)) == Q
    assert r['current_and_retained_training_disjoint'] and r['query_clone_disjoint']
    truth = tuple(a.array(roles, f, r) for f in TRUTH)
    assert len(truth[0]) == Q+1 and np.all(truth[1] >= 0) and np.all(truth[1] < NREF)
    np.testing.assert_allclose(np.add.reduceat(truth[2], truth[0][:-1]), 15, atol=1e-12, rtol=0)
    return refs, truth


def retained(a, dimension):
    name, filename = ('incumbent-local-v3', 'selected085-2d.f32.npy') if dimension == 2 else ('incumbent-conditional-v2', 'selected-3d.f32.npy')
    root, summary, _ = stage(a, name)
    points = a.array(root, filename, summary)
    assert points.shape == (NREF+Q, dimension)
    return points


def restrict_window(positions, coordinates, secondary, inverse, window):
    assert len(positions) == len(coordinates) and len(positions) == len(np.unique(positions))
    assert positions.min(initial=0) >= 0 and positions.max(initial=0) < len(inverse)
    keep = (inverse[positions] >= 0) & (secondary[positions] == window)
    ids = inverse[positions[keep]]
    assert len(ids) == len(np.unique(ids))
    return ids, coordinates[keep]


def case_inputs(a, dimension):
    refs, truth = identity(a); key = f'openalex-{dimension}d'
    indices = np.r_[refs, N+np.arange(Q)]
    mainroot = H/'depth-resolution-evaluation-v1'/key; main = a.receipt(mainroot)
    contextroot = H/'depth-context-evaluation-v1'/key; context = a.receipt(contextroot)
    oldroot = H/'backbone-hierarchy-evaluation-v1'/key; old = a.receipt(oldroot)
    largeroot = H/'large-evaluation-v1'/key; large = a.receipt(largeroot)
    sourceroot = H/'depth-resolution-source-v1'/key; source = a.receipt(sourceroot)
    placedroot = H/'depth-context-placement-v1'/key; placed = a.receipt(placedroot)
    points = {
        'fine16':a.array(oldroot, 'per-view-raw.f32.npy', old)[indices],
        'fine64':a.array(mainroot, 'per-view64-raw.f32.npy', main)[indices],
        'parent263':a.array(largeroot, 'flat263-long-projected.f32.npy', large)[indices],
        'flat563':a.array(mainroot, 'flat563-projected.f32.npy', main)[indices],
        'retained_incumbent':retained(a, dimension)}
    routes = {'fine16':a.array(oldroot, 'route.u8.npy', old)[indices],
              'fine64':a.array(sourceroot, 'route64.u8.npy', source)[indices]}
    np.testing.assert_array_equal(routes['fine64']//4, routes['fine16'])
    secondary = a.array(placedroot, 'target-secondary.i16.npy', placed)
    inverse = np.full(N, -1, np.int32); inverse[refs] = np.arange(NREF)
    windows = []; copies = 0
    for window in range(64):
        positions = a.array(placedroot, f'w{window:02d}-positions.i32.npy', placed)
        coordinates = a.array(placedroot, f'w{window:02d}-coordinates.f32.npy', placed)
        ids, selected_coordinates = restrict_window(positions, coordinates, secondary, inverse, window)
        copies += len(ids)
        assert len(ids) == len(np.unique(ids))
        assert np.all(routes['fine64'][ids] != window) and np.all(routes['fine16'][ids] == window//4)
        windows.append((ids, selected_coordinates))
    assert copies == int(np.sum(secondary[refs] >= 0))
    parent = a.receipt(H/'large-maps-v1'/key)['fits']['flat263long']
    return dict(references=refs, truth=truth, points=points, routes=routes, windows=windows,
                copies=copies, main=main, context=context, parent_fit=parent,
                main_receipt_sha256=sha(mainroot/'complete.json'))


def cost_records(main, context, parent_fit, copies, dimension):
    mapping = {'fine16':(main, 'fine16'), 'fine64':(main, 'fine64_refit'), 'overlap':(context, 'target'),
               'policy16':(main, 'policy16'), 'policy64':(main, 'policy64'), 'policy_three':(main, 'policy_three'),
               'overlap_policy':(context, 'target_policy'), 'overlap_three':(context, 'target_three'), 'flat563':(main, 'flat563')}
    result = {}
    for label, (record, inherited) in mapping.items():
        c = copy.deepcopy(record['full_recipe_costs'][inherited]); overlap = label.startswith('overlap')
        c['original_whole_panel_observations'] = {k:v for k,v in c.items() if 'seconds' in k}
        c['original_reference_coordinate_route_bytes'] = c['reference_coordinate_route_bytes']
        c['reference_coordinate_route_bytes'] = NREF*(4*dimension*c['reference_coordinate_levels']+c['route_bytes_per_reference'])+(copies*(4*dimension+5) if overlap else 0)
        c['extra_reference_copies'] = copies if overlap else 0
        c['secondary_coordinate_id_destination_bytes'] = copies*(4*dimension+5) if overlap else 0
        c['recorded_full_panel_placement_seconds'] = None
        c['common_panel_only_placement_seconds'] = None
        c['scope'] = 'Inherited fits unchanged. Common-reference payload recalculated. Original262K-panel placement/search observations remain explicitly nonadditive; runtime for this common panel alone is unmeasured. Retained comparator has unmatched and incompletely known historical work.'
        result[label] = c
    parent = dict(fit_row_epochs=parent_fit['row_epochs'], fit_calls=1,
                  fit_schedule_edge_checks=parent_fit['directed_edges_after_pruning']*parent_fit['epochs'],
                  recorded_fit_call_seconds=parent_fit['seconds'], original_fit_records=[parent_fit],
                  query_placement_passes=1, reference_coordinate_levels=1, route_bytes_per_reference=0,
                  support_coordinate_bytes=N*dimension*4, reference_coordinate_route_bytes=NREF*dimension*4,
                  query_coordinate_route_bytes=Q*dimension*4, extra_reference_copies=0,
                  secondary_coordinate_id_destination_bytes=0, common_panel_only_placement_seconds=None,
                  isolated_end_to_end_wall_seconds=None, source_index_embedding_metadata_bytes=None,
                  scope='Shared parent fit counted once. Common-panel-only runtime is unmeasured.')
    result['parent263'] = parent
    result['retained_incumbent'] = dict(fit_row_epochs=None, fit_calls=None, query_placement_passes=None,
                                      support_coordinate_bytes=None, reference_coordinate_levels=1,
                                      reference_coordinate_route_bytes=NREF*dimension*4, query_coordinate_route_bytes=Q*dimension*4,
                                      source_index_embedding_metadata_bytes=None, isolated_end_to_end_wall_seconds=None,
                                      scope='Audited retained output arrays and quality, not a matched-work control. Total historical training/search/placement cost unknown, not zero.')
    return result
