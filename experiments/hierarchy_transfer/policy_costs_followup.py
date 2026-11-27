"""Separate fit, placement, shared context and payload costs for fixed follow-ups."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from common import H, read, write, sha, now, guard
from policy_costs import node, total, fixture as fit_fixture

NREF, NQ = 262144, 2048


def payload(d, levels, route_bytes=0, extras=0):
    assert d in [2, 3] and levels in [1, 2, 3] and route_bytes in [0, 1]
    assert 0 <= extras <= NREF
    base_per_point = levels*d*4+route_bytes
    return {'reference_coordinate_and_route_bytes': NREF*base_per_point+extras*(d*4+4),
            'query_coordinate_and_route_bytes': NQ*base_per_point,
            'bytes_per_million_at_observed_reference_copy_ratio': 1000000*(base_per_point+extras/NREF*(d*4+4)),
            'reference_secondary_copy_ratio': extras/NREF,
            'extra_reference_coordinate_and_canonical_ID_bytes': extras*(d*4+4),
            'scope': 'Float32 coordinates; optional uint8 primary route; extra points grouped by view with uint32 canonical reference positions. Common IDs, view directory, embeddings, neighbor indexes, metadata, renderer and transport excluded. Copy-ratio extrapolation conditional on this reference panel.'}


def fixture():
    fit = fit_fixture()
    for d in [2, 3]:
        for levels in [1, 2, 3]:
            for route in [0, 1]:
                for extra in [0, 1, NREF]:
                    p = payload(d, levels, route, extra)
                    expected = sum([NREF*d*4]*levels)+NREF*route+extra*(d*4+4)
                    assert p['reference_coordinate_and_route_bytes'] == expected
                    assert p['query_coordinate_and_route_bytes'] == NQ*(levels*d*4+route)
    return {'status': 'passed', 'fit_DAG': fit, 'payload_cases': 36,
            'missing_projection_runtime_is_not_zero': True}


def case(name, d, out):
    key = f'{name}-{d}d'
    roots = {s: H/s/key for s in ['policy-costs-v1', 'parent-maps-v2', 'local-maps-v2',
             'static-evaluation-v2', 'zoom-evaluation-v1', 'zoom-neighbors-v1', 'frame-fits-v1',
             'frame-evaluation-v1', 'local-assembly-v1', 'context-source-v1', 'context-evaluation-v1',
             'static-blend-v2', 'metric-evaluation-v1']}
    receipts = {s: read(p/'complete.json') for s, p in roots.items()}
    bindings = {str(p/'complete.json'): sha(p/'complete.json') for p in roots.values()}
    initial = receipts['policy-costs-v1']
    for p, digest in initial['input_receipts'].items():
        assert sha(p) == digest
    nodes = dict(initial['fit_nodes'])
    for value in nodes.values():
        assert sha(value['receipt_path']) == value['receipt_sha256']
    parent, zoom, assembly, frames, frame_eval, context, context_source, blend, metric = (receipts[s] for s in
        ['static-evaluation-v2', 'zoom-evaluation-v1', 'local-assembly-v1', 'frame-fits-v1',
         'frame-evaluation-v1', 'context-evaluation-v1', 'context-source-v1', 'static-blend-v2', 'metric-evaluation-v1'])
    assert frames['local_receipt_sha256'] == sha(roots['local-maps-v2']/'complete.json')
    assert frames['parent_receipt_sha256'] == sha(roots['parent-maps-v2']/'complete.json')
    assert frame_eval['fit_receipt_sha256'] == sha(roots['frame-fits-v1']/'complete.json')
    assert context['source_receipt_sha256'] == sha(roots['context-source-v1']/'complete.json')
    assert context['old_zoom_receipt_sha256'] == sha(roots['zoom-evaluation-v1']/'complete.json')
    assert context['static_receipt_sha256'] == sha(roots['static-evaluation-v2']/'complete.json')
    for r in [assembly, blend]:
        for p, digest in r['input_receipts'].items():
            assert sha(p) == digest
    assert assembly['reused_local_projection_seconds'] == zoom['projection_seconds']
    assert blend['costs']['local_insertion_observed_seconds'] == zoom['projection_seconds']
    assert blend['costs']['additional_parent_insertion_observed_seconds'] == parent['cases']['parent100']['projection_seconds']
    full = NREF+NQ
    policies = {}
    for label, value in initial['policies'].items():
        report = {**value, 'policy_kind': 'multiple_views' if len(value['coordinate_levels']) > 1 else 'one_static_map',
                  'full_projection_seconds': value['sum_observed_projection_seconds_264192_points'],
                  'known_projection_seconds': value['sum_observed_projection_seconds_264192_points'],
                  'projection_count': full*value['maximum_query_placements_to_materialize_all_levels'],
                  'projection_runtime_complete_for_this_panel': True,
                  'payload': payload(d, len(value['coordinate_levels']), value['view_assignment_bytes_per_corpus_point']),
                  'inherited_initial_cost_receipt_sha256': sha(roots['policy-costs-v1']/'complete.json'),
                  'unmeasured_costs': value['preprocessing_cost_not_in_fit_sum']}
        assert report['payload']['bytes_per_million_at_observed_reference_copy_ratio'] == value['coordinate_and_assignment_bytes_per_million']
        policies[label] = report

    def add(label, targets, kind, levels, searches, placements, seconds, fitting_rows, route=0, extras=0, **details):
        policies[label] = {**total(nodes, targets), 'policy_kind': kind, 'coordinate_levels': levels,
            'required_source_search_contexts': searches, 'maximum_query_placements_to_materialize_all_levels': placements,
            'projection_count': full*placements+extras, 'full_projection_seconds': seconds,
            'known_projection_seconds': seconds, 'projection_runtime_complete_for_this_panel': seconds is not None,
            'training_coordinate_bytes_for_future_placement': fitting_rows*d*4,
            'payload': payload(d, len(levels), route, extras), **details}

    for label in ['source-frame-1', 'overlap-frame-1']:
        add(label, ['local100'], 'one_static_map', [label], ['small'], 1,
            frame_eval['maps'][label]['projection_seconds'], 65536,
            shared_frame_stage_seconds_not_per_arm=frames['seconds'],
            unmeasured_costs=['isolated frame solve time; stage includes both arms and qualification', 'support and local graph construction'])
    for label in ['local_stitch', 'local_source_frame', 'local_overlap_frame']:
        add(label, ['local100'], 'one_static_map', [label], ['small', 'local'], 1,
            zoom['projection_seconds'], 16*6144,
            measured_initial_similarity_seconds=assembly['initial_similarity_seconds'],
            measured_assembly_and_geometry_qualification_seconds=assembly['maps'][label]['assembly_seconds_excludes_initial_similarity'],
            route_model_owner_bytes=65536, similarity_parameter_bytes=16*(d*d+d+1)*8,
            shared_frame_stage_seconds_not_per_arm=frames['seconds'] if label != 'local_stitch' else 0,
            unmeasured_costs=['isolated assembly arithmetic; measured assembly includes geometry qualification', 'support and local graph construction'])
        assert assembly['one_map_coordinate_payload_bytes'] == full*d*4
    extra = context['extra_reference_copies_per_arm']
    assert extra == context_source['extra_copies_per_arm']
    union_count = sum(w['extra_union_rows'] for w in context['windows'])
    assert extra <= union_count <= 2*extra
    assert context['extra_coordinates_and_canonical_ID_payload_bytes_per_arm'] == extra*(d*4+4)
    for label, levels, placements in [('target_context_view', ['target'], 1), ('random_context_view', ['random'], 1),
                                      ('target_fine15_parent_policy', ['target', 'parent100'], 2)]:
        add(label, ['local100'], 'multiple_views', levels, ['small', 'local', 'secondary_local'], placements,
            None, 16*6144+(65536 if placements == 2 else 0), route=1, extras=extra,
            joint_target_random_extra_projection_seconds=context['projection_seconds_shared_two_arms'],
            joint_target_random_extra_projection_count=union_count,
            shared_context_source_stage_seconds=context_source['seconds'],
            unmeasured_costs=['individual target/random extra projection time; measured once on union', 'isolated target/random neighbor search', 'support and local graph construction'])
        policies[label]['known_projection_seconds'] = zoom['projection_seconds']+(parent['cases']['parent100']['projection_seconds'] if placements == 2 else 0)
    for alpha in [.25, .5, .75]:
        add(f'local_parent_blend_{alpha:g}', ['local100'], 'one_static_map', ['blended'], ['small', 'local'], 2,
            zoom['projection_seconds']+parent['cases']['parent100']['projection_seconds'], 16*6144+65536,
            intermediate_coordinate_buffers_not_final_payload=2,
            unmeasured_costs=['isolated blend arithmetic', 'support and local graph construction'])
        assert blend['costs']['one_final_coordinate_payload_bytes'] == full*d*4
    for arm in ['center-renorm', 'partial-whiten-renorm']:
        fit = H/'metric-maps-v1'/key/arm
        fr = read(fit/'complete.json')
        source = H/'metric-source-v1'/name/arm
        sr = read(source/'complete.json')
        assert metric['arms'][arm]['fit_receipt_sha256'] == sha(fit/'complete.json')
        assert metric['arms'][arm]['source_receipt_sha256'] == fr['source_receipt_sha256'] == sha(source/'complete.json')
        assert fr['row_epochs'] == 250*65536
        nodes[f'metric-{arm}'] = node([fr['parent'], fr['continuation']], [], fit/'complete.json')
        transform = source.parent/'transform.json'
        assert sr['transform_receipt_sha256'] == sha(transform)
        tr = read(transform)
        parameter_files = ['mean.f64.npy']+(['partial-whitening.f64.npy'] if arm == 'partial-whiten-renorm' else [])
        parameter_bytes = 0
        for filename in parameter_files:
            p = source.parent/filename
            assert sha(p) == tr['files'][filename]
            parameter_bytes += np.load(p, mmap_mode='r').nbytes
        add(f'metric-{arm}', [f'metric-{arm}'], 'one_static_map', [arm], [f'transformed_{arm}'], 1,
            metric['arms'][arm]['projection_seconds'], 65536,
            transform_parameter_bytes=parameter_bytes,
            transformed_source_stage_seconds_shared_2D_3D=sr['seconds'],
            fit_stage_seconds_including_graph_and_PCA=fr['seconds'],
            unmeasured_costs=['isolated covariance/transform fitting', 'isolated serving transform and source search; stage includes truth and qualification'])
        bindings[str(fit/'complete.json')] = sha(fit/'complete.json')
        bindings[str(source/'complete.json')] = sha(source/'complete.json')
        bindings[str(transform)] = sha(transform)
    assert len(policies) == 25
    assert policies['local_parent_blend_0.25']['training_row_epochs'] == policies['local_stitch']['training_row_epochs'] == 250*65536
    assert policies['target_context_view']['full_projection_seconds'] is None
    assert policies['target_fine15_parent_policy']['projection_count'] == 2*full+extra
    observations = dict(initial['diagnostic_stage_times'])
    for stage in ['parent-maps-v2', 'local-maps-v2', 'zoom-neighbors-v1', 'frame-fits-v1', 'context-source-v1']:
        r = receipts[stage]
        observations[stage] = {'seconds': r.get('seconds'), 'receipt_sha256': sha(roots[stage]/'complete.json'),
            'additive_to_primitive_fit_or_projection_times': False,
            'scope': 'Whole measured stage may include fits, search, construction, diagnostics and qualification; not an isolated deployment component.'}
    folder = out/key
    folder.mkdir()
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'references': NREF, 'queries': NQ, 'fit_nodes': nodes, 'policies': policies,
              'nonadditive_stage_observations': observations, 'input_receipts': bindings,
              'scope': 'Complete fixed follow-up recipes; no selection or quality inference. Shared-host measured time, explicit unknown costs, no fabricated deployment walltime or full-corpus copy distribution.'}
    write(folder/'complete.json', result)
    return result


def run():
    start = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'policy-costs-followup-intent-v1.json')
    write(out/'intent.json', intent)
    write(out/'math-qualification.json', fixture())
    bindings = {}
    for stage in intent['sources']:
        terminal = read(H/stage/'terminal.json')
        assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(H/stage/'summary.json')
        bindings[stage] = sha(H/stage/'terminal.json')
    records = []
    for name in read(H/'parent-maps-intent-v1.json')['panels']:
        for d in [2, 3]:
            guard()
            records.append(case(name, d, out))
    with (out/'fixed-followup-costs.csv').open('w') as stream:
        w = csv.writer(stream)
        w.writerow(['representation', 'dimension', 'policy', 'kind', 'row_epochs', 'CSR_schedule_checks',
                    'sum_fit_call_seconds', 'projection_count', 'full_projection_seconds_if_identified',
                    'known_projection_seconds', 'joint_context_seconds_not_allocated', 'projection_runtime_complete',
                    'bytes_per_million_at_panel_copy_ratio', 'secondary_reference_copy_ratio', 'query_placements_for_all_required_coordinates'])
        for r in records:
            for label, p in r['policies'].items():
                w.writerow([r['name'], r['dimension'], label, p['policy_kind'], p['training_row_epochs'],
                    p['CSR_edge_schedule_checks'], p['sum_recorded_fit_call_seconds'], p['projection_count'],
                    p['full_projection_seconds'], p['known_projection_seconds'], p.get('joint_target_random_extra_projection_seconds', ''),
                    p['projection_runtime_complete_for_this_panel'], p['payload']['bytes_per_million_at_observed_reference_copy_ratio'],
                    p['payload']['reference_secondary_copy_ratio'], p['maximum_query_placements_to_materialize_all_levels']])
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
        'cases': [{'name': r['name'], 'dimension': r['dimension'], 'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')} for r in records],
        'policies_per_case': 25, 'policy_rows': 400, 'input_stage_terminals': bindings,
        'csv_sha256': sha(out/'fixed-followup-costs.csv'),
        'still_requires_extension': ['dose', 'representative selection', 'coordinate routing', 'placement bridge', 'scaled hierarchy', '1M reference transfer', 'retained OpenAlex incumbent'],
        'scope': intent['accounting']})


if __name__ == '__main__':
    run()
