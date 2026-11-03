"""Cost-only ledgers for all remaining fixed recipes; no quality selection."""
import argparse
import csv
import os
from pathlib import Path
import time

import numpy as np

from common import H, C, PRIOR, guard, now, read, sha, write
from policy_costs import node, total

NQ = 2048
NARROW = 262144
NWIDE = 1048576
ALLOCATIONS = ['parent100_local100', 'parent200_local33']
STAGES = {
    'representative': 'representative-evaluation-v1',
    'routing': 'coordinate-routing-evaluation-v1',
    'placement': 'placement-mechanism-v1',
    'scaled': 'scaled-evaluation-v1',
    'wide': 'wide-evaluation-v2',
    'wide_context': 'wide-context-evaluation-v1',
    'scaled_wide': 'scaled-wide-evaluation-v1',
    'retained': 'incumbent-evaluation-v3',
}
EXPECTED_CASES = dict(representative=16, routing=16, placement=16, scaled=8,
                      wide=8, wide_context=8, scaled_wide=8, retained=2)
EXPECTED_POLICIES = dict(representative=3, routing=6, placement=7, scaled=6,
                         wide=7, wide_context=3, scaled_wide=6, retained=1)


def payload(nref, dimension, levels=1, route=0, copies=0):
    assert nref > 0 and dimension in [2, 3] and levels in [1, 2, 3]
    assert route in [0, 1] and 0 <= copies <= nref
    base = levels * dimension * 4 + route
    return {'references_coordinate_route_bytes': nref * base + copies * (dimension * 4 + 4),
            'queries_coordinate_route_bytes': NQ * base,
            'reference_secondary_copies': copies,
            'bytes_per_million_at_reference_copy_ratio': 1000000 * (base + copies / nref * (dimension * 4 + 4)),
            'scope': 'FP32 coordinates, optional uint8 route, extra copies with uint32 canonical positions. Common IDs, embeddings, search indexes, view directory, metadata, renderer and transport excluded. Copy ratio is panel conditional.'}


class Ledger:
    def __init__(self, name, dimension, references):
        self.name, self.d, self.references = name, dimension, references
        self.key = f'{name}-{dimension}d'
        self.bindings, self.policies, self.observations = {}, {}, {}

    def load(self, path):
        path = Path(path)
        r = read(path)
        assert r['status'] == 'complete', str(path)
        self.bindings[str(path)] = sha(path)
        return r

    def receipt(self, stage, relative=None):
        return self.load(H / stage / (relative or self.key) / 'complete.json')

    def inherit(self):
        r = self.receipt('policy-costs-followup-v1')
        for path, digest in r['input_receipts'].items():
            assert sha(path) == digest
        for n in r['fit_nodes'].values():
            assert sha(n['receipt_path']) == n['receipt_sha256']
        return r

    def observe(self, label, path, seconds=None, **details):
        r = self.load(path)
        self.observations[label] = {
            'seconds': r.get('seconds') if seconds is None else seconds,
            'receipt_path': str(path), 'receipt_sha256': sha(path),
            'additive_to_fit_or_placement_sum': False,
            'scope': 'Whole/shared stage includes preparation, qualification or multiple arms unless explicitly identified.',
            **details}

    def add(self, label, fit, levels, placements, seconds, support_rows,
            route=0, copies=0, **details):
        assert label not in self.policies
        assert placements >= levels
        assert seconds is None or seconds >= 0
        fields = ['training_row_epochs', 'CSR_edge_schedule_checks', 'sum_recorded_fit_call_seconds']
        self.policies[label] = {
            **{k: fit.get(k) for k in fields}, 'fit_nodes': fit.get('fit_nodes'),
            'final_coordinate_levels': levels, 'required_query_placement_passes': placements,
            'intrinsic_panel_placement_count': (self.references + NQ) * placements + copies,
            'intrinsic_panel_projection_seconds_if_identified': seconds,
            'isolated_projection_runtime_known': seconds is not None,
            'retained_support_coordinate_bytes_if_identified': None if support_rows is None else support_rows * self.d * 4,
            'payload': payload(self.references, self.d, levels, route, copies),
            'training_preprocessing_and_isolated_source_search_seconds': None,
            'runtime_scope': 'Recorded shared-host observations; no deployment or full-corpus runtime forecast.',
            **details}


def representative(ledger, r):
    initial = ledger.inherit()
    baseline = initial['policies']['whole250']
    ledger.add('uniform_whole250', baseline, 1, 1, baseline['full_projection_seconds'], 65536)
    selection_path = H / 'representative-selection-v1' / ledger.name / 'complete.json'
    selection = ledger.load(selection_path)
    assert r['selection_receipt_sha256'] == sha(selection_path)
    ledger.observe('subset_selection_and_coverage', selection_path,
                   seconds=selection['selection_and_coverage_seconds'],
                   family_selection_seconds=selection['family_selection_seconds'],
                   scope='Includes all subset arms, coverage diagnostics and greedy qualification; not isolated FPS time.')
    for arm in ['first_per_family', 'farthest_first']:
        path = H / 'representative-maps-v1' / ledger.key / arm / 'complete.json'
        fr = ledger.load(path)
        sr_path = H / 'representative-source-v1' / ledger.name / arm / 'complete.json'
        sr = ledger.load(sr_path)
        ar = r['arms'][arm]
        assert ar['fit_receipt_sha256'] == sha(path)
        assert ar['source_receipt_sha256'] == fr['source_receipt_sha256'] == sha(sr_path)
        fits = {'whole': node([fr['fits']['parent100'], fr['fits']['restart150']], [], path)}
        intrinsic = total(fits, ['whole'])
        assert intrinsic['training_row_epochs'] == 250 * 65536
        identity = fr['identity_to_uniform']
        assert identity == ar['identity_to_uniform'] == sr['identity_to_uniform']
        seconds = baseline['full_projection_seconds'] if identity else ar['projection_seconds']
        if identity:
            assert ar['projection_seconds'] == fr['cost']['new_fit_seconds'] == 0
            assert intrinsic['training_row_epochs'] == baseline['training_row_epochs']
        ledger.add(arm, intrinsic, 1, 1, seconds, 65536,
                   exact_identity_reuse=identity,
                   incremental_experiment_fit_seconds=fr['cost']['new_fit_seconds'],
                   incremental_experiment_projection_seconds=ar['projection_seconds'],
                   known_family_selection_seconds=selection['family_selection_seconds'] if arm == 'first_per_family' else None)
        ledger.observe(arm + '_source', sr_path, graph_seconds=sr.get('graph_seconds'),
                       placement_search_seconds=sr.get('placement_search_seconds'))


def routing(ledger, r):
    initial = ledger.inherit()
    parent = initial['policies']['parent100']
    local = initial['policies']['local_stitch']
    for label in ['whole250', 'fine15']:
        base = initial['policies'][label]
        ledger.add('source_' + label, base, len(base['coordinate_levels']),
                   base['maximum_query_placements_to_materialize_all_levels'],
                   base['full_projection_seconds'], 65536 if label == 'whole250' else 65536 + 16 * 6144,
                   route=int(label == 'fine15'))
    source_path = H / 'coordinate-routing-source-v1' / ledger.key / 'complete.json'
    sr = ledger.load(source_path)
    assert r['source_receipt_sha256'] == sha(source_path)
    assert r['policy_training_row_epochs'] == local['training_row_epochs']
    changed = sum(w['changed_union_inputs'] for w in sr['windows'])
    for router in ['parent_partition', 'parent_centroid']:
        for levels, suffix in [(1, 'fine_view'), (2, 'fine15_parent_policy')]:
            ledger.add(router + '_' + suffix, local, levels, 2, None, 65536 + 16 * 6144, route=1,
                       parent_projection_seconds=parent['full_projection_seconds'],
                       prior_full_fine_projection_seconds=local['full_projection_seconds'],
                       additional_changed_projection_seconds_shared_routers=r['changed_projection_seconds_shared_union'],
                       changed_union_placement_count=changed,
                       individual_changed_router_projection_seconds=None,
                       incremental_experiment_fit_seconds=0,
                       query_requirement='Parent coordinates are required for routing even when only fine coordinates are retained.',
                       scope='Original fine points and changed-router union reused; full individual router runtime was not measured.')
    ledger.observe('changed_router_source_union', source_path,
                   changed_search_seconds_shared_union=r['changed_neighbor_search_seconds_shared_union'])


def placement(ledger, r):
    initial = ledger.inherit()
    local = initial['policies']['local_stitch']
    endpoint = {
        'S_global_stitched': initial['policies']['stitched'],
        'E_raw_original_then_align': local,
    }
    for label, base in endpoint.items():
        ledger.add(label, base, 1, 1, base['full_projection_seconds'],
                   65536 if label.startswith('S_') else 16 * 6144,
                   incremental_experiment_fit_seconds=0, incremental_experiment_projection_seconds=0,
                   fine_view_scoring_also_uses_route_byte=True,
                   fine_view_payload=payload(ledger.references, ledger.d, route=1))
    for label, seconds in r['placement_seconds'].items():
        assert label[0] in 'ABCD'
        ledger.add(label, local, 1, 1, seconds,
                   65536 if label[0] in 'AB' else 16 * 6144,
                   incremental_experiment_fit_seconds=0,
                   incremental_experiment_projection_seconds=seconds,
                   post_placement_alignment_and_qualification_seconds=r['D_alignment_seconds'] if label.startswith('D_') else None,
                   fine_view_scoring_also_uses_route_byte=True,
                   fine_view_payload=payload(ledger.references, ledger.d, route=1),
                   scope='Same fixed map can be scored globally or within routed views; route byte is needed only for view delivery.')
    base = initial['policies']['whole250']
    ledger.add('whole250', base, 1, 1, base['full_projection_seconds'], 65536)
    assert r['new_fits'] == r['new_source_searches'] == 0
    assert r['training_row_epochs_shared'] == local['training_row_epochs']
    for key, value in r['input_receipts'].items():
        assert sha(value['path']) == value['sha256']
        if key == 'neighbor':
            ledger.observe('qualified_local_source', Path(value['path']))


def scaled_fit_nodes(ledger):
    path = H / 'scaled-parents-v1' / ledger.key / 'complete.json'
    pr = ledger.load(path)
    nodes = {'parent100': node([pr['parent100_fit']], [], path),
             'continue150': node([pr['flat_continuation150_fit']], ['parent100'], path),
             'parent200': node([pr['parent200_reused_fit']], [], path)}
    oldpath = H / 'large-maps-v1' / ledger.key / 'complete.json'
    old = ledger.load(oldpath)
    assert pr['parent200_reused_fit'] == old['fits']['coarse200']
    nodes['flat263long'] = node([old['fits']['flat263long']], [], oldpath)
    for allocation, parent in zip(ALLOCATIONS, ['parent100', 'parent200']):
        localpath = H / 'scaled-local-maps-v1' / ledger.key / allocation / 'complete.json'
        lr = ledger.load(localpath)
        nodes[allocation] = node([x['fit'] for x in lr['fits']], [parent], localpath)
        assert total(nodes, [allocation])['training_row_epochs'] == lr['total_row_epochs']
    return nodes


def scaled(ledger, r):
    nodes = scaled_fit_nodes(ledger)
    for allocation in ALLOCATIONS:
        c = r['policy_costs'][allocation]
        fit = total(nodes, [allocation])
        assert fit['training_row_epochs'] == c['training_row_epochs']
        assert abs(fit['sum_recorded_fit_call_seconds'] - c['parent_fit_seconds'] - c['local_fit_seconds']) < 1e-9
        ledger.add(allocation, fit, 2, 2, c['parent_placement_seconds'] + c['fine_placement_seconds'],
                   262144 + 16 * 24576, route=1,
                   parent_placement_seconds=c['parent_placement_seconds'], fine_placement_seconds=c['fine_placement_seconds'])
        assert ledger.policies[allocation]['payload']['bytes_per_million_at_reference_copy_ratio'] == c['coordinate_and_route_bytes_per_million_if_both_levels_loaded']
    for label, target in [('parent100', 'parent100'), ('parent200', 'parent200'),
                           ('flat250_restart', 'continue150'), ('flat263_long', 'flat263long')]:
        fit = total(nodes, [target])
        ledger.add(label, fit, 1, 1, r['global_maps'][label]['placement_seconds'], 262144,
                   reused_prior_experiment=label in ['parent200', 'flat263_long'])
    for stage, relative in [('scaled-local-source-v1', ledger.key), ('large-source-search-v1', ledger.name),
                             ('scaled-parents-v1', ledger.key), ('scaled-local-maps-v1', ledger.key)]:
        ledger.observe(stage, H / stage / relative / 'complete.json')


def wide(ledger, r):
    initial = ledger.inherit()
    mapping = {'small_whole250': 'whole250', 'small_parent100': 'parent100',
               'large_coarse200': 'coarse200', 'large_flat263long': 'flat263-long',
               'fine_coarse': 'fine_coarse', 'three_levels': 'three_levels', 'small_fine15': 'fine15'}
    extra = {label: c['extra_projection_seconds'] for label, c in r['global_checks'].items()}
    fine_seconds = r['fine_checks']['extra_placement_seconds']
    extra.update(fine_coarse=fine_seconds + extra['large_coarse200'],
                 three_levels=fine_seconds + extra['small_parent100'] + extra['large_coarse200'],
                 small_fine15=fine_seconds + extra['small_parent100'])
    for label, base_name in mapping.items():
        base = initial['policies'][base_name]
        levels = len(base['coordinate_levels'])
        support_bytes = base['training_coordinate_bytes_for_future_placement']
        ledger.add(label, base, levels, levels, base['full_projection_seconds'] + extra[label],
                   support_bytes // (ledger.d * 4), route=int(levels > 1),
                   old_reference_and_query_projection_seconds=base['full_projection_seconds'],
                   additional_reference_projection_seconds=extra[label], incremental_new_fit_seconds=0)
    for stage, relative in [('wide-source-v2', ledger.name), ('wide-zoom-neighbors-v2', ledger.key)]:
        ledger.observe(stage, H / stage / relative / 'complete.json')


def wide_context(ledger, r):
    initial = ledger.inherit()
    narrow = ledger.receipt('context-evaluation-v1')
    wider = ledger.receipt('wide-evaluation-v2')
    fit = initial['policies']['local_stitch']
    fine_time = fit['full_projection_seconds'] + wider['fine_checks']['extra_placement_seconds']
    ledger.add('exclusive_fine_view', fit, 1, 1, fine_time, 16 * 6144, route=1)
    # The source receipt counts primary plus secondary occurrences. The ledger
    # already stores every primary reference, so only extra occurrences add cost.
    source = H / 'wide-context-source-v1' / ledger.key
    sr = ledger.load(source / 'complete.json')
    assignments = {}
    for filename in ['route.u8.npy', 'target-route.i16.npy', 'random-route.i16.npy']:
        path = source / filename
        assert sha(path) == sr['files'][filename]
        ledger.bindings[str(path)] = sha(path)
        assignments[filename] = np.load(path)
    target, random = assignments['target-route.i16.npy'], assignments['random-route.i16.npy']
    primary = assignments['route.u8.npy'][:ledger.references]
    assert len(target) == len(random) == len(primary) == ledger.references
    np.testing.assert_array_equal(target >= 0, random >= 0)
    for assigned in [target, random]:
        assert np.all((assigned >= -1) & (assigned < 16))
        assert np.all(assigned[assigned >= 0] != primary[assigned >= 0])
    total_copies = r['reference_copies_per_arm']
    assert total_copies == sr['reference_copies_per_arm']
    copies = secondary_copies(total_copies, ledger.references, target)
    assert r['reference_copy_payload_bytes_per_arm'] == total_copies * (ledger.d * 4 + 4)
    for label in ['target_context_view', 'random_context_view']:
        ledger.add(label, fit, 1, 1, None, 16 * 6144, route=1, copies=copies,
                   base_exclusive_projection_seconds=fine_time,
                   original_context_union_projection_seconds=narrow['projection_seconds_shared_two_arms'],
                   new_context_union_projection_seconds=r['new_extra_placement_seconds_shared_arms'],
                   individual_context_arm_projection_seconds=None,
                   total_primary_and_secondary_reference_copies=total_copies,
                   original_full_view_copy_payload_bytes=r['reference_copy_payload_bytes_per_arm'],
                   scope='Old and added secondary points were placed in target/random unions. Their individual arm times are unidentified.')
    for stage in ['context-source-v1', 'wide-context-source-v1']:
        ledger.observe(stage, H / stage / ledger.key / 'complete.json')


def scaled_wide(ledger, r):
    old = ledger.receipt('policy-costs-scaled-v1')
    nr = ledger.receipt('scaled-evaluation-v1')
    for label, base in old['policies'].items():
        if label in ALLOCATIONS:
            c = r['policy_costs'][label]
            extra = c['additional_fine_placement_seconds'] + c['additional_parent_placement_seconds']
        elif label in r['policy_costs']:
            extra = r['policy_costs'][label]['additional_placement_seconds']
        else:
            g = r['global_maps'][label]
            extra = g.get('previously_measured_extra_projection_seconds', g['extra_projection_seconds'])
        ledger.add(label, base, base['final_coordinate_levels'], base['required_query_placement_passes'],
                   base['intrinsic_panel_projection_seconds_if_identified'] + extra,
                   base['retained_support_coordinate_bytes_if_identified'] // (ledger.d * 4),
                   route=int(label in ALLOCATIONS),
                   old_reference_and_query_projection_seconds=base['intrinsic_panel_projection_seconds_if_identified'],
                   additional_reference_projection_seconds=extra, incremental_new_fit_seconds=0)
        if label in ALLOCATIONS:
            assert r['policy_costs'][label]['training_row_epochs'] == nr['policy_costs'][label]['training_row_epochs'] == base['training_row_epochs']
    for stage, relative in [('wide-source-v2', ledger.name), ('scaled-wide-source-v1', ledger.key)]:
        ledger.observe(stage, H / stage / relative / 'complete.json')


def retained(ledger, r):
    intent = read(H / 'openalex-incumbent-intent-v2.json')
    head = intent['native_heads'][str(ledger.d)]
    assert sha(head['path']) == head['sha256']
    anchor_path = C / 'support4m-graph-v1/anchor_store_rows.u32.npy'
    assert sha(anchor_path) == intent['anchor_rows_sha256']
    support = len(np.load(anchor_path, mmap_mode='r'))
    assert support == 4000000
    observations = ['incumbent-native-v2', 'incumbent-source-v2', 'incumbent-conditional-v2']
    known_local_fits = []
    if ledger.d == 2:
        observations.append('incumbent-local-v3')
        local = ledger.load(H / 'incumbent-local-v3/summary.json')
        for region in local['regions']:
            p = PRIOR / 'openalex-4m-full-fit-v1' / f"2d-w{region['window']:03d}" / 'complete.json'
            fr = ledger.load(p)
            assert region['fit_receipt_sha256'] == sha(p)
            known_local_fits.append({k: fr[k] for k in ['window', 'rows', 'epochs', 'fit_seconds']})
        assert len(known_local_fits) == 128
    for stage in observations:
        ledger.observe(stage, H / stage / 'summary.json',
                       scope='Mixed dimensions, replay witnesses, reused windows and/or search qualification; no isolated total per-recipe serving runtime.')
    ledger.add('retained_selected085' if ledger.d == 2 else 'retained_conditional10', {},
               1, 3 if ledger.d == 2 else 2, None, None,
               placement_stages=['neural_native', 'affine_and_conditional'] + (['local_UMAP_and_mixture'] if ledger.d == 2 else []),
               intrinsic_panel_placement_count=None,
               native_training_rows=head['training_rows'], native_accepted_updates=head['accepted_updates'],
               native_checkpoint_bytes=Path(head['path']).stat().st_size,
               native_checkpoint_sha256=head['sha256'], global_support_rows=support,
               retained_science_intent_sha256=sha(H / 'openalex-incumbent-intent-v2.json'),
               global_anchor_rows_sha256=sha(anchor_path),
               conditional_updates=100 if ledger.d == 2 else 10,
               local_fit_rows_including_overlap=sum(f['rows'] for f in known_local_fits),
               local_only_row_epochs=sum(f['rows'] * f['epochs'] for f in known_local_fits),
               local_only_fit_call_seconds=sum(f['fit_seconds'] for f in known_local_fits),
               local_raw_coordinate_bytes=sum(f['rows'] for f in known_local_fits) * ledger.d * 4,
               local_fit_components=known_local_fits,
               overall_historical_training_cost_known=False,
               not_commensurate='Neural updates, global tSNE optimization and local UMAP row-epochs are separate units. Aggregate training/placement runtime is unknown, not zero. The common-reference quality comparison does not equalize training cost.',
               query_pass_count_scope='Named placement stages, not equal-cost kernels; affine and conditional work share one stage.')
    assert r['references'] == ledger.references and r['queries'] == NQ


FUNCTIONS = dict(representative=representative, routing=routing, placement=placement,
                 scaled=scaled, wide=wide, wide_context=wide_context,
                 scaled_wide=scaled_wide, retained=retained)


def secondary_copies(total_copies, references, assignment):
    copies = int(np.count_nonzero(np.asarray(assignment) >= 0))
    assert len(assignment) == references and total_copies == references + copies
    assert 0 <= copies <= references
    return copies


def fixture():
    checks = 0
    for nref in [217782, NARROW, NWIDE]:
        for d in [2, 3]:
            for levels in [1, 2, 3]:
                for route in [0, 1]:
                    for copies in [0, 1, nref]:
                        p = payload(nref, d, levels, route, copies)
                        assert p['references_coordinate_route_bytes'] == nref * levels * d * 4 + nref * route + copies * d * 4 + copies * 4
                        assert p['queries_coordinate_route_bytes'] == NQ * (levels * d * 4 + route)
                        checks += 1
    ledger = Ledger('fixture', 2, NARROW)
    ledger.add('unknown', {}, 1, 2, None, None)
    p = ledger.policies['unknown']
    assert p['training_row_epochs'] is p['intrinsic_panel_projection_seconds_if_identified'] is None
    assert p['required_query_placement_passes'] == 2 and p['final_coordinate_levels'] == 1
    for assignment in [np.full(11, -1), np.arange(11), np.r_[[-1]*7, [2]*4]]:
        expected = sum(int(v >= 0) for v in assignment)
        assert secondary_copies(11 + expected, 11, assignment) == expected
        try:
            secondary_copies(12 + expected, 11, assignment)
        except AssertionError:
            pass
        else:
            raise AssertionError('incorrect total occurrence count accepted')
    return {'status': 'passed', 'payload_cases': checks, 'unknown_costs_preserved': True,
            'placement_passes_distinct_from_payload_levels': True,
            'total_vs_secondary_copy_fixtures': 6}


def run(group, intent_name='policy-costs-extended-intent-v1.json'):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H / intent_name)
    write(out / 'intent.json', {'group': group, **intent})
    source = H / STAGES[group]
    for stage in intent['groups'][group]:
        tr = read(H / stage / 'terminal.json')
        assert tr['status'] == 'complete' and tr['summary_sha256'] == sha(H / stage / 'summary.json')
    summary = read(source / 'summary.json')
    assert len(summary['cases']) == EXPECTED_CASES[group]
    records, rows = [], []
    for case in summary['cases']:
        guard()
        name, d = case.get('name', 'openalex'), case['dimension']
        nref = NWIDE if group in ['wide', 'wide_context', 'scaled_wide'] else 217782 if group == 'retained' else NARROW
        ledger = Ledger(name, d, nref)
        r = ledger.receipt(STAGES[group])
        assert case['receipt_sha256'] == ledger.bindings[str(source / ledger.key / 'complete.json')]
        FUNCTIONS[group](ledger, r)
        assert len(ledger.policies) == EXPECTED_POLICIES[group]
        folder = out / ledger.key
        folder.mkdir()
        record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
            'group': group, 'references': nref, 'queries': NQ, 'policies': ledger.policies,
            'nonadditive_stage_observations': ledger.observations, 'input_receipts': ledger.bindings,
            'scope': intent['accounting'], 'quality_audited_by_this_report': False}
        write(folder / 'complete.json', record)
        records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder / 'complete.json')})
        for label, p in ledger.policies.items():
            rows.append({'representation': name, 'dimension': d, 'group': group, 'policy': label,
                'references': nref, 'training_row_epochs': p['training_row_epochs'],
                'CSR_schedule_checks': p['CSR_edge_schedule_checks'],
                'fit_seconds': p['sum_recorded_fit_call_seconds'],
                'projection_seconds_if_identified': p['intrinsic_panel_projection_seconds_if_identified'],
                'query_placement_passes': p['required_query_placement_passes'],
                'coordinate_levels': p['final_coordinate_levels'],
                'panel_placement_count_if_commensurate': p['intrinsic_panel_placement_count'],
                'support_coordinate_bytes_if_identified': p['retained_support_coordinate_bytes_if_identified'],
                'bytes_per_million_at_panel_copy_ratio': p['payload']['bytes_per_million_at_reference_copy_ratio'],
                'full_reference_payload_bytes': p['payload']['references_coordinate_route_bytes'],
                'secondary_reference_copies': p['payload']['reference_secondary_copies']})
    with (out / 'costs.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
        'group': group, 'cases': records, 'policy_rows': len(rows), 'policies_per_case': EXPECTED_POLICIES[group],
        'source_terminal_sha256': sha(source / 'terminal.json'), 'csv_sha256': sha(out / 'costs.csv'),
        'no_quality_selection_or_new_inference': True,
        'unknown_times_are_not_zero_and_shared_times_not_allocated': True, 'scope': intent['accounting']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=sorted(FUNCTIONS), required=True)
    parser.add_argument('--intent-name', default='policy-costs-extended-intent-v1.json')
    args = parser.parse_args()
    run(args.group, args.intent_name)
