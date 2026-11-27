"""Actual M2 canonical-input deployment dependency union and inherited exposure."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    science = read(checked(spec['scientific']))
    source = read(spec['source_result'])['result']
    books = read(spec['books_result'])['result']
    projection = read(spec['projection_result'])['result']
    serving = read(spec['serving_result'])['result']
    navigation = read(spec['navigation_result'])['result']
    index = read(spec['index_result'])['result']
    parents = read(checked(books['parents']))['result']
    common = {}
    tensor_bytes = 0
    historical = {}
    parent_roles = []
    for key, binding in parents['parents'].items():
        path = checked(binding)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        state = saved['model_state_dict']
        actual = sum(v.numel()*v.element_size() for v in state.values())
        tensor_bytes += actual
        common[key] = dict(**bind(path), bytes=Path(path).stat().st_size, state_tensor_bytes=actual)
        fit_binding = science['parents'][key]['fit_receipt']
        fit = read(checked(fit_binding))
        roles = read(checked(fit['source_roles']))
        role = roles['records']['train_A_4000000']
        if fit['actual_n'] != 4000000 or fit['successful_updates'] != 650874:
            raise ValueError('Expected completed inherited4M parents')
        parent_roles.append(role['ids'])
        historical[key] = dict(model=binding, fit=fit_binding, training_role=role,
            successful_updates=fit['successful_updates'], actual_positive_pair_events=fit['actual_positive_pair_events'],
            actual_negative_pair_events=fit['actual_negative_pair_events'],
            producer_elapsed_seconds=fit['elapsed_seconds'], producer_fit_seconds=fit['fit_seconds'],
            cost_label='Inherited producer-recorded elapsed/fit seconds, not reconstructed GPU-lease/CPU accounting. No new campaign charge for reusing these weights.')
        del saved, state
    for key, binding in [('RQ_books', books['books']['RQ']), ('registry_active', books['registries']['RQ']['active']), ('movement_scale_rho', books['rho'])]:
        path = checked(binding)
        common[key] = dict(**bind(path), bytes=Path(path).stat().st_size)
    for key in ('mean_h', 'denom_h', 'mean_y'):
        path = checked(books['statistics'][key])
        common[key] = dict(**bind(path), bytes=Path(path).stat().st_size)
    normalization = out/'retained/normalization.json'
    write(normalization, {k:v for k,v in books['statistics'].items() if k != 'statistics_seconds'})
    common['normalization_metadata'] = dict(**bind(normalization), bytes=normalization.stat().st_size)
    footprint = read(checked(navigation['footprints']['RQ']))
    registry = out/'retained/window-registry.json'
    write(registry, dict(nodes=[{k:n[k] for k in ('prefix','depth','parent','lower','upper','training_rows','area')} for n in footprint['nodes']],
        active=books['registries']['RQ']['active'], movement_scale=books['rho'],
        scope='Training-derived descriptive bounds and frozen active prefix ancestry. Deterministic rule pre-registered; this serialization assembled after development outcomes without adapting bounds. No arbitrary-region selection interface.'))
    common['window_registry'] = dict(**bind(registry), bytes=registry.stat().st_size)
    # Hash-identical files count once, with all logical uses retained. Different
    # serializations of overlapping tensors are actual separate runtime files.
    unique = {}
    for name, value in common.items():
        unique.setdefault(value['sha256'], dict(bytes=value['bytes'], uses=[], paths=[]))['uses'].append(name)
        unique[value['sha256']]['paths'].append(value['path'])
    common_bytes = sum(v['bytes'] for v in unique.values())
    models = {}
    for arm in ('C', 'A', 'U'):
        name = arm+'-u65536'
        binding = projection['models'][name]
        path = checked(binding)
        head_bytes = Path(path).stat().st_size
        head_state = serving['head_storage'][name]['state_tensor_bytes']
        idx = index['index_bundles'][arm+'-RQ']
        # Index serialization embeds FP64 coordinates and row positions. IDs
        # and family arrays are still external dependencies; do not add the
        # same coordinate cache as if it were a second necessary storage bill.
        external = {key:source['roles']['reference'][key] for key in ('ids','families')}
        external_bytes = sum(Path(checked(v)).stat().st_size for v in external.values())
        overview = books['normalized']['reference']['root']
        overview_bytes = Path(checked(overview)).stat().st_size
        models[arm] = dict(head=dict(**binding, bytes=head_bytes), head_state_tensor_bytes=head_state,
            parent_plus_head_tensor_bytes=tensor_bytes+head_state,
            canonical_input_map_file_union_bytes=common_bytes+head_bytes,
            canonical_input_map_common=common, reference_index=idx['serialized_index'],
            index_embeds='FP64 per-view coordinates and original row positions, including shared all-depth/root entries',
            external_reference_metadata=external, external_reference_metadata_bytes=external_bytes,
            overview_cache=overview, overview_cache_bytes=overview_bytes,
            map_plus_cached_index_and_ID_family_bytes=common_bytes+head_bytes+idx['serialized_index']['bytes']+external_bytes,
            with_separate_overview_coordinate_cache_bytes=common_bytes+head_bytes+idx['serialized_index']['bytes']+external_bytes+overview_bytes,
            cache_rule='Repeatable index size measured before retirement; not a claim that retired pickle still exists. Original FP32 coordinate files retained as rebuild evidence, distinct from minimal index-ready runtime assets.')
    a, c = models['A'], models['C']
    reduction = {key:(a[key]-c[key])/a[key] for key in ('head_state_tensor_bytes','parent_plus_head_tensor_bytes','canonical_input_map_file_union_bytes','map_plus_cached_index_and_ID_family_bytes','with_separate_overview_coordinate_cache_bytes')}
    parent_ids = [np.load(checked(b), allow_pickle=False) for b in parent_roles]
    if not np.array_equal(parent_ids[0], parent_ids[1]):
        raise ValueError('Expected identical inherited4M support; report a new union if changed')
    direct = np.load(checked(source['roles']['train']['ids']), allow_pickle=False)
    inherited = np.sort(parent_ids[0])
    positions = np.searchsorted(inherited, direct)
    subset = bool(np.all(positions < len(inherited)) and np.array_equal(inherited[positions], direct))
    if not subset:
        raise ValueError('Actual1M support is not subset of inherited4M; union scope must be repaired')
    receipts = []
    for path in sorted(Path(spec['jobs_root']).glob('*/receipt.json')):
        record = read(path)
        if record.get('card_id') == spec['card_id']:
            receipts.append(dict(id=record['id'], receipt=bind(path), cpu_seconds=record.get('charged_cpu_seconds', 0), gpu_seconds=record.get('gpu_stage_seconds', 0), status=record['status']))
    return dict(models=models, common_file_union=unique, common_file_union_bytes=common_bytes,
        C_relative_A_reductions=reduction, inherited_production=historical,
        known_training_identity_union=dict(rows=4000000, direct_new_training_rows=len(direct), direct_is_subset_of_each_parent=True,
            inherited_parent_roles=parent_roles, new_role=source['roles']['train']['ids'],
            scope='4M distinct known records, not9M or1M total information. Two parents train on the same4M; new books/statistics/heads use its1M subset. Upstream text/source-encoder training exposure and overlap unknown. H0 baseline additionally inherits its separately documented alignment exposure and is not part of the C/A/U dependency union.'),
        card_receipt_snapshot=receipts, snapshot_cpu_seconds=sum(v['cpu_seconds'] for v in receipts),
        snapshot_gpu_seconds=sum(v['gpu_seconds'] for v in receipts),
        source_cache_dependency=source['source_cache'], graph_dependency=source['graph_reuse'],
        scientific=spec['scientific'], scope='Actual files used by the canonical768-input map plus separately measured all-level index/ID/family cache. Counts bytes by file SHA and attributes shared parents once per logical map. Runtime libraries, encoder/normalization for raw inputs, training caches, OS page cache, process/CUDA workspaces, network/browser and inherited source graph production costs are outside this storage subtotal or unmeasured, never zero. Card receipt snapshot excludes ongoing task and metadata ledger; authoritative total remains campaign accounting. No whole-service20% saving claim.')


def main(path):
    from .owner_r4_worker_v2 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np, torch, guard = environment(False)
        result = run(spec, out, np, torch)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
