"""M4 deployment unions, inherited support and discrete-navigation cost."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    from .owner_r4_assets_v1 import save_array
    from .owner_r4_truth_v1 import bundle
    from .owner_m4_navigation_v2 import rectangles, select_region, switch_view
    science = read(checked(spec['scientific']))
    source = read(checked(spec['source_result']))['result']
    projection = read(spec['projection_result'])['result']
    h = read(spec['h_result'])['result']
    selectors = read(spec['selector_result'])['result']
    utility = read(spec['utility_result'])['result']
    serving = read(spec['serving_result'])['result']
    index = read(spec['index_result'])['result']
    navigation = read(spec['navigation_result'])['result']
    tree = read(checked(source['tree']))
    registry = rectangles(tree)
    release = spec['scientific']['sha256']
    def array(b):
        return np.load(checked(b), allow_pickle=False)
    fixed_registry = out/'retained/navigation-registry.json'
    write(fixed_registry, dict(tree=source['tree'], release=release,
        defaults={k:{s:utility['fixed'][k][s] for s in ('selected', 'counts')} for k in ('I', 'D')},
        wide_release=utility['wide_release']['selected'],
        rectangle_policy='Original positive-area intersection, descending area then ownerID, maximum4; actual runtime helper derives owner bounds from the frozen tree.',
        scope='Exact serialization of original choices, assembled after outcomes without changing choices. No independent compact-package latency claim.'))
    files = {}
    bindings = dict(parent=science['parent'], h=h['exports']['h64'], tree=source['tree'],
        utilities=bind(spec['utility_result']), navigation_registry=bind(fixed_registry))
    bindings.update(projection['models'])
    bindings.update(selectors['models'])
    for name, binding in bindings.items():
        path = checked(binding)
        tensor_bytes = None
        if str(path).endswith('.pt'):
            saved = torch.load(path, map_location='cpu', weights_only=False)
            state = saved['model_state_dict'] if name == 'parent' else saved['model']
            tensor_bytes = sum(t.numel()*t.element_size() for t in state.values())
            del saved, state
        files[name] = dict(**binding, bytes=Path(path).stat().st_size, learned_state_tensor_bytes=tensor_bytes)
    # Only actual inherited/training IDs are inspected; no held-out outcomes.
    fit = read(checked(spec['parent_fit']))
    roles = read(checked(fit['source_roles']))
    parent_role = roles['records']['train_A_4000000']
    if fit['actual_n'] != 4000000 or fit['successful_updates'] != 650874 or fit['source_roles'] != science['source_identity']['roles']:
        raise ValueError('Original completed inherited4M parent required')
    parent_ids = np.sort(array(parent_role['ids']))
    direct = np.concatenate([array(source['roles'][role]['ids']) for role in ('G', 'S', 'R_s')])
    if len(direct) != 344064 or len(np.unique(direct)) != 344064:
        raise ValueError('Original distinct direct-information roles required')
    pos = np.searchsorted(parent_ids, direct)
    if np.any(pos >= len(parent_ids)) or not np.array_equal(parent_ids[pos], direct):
        raise ValueError('Direct roles not subset of inherited4M')
    reference = {}
    for tier in (65536, 262144):
        metadata = {k:save_array(out/'retained'/f'reference-{tier}-{k}.npy', array(source['roles']['reference'][k])[:tier]) for k in ('ids', 'families')}
        overview = save_array(out/'retained'/f'reference-{tier}-overview.npy', array(projection['root']['reference'])[:tier])
        reference[tier] = dict(metadata=metadata, metadata_bytes=sum(Path(checked(b)).stat().st_size for b in metadata.values()),
            overview=overview, overview_bytes=Path(checked(overview)).stat().st_size)
    products = {}
    for name in ('F0-all', 'F0-filter', 'W0', 'W+', 'W-released', 'I-view0', 'I-view1', 'I-view2', 'D-view0', 'D-view1', 'D-view2', 'I-fixed', 'D-fixed', 'I-linear', 'D-linear', 'I-MLP', 'D-MLP'):
        names = ['parent']
        serving_name = None
        if name == 'F0-filter':
            names += ['tree']
        elif not name.startswith('F0'):
            names += ['h', 'tree', 'utilities', 'navigation_registry']
            if name in ('W0', 'W+'):
                names += [name]
                serving_name = name
            elif name == 'W-released':
                names += ['W0', 'W+']
                serving_name = name
            else:
                names += [name[0]]
                if name.endswith('-linear') or name.endswith('-MLP'):
                    serving_name = name[0]+'_'+('linear' if name.endswith('-linear') else 'mlp')
                    names += [serving_name]
                elif name.endswith('-fixed'):
                    serving_name = name
        unique = {}
        for key in names:
            item = files[key]
            unique.setdefault(item['sha256'], dict(bytes=item['bytes'], paths=[], uses=[]))['paths'].append(item['path'])
            unique[item['sha256']]['uses'].append(key)
        file_bytes = sum(v['bytes'] for v in unique.values())
        tensor_bytes = sum(files[k]['learned_state_tensor_bytes'] or 0 for k in names)
        served = None if serving_name is None else read(checked(serving['maps'][serving_name]))
        if served is not None:
            for key, binding in served['bindings'].items():
                if binding['sha256'] not in unique:
                    raise ValueError('Measured serving dependency omitted: '+name+'/'+key)
        caches = {}
        for tier in (65536, 262144):
            case = index['cases'][str(tier)+'-'+name]
            idx = index['index_bundles'][case['index_bundle']]
            subtotal = file_bytes+idx['serialized_index']['bytes']+reference[tier]['metadata_bytes']
            caches[str(tier)] = dict(index_bundle=case['index_bundle'], serialized_index=idx['serialized_index'],
                metadata=reference[tier]['metadata'], metadata_bytes=reference[tier]['metadata_bytes'],
                map_plus_index_ID_family_bytes=subtotal,
                optional_separate_overview_cache=reference[tier]['overview'], optional_separate_overview_bytes=reference[tier]['overview_bytes'],
                with_separate_overview_coordinate_cache_bytes=subtotal+reference[tier]['overview_bytes'])
        products[name] = dict(parameter_and_registry_files={k:files[k] for k in names}, file_union=unique,
            canonical_input_map_file_union_bytes=file_bytes, learned_state_tensor_bytes=tensor_bytes,
            caches=caches, measured_serving=None if served is None else serving['maps'][serving_name],
            serving_scope='Exact nine-product serving result, including source-row access clocks separately; canonical placement returns both overview and selected detail.' if served is not None else 'Named-view coordinates and input-order invariance were qualified during complete projection; no separate fresh-process latency for this explicit named/control product is claimed.',
            explicit_bank_scope='I/D files and indexes contain all three persistent views. No hypothetical per-view pruning. Utilities/registry reflect original fixed and fallback decisions; harness-only quality and input-source files are excluded from map parameters.')
    # Repeat the original saved-coordinate operation, not neural placement.
    root = array(projection['root']['query'])
    owners = array(projection['owners']['query'])
    navigation_costs = {}
    for bank in ('I', 'D'):
        maps = array(projection['maps'][bank]['query'])
        boxes = read(checked(navigation['region_cases'][bank+'-262144']))['rows']
        default = utility['fixed'][bank]['selected']
        counts = utility['fixed'][bank]['counts']
        switch_times = np.zeros((5, len(owners), 4), np.float64)
        region_times = np.zeros((5, len(boxes)), np.float64)
        for repeat in range(5):
            for row, owner in enumerate(owners):
                for view in range(4):
                    destination = 'root' if view == 3 else (int(owner), view)
                    begin = time.monotonic()
                    status, value = switch_view(int(owner), destination, root[row], maps[row], release, release)
                    switch_times[repeat, row, view] = time.monotonic()-begin
                    expected = root[row] if view == 3 else maps[row, view]
                    if not status.startswith('OK') or value.tobytes() != expected.tobytes():
                        raise ValueError('Timed switch changed canonical destination')
            for row, box in enumerate(boxes):
                begin = time.monotonic()
                actual = select_region(tree, registry, box['bounds'], default, counts, release, release)
                region_times[repeat, row] = time.monotonic()-begin
                if actual != box['selection']:
                    raise ValueError('Timed region changed original selection')
        folder = out/'retained'/bank
        folder.mkdir()
        write(folder/'navigation-cost.json', bundle(folder/'navigation-cost.npz', dict(switch_seconds=switch_times, region_seconds=region_times)))
        navigation_costs[bank] = dict(arrays=bind(folder/'navigation-cost.json'), repeats=5,
            switch_quantiles={str(p):np.quantile(switch_times, p, axis=(0, 1), method='higher').tolist() for p in (.5, .95, .99, 1)},
            region_quantiles={str(p):float(np.quantile(region_times, p, method='higher')) for p in (.5, .95, .99, 1)},
            scope='Loaded saved-coordinate destination copy and frozen16-owner rectangle selection only. Single-thread warm process, fixed4096-query/256-rectangle roster, five repeats; timer overhead included. No index loading, neural placement, viewport rendering, network or user-interaction distribution.')
    receipts = []
    for path in sorted(Path(spec['jobs_root']).glob('*/receipt.json')):
        value = read(path)
        if value.get('card_id') == spec['card_id']:
            receipts.append(dict(id=value['id'], status=value['status'], receipt=bind(path), cpu_seconds=value.get('charged_cpu_seconds', 0), gpu_seconds=value.get('gpu_stage_seconds', 0)))
    return dict(products=products, files=files, navigation_costs=navigation_costs,
        known_training_identity_union=dict(rows=4000000, new_direct_rows=344064, inherited_parent_rows=4000000, direct_is_subset_of_parent=True,
            parent_role=parent_role['ids'], direct_roles={k:source['roles'][k]['ids'] for k in ('G', 'S', 'R_s')},
            scope='Known source-ID union4M. All direct feature/head/selector/utility support lies in inherited parent support. Directed graph selected neighbors on1M, also within4M. Upstream text encoder fitting information remains unknown;4M is not total lifetime knowledge.'),
        inherited_parent=dict(model=science['parent'], fit=spec['parent_fit'], successful_updates=fit['successful_updates'],
            positive_pair_events=fit['actual_positive_pair_events'], negative_pair_events=fit['actual_negative_pair_events'],
            producer_fit_seconds=fit['fit_seconds'], producer_elapsed_seconds=fit['elapsed_seconds'],
            scope='Inherited original producer clocks, not reconstructed GPU-stage/CPU accounting and not charged again.'),
        physical_shared_fit_rule=science['physical_accounting'], inherited_graph=science['source_identity']['graph'],
        card_receipt_snapshot=receipts, snapshot_cpu_seconds=sum(v['cpu_seconds'] for v in receipts),
        snapshot_gpu_seconds=sum(v['gpu_seconds'] for v in receipts), scientific=spec['scientific'],
        scope='All17 original implementable products and both reference tiers. SHA-deduplicated actual parameter/registry files plus measured index bytes and aligned ID/family metadata. Indexes embed FP64 coordinates/row positions; retained FP32 source coordinates are rebuild evidence, not a second mandatory index cache. Optional overview cache is separate. Indexes were retired after verification; sizes/hashes remain evidence. Runtime libraries, OS/CUDA workspace, source encoder/canonicalization, network/browser and historical graph costs excluded or unmeasured, not zero. Current task and metadata excluded from snapshot; authoritative spending remains campaign accounting.')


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
