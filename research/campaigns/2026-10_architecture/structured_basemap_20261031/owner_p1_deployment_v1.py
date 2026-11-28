"""P1 exact served dependency unions and inherited fitting identities."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    science = read(checked(spec['scientific']))
    cached = read(spec['cache_result'])['result']
    projection = read(spec['projection_result'])['result']
    serving = read(spec['serving_result'])['result']
    index = read(spec['index_result'])['result']
    roles = read(checked(science['p1_source_identity']['roles']))
    fit = read(checked(spec['parent_fit']))
    if fit['successful_updates'] != 650874 or fit['actual_n'] != 4000000 or fit['source_roles'] != science['p1_source_identity']['roles']:
        raise ValueError('Original completed4M parent required')
    def array(b):
        return np.load(checked(b), allow_pickle=False)
    parent_ids = np.sort(array(roles['records']['train_A_4000000']['ids']))
    direct = array(cached['roles']['train_A_1000000']['ids'])
    positions = np.searchsorted(parent_ids, direct)
    if len(direct) != 1000000 or np.any(positions >= len(parent_ids)) or not np.array_equal(parent_ids[positions], direct):
        raise ValueError('Original direct1M must be subset of inherited4M')
    alignment = array(roles['records']['alignment_fit']['ids'])
    if len(alignment) != 16384 or len(np.unique(alignment)) != 16384 or np.intersect1d(alignment, parent_ids).size:
        raise ValueError('Original independent tree-fit identity scope changed')
    files = {}
    products = {}
    for name, result_binding in serving['maps'].items():
        served = read(checked(result_binding))
        bindings = dict(served['bindings'])
        if 'pca' in bindings:
            pca = read(checked(bindings['pca']))
            bindings.update({'pca_'+key:value for key,value in pca['arrays'].items()})
        for key, binding in bindings.items():
            if binding['sha256'] in files:
                continue
            path = checked(binding)
            tensor_bytes = None
            if str(path).endswith('.pt'):
                saved = torch.load(path, map_location='cpu', weights_only=False)
                state = saved['model_state_dict'] if key == 'parent' else saved['model']
                tensor_bytes = sum(t.numel()*t.element_size() for t in state.values())
                del saved, state
            files[binding['sha256']] = dict(**binding, bytes=Path(path).stat().st_size, learned_state_tensor_bytes=tensor_bytes)
        union = {b['sha256']:files[b['sha256']] for b in bindings.values()}
        parameter_bytes = sum(v['bytes'] for v in union.values())
        cases = {}
        for panel, role in [('clean','reference_clean'), ('unseen_fitted','train_A_1000000')]:
            item = index['cases'][name+'--'+panel]
            external = {key:cached['roles'][role][key] for key in ('ids','families')}
            ext_union = {b['path']:dict(**b,bytes=Path(checked(b)).stat().st_size) for b in external.values()}
            external_bytes = sum(v['bytes'] for v in ext_union.values())
            overview = projection['coordinates'][role]['root2']
            overview_bytes = Path(checked(overview)).stat().st_size
            total = parameter_bytes+item['serialized_index']['bytes']+external_bytes
            cases[panel] = dict(index=item['serialized_index'], index_cost_case=name+'--'+panel,
                external_ID_family=external, external_file_union=ext_union, external_metadata_bytes=external_bytes,
                map_plus_index_ID_family_bytes=total, optional_separate_overview=overview,
                optional_separate_overview_bytes=overview_bytes, with_separate_overview_cache_bytes=total+overview_bytes)
        tree = 'tree' in bindings
        products[name] = dict(definition=served['map'], serving=result_binding, bindings=bindings, file_union=union,
            canonical_input_map_file_union_bytes=parameter_bytes,
            learned_state_tensor_bytes=sum(v['learned_state_tensor_bytes'] or 0 for v in union.values()),
            reference_populations=cases, known_training_identity_union_rows=4016384 if tree else 4000000,
            inherited_tree_fit=spec['tree_fit_registration'] if tree else None,
            warm=served['warm'], first_checked_output_seconds=served['fresh_process_to_first_checked_output_seconds'],
            scope='Actual complete overview/detail/membership serving files. Includes all PCA arrays loaded by the qualified implementation, including eigenvalues; no hypothetical file pruning or parameter-only package. Tree-containing controls inherit independent16384 alignment-fit identities.')
    if len(products) != 20 or len(index['cases']) != 40:
        raise ValueError('All20 original maps and both1M reference populations required')
    return dict(products=products, files=files, scientific=spec['scientific'],
        information=dict(parent_role=roles['records']['train_A_4000000']['ids'], direct_role=cached['roles']['train_A_1000000']['ids'],
            direct_is_subset=True, tree_fit_role=roles['records']['alignment_fit']['ids'], tree_fit_disjoint_from_parent=True,
            tree_fit_registration=spec['tree_fit_registration'],
            scope='Known source-ID union4M for neural/PCA products;4M+16384 for inherited root-tree controls. Direct1M includes all code/router/head/PCA fitting rows and source-graph endpoints. Encoder pretraining information remains unknown; these are not total lifetime training counts.'),
        inherited_parent=dict(model=science['root'],fit=spec['parent_fit'],successful_updates=fit['successful_updates'],
            positive_pair_events=fit['actual_positive_pair_events'],negative_pair_events=fit['actual_negative_pair_events'],
            producer_fit_seconds=fit['fit_seconds'],producer_elapsed_seconds=fit['elapsed_seconds'],
            scope='Inherited original clocks, not reconstructed GPU-stage/CPU charges. Physical shared code/R3 producer spending charged once under R4; all descendants inherit its fitting information.'),
        scope='Exact actual file unions plus measured serialized index and aligned ID/family metadata. Indexes already embed FP64 coordinates and row positions/owner grouping; no mandatory duplicate coordinate or membership array. Separate overview cache is optional and shown. Indexes retired after parity; size/hash remains evidence. Libraries, workspace, raw-content encoder, browser/network and historical graph/tree production cost excluded or unmeasured, never zero. Serving first-output clock begins inside child after interpreter startup, not cold-launch latency. No quality outcome or gate changed.')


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
        write(out/'result.json', dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
