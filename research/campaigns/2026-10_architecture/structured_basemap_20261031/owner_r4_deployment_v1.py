"""R4 actual saved model/index dependencies and inherited information scope."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, np, torch):
    science = read(checked(spec['scientific']))
    cached = read(spec['source_cache_result'])['result']
    serving = read(spec['serving_result'])['result']
    index = read(spec['payload_result'])['result']
    roles = read(checked(science['p1_source_identity']['roles']))
    fit = read(checked(spec['parent_fit']))
    if (fit['actual_n'] != 4000000 or fit['successful_updates'] != 650874
            or fit['source_roles'] != science['p1_source_identity']['roles']):
        raise ValueError('Original completed 4M parent required')
    parent_ids = np.sort(np.load(checked(roles['records']['train_A_4000000']['ids']), allow_pickle=False))
    direct = np.load(checked(cached['roles']['train_A_1000000']['ids']), allow_pickle=False)
    positions = np.searchsorted(parent_ids, direct)
    if (len(direct) != 1000000 or np.any(positions >= len(parent_ids))
            or not np.array_equal(parent_ids[positions], direct)):
        raise ValueError('New 1M support must be contained in inherited 4M')
    preprocessing = None
    inherited_pca = None
    if science['p1_source_identity']['dataset'] == 'monet':
        raw = read(spec['raw_source_result'])['result']
        receipt_binding = raw['original_source_bindings']['pca_receipt']
        receipt = read(checked(receipt_binding))
        transform = receipt['pca_transform']
        audit = read(checked(transform['fit_identity_audit']))
        if (audit['status'] != 'verified' or audit['fit_rows'] != 6000000
                or not audit['fit_ids_equal_nested_6m_membership']
                or 'inheritedprotectedclosurealreadyremoved' not in roles['role_identity_checks']):
            raise ValueError('Audited inherited PCA scope and exclusion required')
        preprocessing = dict(path=transform['model_path'], sha256=transform['model_sha256'])
        pca_path = checked(preprocessing)
        with np.load(pca_path, allow_pickle=False) as data:
            pca_tensor_bytes = data['mean'].size * 4 + data['components'].size * 4
        inherited_pca = dict(model=preprocessing, receipt=receipt_binding, identity_audit=transform['fit_identity_audit'],
            fit_rows=6000000, FP32_mean_and_components_tensor_bytes=pca_tensor_bytes, production_cost_seconds=None,
            scope='Actual original Source(MONET) PCA file, reused without fitting. Audit metadata only; protected arrays stay closed. Historical producer cost unavailable, not zero.')
    files = {}
    saved_definitions = {}
    for name, binding in serving['maps'].items():
        served = read(checked(binding))
        product_files = {}
        for kind, model_binding in served['bindings'].items():
            digest = model_binding['sha256']
            if digest not in files:
                p = checked(model_binding)
                saved = torch.load(p, map_location='cpu', weights_only=False)
                state = saved['model_state_dict'] if kind == 'parent' else saved['model']
                files[digest] = dict(**model_binding, bytes=Path(p).stat().st_size,
                    state_tensor_bytes=sum(v.numel() * v.element_size() for v in state.values()),
                    state_keys=list(state), scope='Exact file loaded by qualified serving, including any serialized metadata. State tensor bytes include buffers such as router normalization.')
                del saved, state
            product_files[digest] = files[digest]
        saved_definitions[name] = dict(definition=served['map'], result=binding, files=product_files,
            file_bytes=sum(v['bytes'] for v in product_files.values()),
            state_tensor_bytes=sum(v['state_tensor_bytes'] for v in product_files.values()),
            warm=served['warm'], child_entry_to_first_projection_seconds=served['fresh_process_to_first_checked_output_seconds'])
    products = {}
    for name in ('root-all', 'root-width2-full', 'root-width32-full'):
        product = saved_definitions[name]
        full_files = dict(product['files'])
        if preprocessing is not None:
            full_files[preprocessing['sha256']] = dict(**preprocessing, bytes=Path(preprocessing['path']).stat().st_size)
        per_reference = {}
        for role in ('reference_clean', 'train_A_1000000'):
            key = name + '--' + role
            item = index['indexes'][key]
            reference_files = {}
            for binding in (cached['roles'][role]['ids'], cached['roles'][role]['families'], cached['coordinates'][role]['root2']):
                p = checked(binding)
                reference_files[binding['sha256']] = dict(**binding, bytes=Path(p).stat().st_size)
            union = dict(full_files)
            union.update(reference_files)
            per_reference[role] = dict(index_cost_key=key, index=item['serialized_index'],
                files=union, existing_file_union_bytes=sum(v['bytes'] for v in union.values()),
                core_map_index_and_payload_files_bytes=sum(v['bytes'] for v in union.values()) + item['serialized_index']['bytes'],
                tested_payload_requires_FP32_overview_cache=True,
                overview_cache=cached['coordinates'][role]['root2'],
                query_loaded_worker_RSS_bytes=item['loaded_worker_RSS_bytes'],
                query_worker_RSS_with_family_counts_bytes=item['worker_RSS_with_family_counts_bytes'],
                index_retired=True,
                scope='Exact model/PCA plus serialized index, aligned IDs/families and the FP32 overview cache used by the measured encoder. Index embeds FP64 displayed coordinates and posting lists. Removing the duplicate root cache could be engineered, but that smaller variant was not measured. Reference membership arrays are build evidence, not an extra loaded search dependency.')
        products[name] = dict(served=product, canonical_map_file_union_bytes=product['file_bytes'],
            supplied_embedding_map_files=full_files, supplied_embedding_map_file_union_bytes=sum(v['bytes'] for v in full_files.values()),
            reference_populations=per_reference, known_source_training_identity_union_rows=10000000 if inherited_pca else 4000000)
    manifests = {key: bind(spec[key]) for key in ('source_cache_result', 'code_result', 'router_result', 'routes_result', 'serving_result', 'payload_result')}
    manifests.update(scientific=spec['scientific'], scoring=spec['scoring'], source_roles=science['p1_source_identity']['roles'], source_manifest=science['p1_source_identity']['source_manifest'])
    if len(saved_definitions) != 9 or len(index['indexes']) != 6 or len(index['cases']) != 9:
        raise ValueError('Original saved states and full final deployment roster required')
    return dict(products=products, saved_definitions=saved_definitions, unique_model_files=files,
        inherited_parent=dict(model=science['root'], fit=spec['parent_fit'], successful_updates=650874,
            positive_pair_events=fit['actual_positive_pair_events'], negative_pair_events=fit['actual_negative_pair_events'],
            producer_fit_seconds=fit['fit_seconds'], producer_elapsed_seconds=fit['elapsed_seconds'],
            scope='Original producer clocks; inherited costs not charged anew or reconstructed as occupied GPU/CPU.'),
        inherited_preprocessing=inherited_pca,
        known_information=dict(direct_ids=cached['roles']['train_A_1000000']['ids'], parent_ids=roles['records']['train_A_4000000']['ids'],
            direct_subset_of_parent=True, final_display_union_rows=10000000 if inherited_pca else 4000000,
            standalone_code_diagnostic_union_rows=7000000 if inherited_pca else 1000000,
            scope='All three final displays inherit the 4M parent; code/router rows are its 1M subset. MONET also inherits disjoint 6M PCA fitting identities. Encoder pretraining unknown. Global known information is not a total lifetime training count.'),
        research_manifests=manifests, research_manifest_file_bytes=sum(Path(checked(b)).stat().st_size for b in {b['sha256']: b for b in manifests.values()}.values()),
        source_delivery_and_guard=dict(source_manifest=science['p1_source_identity']['source_manifest'], source_roles=science['p1_source_identity']['roles'],
            original_pca_audit_receipt=None if inherited_pca is None else inherited_pca['receipt'],
            scope='The benchmark Source wrapper additionally opens approved selectors/IDs, verified source stores and MONET row digests. They are input delivery and research validation infrastructure, outside the core supplied-embedding map/index file totals. Its measured preprocessing overhead remains in original serving observations; no compact external serving wrapper was qualified here.'),
        scope='Exact retained model files and six measured index/payload unions. All nine saved serving definitions preserved; only final rooted displays are deployment products. No half/grid/graph/training-coordinate caches added to served core. Original child timer is relabeled narrowly; inclusive parent-launch measurements have separate queued receipts. Worker RSS covers CPU index process; historical allocator peaks, CUDA workspace, libraries, source-store backing bytes, network/browser and encoder are not inferred. No new scientific decision.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        from .owner_r4_worker_v2 import environment
        np, torch, guard = environment(False)
        result = run(spec, np, torch)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
