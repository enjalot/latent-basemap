"""M1 actual serving-file unions and inherited preprocessing exposure."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    source = read(spec['source_result'])['result']
    evaluation = read(spec['evaluation_source_result'])['result']
    projection = read(spec['evaluation_projection_result'])['result']
    raw = read(spec['raw_source_result'])['result']
    serving = read(spec['complete_serving_result'])['result']
    index = read(spec['index_result'])['result']
    pca_receipt = read(checked(raw['original_source_bindings']['pca_receipt']))
    audit_binding = pca_receipt['pca_transform']['fit_identity_audit']
    audit = read(checked(audit_binding))
    roles = read(checked(source['source_identity']['roles']))
    if audit['status'] != 'verified' or audit['fit_rows'] != 6000000 or not audit['fit_ids_equal_nested_6m_membership'] or audit['protected_source_rows'] != 6400000:
        raise ValueError('Audited inherited PCA identity scope required')
    if roles['source_manifest'] != source['source_identity']['source_manifest'] or 'inheritedprotectedclosurealreadyremoved' not in roles['role_identity_checks']:
        raise ValueError('Current training roles must descend from protected-closure exclusion')
    ids = np.load(checked(source['roles']['ids']), allow_pickle=False)
    if len(ids) != 1000000 or len(np.unique(ids)) != 1000000:
        raise ValueError('Original distinct new1M training identities required')
    preprocessing = raw['preprocessing']
    pca_bytes = Path(checked(preprocessing)).stat().st_size
    reference_metadata = {k:evaluation['roles']['reference_clean'][k] for k in ('ids', 'families')}
    external_files = {b['sha256']:dict(**b, bytes=Path(checked(b)).stat().st_size) for b in reference_metadata.values()}
    external_bytes = sum(v['bytes'] for v in external_files.values())
    packages = {}
    for name, item in serving['products'].items():
        value = read(checked(item['result']))
        path = checked(item['deployment'])
        saved = torch.load(path, map_location='cpu', weights_only=False)
        roots = {arm:sum(t.numel()*t.element_size() for t in state.values()) for arm, state in saved['roots'].items()}
        head_bytes = sum(t.numel()*t.element_size() for t in saved.get('head_state', {}).values())
        prototype_bytes = sum(v.nbytes for data in saved['prototypes'].values() for v in data.values())
        frame_bytes = 0 if 'frames' not in saved else saved['frames'].nbytes
        package_bytes = Path(path).stat().st_size
        if package_bytes != value['serialized_bytes'] or value['preprocessing'] != preprocessing:
            raise ValueError('Measured serving package/preprocessing identity mismatch')
        files = {item['deployment']['sha256']:dict(**item['deployment'], bytes=package_bytes), preprocessing['sha256']:dict(**preprocessing, bytes=pca_bytes)}
        packages[name] = dict(deployment=item['deployment'], canonical_input_package_bytes=package_bytes,
            supplied1536_embedding_map_file_union=files, supplied1536_embedding_map_file_union_bytes=sum(v['bytes'] for v in files.values()),
            root_state_tensor_bytes=roots, head_state_tensor_bytes=head_bytes,
            total_learned_state_tensor_bytes=sum(roots.values())+head_bytes,
            prototype_tensor_bytes=prototype_bytes, frame_tensor_bytes=frame_bytes,
            pca_tensor_bytes=raw['preprocessing_tensor_bytes'],
            serving_result=item['result'], warm=value['warm'],
            first_checked_output_seconds=value['fresh_process_to_first_checked_output_seconds'],
            actual_loaded_encoder_count=len(roots),
            explicit_scope='Explicit common-chart calls execute their own encoder only, but this exact qualified automatic-capable package still holds every root listed here. No hypothetical smaller package is substituted.' if saved['head'] else None)
        del saved
    if len(packages) != 15:
        raise ValueError('All15 complete serving products required')
    products = {}
    for name, item in index['cases'].items():
        definition = item['definition']
        if definition.get('alias_of'):
            base = index['cases'][definition['alias_of']]
            definition = base['definition']
        if definition['kind'] == 'actual_FP32_3D_global_root':
            key = definition['producer']
            overview_arm = key
        elif definition['kind'] == 'actual_FP32_3D_framed_chart':
            key = definition['head'].replace('-', '_')
            overview_arm = 'E32-scale'
        else:
            metric = name.split('-under-', 1)[1].rsplit('-top1', 1)[0]
            overview_arm = 'E32-scale' if definition['kind'] == 'isolated_eligibility_with_fixed_final_E_root_coordinates' else definition['root'].rsplit('-u', 1)[0]
            key = overview_arm+'-with-'+metric
        package = packages[key]
        indexed = index['index_bundles'][item['index_bundle']]
        overview = projection['roles']['reference_clean']['projection'][overview_arm]['root']
        overview_bytes = Path(checked(overview)).stat().st_size
        without_overview = package['supplied1536_embedding_map_file_union_bytes']+indexed['serialized_index']['bytes']+external_bytes
        products[name] = dict(serving_product=key, package=package, index_bundle=item['index_bundle'],
            index=indexed['serialized_index'], external_reference_metadata=reference_metadata,
            external_reference_metadata_file_union_bytes=external_bytes,
            map_plus_index_ID_family_bytes=without_overview,
            optional_separate_overview_cache=overview, optional_separate_overview_cache_bytes=overview_bytes,
            with_separate_overview_coordinate_cache_bytes=without_overview+overview_bytes,
            index_coordinate_rule='Serialized index already embeds FP64 displayed coordinates and row positions. Original retained FP32 coordinate files are rebuild evidence, not an additional required runtime duplicate. Optional separate overview coordinates are reported separately.',
            index_lifetime='Measured size/hash before retirement; this record does not claim the retired pickle remains on disk.',
            logical_alias_of=item.get('alias_of'))
    if len(products) != 16 or len({v['serving_product'] for v in products.values()}) != 15:
        raise ValueError('All16 logical/15 actual final products must join')
    receipts = []
    for path in sorted(Path(spec['jobs_root']).glob('*/receipt.json')):
        value = read(path)
        if value.get('card_id') == spec['card_id']:
            receipts.append(dict(id=value['id'], status=value['status'], receipt=bind(path), cpu_seconds=value.get('charged_cpu_seconds', 0), gpu_seconds=value.get('gpu_stage_seconds', 0)))
    return dict(products=products, serving_packages=packages,
        inherited_preprocessing=dict(receipt=raw['original_source_bindings']['pca_receipt'], identity_audit=audit_binding,
            model=dict(path=pca_receipt['pca_transform']['model_path'], sha256=pca_receipt['pca_transform']['model_sha256']),
            fit_rows=6000000, production_cost_seconds=None, production_cost_scope='Inherited PCA fitting CPU/GPU cost is not measured by this campaign; missing is not zero. Original model/audit reused, no refit or new charge.'),
        known_training_identity_union=dict(rows=7000000, new_neural_support_rows=1000000, inherited_PCA_fit_rows=6000000,
            inherited_PCA_fit_excluded_from_new_roles=True, support_ids=source['roles']['ids'], roles=source['source_identity']['roles'],
            evidence_scope='Known source-row identities from the verified inherited PCA audit plus the original1M protected-excluded role. Protected identity/value arrays are not reopened. Three fresh neural roots and four heads reuse the same1M. Upstream DINO encoder training/overlap remains unknown;7M is not total lifetime information.'),
        cache_and_graph_dependencies=dict(original_source=source['original_source'], source_identity=source['source_identity'],
            scope='Existing canonical source caches and source graphs are data dependencies, not inherited R4 or A4M trained neural weights. Producer graph/PCA costs remain inherited and unmeasured here; reuse is not charged as a new construction.'),
        card_receipt_snapshot=receipts, snapshot_cpu_seconds=sum(v['cpu_seconds'] for v in receipts),
        snapshot_gpu_seconds=sum(v['gpu_seconds'] for v in receipts), scientific=spec['scientific'],
        scope='Actual qualified supplied-embedding packages, common PCA and per-product index/ID/family file union. No hypothetical tensor deduplication across distinct runtime files. Canonical package and optional overview costs shown separately. Runtime libraries, OS/CUDA workspace, raw-content encoder, network/browser and historical source producers are outside these file-byte totals. Cost snapshot excludes ongoing task and metadata; authoritative spending remains campaign accounting. No new quality decision or promotion claim.')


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
