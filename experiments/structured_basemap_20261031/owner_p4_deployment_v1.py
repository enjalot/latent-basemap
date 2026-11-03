"""P4 model/index unions with inherited native parent and PCA exposure."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    from .owner_r4_assets_v1 import save_array
    data = read(spec['data_result'])['result']
    cache = read(spec['r4_cache_result'])['result']
    projection = read(spec['projection_result'])['result']
    serving = read(spec['serving_result'])['result']
    index = read(spec['index_result'])['result']
    raw = read(spec['raw_source_result'])['result']
    parent = projection['parent']
    fit = read(checked(parent['fit']))
    roles = read(checked(parent['source_roles']))
    pca_receipt = read(checked(raw['original_source_bindings']['pca_receipt']))
    pca_transform = pca_receipt['pca_transform']
    audit = read(checked(pca_transform['fit_identity_audit']))
    if fit['actual_n'] != 4000000 or fit['successful_updates'] != 650874 or fit['source_roles'] != data['source_identity']['roles']:
        raise ValueError('Original completed native3D parent required')
    if audit['status'] != 'verified' or audit['fit_rows'] != 6000000 or not audit['fit_ids_equal_nested_6m_membership'] or 'inheritedprotectedclosurealreadyremoved' not in roles['role_identity_checks']:
        raise ValueError('Verified inherited PCA exclusion required')
    def array(b):
        return np.load(checked(b),allow_pickle=False)
    parent_ids = np.sort(array(roles['records']['train_A_4000000']['ids']))
    for binding, count in [(cache['roles']['train_A_1000000']['ids'],1000000),(data['roles']['calibration']['ids'],16384)]:
        ids = array(binding)
        pos = np.searchsorted(parent_ids,ids)
        if len(ids) != count or np.any(pos >= len(parent_ids)) or not np.array_equal(parent_ids[pos],ids):
            raise ValueError('Direct fitting/calibration role not subset of inherited4M')
    preprocessing = dict(path=pca_transform['model_path'],sha256=pca_transform['model_sha256'])
    # The original Source(MONET) serving path reads this exact PCA model.
    pca_path = checked(preprocessing)
    files = {'pca':dict(**preprocessing,bytes=Path(pca_path).stat().st_size)}
    for name, item in projection['projections'].items():
        path = checked(item['model'])
        saved = torch.load(path,map_location='cpu',weights_only=False)
        state = saved['model_state_dict'] if item['arm'] == 'parent' else saved['model']
        files[name] = dict(**item['model'],bytes=Path(path).stat().st_size,
            learned_state_tensor_bytes=sum(t.numel()*t.element_size() for t in state.values()))
        del saved,state
    reference = {}
    parent_projection = projection['projections']['P4-project-parent-u650874']
    for tier in (65536,262144):
        metadata = {key:save_array(out/'retained'/f'{tier}-{key}.npy',array(cache['roles']['reference_clean'][key])[:tier]) for key in ('ids','families')}
        union = {b['path']:dict(**b,bytes=Path(checked(b)).stat().st_size) for b in metadata.values()}
        overview = save_array(out/'retained'/f'{tier}-parent.npy',array(parent_projection['maps']['reference']['coordinates'])[:tier])
        reference[tier] = dict(metadata=metadata,metadata_file_union=union,metadata_bytes=sum(v['bytes'] for v in union.values()),
            overview=overview,overview_bytes=Path(checked(overview)).stat().st_size)
    products = {}
    for name, item in projection['projections'].items():
        served = read(checked(serving['maps'][name]))
        if served['model'] != item['model'] or served['parent']['model'] != parent['model']:
            raise ValueError('Serving/model identity differs')
        keys = ['P4-project-parent-u650874']+([] if item['arm']=='parent' else [name])
        canonical = {files[key]['sha256']:files[key] for key in keys}
        full = dict(canonical)
        full[preprocessing['sha256']] = files['pca']
        canonical_bytes = sum(v['bytes'] for v in canonical.values())
        raw_bytes = sum(v['bytes'] for v in full.values())
        cases = {}
        for case_name, case in index['cases'].items():
            if case['definition']['projection_id'] != name:
                continue
            tier = case['definition']['reference_prefix']
            serial = index['index_bundles'][case['index_bundle']]['serialized_index']
            total = raw_bytes+serial['bytes']+reference[tier]['metadata_bytes']
            cases[str(tier)] = dict(index_cost_case=case_name,index=serial,reference=reference[tier],
                map_plus_index_ID_family_bytes=total,with_separate_parent_coordinate_cache_bytes=total+reference[tier]['overview_bytes'])
        if len(cases) != 2:
            raise ValueError('Both registered reference tiers required')
        products[name] = dict(arm=item['arm'],checkpoint=item['checkpoint'],canonical_input_files=canonical,
            canonical_input_map_file_union_bytes=canonical_bytes,supplied1536_embedding_files=full,
            supplied1536_embedding_map_file_union_bytes=raw_bytes,
            learned_state_tensor_bytes=sum(v['learned_state_tensor_bytes'] for v in canonical.values()),
            serving=serving['maps'][name],warm=served['warm'],reference_tiers=cases)
    if len(products) != 7 or len(index['cases']) != 14:
        raise ValueError('Original parent and all6 residual half/full maps required')
    return dict(products=products,files=files,scientific=spec['scientific'],
        known_training_identity_union=dict(rows=10000000,inherited_neural_rows=4000000,inherited_PCA_rows=6000000,
            direct_neural_rows=1000000,direct_and_calibration_subset_of_parent=True,
            parent_role=roles['records']['train_A_4000000']['ids'],direct_role=cache['roles']['train_A_1000000']['ids'],
            calibration_role=data['roles']['calibration']['ids'],pca_identity_audit=pca_transform['fit_identity_audit'],roles=parent['source_roles'],
            scope='Known10M source-ID union: native parent4M plus disjoint audited inherited PCA6M. Direct residual1M/calibration16384 are inside the4M. No protected identity/value arrays reopened. Upstream DINO fitting information unknown;10M is not total lifetime knowledge.'),
        inherited_parent=dict(model=parent['model'],fit=parent['fit'],successful_updates=fit['successful_updates'],
            positive_pair_events=fit['actual_positive_pair_events'],negative_pair_events=fit['actual_negative_pair_events'],
            producer_fit_seconds=fit['fit_seconds'],producer_elapsed_seconds=fit['elapsed_seconds']),
        inherited_preprocessing=dict(model=preprocessing,receipt=raw['original_source_bindings']['pca_receipt'],fitting_cost_seconds=None,
            scope='Original source-path PCA dependency, no new fit. Original qualification/source clocks include its canonicalization. No separate compact standalone raw-embedding package was requalified by this accounting consumer.'),
        scope='Actual parent/residual/PCA file union, plus verified serialized3D index and ID/family metadata. Index contains FP64 coordinates; duplicate FP32 cache not required. Separate parent overview cache shown as optional. Qualified serving starts from canonical Source(MONET) reads including fixed padded PCA; no query-time ANN in placement. Source encoder, libraries, OS/workspace, network/browser and inherited graph/PCA production costs excluded or unknown, not zero. First checked-output clock begins inside child, not cold process startup. Temporary indexes retired after verification. No model, quality outcome or gate changed.')


def main(path):
    from .owner_r4_worker_v2 import environment
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True,exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        np,torch,guard = environment(False)
        result = run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
