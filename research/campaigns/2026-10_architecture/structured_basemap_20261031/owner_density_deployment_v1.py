"""Fixed1M/4M density pair: unchanged map files and complete index unions."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import checked, read, write


def run(spec, out):
    from .owner_r4_assets_v1 import save_array
    source = read(spec['source_result'])['result']
    projection = read(spec['projection_result'])['result']
    index = read(spec['index_result'])['result']
    dependency = read(spec['p1_deployment_result'])['result']
    cache = read(checked(spec['source_cache']))['result']
    reference = {}
    def array(binding):
        return np.load(checked(binding), allow_pickle=False)
    full_ids = array(source['reference']['ids'])
    full_families = array(source['reference']['families'])
    root = array(projection['reference']['root'])
    if len(full_ids) != 4000000 or root.shape != (4000000,2):
        raise ValueError('Original complete4M reference roles required')
    for key, value in [('ids',full_ids),('families',full_families)]:
        if not np.array_equal(value[:1000000],array(cache['roles']['reference_clean'][key])):
            raise ValueError('Original nested1M reference identities differ')
    for tier in (1000000,4000000):
        metadata = {key:(cache['roles']['reference_clean'][key] if tier == 1000000 else source['reference'][key]) for key in ('ids','families')}
        metadata_bytes = sum(Path(checked(b)).stat().st_size for b in metadata.values())
        overview = save_array(out/'retained'/f'overview-{tier}.npy',root[:tier])
        reference[tier] = dict(metadata=metadata,metadata_bytes=metadata_bytes,optional_separate_overview=overview,
            optional_separate_overview_bytes=Path(checked(overview)).stat().st_size)
    products = {}
    for arm, name in [('H3','H3-u81920'),('H4','H4-R3-u81920')]:
        package = dependency['products'][name]
        for key, original in [('parent','root'),('code','code'),('router','router'),('head',arm)]:
            if package['bindings'][key] != projection['model_bindings'][original]:
                raise ValueError('Density/deployment map dependency differs: '+arm+'/'+key)
        if package['known_training_identity_union_rows'] != 4000000:
            raise ValueError('Original4M inherited neural support required')
        cases = {}
        for tier in (1000000,4000000):
            cost = index['cases'][arm+'-'+str(tier)]
            total = package['canonical_input_map_file_union_bytes']+cost['serialized_index']['bytes']+reference[tier]['metadata_bytes']
            cases[str(tier)] = dict(serialized_index=cost['serialized_index'],index_cost_case=arm+'-'+str(tier),
                reference=reference[tier],map_plus_index_ID_family_bytes=total,
                with_separate_overview_cache_bytes=total+reference[tier]['optional_separate_overview_bytes'],
                payload_mean=cost['payload_mean'],search_seconds_quantiles=cost['search_seconds_quantiles'],budgets=cost['budgets'])
        products[arm] = dict(p1_serving_product=name,qualified_serving=package['serving'],
            map_files=package['file_union'],map_file_union_bytes=package['canonical_input_map_file_union_bytes'],
            source_ID_fitting_union_rows=4000000,reference_tiers=cases,
            reference_growth_package_ratio=cases['4000000']['map_plus_index_ID_family_bytes']/cases['1000000']['map_plus_index_ID_family_bytes'],
            source_placement_cost_scope='Same fixed model/input/overview/detail/router path qualified under P1. No density-dependent placement or new fit; original serving clocks are reused, not independently retimed.')
    return dict(products=products,scientific=spec['scientific'],p1_deployment=spec['p1_deployment_result'],
        information=dependency['information'],
        scope='Exact fixed H3/H4-R3 models, same1M/4M nested clean reference competition. Known fitting union stays4M; four million served clean references are not new fitting exposure. Metadata includes actual NPY headers; serialized index includes FP64 detail coordinates and per-owner row positions, so reference membership/FP32 detail caches are rebuild evidence rather than compulsory duplicates. Optional overview is a coordinate cache, not an overview search index: simultaneous indexed overview/detail needs its additional deduplicated overview index. Runtime libraries/workspace/family dictionaries, raw text encoder, transport/browser and controlled disk-cold service excluded. Historical P1/R4 fit/serving costs are inherited and physically charged once. This consumer adds no quality outcomes/gates; no all-density precision or universal applicability claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True,exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec,out)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
