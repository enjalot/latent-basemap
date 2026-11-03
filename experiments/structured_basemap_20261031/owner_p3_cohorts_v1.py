"""Freeze inherited source-only P3 strata before candidate quality outcomes."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def freeze(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    from experiments.benchmark_20261019.truth import array_sha256
    science=read(checked(spec['scientific']));data=read(checked(spec['evaluation_source']))['result'];regions=read(checked(spec['source_regions']));support=read(checked(spec['support_distance']));evaluation=read(checked(science['data']['evaluation_pack']));truth=read(checked(science['data']['truth']));role=science['source_identity']['roles']
    if regions['roles']!=role or support['roles']!=role or regions['evaluation']!=science['data']['evaluation_pack'] or support['evaluation']!=science['data']['evaluation_pack']:raise ValueError('Inherited source cohort identities differ')
    with np.load(checked(evaluation['queries']),allow_pickle=False) as f:all_ids=f['ids'];all_families=f['families']
    if array_sha256(all_ids)!=truth['query_ids_sha256']:raise ValueError('Original truth query order differs')
    with np.load(checked(regions['artifacts']),allow_pickle=False) as f:region=f['query_labels'];radius=np.sqrt(f['query_squared_distance'].astype(np.float64));train_regions=f['training_labels'][:1000000]
    with np.load(checked(support['arrays']),allow_pickle=False) as f:positions=f['query_pack_positions'];support_ids=f['query_ids'];support_families=f['families'];distance=f['nearest_distance'][:,support['support_sizes'].index(1000000)]
    if not np.array_equal(support_ids,all_ids[positions]) or not np.array_equal(support_families,all_families[positions]):raise ValueError('Source support query identity differs')
    support_all=np.full(len(all_ids),np.nan);support_all[positions]=distance
    folder=Path(science['data']['truth']['path']).parent;name='source-cutoff.f32.npy';cutoff=np.load(checked(dict(path=str(folder/name),sha256=truth['files_sha256'][name])),allow_pickle=False).astype(np.float64);cal=np.arange(*evaluation['query_ranges']['calibration']);prevalence=np.asarray(regions['source_region_counts']['1000000']['records'],np.float64)/1000000
    variables=dict(source15_cosine_cutoff=cutoff,source_centroid_radius=radius,training_region_prevalence=prevalence[region],nearest_A1M_source_distance=support_all)
    thresholds={}
    for key,values in variables.items():
        if not np.isfinite(values[cal]).all():raise ValueError('Missing original1024calibration source stratum values')
        thresholds[key]=np.quantile(values[cal],[.25,.5,.75],method='linear')
    panels={}
    for role_name in ('dev','calibration'):
        role_record=data['roles'][role_name];pos=np.load(checked(role_record['evaluation_pack_positions']),allow_pickle=False);ids=np.load(checked(role_record['ids']),allow_pickle=False);families=np.load(checked(role_record['families']),allow_pickle=False)
        if not np.array_equal(ids,all_ids[pos]) or not np.array_equal(families,all_families[pos]):raise ValueError('P3 panel identity differs from inherited cohort pack')
        arrays=dict(query_ids=ids,query_families=families,source_region=region[pos].astype(np.int64));definitions={'source_region':dict(groups=64,meaning='Inherited16384-calibration-only64Euclidean-kmeansregions; notsemanticlabels.')}
        for key,values in variables.items():arrays[key]=values[pos];arrays[key+'_quartile']=np.searchsorted(thresholds[key],values[pos],side='right').astype(np.int64);definitions[key+'_quartile']=dict(groups=4,cutpoints=thresholds[key].tolist(),equality='upperbin',calibration_queries=1024)
        groups={}
        for key,definition in definitions.items():
            for group in range(definition['groups']):
                selected=arrays[key]==group;count=int(selected.sum());families_count=len(np.unique(families[selected]));groups[key+'-'+str(group)]=dict(label=key,value=group,queries=count,query_families=families_count,supported=families_count>=30)
        panels[role_name]=dict(arrays={k:save_array(out/'retained'/f'{role_name}-{k}.npy',v) for k,v in arrays.items()},groups=groups,definitions=definitions,language=dict(status='unmeasured',reason='No frozen language-label array is present in registered original source/evaluation/cohort assets. No new labels collected or inferred.'))
    return dict(dataset=science['dataset'],source_regions=spec['source_regions'],support_distance=spec['support_distance'],original_evaluation=science['data']['evaluation_pack'],original_truth=science['data']['truth'],evaluation_source=spec['evaluation_source'],thresholds={k:v.tolist() for k,v in thresholds.items()},panels=panels,training_regions=save_array(out/'retained/training-A1M-source-regions.npy',train_regions),scope='Source-only inherited populations andcalibration cutpoints; no candidatecoordinates or quality read. All64regions retained, >=30distinctqueryfamilies required for supportedcohortclaims; unsupportedcounts preserved. No jointcohortselection or promotiongate.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=freeze(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
