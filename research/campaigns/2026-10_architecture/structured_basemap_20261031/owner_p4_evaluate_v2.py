"""Saved-artifact P4 evaluation; source events precede candidate projections."""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_truth_v1 import CanonicalRows,bundle
from .owner_r4_profiles_v1 import unbundle


def array(binding):
    return np.load(checked(binding),allow_pickle=False)


def save_bundle(path,value):
    record=bundle(path.with_suffix('.npz'),value);write(path,record);return bind(path)


def save_collision_json(path,value):
    # Collision arrays are nested under named views; keep them in ordinary
    # JSON lists rather than feeding nested ndarrays to the flat NPZ bundler.
    def portable(item):
        if isinstance(item,np.ndarray):return item.tolist()
        if isinstance(item,np.generic):return item.item()
        if isinstance(item,dict):return {k:portable(v) for k,v in item.items()}
        if isinstance(item,(tuple,list)):return [portable(v) for v in item]
        return item
    write(path,portable(value));return bind(path)


def events(spec,out):
    from .p4_evaluation_v3 import freeze_relation_events
    panels=[];inputs=[]
    for path in spec['truth_results']:
        value=read(path)['result'];n=value['reference_count']
        panels.append(dict(query_ids=array(value['query_ids']),reference_ids=array(value['reference_ids'])[:n],
            query_families=array(value['query_families']),reference_families=array(value['reference_families'])[:n],truth=unbundle(value['truth'])))
        inputs.append(bind(path))
    records=freeze_relation_events(panels)
    return dict(events={str(v['reference_count']):save_bundle(out/'retained'/f"events-{v['reference_count']}.json",v) for v in records},
        source_truths=inputs,scope='Frozen source-only events before loading or projecting candidate coordinates; unchanged seed/order/exclusions.')


def projection(spec,out):
    from .owner_p4_worker_v1 import environment
    from . import p4_model_assets_v2 as assets
    from .p1_model_assets_v2 import load_exact_state
    from .p1_pipeline_v1 import clamp_known_import_effects
    _,torch,guard=environment(spec);scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
    frozen_events=read(spec['events_result']);fit=read(spec['fit_result']);data=read(spec['data_result'])['result'];cached=read(spec['r4_cache_result'])['result']
    if frozen_events['status']!='complete' or fit['status']!='complete' or fit['result']['residual']['successful_updates']!=161551:
        raise ValueError('Completed frozen events and full registered fit required')
    parent,parent_record=assets.parent(scientific['parent'],expected_roles=scientific['source_identity']['roles'],device='cuda:0')
    extra_guard,_=clamp_known_import_effects()
    inputs=dict(query=data['roles']['query']['canonical'],calibration=data['roles']['calibration']['canonical'],reference=cached['canonical']['reference_clean'])
    readers={k:CanonicalRows(v,262144 if k=='reference' else None) for k,v in inputs.items()}
    records={};validity={};costs={}
    try:
        definitions={v['projection_id']:v for v in scoring['profiles']}
        for name,definition in definitions.items():
            arm=definition['arm'];u=definition['checkpoint'];model_binding=scientific['parent']['model'];residual=None
            if arm!='parent':
                model_binding=fit['result']['exports'][f'{arm}-u{u}.pt'];saved=torch.load(checked(model_binding),map_location='cpu',weights_only=False)
                if saved['arm']!=arm or saved['successful_updates']!=u or saved['stage']!='residual' or saved['mode']!='production':raise ValueError('Exact production inference export required')
                residual=assets.construct(arm,saved['radius']);load_exact_state(residual,saved['model']);residual.to('cuda:0').eval().requires_grad_(False)
            mapper=assets.PointMap(parent,residual);directory=out/'retained'/name;directory.mkdir();maps={};begun=time.monotonic()
            for role,reader in readers.items():
                if role=='calibration' and arm!='parent':continue
                result=dict(coordinates=np.empty((len(reader),3),np.float32))
                if arm!='parent':result['code']=np.empty((len(reader),32),np.float32)
                for first in range(0,len(reader),4096):
                    last=min(first+4096,len(reader));block=mapper.project(reader[np.arange(first,last)],include_code=arm!='parent')
                    for key,values in block.items():result[key][first:last]=values
                from .owner_r4_assets_v1 import save_array
                maps[role]={k:save_array(directory/f'{role}-{k}.npy',v) for k,v in result.items()}
            x=readers['query'][np.arange(32)];expected=array(maps['query']['coordinates'])[:32]
            singleton=np.concatenate([mapper.project(x[i:i+1])['coordinates'] for i in range(32)])
            reverse=mapper.project(x[::-1].copy())['coordinates'][::-1]
            order=np.r_[np.arange(31,-1,-1),np.arange(8)];mixed=mapper.project(x[order])['coordinates']
            state0=mapper.project(x,state=0)['coordinates'];parent_expected=assets.PointMap(parent).project(x)['coordinates']
            checks=dict(singleton=np.array_equal(expected.view(np.uint32),singleton.view(np.uint32)),
                reverse=np.array_equal(expected.view(np.uint32),reverse.view(np.uint32)),
                mixed_duplicate=np.array_equal(expected[order].view(np.uint32),mixed.view(np.uint32)),
                state0_exact_parent=np.array_equal(state0.view(np.uint32),parent_expected.view(np.uint32)))
            validity[name]=dict(passed=all(checks.values()),checks=checks,rows=32,scope='Saved coordinate/reloaded model, singleton/reorder/duplicate and exact state0; fresh-process serving follows separately.')
            records[name]=dict(arm=arm,checkpoint=u,model=model_binding,maps=maps);costs[name]=time.monotonic()-begun
            write(out/'progress.json',dict(completed=list(records),validity=validity));del mapper,residual;gc.collect()
        return dict(projections=records,validity=validity,projection_and_parity_seconds=costs,parent=parent_record,canonical_inputs=inputs,
            frozen_relation_events=bind(spec['events_result']),scientific_comparison_complete=False)
    finally:
        for reader in readers.values():reader.close()


def profiles(spec,out):
    from . import p4_evaluation_v3 as evaluation,architecture_collisions_v1 as collisions
    scoring=read(checked(spec['scoring']));n=spec['references'];data=read(spec['data_result'])['result'];truth_result=read(spec['truth_result'])['result']
    projected=read(spec['projection_result'])['result'];frozen=read(spec['events_result'])['result']
    truth=unbundle(truth_result['truth']);events=unbundle(frozen['events'][str(n)])
    query=data['roles']['query'];calibration=data['roles']['calibration']
    qi=array(query['ids']);qf=array(query['families']);ri=array(truth_result['reference_ids'])[:n];rf=array(truth_result['reference_families'])[:n]
    qs=CanonicalRows(query['canonical']);cs=CanonicalRows(calibration['canonical']);rs=CanonicalRows(truth_result['source_reference'],n)
    try:
        parent=projected['projections']['P4-project-parent-u650874'];parent_q=array(parent['maps']['query']['coordinates'])
        tree=evaluation.fit_regions(array(parent['maps']['calibration']['coordinates']),array(calibration['ids']))
        cohorts=evaluation.make_cohorts(tree,parent_q,qi,qs,cs,truth)
        cohort_binding=save_bundle(out/'retained/cohorts.json',cohorts);write(out/'retained/regions.json',tree)
        records={};costs={}
        for definition in scoring['profiles']:
            if definition['reference_prefix']!=n:continue
            name=definition['profile_id'];projection_id=definition['projection_id'];saved=projected['projections'][projection_id]
            q=array(saved['maps']['query']['coordinates']);r=array(saved['maps']['reference']['coordinates'])[:n];t=time.monotonic()
            profile,summary,rank=evaluation.complete_profile(qs,rs,qi,ri,qf,rf,truth,q,r,parent_q,cohorts,events)
            geometry=evaluation.geometry_profile(qs[np.arange(256)],q[:256],qi[:256],qf[:256])
            collision=collisions.profile(r,rs,ri)
            directory=out/'retained'/name;directory.mkdir()
            profile_binding=save_bundle(directory/'profile.json',profile);write(directory/'summary.json',summary)
            records[name]=dict(profile=profile_binding,summary=bind(directory/'summary.json'),geometry=save_bundle(directory/'geometry.json',geometry),
                collisions=save_collision_json(directory/'collisions.json',collision),definition=definition,projection=saved,truth=truth_result['truth'],cohorts=cohort_binding,
                pointwise_validity=projected['validity'][projection_id])
            costs[name]=time.monotonic()-t;write(out/'progress.json',dict(completed_profiles=list(records),profile_seconds=costs));del profile,summary,rank;gc.collect()
        return dict(profiles=records,profile_seconds=costs,reference_count=n,scientific_comparison_complete=False)
    finally:
        for reader in (qs,cs,rs):reader.close()


def uncertainty(spec,out):
    from . import p4_uncertainty_v2 as u
    scoring=read(checked(spec['scoring']));data=read(spec['data_result'])['result']['roles']['query'];records={}
    for path in spec['profile_results']:records.update(read(path)['result']['profiles'])
    expected={v['profile_id'] for v in scoring['profiles']}
    if set(records)!=expected or len(expected)!=14:raise ValueError('Complete frozen fourteen-profile target required')
    source={k:unbundle(v['profile']) for k,v in records.items()};points={k:u.profile_statistics(v)[0] for k,v in source.items()}
    samples={k:np.lib.format.open_memmap(out/'retained'/(k+'.npy'),mode='w+',dtype=np.float64,shape=(u.RESAMPLES,15)) for k in records}
    stream=u.FamilyDraws(array(data['ids']),array(data['families']))
    try:
        for start,counts in stream.batches():
            for name,profile in source.items():samples[name][start:start+len(counts)]=u.profile_statistics(profile,counts)
            if (start+len(counts))%8192==0:write(out/'progress.json',dict(completed_draws=start+len(counts),required=u.RESAMPLES))
        for value in samples.values():value.flush()
        lookup={(v['arm'],v['checkpoint'],v['reference_prefix']):v['profile_id'] for v in scoring['profiles']};blocks=[]
        for update in (80000,161551):
            for n in (65536,262144):
                for contrast in scoring['contrasts']:
                    a=lookup[(contrast['candidate'],update,n)];b=lookup[(contrast['control'],650874 if contrast['control']=='parent' else update,n)]
                    point=u.absolute_statistics(points[a][None,:],points[b][None,:])[0]
                    absolute=u.simultaneous_interval(point,u.absolute_statistics(samples[a],samples[b]),block_count=20)
                    relative=u.relative_interval(points[a],points[b],samples[a],samples[b],block_count=20)
                    blocks.append(dict(update=update,reference_count=n,contrast=contrast,candidate=a,control=b,absolute=absolute,relative=relative))
        return dict(blocks=blocks,shared_draws=stream.record(),points={k:v.tolist() for k,v in points.items()},
            samples={k:bind(out/'retained'/(k+'.npy')) for k in records},profiles={k:v['profile'] for k,v in records.items()},
            fixed_allocation='Twenty absolute and twenty relative blocks; no retrospective fallback allocation.',
            scope='Conditional exploratory paired-family evidence from one fit per arm; no promotion or confirmation claim.')
    finally:
        for value in samples.values():value.flush();value._mmap.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        result=globals()[spec['operation']](spec,out)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
