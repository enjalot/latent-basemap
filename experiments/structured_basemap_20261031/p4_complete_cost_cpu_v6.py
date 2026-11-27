"""UNINSTALLED full-reference P4 CPU cost path, never development quality.

Sixteen fixed training queries, actual A1M-source prefixes at both required
reference sizes, proxy coordinates, and the full synthetic14-profile/20-pair
65536-draw orchestration. All direct outcome-like values are cost fixtures.
"""
import gc
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from . import p4_source_assets_v1 as graphs
from . import architecture_truth_v1 as truth_tools
from . import p4_evaluation_v3 as evaluation,p4_uncertainty_v2 as uncertainty
from . import architecture_collisions_v1 as collisions
from .p1_complete_cost_cpu_v2 import SelectedRows,bundle,timed
from .durable_common import bind,checked,read

COMPONENTS=['fixtures','source','truth','profiles','bootstrap']
PARAMETERS=dict(query_positions=[0,16],reference_rows=[65536,262144],source_dimensions=768,
    truth_query_batch_rows=8,truth_reference_chunk_rows=20000,maximum_tied_entries=1000000,
    coordinate_proxy='canonical_source_first3_columns',rank_scenarios=['coordinate_slice','all_tied','integer_clustered'],
    calibration_rows=16384,geometry_rows=256,bootstrap_resamples=65536,bootstrap_batch_rows=128,
    bootstrap_profiles=14,bootstrap_contrast_blocks=20,cleanup_seconds=90,source_construction_chunk_rows=20000,source_construction_order='stable_physical_source_rows')


def bootstrap_cost(directory,scoring,publish):
    n=4096;indices=np.arange(n);profiles=scoring['profiles']
    if len(profiles)!=14:raise ValueError('Complete target14 profile roster required')
    source={};point={};samples={};cost={};point_seconds=0.
    for number,p in enumerate(profiles):
        base=.2+(indices%31)/128+(number+1)*(1+(indices%13))/4096
        recall=base[:,None]*np.asarray([.0625,.125,.25,.03125,.25,1.])[None,:]
        for column in range(6):recall[(indices+number+column)%(7+column)==0,column]=0
        source[p['profile_id']]=dict(recall=recall,source_excess=.1+(indices%23)/128+(number+1)*(indices%19+1)/8192,
            relation_loss=.2+(indices%17)/64+(number+1)*(indices%11+1)/4096)
        result,seconds=timed(lambda:uncertainty.profile_statistics(source[p['profile_id']]))
        point[p['profile_id']]=result[0];point_seconds+=seconds;cost[p['profile_id']]=0.
    stream=uncertainty.FamilyDraws(np.arange(4096,dtype=np.int64),np.arange(4096,dtype=np.int64)+10000,batch_rows=128)
    draw_seconds=0.;windows=[]
    try:
        for name in source:samples[name]=np.lib.format.open_memmap(directory/(name+'.npy'),mode='w+',dtype=np.float64,shape=(65536,15))
        iterator=iter(stream.batches());completed=0
        while True:
            begun=time.monotonic()
            try:start,counts=next(iterator)
            except StopIteration:break
            draw_cost=time.monotonic()-begun;draw_seconds+=draw_cost;window=dict(start=start,stop=start+len(counts),draw_seconds=draw_cost,profiles={})
            for name in source:
                values,seconds=timed(lambda:uncertainty.profile_statistics(source[name],counts))
                samples[name][start:start+len(counts)]=values;cost[name]+=seconds;window['profiles'][name]=seconds
            completed=start+len(counts);windows.append(window)
            if completed%8192==0:publish('bootstrap-progress',dict(completed=completed,profile_count=14,draw_seconds=draw_seconds,profile_statistics_seconds=cost))
        if completed!=65536:raise AssertionError('Incomplete shared attempt stream')
        for name,value in samples.items():
            value.flush()
            with (directory/(name+'.npy')).open('rb') as f:os.fsync(f.fileno())
        lookup={(p['arm'],p['checkpoint'],p['reference_prefix']):p['profile_id'] for p in profiles}
        blocks=[]
        for update in (80000,161551):
            for count in (65536,262144):
                for contrast in scoring['contrasts']:
                    candidate=lookup[(contrast['candidate'],update,count)]
                    control=lookup[(contrast['control'],650874 if contrast['control']=='parent' else update,count)]
                    pa=uncertainty.absolute_statistics(point[candidate][None,:],point[control][None,:])[0]
                    absolute_samples,cs=timed(lambda:uncertainty.absolute_statistics(samples[candidate],samples[control]))
                    absolute,aa=timed(lambda:uncertainty.simultaneous_interval(pa,absolute_samples,block_count=20))
                    relative,rr=timed(lambda:uncertainty.relative_interval(point[candidate],point[control],samples[candidate],samples[control],block_count=20))
                    fallback=None
                    if update==80000:
                        fa,fas=timed(lambda:uncertainty.simultaneous_interval(pa,absolute_samples,block_count=10))
                        fr,frs=timed(lambda:uncertainty.relative_interval(point[candidate],point[control],samples[candidate],samples[control],block_count=10))
                        fallback=dict(absolute=fa,relative=fr,absolute_seconds=fas,relative_seconds=frs)
                    if absolute['status']!='computed' or relative['status']!='computed' or (fallback is not None and any(fallback[k]['status']!='computed' for k in ('absolute','relative'))):
                        raise ValueError('Synthetic block did not complete interval arithmetic; early rejection cannot stand in for complete cost')
                    blocks.append(dict(update=update,reference_count=count,contrast=contrast,candidate=candidate,control=control,
                        absolute=absolute,relative=relative,fallback=fallback,absolute_contrast_seconds=cs,absolute_seconds=aa,relative_seconds=rr))
                    publish('bootstrap-blocks',dict(completed=len(blocks),required=20,latest=blocks[-1]))
        if len(blocks)!=20:raise AssertionError('Missing frozen synthetic contrast blocks')
        return dict(status='complete',synthetic_cost_inputs=True,shared_draws=stream.record(),draw_seconds=draw_seconds,
            point_statistics_seconds=point_seconds,profile_statistics_seconds=cost,batch_windows=windows,
            samples={name:bind(directory/(name+'.npy')) for name in samples},blocks=blocks,
            cost_scope='All14 synthetic per-profile statistics and20 absolute/20 relative target blocks, plus10 fallback blocks each; one shared65536 stream. Each slot is distinct, not a representative-block multiplication.',
            interpretation='Arithmetic and full orchestration cost only; synthetic effects are not population evidence.')
    finally:
        errors=[]
        for value in samples.values():
            try:value.flush()
            except BaseException as error:errors.append(error)
            try:value._mmap.close()
            except BaseException as error:errors.append(error)
        if errors:raise RuntimeError('Uncertainty scratch finalization failed') from errors[0]


def run(source,scientific,request,binding,inputs,workspace,publish,retire):
    if request['parameters']!=PARAMETERS:raise ValueError('Exact frozen complete CPU probe parameters required')
    from . import p4_evaluation_qualification_v4 as eval_fixture,p4_uncertainty_qualification_v2 as uncertainty_fixture
    from . import architecture_rank_qualification_v1 as rank_fixture,architecture_truth_qualification_v1 as truth_fixture
    directory=workspace.create('fixtures');records={}
    for name,function in [('rank',rank_fixture.run_fixture_suite),('truth',lambda:truth_fixture.run_fixture_suite(directory/'truth')),
                          ('p4_scoring',eval_fixture.run_fixture_suite),('uncertainty',uncertainty_fixture.run_fixture_suite),('collisions',collisions.qualify)]:
        value,seconds=timed(function);records[name]=dict(result=value,seconds=seconds);publish('fixtures',records)
    retire('fixtures',records)
    role,ids,families,manifest=graphs.authenticate(source,scientific['source_identity']);families=families.astype(np.int64)
    directory=workspace.create('source');path=directory/'reference-source.npy';references=None;truths=[];rank_records=[]
    try:
        references=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(262144,768));began=time.monotonic()
        order=np.argsort(role.rows[:262144],kind='stable');blocks=[]
        read_start=float(source.read_seconds);pca_start=float(source.pca_seconds)
        for begin in range(0,262144,20000):
            positions=np.ascontiguousarray(order[begin:begin+20000]);started=time.monotonic()
            block=np.ascontiguousarray(role[positions])
            if block.shape!=(len(positions),768) or block.dtype!=np.float32 or not np.isfinite(block).all():
                raise ValueError('Invalid canonical source block')
            references[positions]=block
            if not np.array_equal(np.ascontiguousarray(references[positions]).view(np.uint32),block.view(np.uint32)):
                raise ValueError('CPU resident source scatter changed canonical bits')
            blocks.append(dict(complete_rows=begin+len(positions),seconds=time.monotonic()-started))
            publish('source-progress',dict(complete_rows=blocks[-1]['complete_rows'],total_rows=262144,completed_blocks=list(blocks)))
            del positions,block
        del order
        references.flush()
        with path.open('rb') as f:os.fsync(f.fileno())
        source_record=dict(rows=262144,seconds=time.monotonic()-began,artifact=bind(path),
            construction_chunk_rows=20000,construction_order='stable_physical_source_rows',completed_blocks=blocks,
            source_read_seconds=float(source.read_seconds)-read_start,source_pca_seconds=float(source.pca_seconds)-pca_start,
            canonical_sha256=hashlib.sha256(memoryview(references).cast('B')).hexdigest(),
            canonical_boundary='Unchanged guarded PCA/row digest and role normalization; exact FP32 scatter parity. Digest is in frozen role order, no clean/development data read.',
            role=source.roles['records']['train_A_1000000'],scope='Actual canonical training source prefix only; no exposed dev or clean reference quality.')
        publish('source',source_record)
        truth_directory=workspace.create('truth');panels=[];truth_records=[]
        # One16-query panel per tier freezes its complete relation event order.
        # Truth tiles by8 internally; timings are whole16-query aggregates,
        # not separately measured per-tile windows or a maximum-of-two bound.
        positions=np.arange(16,dtype=np.int64);q=np.asarray(references[:16]).copy()
        for count in PARAMETERS['reference_rows']:
            truth,seconds=timed(lambda:truth_tools.build_truth(q,references[:count],ids[:16],ids[:count],families[:16],families[:count],
                provenance=dict(qualification_cost_only=True,request=binding,source_identity=scientific['source_identity'],training_query_positions=positions.tolist()),
                query_batch_rows=8,reference_chunk_rows=20000,maximum_tied_entries=1000000))
            panels.append(dict(query_ids=ids[:16],reference_ids=ids[:count],query_families=families[:16],reference_families=families[:count],truth=truth))
            truths.append(truth);truth_records.append(dict(reference_count=count,seconds=seconds,truth=bundle(truth_directory/(str(count)+'.npz'),truth)))
            publish('truth',dict(completed=truth_records))
        relation,relation_seconds=timed(lambda:evaluation.freeze_relation_events(panels))
        event_records=[bundle(truth_directory/(str(p['reference_count'])+'-events.npz'),p) for p in relation]
        publish('truth',dict(completed=truth_records,relation_freeze_seconds=relation_seconds,relation_events=event_records))
        directory=workspace.create('profiles');parent=np.asarray(references[:,:3]).copy()
        tree,tree_seconds=timed(lambda:evaluation.fit_regions(parent[:16384],ids[:16384]));cohort_records=[]
        for count,truth,events in zip(PARAMETERS['reference_rows'],truths,relation):
            cohorts,cohort_seconds=timed(lambda:evaluation.make_cohorts(tree,parent[:16],ids[:16],q,references[:16384],truth))
            cohort_records.append(dict(reference_count=count,seconds=cohort_seconds,cohorts=bundle(directory/(str(count)+'-cohorts.npz'),cohorts)))
            for scenario in PARAMETERS['rank_scenarios']:
                mapped=parent[:count].copy() if scenario=='coordinate_slice' else np.zeros((count,3),np.float32) if scenario=='all_tied' else np.floor(parent[:count]*8).astype(np.float32)
                result,seconds=timed(lambda:evaluation.complete_profile(q,references[:count],ids[:16],ids[:count],families[:16],families[:count],truth,
                    mapped[:16],mapped,parent[:16],cohorts,events))
                profile,summary,rank=result;label=str(count)+'-'+scenario
                geom,geometry_seconds=timed(lambda:evaluation.geometry_profile(references[:256],mapped[:256],ids[:256],families[:256]))
                collision,collision_seconds=timed(lambda:collisions.profile(mapped,references[:count],ids[:count]))
                record=dict(label=label,profile_seconds=seconds,profile=bundle(directory/(label+'-profile.npz'),profile),
                    rank=bundle(directory/(label+'-rank.npz'),rank),summary=summary,geometry_seconds=geometry_seconds,
                    geometry=bundle(directory/(label+'-geometry.npz'),geom),collision_seconds=collision_seconds,
                    collisions={key:bundle(directory/(label+'-'+key+'.npz'),collision[key]) for key in ('raw_coordinates',)},display_address_policy='One global native3D map; raw coordinates are the addresses, no separate chart membership.',cost_only=True)
                rank_records.append(record);publish('profiles',dict(tree=tree,tree_seconds=tree_seconds,cohorts=cohort_records,completed=rank_records))
                del result,profile,summary,rank,geom,collision,mapped;gc.collect()
        retire('profiles',dict(tree=tree,tree_seconds=tree_seconds,cohorts=cohort_records,completed=rank_records))
        truths.clear();panels.clear();relation.clear();gc.collect()
        retire('truth',dict(completed=truth_records,relation_freeze_seconds=relation_seconds,relation_events=event_records))
    finally:
        if references is not None:
            try:references.flush()
            finally:references._mmap.close()
    retire('source',source_record)
    directory=workspace.create('bootstrap');scoring=read(checked(request['scoring_registration']))
    result,seconds=timed(lambda:bootstrap_cost(directory,scoring,publish));result['whole_seconds']=seconds
    publish('bootstrap',result);retire('bootstrap',result)
    return dict(status='complete',measured_paths=COMPONENTS,quality_or_confirmation_outcomes=False,
        limitations=['Actual reference cardinalities but training-query/coordinate proxies; unseen trained timing remains uncertain. One16-query aggregate per tier/scenario, not two independently timed windows.',
            'Full scientific output/producer DAG, actual clean-role preparation and retained publication require separate complete production integration.',
            'Complete synthetic uncertainty orchestration is not a scientific interval estimate.'])
