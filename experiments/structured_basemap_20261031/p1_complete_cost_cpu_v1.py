"""UNINSTALLED finite full-reference scorer/uncertainty cost qualification.

All true-source queries are registered training rows. Coordinate proxies and
synthetic bootstrap panels are explicitly cost inputs, never development
quality or scientific population estimates. No dependency on GPU outcomes.
"""
import gc
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from . import p1_source_assets_v1 as graphs
from . import architecture_truth_v1 as truth_tools,architecture_profiles_v1 as profiles
from . import architecture_tail_profiles_v1 as tails,p1_uncertainty_v1 as uncertainty
from . import architecture_collisions_v1 as collisions
from .durable_common import bind,checked,immutable

COMPONENTS=['fixtures','truth','rank','bootstrap','collisions']
PARAMETERS=dict(query_windows=[[0,8],[8,16]],reference_rows=1000000,source_dimensions=768,
    truth_query_batch_rows=8,truth_reference_chunk_rows=20000,maximum_tied_entries=1000000,
    coordinate_proxy='canonical_source_first32_columns',dimensions=[2,32],
    rank_scenarios=['coordinate_slice','all_tied','integer_clustered'],
    window_modes=['all','row_mod16'],bootstrap_resamples=65536,bootstrap_batch_rows=256,
    cleanup_seconds=120)


def timed(function):
    start=time.monotonic();value=function()
    return value,time.monotonic()-start


class SelectedRows:
    def __init__(self,role,positions):
        self.role=role;self.positions=np.asarray(positions,np.int64);self.shape=(len(self.positions),role.shape[1])
    def __len__(self):return len(self.positions)
    def __getitem__(self,key):return self.role[self.positions[key]]


def bundle(path,value):
    """Exact arrays retained in owned scratch; metadata stores their hashes."""
    arrays={key:item for key,item in value.items() if isinstance(item,np.ndarray)}
    with path.open('xb') as stream:
        np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
    return dict(array_archive=bind(path),arrays={key:dict(shape=list(item.shape),dtype=str(item.dtype),
        sha256=hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()) for key,item in arrays.items()},
        metadata={key:item for key,item in value.items() if key not in arrays})


def bootstrap_cost(directory,publish):
    panels={name:dict(query_ids=np.arange(offset,offset+size,dtype=np.int64),families=np.arange(offset+100000,offset+100000+size,dtype=np.int64))
        for name,size,offset in [('clean',2048,0),('fitted',512,10000)]}
    panels['unseen_fitted']={key:value[:512].copy() for key,value in panels['clean'].items()}
    values={};points={};costs={};point_seconds=0.
    for name,panel in panels.items():
        n=len(panel['query_ids']);index=np.arange(n);base=.25+(index%17)/64
        data={}
        for arm in ('control','candidate'):
            coverage=base+(0 if arm=='control' else .0625)
            recall=coverage[:,None]*np.asarray([0.,.125,.25,.5,.75,1.])[None,:]
            # Nonconstant zero fractions exercise every endpoint without
            # making these artificial outcomes a scientific effect estimate.
            recall[index%7==0,0]=coverage[index%7==0]/32
            payload=(50000+(index%31)*100).astype(np.int64)
            if arm=='candidate':payload=payload+100
            data[arm]=dict(coverage=coverage,recall=recall,eligible_reference_count=payload)
        values[name]=data
        begun=time.monotonic();points[name]=uncertainty.absolute_statistics(
            uncertainty.profile_statistics(data['candidate']),uncertainty.profile_statistics(data['control']))[0]
        point_seconds+=time.monotonic()-begun
        costs[name]=dict(candidate_statistics_seconds=0.,control_statistics_seconds=0.,absolute_contrast_seconds=0.)
    samples={}
    try:
        for name in panels:
            samples[name]=np.lib.format.open_memmap(directory/(name+'-absolute.npy'),mode='w+',dtype=np.float64,shape=(65536,17))
        stream=uncertainty.FamilyDraws(panels,batch_rows=256);iterator=stream.batches();draw_seconds=0.;windows=[];completed=0
        while True:
            began=time.monotonic()
            try:start,counts=next(iterator)
            except StopIteration:break
            draw_elapsed=time.monotonic()-began;draw_seconds+=draw_elapsed
            length=len(counts['clean']);window=dict(start=start,stop=start+length,draw_seconds=draw_elapsed,panels={})
            for name in panels:
                control,cs=timed(lambda:uncertainty.profile_statistics(values[name]['control'],counts[name]))
                candidate,ks=timed(lambda:uncertainty.profile_statistics(values[name]['candidate'],counts[name]))
                contrasts,ds=timed(lambda:uncertainty.absolute_statistics(candidate,control))
                samples[name][start:start+length]=contrasts
                costs[name]['control_statistics_seconds']+=cs;costs[name]['candidate_statistics_seconds']+=ks;costs[name]['absolute_contrast_seconds']+=ds
                window['panels'][name]=dict(control_seconds=cs,candidate_seconds=ks,contrast_seconds=ds)
            completed=start+length;windows.append(window)
            if completed%8192==0:publish('bootstrap-progress',dict(completed=completed,required=65536,draw_seconds=draw_seconds,statistics_costs=costs))
        if completed!=65536 or stream.generated!=65536:raise AssertionError('Complete fixed bootstrap stream required')
        intervals={}
        for name in panels:
            samples[name].flush()
            with (directory/(name+'-absolute.npy')).open('rb') as handle:os.fsync(handle.fileno())
            intervals[name]={}
            for abs_count,rel_count in [(94,18),(45,9)]:
                absolute,sa=timed(lambda:uncertainty.simultaneous_interval(points[name],samples[name],block_count=abs_count))
                relative,sr=timed(lambda:uncertainty.relative_interval(points[name],samples[name],absolute,block_count=rel_count,absolute_block_count=abs_count))
                if absolute['status']!='computed' or relative['status']!='computed':
                    raise ValueError('Synthetic interval cost path is incomplete; early rejection cannot substitute for full arithmetic')
                intervals[name][str(abs_count)]=dict(absolute=absolute,relative=relative,absolute_interval_seconds=sa,relative_interval_seconds=sr)
        return dict(status='complete',synthetic_cost_inputs=True,draws=stream.record(),draw_seconds=draw_seconds,
            point_statistics_seconds=point_seconds,statistics_costs=costs,batch_windows=windows,intervals=intervals,
            samples={name:bind(directory/(name+'-absolute.npy')) for name in panels},
            forecast_attribution='One shared draw stream per whole card. Multiply own per-profile statistics cost by the exact profile roster; multiply contrast/interval costs by exact block counts. Never charge shared draw generation once per contrast or treat the six sample profiles as real population outcomes.',
            scope='65536 attempts for each of three representative complete17-endpoint blocks, with exact R1/R4 multiplicity/relative gates. This qualifies cost/arithmetic at panel sizes2048/512/512, not scientific uncertainty or all registered blocks.')
    finally:
        failures=[]
        for value in samples.values():
            try:value.flush()
            except BaseException as error:failures.append(error)
            try:value._mmap.close()
            except BaseException as error:failures.append(error)
        if failures:raise RuntimeError('Bootstrap mapping finalization failed') from failures[0]


def run(source,scientific,request,binding,inputs,workspace,publish,retire):
    parameters=request['parameters'];identity=scientific['p1_source_identity']
    if parameters!=PARAMETERS:raise ValueError('The complete frozen CPU cost roster is required')
    role,families,manifest=graphs.authenticate(source,identity);families=families.astype(np.int64);ids=np.asarray(role.ids,np.int64)
    if role.shape[1]!=768 or len(role)!=parameters['reference_rows']:raise ValueError('Exact full1M reference required')
    directory=workspace.create('fixtures');fixture,seconds=timed(collisions.qualify)
    fixture_record=dict(fixture=fixture,whole_seconds=seconds);publish('fixtures',fixture_record);retire('fixtures',fixture_record)
    truth_directory=workspace.create('truth');truths=[];truth_records=[]
    for number,(start,stop) in enumerate(parameters['query_windows']):
        positions=np.arange(start,stop,dtype=np.int64);reader=SelectedRows(role,positions)
        truth,seconds=timed(lambda:truth_tools.build_truth(reader,role,ids[positions],ids,families[positions],families,
            provenance=dict(qualification_cost_only=True,request=binding,source_identity=identity,
                reference_role=source.roles['records']['train_A_1000000'],query_training_positions=positions.tolist()),
            query_batch_rows=parameters['truth_query_batch_rows'],reference_chunk_rows=parameters['truth_reference_chunk_rows'],
            maximum_tied_entries=parameters['maximum_tied_entries']))
        record=dict(window=number,rows=[start,stop],whole_seconds=seconds,producer=bundle(truth_directory/(str(number)+'.npz'),truth))
        truths.append((positions,reader,truth));truth_records.append(record);publish('truth',dict(completed_windows=truth_records))
    directory=workspace.create('rank');path=directory/'canonical-first32.npy'
    references=None
    try:
        references=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(role),32))
        digest=hashlib.sha256();began=time.monotonic()
        for start in range(0,len(role),4096):
            values=np.ascontiguousarray(role[start:start+4096]);references[start:start+len(values)]=values[:,:32];digest.update(values.tobytes())
        references.flush()
        with path.open('rb') as handle:os.fsync(handle.fileno())
        if digest.hexdigest()!=manifest['normalized_input_full_sha256']:
            raise ValueError('Complete canonical source bytes differ from the authenticated inherited graph')
        preparation=dict(seconds=time.monotonic()-began,canonical_source_sha256=digest.hexdigest(),proxy=bind(path),
            scope='Actual canonical source read plus first32 coordinate slice. This is a full-shape cost proxy, not a learned code or architecture result.')
        # All datasets use the same immutable reference IDs/families. Membership is
        # a declared synthetic benchmark address on those IDs, never a learned route.
        member=(np.arange(len(role))%16).astype(np.int32);rank_records=[]
        for dimension in parameters['dimensions']:
            for scenario in parameters['rank_scenarios']:
                if scenario=='coordinate_slice':reference_map=np.asarray(references[:,:dimension])
                elif scenario=='all_tied':reference_map=np.zeros((len(role),dimension),np.float32)
                else:reference_map=np.floor(np.asarray(references[:,:dimension])*8).astype(np.float32)
                for window_mode in parameters['window_modes']:
                    for number,(positions,reader,truth) in enumerate(truths):
                        charts={} if window_mode=='all' else dict(query_charts=member[positions],reference_charts=member)
                        rank,rank_seconds=timed(lambda:profiles.point_window_rank(reference_map[positions],reference_map,ids[positions],ids,truth,
                            query_families=families[positions],reference_families=families,**charts))
                        (profile,summary),score_seconds=timed(lambda:tails.complete_current_profile(reader,role,ids[positions],ids,truth,rank,
                            query_families=families[positions],reference_families=families,root_regions=member[positions],
                            budget_rounding_rule='ceil',**charts))
                        summary['cohorts']['policy']='Qualification-only synthetic row_mod16 region slot; no inherited R0 tree was read or certified. Source-radius quartiles use this fixed training-query window.'
                        summary['cohorts']['region_field_scope']='inherited_root_region is the unchanged scorer API field populated with synthetic cost labels in this fixture only; never a scientific inherited-region result.'
                        label=f'd{dimension}-{scenario}-{window_mode}-w{number}'
                        record=dict(label=label,rank_seconds=rank_seconds,profile_tail_excess_seconds=score_seconds,
                            rank=bundle(directory/(label+'-rank.npz'),rank),profile=bundle(directory/(label+'-profile.npz'),profile),
                            summary=summary,cost_only=True,
                            cohort_scope='row_mod16 labels exercise cohort arithmetic only; they are not the inherited R0 tree regions and cannot support regional scientific claims.')
                        rank_records.append(record);publish('rank',dict(preparation=preparation,completed_cases=rank_records))
                        del rank,profile,summary
                del reference_map;gc.collect()
        directory=workspace.create('collisions')
        results=[]
        for scenario in ('coordinate_slice','all_tied'):
            coordinates=np.asarray(references) if scenario=='coordinate_slice' else np.zeros((len(role),32),np.float32)
            result,seconds=timed(lambda:collisions.profile(coordinates,role,ids,membership=member))
            serialized={key:bundle(directory/(scenario+'-'+key+'.npz'),result[key]) for key in ('raw_coordinates','display_addresses')}
            results.append(dict(scenario=scenario,whole_seconds=seconds,policy=result['policy'],views=serialized,
                scope='Complete1M canonical source identity within cost-proxy coordinate/address collisions; no inference about a learned architecture.'))
            publish('collisions',dict(cases=results));del result,coordinates;gc.collect()
        retire('collisions',dict(cases=results))
    finally:
        if references is not None:
            try:references.flush()
            finally:references._mmap.close()
    retire('rank',dict(preparation=preparation,completed_cases=rank_records))
    truths.clear();gc.collect();retire('truth',dict(completed_windows=truth_records))
    directory=workspace.create('bootstrap');result,seconds=timed(lambda:bootstrap_cost(directory,publish))
    result['whole_seconds']=seconds;publish('bootstrap',result);retire('bootstrap',result)
    return dict(status='complete',measured_paths=list(COMPONENTS),quality_or_confirmation_outcomes=False,
        limitations=['Only16 fixed training queries across two nonoverlapping windows; unseen panel cost scaling remains an extrapolation.',
            'Coordinate proxies and synthetic routing/cohorts are cost stress, not learned models or valid architecture scientific profiles.',
            'One complete shared65536 draw stream and representative blocks; the exact full scientific roster still requires production integration/admission.',
            'Complete retained/full-role production artifact publication and special own-code diagnostics remain separate forecast terms.'])
