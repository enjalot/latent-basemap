"""UNINSTALLED finite second-tranche GPU cost paths; never a production producer.

The reviewed wrapper owns exact inputs, limits, progress and disposal. All
new models in this module are qualification-only and are discarded. Cost
scenarios never grant a failing router permission for scientific local fits.
"""
import copy
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from . import p1_assets as assets, p1_components as components, p1_events as events
from . import p1_features_v2 as features, p1_model_assets_v2 as models
from . import p1_routing_assets_v1 as routing, p1_source_assets_v1 as graphs
from . import p1_training_clock_v1 as training, p1_root_initialization_v1 as initialization
from .p1_point_map_v1 import PointMap
from .durable_common import bind, checked, immutable, read

COMPONENTS=['native','graph','pca','features','routers','initialization','local-r2','local-r3','serving']
PARAMETERS=dict(router_updates=192,local_updates=192,root_initialization_updates=1024,
    projection_windows=[[0,4096],[4096,8192]],serving_rows=[1,32,256,1024],
    serving_warm_repeats=3,qualification_code_state='fresh_registered_seed1729_learned32',
    local_cost_memberships=['actual_if_valid_else_row_mod16','single_chart_all_rows'],
    cleanup_seconds=60)


def timed(function):
    start=training.synchronized_time('cuda:0');value=function()
    return value,training.synchronized_time('cuda:0')-start


def paired(model_set,feature_set,stream,stage,identity,constructors,output):
    """Same production engine and simultaneous states; only192accepted updates."""
    class Windowed(training.PairedFit):
        def update_clock(self):
            own=super().update_clock();u=self.stream.successful_updates
            if u%64==0 and u not in self.windows:
                self.windows[u]=dict(elapsed=self.attributable_seconds,own=dict(own))
            return own
    start=training.synchronized_time('cuda:0')
    fit=Windowed(model_set,feature_set,stream,stage,identity,constructors,output,mode='qualification')
    fit.windows={};constructed=training.synchronized_time('cuda:0')
    result=copy.deepcopy(fit.run(192));returned=training.synchronized_time('cuda:0')
    if result['status']!='complete' or result['successful_updates']!=192:
        raise RuntimeError('The exact192-update qualification did not complete')
    from .p1_cost_probe_v3 import tree_digest
    checkpoint_started=training.synchronized_time('cuda:0')
    saved_checkpoint=torch.load(checked(bind(output/'latest.pt')),map_location='cpu',weights_only=False)
    tape=(output/'accepted-packs.sha256').read_bytes()
    if (saved_checkpoint['schema']!='p1-stage-resume-v1' or saved_checkpoint['mode']!='qualification' or
        saved_checkpoint['stage']!=stage or saved_checkpoint['identity']!=identity or saved_checkpoint['constructors']!=constructors or
        saved_checkpoint['successful_updates']!=192 or saved_checkpoint['attempted_updates']!=192 or
        saved_checkpoint['stream']['successful_updates']!=192 or saved_checkpoint['stream']['pending'] is not None or
        saved_checkpoint['accepted_tape_bytes']!=len(tape) or len(tape)!=32*192 or
        saved_checkpoint['accepted_tape_sha256']!=hashlib.sha256(tape).hexdigest() or
        saved_checkpoint['accepted_tape_sha256']!=result['accepted_tape_sha256'] or
        saved_checkpoint['stream']['hash_chain']!=result['event_hash_chain'] or
        saved_checkpoint['initial_model_sha256']!=fit.initial_model_sha256):
        raise ValueError('Actual full-size checkpoint is not the complete accepted endpoint')
    comparisons={'models':{name:model.state_dict() for name,model in model_set.items()},
        'optimizers':{name:optimizer.state_dict() for name,optimizer in fit.optimizers.items()},
        'stream':stream.state_dict(),'history':fit.history}
    checkpoint_digests={}
    for key,value in comparisons.items():
        checkpoint_digests[key]=tree_digest(saved_checkpoint[key],torch)
        if checkpoint_digests[key]!=tree_digest(value,torch):raise ValueError('Full-size checkpoint state changed: '+key)
    checkpoint_seconds=training.synchronized_time('cuda:0')-checkpoint_started
    del saved_checkpoint,comparisons
    fit.export();exported=training.synchronized_time('cuda:0')
    windows=[dict(from_update=a,to_update=a+64,role='warmup' if a==0 else 'steady',
        paired_seconds=fit.windows[a+64]['elapsed']-fit.windows[a]['elapsed'],
        own_arm_seconds={name:fit.windows[a+64]['own'][name]-fit.windows[a]['own'][name] for name in model_set})
        for a in (0,64,128)]
    exports={name:bind(output/(name+'-u192.pt')) for name in model_set}
    reloaded={}
    for name,model in model_set.items():
        saved=torch.load(checked(exports[name]),map_location='cpu',weights_only=False)
        if (saved['mode']!='qualification' or saved['identity']!=identity or saved['successful_updates']!=192 or
            saved['arm']!=name or saved['constructor']!=constructors[name] or saved['stage']!=stage or
            saved['accepted_tape_sha256']!=result['accepted_tape_sha256'] or saved['event_hash_chain']!=result['event_hash_chain']):
            raise ValueError('Qualification export identity differs')
        reconstructed,reconstructed_stage=models.construct_stage_model(constructors[name])
        if reconstructed_stage!=stage:raise ValueError('Serialized stage constructor differs')
        models.load_exact_state(reconstructed,saved['model'])
        if training.state_identity({name:reconstructed})!=training.state_identity({name:model}):
            raise ValueError('Actual complete-shape serialized state changed')
        reloaded[name]=models.freeze_model(reconstructed,'cuda:0')
    witness=dict(mode='qualification',fit=result,windows=windows,exports=exports,
        resume=bind(output/'latest.pt'),accepted_packs=bind(output/'accepted-packs.sha256'),
        accepted_pack_digests_hex=(output/'accepted-packs.sha256').read_bytes().hex(),
        original_state=training.state_identity(model_set),reload_state=training.state_identity(reloaded),
        checkpoint_digests=checkpoint_digests,checkpoint_deserialization_and_exact_state_check_seconds=checkpoint_seconds,
        resumed_update_qualified=False,constructor_seconds=constructed-start,run_seconds=returned-constructed,
        extra_export_seconds=exported-returned-checkpoint_seconds,total_function_seconds=training.synchronized_time('cuda:0')-start,
        scope='Same engine, event law, exact192 accepted updates, simultaneous paired optimizers and full1M features/graph; no production reuse or full-horizon result.')
    return reloaded,witness


def alias_fixture(role,output):
    from .source_storage_v1 import CanonicalHalfRows
    rows=np.asarray([0,17,31,17,4095],np.int64)
    raw=np.ascontiguousarray(role.source.raw_rows(role.rows[rows]));divisor=np.linalg.norm(raw.astype(np.float32),axis=1,keepdims=True)
    canonical=np.ascontiguousarray(role[rows]);digest=hashlib.sha256(canonical.tobytes()).hexdigest()
    identity={'scope':'qualification-only alias/reload','rows':rows.tolist()}
    witnesses=[]
    for key in ('raw','divisor'):
        a=torch.as_tensor(raw.copy(),device='cuda:0');b=torch.as_tensor(divisor.copy(),device='cuda:0')
        view=CanonicalHalfRows(a,b,identity=identity,canonical_sha256=digest)
        if not np.array_equal(view[:].cpu().numpy(),canonical):raise AssertionError('Actual-source adapter reconstruction differs')
        if key=='raw':a[0,0].add_(1)
        else:b[0,0].add_(1)
        try:view[:]
        except RuntimeError:pass
        else:raise AssertionError('External constructor alias mutation was accepted')
        witnesses.append(dict(alias=key,mutation_rejected=True))
    path=output/'adapter-backing.pt'
    training.atomic_torch_save(path,dict(raw=torch.from_numpy(raw),divisor=torch.from_numpy(divisor),identity=identity,canonical_sha256=digest))
    saved=torch.load(path,map_location='cpu',weights_only=False)
    view=CanonicalHalfRows(saved['raw'].to('cuda:0'),saved['divisor'].to('cuda:0'),identity=saved['identity'],canonical_sha256=saved['canonical_sha256'])
    observed=view[np.ascontiguousarray(np.arange(len(rows),dtype=np.int64)[::-1])].cpu().numpy()
    if not np.array_equal(observed,canonical[::-1]):raise AssertionError('Serialized source-adapter reconstruction changed')
    return dict(status='passed',actual_training_rows=rows.tolist(),aliases=witnesses,serialized_backing=bind(path),
        canonical_sha256=digest,reordered_reload_exact=True,scope='Ordinary version-tracked aliases; .data/raw-storage hostile bypasses remain outside the adapter contract.')


def local_cost_stream(graph_binding,membership,label,output):
    """Cost-only law from real original edges; never a qualified-router receipt."""
    graph,arrays=graphs.load(graph_binding);n=graph['rows']
    if membership.shape!=(n,) or membership.dtype!=np.int32:raise ValueError('Full1M cost memberships required')
    a=np.repeat(np.arange(n,dtype=np.int32),np.diff(arrays['offsets']))
    local=assets.local_incidence_graph(a,arrays['targets'],arrays['original_weights'],np.arange(16)[None,:]==membership[:,None])
    if local['retained_original_mass']<=0:raise ValueError('This finite cost scenario has no defined local positive law')
    ua,ub=assets.bidirectional_positive_union(a,arrays['targets'],n)
    complement=assets.complement_counts(arrays['families'],ua,ub,membership=membership,charts=16)
    del a,ua,ub
    values={key:local['csr'][key] for key in ('offsets','targets','row_cdf','row_mass')}
    values.update({key:local[key] for key in ('incidence_rows','incidence_charts','chart_mass')})
    values.update({key:complement[key] for key in ('allowed_counts','membership','posting_offsets','posting_rows')})
    output.mkdir()
    bindings={name:graphs.save_array(output/(name+'.npy'),value) for name,value in values.items()}
    producer=dict(schema='p1-qualification-only-local-cost-assets-v1',mode='qualification',status='complete',
        graph=graph_binding,scenario=label,arrays=bindings,maximum_degree=local['csr']['maximum_degree'],
        retained_original_edges=local['retained_original_edges'],retained_original_mass=local['retained_original_mass'],
        excluded_original_mass=local['excluded_original_mass'],finite_cdf=local['csr']['finite_cdf'],
        chart_sizes=complement['chart_sizes'].tolist(),empty_complement_records=complement['empty_complement_records'],
        scientific_local_eligibility=False)
    immutable(output/'complete.json',producer)
    _,original,families,_=routing.original_on_device(graph_binding,'cuda:0')
    local_graph=routing.device_graph(producer,values,'cuda:0')
    tensors={key:torch.as_tensor(np.array(values[key],copy=True),device='cuda:0') for key in
        ('allowed_counts','membership','posting_offsets','posting_rows','incidence_rows','incidence_charts','chart_mass')}
    exclusion=events.Complement(original,families,tensors['allowed_counts'],memberships=tensors['membership'],
        posting_offsets=tensors['posting_offsets'],posting_rows=tensors['posting_rows'])
    stream=events.LocalStream(local_graph,exclusion,tensors['incidence_rows'],tensors['incidence_charts'],tensors['chart_mass'],
        identity=dict(positive_graph=bind(output/'complete.json'),original_exclusion_graph=graph_binding,
            ordered_source_rows=read(checked(graph['identity']['roles']))['records']['train_A_1000000'],
            families=graph['arrays']['families'],memberships=bindings['membership'],event_implementation=bind(events.__file__),
            rng_implementation={'torch_version':torch.__version__,'qualification_cost_scenario':label}))
    return stream,producer


def serving(mappers,role,parameters):
    """Synchronous source-to-every-display-field boundary; reads separated."""
    before=training.synchronized_time('cuda:0');sample=np.ascontiguousarray(role[:4096]);read_seconds=training.synchronized_time('cuda:0')-before
    results={}
    def equal(a,b):
        if set(a)!=set(b):return False
        for key in a:
            if isinstance(a[key],dict):
                if not equal(a[key],b[key]):return False
            elif a[key] is None:
                if b[key] is not None:return False
            elif not np.array_equal(a[key],b[key]):return False
        return True
    for name,mapper in mappers.items():
        baseline,baseline_seconds=timed(lambda:mapper.project(sample))
        reordered=np.r_[np.arange(63,-1,-1),0,17,17]
        observed=mapper.project(sample[reordered])
        expected={key:({k:v[reordered] for k,v in value.items()} if isinstance(value,dict) else None if value is None else value[reordered]) for key,value in baseline.items()}
        if not equal(observed,expected):raise AssertionError('Actual-model reorder/duplicate point map changed: '+name)
        records=[]
        for count in parameters['serving_rows']:
            # "cold" is the first measured invocation at this shape after the
            # parity pass, not a fresh process or an uninitialized CUDA runtime.
            durations=[];source_reads=[]
            for repeat in range(1+parameters['serving_warm_repeats']):
                began=training.synchronized_time('cuda:0');values=np.ascontiguousarray(role[:count]);loaded=training.synchronized_time('cuda:0')
                result=mapper.project(values);finished=training.synchronized_time('cuda:0')
                wanted={key:({k:v[:count] for k,v in value.items()} if isinstance(value,dict) else None if value is None else value[:count]) for key,value in baseline.items()}
                if not equal(result,wanted):raise AssertionError('Singleton/mixed-size full-display parity changed: '+name)
                durations.append(finished-began);source_reads.append(loaded-began)
            records.append(dict(rows=count,first_call_seconds=durations[0],warm_seconds=durations[1:],input_read_seconds=source_reads,
                boundary='Guarded canonical source read through coordinates, memberships and all routing diagnostics, synchronized. No source-neighbor lookup.'))
        windows=[]
        for lower,upper in parameters['projection_windows']:
            began=training.synchronized_time('cuda:0');values=np.ascontiguousarray(role[lower:upper]);loaded=training.synchronized_time('cuda:0')
            result=mapper.project(values);finished=training.synchronized_time('cuda:0')
            windows.append(dict(first_row=lower,stop_row=upper,source_read_seconds=loaded-began,complete_seconds=finished-began,
                coordinates_sha256=hashlib.sha256(result['coordinates'].tobytes()).hexdigest()))
        results[name]=dict(first4096_source_read_seconds=read_seconds,first4096_map_seconds=baseline_seconds,
            actual_model_exact_parity=True,serving=records,projection_windows=windows,
            cost_limits='Two disjoint4096-row production-shape windows only; full1M features measured separately. Max-window×ceil(N/4096)×1.25 is variable-only extrapolation; final artifacts/serialization/hashes/full-role identity remain fixed costs. First-call timing is a warm-process shape boundary, not fresh-process cold-start latency.')
    return results


def run(source,scientific,request,binding,inputs,workspace,publish,retire):
    """Caller persists each result before disposal; partial evidence survives."""
    identity=scientific['p1_source_identity'];registration=request['card_registration'];parameters=request['parameters']
    if parameters!=PARAMETERS:raise ValueError('The complete frozen GPU cost roster is required')
    role,families,_=graphs.authenticate(source,identity);role_binding=source.roles['records']['train_A_1000000']
    directory=workspace.create('native')
    from . import p1_clock_native_qualification_v1 as clock_fixture,p1_point_map_qualification_v1 as point_fixture
    native={}
    native['clock'],native['clock_seconds']=timed(lambda:clock_fixture.qualify('cuda:0',directory/'clock'))
    native['point_map'],native['point_map_seconds']=timed(lambda:point_fixture.qualify('cuda:0'))
    native['source_alias_reload'],native['source_alias_reload_seconds']=timed(lambda:alias_fixture(role,directory))
    publish('native',native);retire('native',native)
    directory=workspace.create('graph');graph,seconds=timed(lambda:graphs.prepare(source,identity,directory/'assets'))
    graph_binding=bind(directory/'assets/complete.json');publish('graph',dict(producer=graph,whole_seconds=seconds))
    directory=workspace.create('pca');pca_record,seconds=timed(lambda:features.fit_pca(role,role_binding,registration,directory/'state'))
    pca_binding=bind(directory/'state/complete.json');publish('pca',dict(producer=pca_record,whole_seconds=seconds))
    pca,_=features.load_pca(pca_binding,role_binding=role_binding,registration=registration)
    (root,root_record),root_load_seconds=timed(lambda:models.root2(inputs['root_model'],inputs['root_fit'],expected_roles=identity['roles'],device='cuda:0'))
    code=models.freeze_model(components.Code(dimension=32,seed=1729),'cuda:0')
    directory=workspace.create('features');code_path=directory/'qualification-initial-learned32.pt'
    training.atomic_torch_save(code_path,dict(mode='qualification',scientific_registration=registration,successful_updates=0,model=code.state_dict()))
    serialized=torch.load(checked(bind(code_path)),map_location='cpu',weights_only=False)
    reconstructed=components.Code(dimension=32,seed=1729);models.load_exact_state(reconstructed,serialized['model'])
    if training.state_identity({'learned32':code})!=training.state_identity({'learned32':reconstructed}):
        raise ValueError('Qualification code serialization changed')
    code=models.freeze_model(reconstructed,'cuda:0');del serialized,reconstructed
    cache,seconds=timed(lambda:features.training_cache(role,role_binding,registration,directory/'cache',pca=pca_binding,
        models={'root2':root,'learned32':code},model_bindings={'root2':inputs['root_model'],'learned32':bind(code_path)},
        expected_input_sha256=graph['canonical_input_sha256'],producer_bindings={'graph':graph_binding,'pca':pca_binding},purpose='p1_full'))
    cache_binding=bind(directory/'cache/complete.json');publish('features',dict(producer=cache,whole_seconds=seconds,root=root_record,root_model_load_constructor_and_placement_seconds=root_load_seconds,
        learned_code_state='Qualification-only fresh seed1729; zero learned updates. This cache is not a production cache stage and cannot authorize scientific consumers.'))
    raw={name:torch.as_tensor(np.array(routing.cache_feature(cache_binding,name)[2],copy=True),device='cuda:0') for name in ('root2','pca32','learned32')}
    stage_identity=dict(scientific_registration=registration,stage_registration=binding,source_role=role_binding,source_graph=graph_binding,
        families=graph['arrays']['families'],implementation={'complete_cost_gpu':bind(__file__)},precision='Registered FP32; all new models qualification-only',
        feature_cache=cache_binding)
    directory=workspace.create('routers');router_set={};router_initializers={};router_constructors={}
    for arm,name in [('R1','root2'),('R2','pca32'),('R3','learned32')]:
        (model,initial),seconds=timed(lambda name=name:routing.initialize_router(cache_binding,name,'cuda:0'))
        router_set[arm]=model;router_initializers[arm]=dict(initializer=initial,seconds=seconds)
        router_constructors[arm]=dict(kind='p1_affine_router',dimension=raw[name].shape[1],charts=16,feature=name)
    stream=routing.global_stream(graph_binding,'cuda:0','router')
    (routers,router_result),seconds=timed(lambda:paired(router_set,{arm:raw[name] for arm,name in [('R1','root2'),('R2','pca32'),('R3','learned32')]},
        stream,'router',stage_identity,router_constructors,directory/'fit'))
    del router_set,stream;gc.collect();torch.cuda.empty_cache()
    routes={};memberships={}
    for arm,name in [('R1','root2'),('R2','pca32'),('R3','learned32')]:
        route,elapsed=timed(lambda arm=arm,name=name:routing.qualify_router(routers[arm],router_result['exports'][arm],cache_binding,name,graph_binding,directory/arm))
        memberships[arm]=np.array(np.load(checked(route['memberships']),allow_pickle=False),copy=True);routes[arm]=dict(producer=route,seconds=elapsed)
    router_record=dict(result=router_result,whole_fit_seconds=seconds,initializers=router_initializers,routes=routes)
    publish('routers',router_record);retire('routers',router_record)
    directory=workspace.create('initialization')
    root_normalization={key:torch.as_tensor(value,device='cuda:0',dtype=torch.float32) for key,value in
        [('mean',cache['features']['root2']['mean_fp32']),('vector_rms',cache['features']['root2']['vector_rms_fp32'])]}
    init_identity=dict(training_role=role_binding,families=graph['arrays']['families'],parent=inputs['root_model'],
        pca_features=cache['features']['pca32']['array'],learned_features=cache['features']['learned32']['array'],root_features=cache['features']['root2']['array'],
        normalization={key:components.tensor_digest(value) for key,value in root_normalization.items()},implementation={'complete_cost_gpu':bind(__file__)})
    (constants,init_record),seconds=timed(lambda:initialization.initialize({name:raw[name] for name in ('pca32','learned32')},raw['root2'],root_normalization,init_identity,directory/'fit'))
    heads=initialization.clone_four_heads(constants);del constants
    initial_record=dict(result=init_record,whole_seconds=seconds,mode='qualification_only_disposable')
    publish('initialization',initial_record);retire('initialization',initial_record)
    for arm,head_names in [('R2',('H1','H2')),('R3',('H3','H4'))]:
        component='local-'+arm.lower();directory=workspace.create(component)
        if arm=='R2' and routes[arm]['producer']['hard_route_qualified']:
            membership=memberships[arm];scenario='actual192update_R2_qualified_training_load'
        elif arm=='R2':
            membership=(np.arange(len(role))%16).astype(np.int32);scenario='cost_only_balanced_row_mod16'
        else:
            membership=np.zeros(len(role),np.int32);scenario='cost_only_single_chart_max_retention'
        (stream,local_record),prep_seconds=timed(lambda:local_cost_stream(graph_binding,membership,scenario,directory/'assets'))
        constructors={name:dict(kind='p1_local_decoder',conditioned=name!='H4',charts=16) for name in head_names}
        head_features={name:raw['pca32' if name=='H1' else 'learned32'] for name in head_names}
        (trained,result),fit_seconds=timed(lambda:paired({name:heads[name] for name in head_names},head_features,stream,'local',
            dict(stage_identity,qualification_membership=scenario),constructors,directory/'fit'))
        heads.update(trained);del trained,stream;gc.collect();torch.cuda.empty_cache()
        value=dict(scenario=scenario,local_assets=local_record,preparation_seconds=prep_seconds,paired_fit_seconds=fit_seconds,result=result,
            validity_scope='This measures the registered model/event arithmetic on explicit full1M cost stress. It grants no scientific branch eligibility, including when actual undertrained routers fail their alarms.')
        publish(component,value);retire(component,value)
    directory=workspace.create('serving');mappers={'root':PointMap('root2',{'root2':root})}
    pc={key:pca[key] for key in ('mean','components')}
    for arm,feature in [('R1','root2'),('R2','pca32'),('R3','learned32')]:
        needed={'root2':root};pca_needed=None
        if feature=='learned32':needed['learned32']=code
        if feature=='pca32':pca_needed=pc
        mappers['root-'+arm]=PointMap('root2',needed,pca=pca_needed,router=routers[arm],router_feature=feature)
    for name in ('H1','H2','H3','H4'):
        route='R2' if name in ('H1','H2') else 'R3';feature='pca32' if name=='H1' else 'learned32'
        router_feature='pca32' if route=='R2' else 'learned32';needed={} if feature==router_feature=='pca32' else {'learned32':code}
        mappers[name]=PointMap('local',needed,pca=pc if 'pca32' in (feature,router_feature) else None,
            router=routers[route],router_feature=router_feature,decoder=heads[name],decoder_feature=feature)
    mappers['H4-R2']=PointMap('local',{'learned32':code},pca=pc,router=routers['R2'],router_feature='pca32',decoder=heads['H4'],decoder_feature='learned32')
    mappers['H4-all']=PointMap('local',{'learned32':code},decoder=heads['H4'],decoder_feature='learned32')
    from .p1_root_regions_v1 import load_registered_tree
    tree=load_registered_tree(inputs['root_tree'],read(checked(scientific['scoring_roster'])))
    class DisplayMap:
        def __init__(self,mapper,overview=None,regions=None):self.mapper=mapper;self.overview=overview;self.regions=regions
        def project(self,values):
            result=self.mapper.project(values)
            if self.overview is not None:result['overview']=self.overview.project(values)['coordinates']
            if self.regions is not None:result['membership']=self.regions.route(result['coordinates'])
            return result
    root_mapper=mappers['root']
    for name in list(mappers):
        if name.startswith('H'):mappers[name]=DisplayMap(mappers[name],overview=root_mapper)
    mappers['root-R0']=DisplayMap(root_mapper,regions=tree)
    result,seconds=timed(lambda:serving(mappers,role,parameters));publish('serving',dict(maps=result,whole_seconds=seconds));retire('serving',dict(maps=result,whole_seconds=seconds))
    del mappers,heads,routers,raw,code,root;gc.collect();torch.cuda.empty_cache()
    retire('features',dict(producer=cache,complete=True));retire('pca',dict(producer=pca_record,complete=True));retire('graph',dict(producer=graph,complete=True))
    return dict(status='complete',measured_paths=list(COMPONENTS),production_reuse_authorized=False,
        limitations=['Fresh initialized32D qualification code, not a converged/final trained feature distribution.',
            'One actual route and one explicit worst-retention local scenario; full-horizon data-dependent state variation is unmeasured.',
            'Serving first-call times are warm-process boundaries, not fresh-process CUDA/import/model-load cold starts.',
            'Complete scientific production integration and scoring, complete measured forecast and independent admission still required.'])
