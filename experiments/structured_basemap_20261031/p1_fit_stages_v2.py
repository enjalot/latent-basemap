"""UNADMITTED P1 fresh production fit adapters with unclipped exact clocks.

No CLI, task admission, checkpoint selection or partial-producer fallback.
The supervised caller must authenticate terminal producer receipts, source
closure and its exact request before calling, then recheck after use. These
adapters only consume complete production caches; cost-only pilot features
need their own explicit, separately reviewed path.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time

import numpy as np
import torch

from . import p1_components as components, p1_training_clock_v1 as training
from . import p1_features_v1 as features, p1_routing_assets_v1 as routing
from . import p1_source_assets_v1 as source_assets
from . import p1_root_initialization_v1 as initialization
from . import p1_model_assets_v2 as models
from .durable_common import bind, checked, immutable, read


ROUTER_ARMS={'R1':{'R1':'root2','R2':'pca32','R3':'learned32'},
             'R4_fresh':{'router2':'learned2','router32':'learned32'}}
HEAD_ARMS={'R2':{'H1':'pca32','H2':'learned32'},
           'R3':{'H3':'learned32','H4':'learned32'}}


def request_identity(request,request_binding,operation):
    if read(checked(request_binding))!=request:
        raise ValueError('Exact immutable stage request required')
    if (request.get('schema')!='structured-architecture-stage-v1' or
        request.get('status')!='registered' or request['phase']!='B' or
        request['kind']!='production' or request['operation']!=operation):
        raise ValueError('Only the exact declared production operation is implemented')
    scientific=read(checked(request['card_registration']))
    if scientific.get('status')!='registered' or scientific.get('code_purpose') not in ROUTER_ARMS:
        raise ValueError('Registered P1 or fresh R4 scientific roster required')
    return scientific


def completed_cache(cache_stage_binding,graph_binding,registration,scientific):
    """Join cache state/source/roles; caller also proves its terminal producer."""
    stage=read(checked(cache_stage_binding))
    purpose='p1_full' if scientific['code_purpose']=='R1' else 'r4_codes'
    if (stage.get('schema')!='p1-training-cache-stage-v1' or stage.get('status')!='complete' or
        stage['scientific_registration']!=registration or stage['source_identity']!=scientific['p1_source_identity'] or
        stage['purpose']!=purpose or stage['code_successful_updates']!=81920 or stage['graph']!=graph_binding):
        raise ValueError('Exact completed final-code training cache stage required')
    cache_binding=stage['cache'];cache=read(checked(cache_binding))
    graph,arrays=source_assets.load(graph_binding);del arrays
    role=read(checked(graph['identity']['roles']))['records'][graph['identity']['role_name']]
    expected=set(ROUTER_ARMS[scientific['code_purpose']].values())
    if (graph['identity']!=scientific['p1_source_identity'] or
        cache.get('schema')!='p1-training-features-v1' or cache.get('status')!='complete' or
        cache['scientific_registration']!=registration or cache['purpose']!=purpose or
        cache['policy']!=features.POLICY or scientific['p1_feature_policy']!=features.POLICY or
        cache['training_role']!=role or cache['source_roles']!=graph['identity']['roles'] or
        cache['canonical_source_sha256']!=graph['canonical_input_sha256'] or
        cache['producer_bindings']['graph']!=graph_binding or set(cache['features'])!=expected):
        raise ValueError('Cached arrays differ from the exact final feature/source roster')
    for name in expected:
        if name=='pca32':continue
        record=stage['models'][name]
        if cache['model_bindings'][name]!=record['model']:
            raise ValueError('Cached model output identity differs from its stage')
        if name.startswith('learned'):
            if (cache['model_state_sha256'][name]!=record['state_sha256'] or
                record['successful_updates']!=81920 or record['registration']!=registration):
                raise ValueError('Partial, mismatched or cross-card learned cache requires a different reviewed path')
        elif (record['model']!=models.PARENT_MODEL or record['fit']!=models.PARENT_FIT or
              record['parent_state_sha256']!=read(checked(models.PARENT_FIT))['final_state_sha256']):
            raise ValueError('Root provenance differs from the one completed inherited parent')
    return cache_binding,cache,graph,role


def device_features(cache_binding,names,device):
    """Raw frozen features, without applying router normalization to heads."""
    values={}
    for name in names:
        _,_,array=routing.cache_feature(cache_binding,name)
        value=torch.as_tensor(np.array(array,copy=True),device=device)
        if value.dtype!=torch.float32 or value.requires_grad or not bool(torch.isfinite(value).all()):
            raise ValueError('Finite raw FP32 feature cache required')
        values[name]=value
    return values


def stage_identity(request,request_binding,graph_binding,graph,role,cache_stage,cache,**extra):
    return dict(scientific_registration=request['card_registration'],stage_registration=request_binding,
        source_role=role,source_graph=graph_binding,families=graph['arrays']['families'],
        cache_stage=cache_stage,feature_cache=cache,
        implementation={name:bind(Path(__file__).with_name(name+'.py')) for name in
            ('p1_fit_stages_v2','p1_components','p1_training','p1_training_clock_v1','p1_clock_math_v1','p1_events','p1_routing_assets_v1',
             'p1_features_v1','p1_source_assets_v1','p1_root_initialization_v1','p1_model_assets_v2')},
        precision='FP32 model, raw cached features, gradients, loss and Adam; no AMP/TF32; exact unchanged registered event stream and serialized initialization.',
        **extra)


def run_paired(model_set,feature_set,stream,stage,identity,constructors,root):
    device=next(iter(model_set.values())).parameters().__next__().device
    began=training.synchronized_time(device)
    fit=training.PairedFit(model_set,feature_set,stream,stage,identity,constructors,root/'fit',mode='production')
    constructed=training.synchronized_time(device)
    result=copy.deepcopy(fit.run(81920))
    returned=training.synchronized_time(device)
    if result['status']!='complete' or result['successful_updates']!=81920:
        raise RuntimeError('Safely checkpointed partial fit does not satisfy the production endpoint')
    positive=stream.graph.positive_rows
    exposure=dict(positive_degree_rows_or_incidences=len(positive),
        visited_positive_anchors_or_incidences=int((stream.anchor_counts[positive]>0).sum()),
        source_rows_with_positive_endpoint=int((stream.source_positive_counts>0).sum()),
        distinct_directed_edges_visited=int((stream.edge_counts>0).sum()),directed_edges=len(stream.edge_counts),
        positive_degree_zero_rows_or_incidences=stream.graph.n-len(positive),
        negative_attempts=stream.negative_attempts,empty_negative_events=stream.empty_negative_events)
    if exposure['visited_positive_anchors_or_incidences']!=len(positive):
        raise RuntimeError('Registered full horizon did not visit every allowed positive-degree anchor')
    if stage=='local':
        exposure.update(positive_endpoint_incidences=int((stream.positive_endpoint_incidence_counts>0).sum()),
            chart_positive_counts=stream.chart_positive_counts.tolist(),chart_negative_counts=stream.chart_negative_counts.tolist(),
            chart_empty_negative_counts=stream.chart_empty_negative_counts.tolist(),
            chart_negative_attempts=stream.chart_negative_attempts.tolist(),
            expected_empty_negative_probability=stream.expected_empty_negative_probability)
    exports={path.name:bind(path) for path in sorted((root/'fit').glob('*-u*.pt'))}
    record=dict(status='complete',fit=result,models=exports,identity=identity,exposure=exposure,
        accepted_packs=bind(root/'fit/accepted-packs.sha256'),latest_resume=bind(root/'fit/latest.pt'),
        scope='Completed registered training stage only. Hard route validity, full profiles, native serving, utility and promotion remain separate.')
    ended=training.synchronized_time(device)
    record['engine_timings']=dict(shared_constructor_seconds=constructed-began,
        run_call_seconds=returned-constructed,post_fit_exposure_and_binding_seconds=ended-returned,
        complete_function_elapsed_seconds=ended-began,
        policy='PairedFit constructor/optimizer/state-hash/tape setup is shared setup outside its run clock. Own-arm cumulative clocks are the fit history. Post-fit exposure and export/receipt hashing is recorded separately; whole supervised occupancy remains the charge.')
    return record


def router_fit(request,request_binding,graph_binding,cache_stage_binding,output,*,device):
    features.validate_environment();started=training.synchronized_time(device)
    scientific=request_identity(request,request_binding,'router_fit');purpose=scientific['code_purpose']
    if request['parameters']!={'purpose':purpose,'updates':81920}:
        raise ValueError('Complete fixed router roster/horizon required')
    cache_binding,cache,graph,role=completed_cache(cache_stage_binding,graph_binding,request['card_registration'],scientific)
    raw={};model_set={};initializers={};constructors={};arm_preparation={}
    for arm,name in ROUTER_ARMS[purpose].items():
        arm_started=training.synchronized_time(device)
        raw.update(device_features(cache_binding,(name,),device))
        loaded=training.synchronized_time(device)
        model_set[arm],initializers[arm]=routing.initialize_router(cache_binding,name,device)
        constructors[arm]=dict(kind='p1_affine_router',dimension=raw[name].shape[1],charts=16,feature=name)
        initialized=training.synchronized_time(device)
        arm_preparation[arm]=dict(raw_feature_load_seconds=loaded-arm_started,
            normalization_seed_and_model_initialization_seconds=initialized-loaded,
            exclusive_preparation_seconds=initialized-arm_started)
    stream=routing.global_stream(graph_binding,device,'router')
    identity=stage_identity(request,request_binding,graph_binding,graph,role,cache_stage_binding,cache_binding,
        arm_features=ROUTER_ARMS[purpose],initializers=initializers)
    output=features.new_scope(output)
    immutable(output/'initializers.json',initializers)
    prepared=training.synchronized_time(device)
    pre_run=prepared-started
    shared=pre_run-sum(value['exclusive_preparation_seconds'] for value in arm_preparation.values())
    if shared<0:raise AssertionError('Preparation timing intervals overlap')
    result=run_paired(model_set,{arm:raw[name] for arm,name in ROUTER_ARMS[purpose].items()},stream,'router',identity,constructors,output)
    result.update(initializers=bind(output/'initializers.json'),elapsed_before_receipt_seconds=time.monotonic()-started,
        timings=dict(pre_run_setup_seconds=pre_run,shared_preparation_seconds=shared,arm_preparation=arm_preparation,
            shared_engine_constructor_seconds=result['engine_timings']['shared_constructor_seconds'],
            arm_pipeline_preparation_seconds={arm:shared+value['exclusive_preparation_seconds']+result['engine_timings']['shared_constructor_seconds'] for arm,value in arm_preparation.items()},
            attribution='Synchronized own-arm raw feature loading/normalization-seeding/model construction is attributed only to that arm. Shared request/source/cache authentication, global event preparation, identity and initializer receipts are attributed fully to each arm. This is separate from PairedFit own-stage cumulative export clocks; canonical source/code/cache producer costs must be joined separately, without queue/other-arm work or downstream evaluation.'))
    return result


def root_initialization(request,request_binding,graph_binding,cache_stage_binding,output,*,device):
    features.validate_environment();started=time.monotonic()
    scientific=request_identity(request,request_binding,'root_initialization')
    if scientific['code_purpose']!='R1' or request['parameters']!={'updates_per_arm':1024}:
        raise ValueError('Both exact P1 root-regression initializers are compulsory')
    cache_binding,cache,graph,role=completed_cache(cache_stage_binding,graph_binding,request['card_registration'],scientific)
    raw=device_features(cache_binding,('root2','pca32','learned32'),device)
    root_record=cache['features']['root2']
    normalization=dict(mean=torch.tensor(root_record['mean_fp32'],device=device,dtype=torch.float32),
        vector_rms=torch.tensor(root_record['vector_rms_fp32'],device=device,dtype=torch.float32))
    identity=stage_identity(request,request_binding,graph_binding,graph,role,cache_stage_binding,cache_binding)
    init_identity=dict(training_role=role,families=graph['arrays']['families'],parent=cache['model_bindings']['root2'],
        pca_features=cache['features']['pca32']['array'],learned_features=cache['features']['learned32']['array'],
        root_features=root_record['array'],normalization={key:components.tensor_digest(value) for key,value in normalization.items()},
        implementation=identity['implementation'])
    output=features.new_scope(output)
    _,result=initialization.initialize({name:raw[name] for name in ('pca32','learned32')},raw['root2'],normalization,init_identity,output/'initialization')
    return dict(status='complete',initialization=result,identity=identity,initialization_identity=init_identity,
        checkpoints={str(update):bind(output/'initialization'/f'initialization-u{update}.pt') for update in (0,512,1024)},
        accepted_rows=bind(output/'initialization/accepted-row-batches.sha256'),
        elapsed_before_receipt_seconds=time.monotonic()-started,
        scope='Both1024-update root regressions complete; local source-graph training has not yet occurred.')


def load_initializers(initialization_stage,registration,graph_binding,cache_stage_binding,cache,*,device):
    stage=read(checked(initialization_stage));result=stage['result']
    if (stage.get('schema')!='p1-supervised-stage-v1' or stage.get('status')!='complete' or
        stage['operation']!='root_initialization' or stage['mode']!='production' or stage['card_registration']!=registration or
        result['status']!='complete' or result['initialization']['status']!='complete' or
        result['initialization']['successful_updates_per_arm']!=1024 or
        result['identity']['source_graph']!=graph_binding or result['identity']['cache_stage']!=cache_stage_binding or
        result['identity']['feature_cache']!=cache):
        raise ValueError('Exact complete common root-initialization producer required')
    request=read(checked(stage['request']))
    if (request['output']!=initialization_stage['path'] or request['card_registration']!=registration or
        request_identity(request,stage['request'],'root_initialization')['code_purpose']!='R1'):
        raise ValueError('Initializer request/producer does not join')
    saved=torch.load(checked(result['checkpoints']['1024']),map_location='cpu',weights_only=False)
    if (saved.get('schema')!='p1-root-initialization-v1' or saved['identity']!=result['initialization_identity'] or
        saved['successful_updates']!=1024 or saved['attempted_updates']!=1024 or
        saved['model_seed']!=initialization.MODEL_SEED or saved['row_seed']!=initialization.ROW_SEED or
        saved['accepted_rows_sha256']!=result['initialization']['accepted_rows_sha256'] or
        set(saved['models'])!={'pca32','learned32'}):
        raise ValueError('Incomplete or mismatched initializer state')
    constants={name:components.LocalDecoder(False) for name in ('pca32','learned32')}
    for name,model in constants.items():
        models.load_exact_state(model,saved['models'][name]);constants[name]=model.to(device)
    if training.state_identity(constants)!=result['initialization']['final_model_sha256']:
        raise ValueError('Initializer reconstructed state differs from the completed producer')
    return initialization.clone_four_heads(constants),result


def local_fit(request,request_binding,graph_binding,cache_stage_binding,initialization_stage_binding,
              local_binding,route_binding,router_stage_binding,output,*,device):
    """R2 H1/H2 and R3 H3/H4 are independent exact paired-event stages."""
    features.validate_environment();started=time.monotonic()
    scientific=request_identity(request,request_binding,'local_fit');parameters=request['parameters']
    if (scientific['code_purpose']!='R1' or set(parameters)!={'router','updates'} or
        parameters['router'] not in HEAD_ARMS or parameters['updates']!=81920):
        raise ValueError('Only the registered R2 or R3 paired local branch is implemented')
    router_arm=parameters['router'];feature='pca32' if router_arm=='R2' else 'learned32'
    cache_binding,cache,graph,role=completed_cache(cache_stage_binding,graph_binding,request['card_registration'],scientific)
    route=read(checked(route_binding));local=read(checked(local_binding))
    if (route.get('schema')!='p1-training-router-qualification-v1' or route.get('status')!='complete' or
        route['hard_route_qualified'] is not True or route['graph']!=graph_binding or
        route['feature_cache']!=cache_binding or route['feature']!=feature or route['rows']!=1000000 or route['charts']!=16 or
        local.get('schema')!='p1-local-event-assets-v1' or local.get('status')!='complete' or
        local['graph']!=graph_binding or local['router']!=route_binding):
        raise ValueError('This exact complete final router did not qualify its local branch')
    _,router_record=models.stage_model(route['model'],router_stage_binding,registration=request['card_registration'],
        constructor=dict(kind='p1_affine_router',dimension=32,charts=16,feature=feature),arm=router_arm,update=81920,device=device)
    if router_record['state_sha256']!=route['model_state_sha256'] or router_record['identity']['feature_cache']!=cache_binding:
        raise ValueError('Qualified router is not the final completed producer state for these cached features')
    heads,initialization_result=load_initializers(initialization_stage_binding,request['card_registration'],graph_binding,
        cache_stage_binding,cache_binding,device=device)
    selected={arm:heads[arm] for arm in HEAD_ARMS[router_arm]}
    raw=device_features(cache_binding,set(HEAD_ARMS[router_arm].values()),device)
    stream=routing.local_stream(graph_binding,local_binding,device)
    identity=stage_identity(request,request_binding,graph_binding,graph,role,cache_stage_binding,cache_binding,
        local_assets=local_binding,router_qualification=route_binding,router_stage=router_stage_binding,
        initialization_stage=initialization_stage_binding,initialization_identity=initialization_result['initialization_identity'],
        arm_features=HEAD_ARMS[router_arm])
    constructors={arm:dict(kind='p1_local_decoder',conditioned=arm!='H4',charts=16) for arm in selected}
    output=features.new_scope(output)
    result=run_paired(selected,{arm:raw[name] for arm,name in HEAD_ARMS[router_arm].items()},stream,'local',identity,constructors,output)
    result['elapsed_before_receipt_seconds']=time.monotonic()-started
    return result
