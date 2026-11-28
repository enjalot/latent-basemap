"""UNADMITTED fresh R4 producer joins for exact progress selection.

No CLI, source discovery, task admission or quality input. A future reviewed
supervised wrapper supplies these six prospectively declared dependencies,
its authenticated resolution witness, and the exact scientific registration.
Loading/hashing all168 exports is part of that wrapper's own measured cost.
"""
from pathlib import Path
import hashlib
import copy

import numpy as np
import torch

from .durable_common import ROOT,MODULE,bind,checked,read
from . import architecture_resources as resources
from .architecture_stage_context_v7 import recheck_inputs
from .architecture_stage_registration_v1 import resolve_execution_registration
from .p1_pipeline_v4 import validate_request as validate_producer_request
from . import p1_clock_composition_v1 as clock,p1_model_assets_v2 as models
from . import p1_fit_stages_v2 as fits,p1_components as components,p1_training as training


LABELS={'graph_stage','graph','code_stage','cache_stage','cache','router_stage'}
STAGES={'graph':'graph','code':'code_fit','cache':'training_cache','router':'router_fit'}
BOUNDARIES=('after_imports','before_stage','after_stage')
SOFTWARE=('python','torch','numpy','cuda','package_versions')


def produced(label,inputs,resolution):
    witness=resolution['inputs'][label]
    dependency=witness['declared']['producer_dependency']
    producer_id=dependency['producer_task_id']
    if (witness['artifact']!=inputs[label] or witness['declared']['role']!='produced' or
        witness['producer_receipt']['path']!=str(ROOT/'jobs'/producer_id/'receipt.json') or
        witness['producer_spec']['path']!=str(ROOT/'jobs'/producer_id/'spec.json') or
        resources.producer_dependency(dependency)!=inputs[label]):
        raise ValueError('Exact completed produced artifact required: '+label)
    receipt=read(checked(witness['producer_receipt']));spec=read(checked(witness['producer_spec']))
    if (receipt['status']!='complete' or receipt['phase']!='B' or receipt['returncode']!=0 or
        receipt['spec']!=witness['producer_spec'] or receipt['id']!=spec['id'] or spec['id']!=producer_id or
        inputs[label] not in receipt['outputs']):
        raise ValueError('Artifact does not join its successful terminal producer: '+label)
    return read(checked(inputs[label])),receipt,spec,witness


def stage(label,operation,inputs,resolution,registration):
    value,receipt,spec,witness=produced(label,inputs,resolution)
    request=read(checked(value['request']))
    if (value.get('schema')!='p1-supervised-stage-v1' or value.get('status')!='complete' or
        value['operation']!=operation or value['mode']!='production' or value['card_registration']!=registration or
        spec['phase']!='B' or spec['kind']!='production' or spec['card_registration']!=registration or
        spec['stage_request']!=value['request'] or spec['argv'][1:]!=['-B','-m',MODULE+'.p1_pipeline_v4',value['request']['path']] or
        request['output']!=inputs[label]['path'] or request['card_registration']!=registration or
        request.get('schema')!='structured-architecture-stage-v1' or
        request['operation']!=operation or request['kind']!='production' or request['status']!='registered'):
        raise ValueError('Exact fresh production wrapper/request/operation join required: '+label)
    resolve_execution_registration(spec,request)
    validate_producer_request(spec,request,Path(request['artifact_root']),Path(request['output']))
    for name in ('p1_pipeline_v4','architecture_stage_context_v7','p1_environment_v1'):
        if bind(Path(__file__).with_name(name+'.py')) not in spec['sources']:
            raise ValueError('Executed exact-clock wrapper/environment source is unbound')
    inner=value['input_resolution']
    if (inner['request']!=value['request'] or inner['execution_registration']!=spec['registration'] or
        inner['execution_admission_id']!=spec['admission_id'] or
        {k:v['declared'] for k,v in inner['inputs'].items()}!=request['inputs'] or
        inner['data_inputs']!=request['data_inputs'] or
        value['timing']['publication_wait_seconds']!=inner['publication_wait_seconds']):
        raise ValueError('Producer input/timing witness differs from the exact executed request')
    recheck_inputs(inner)
    if set(value['environment'])!=set(BOUNDARIES):raise ValueError('Every producer environment boundary is required')
    observed=[]
    for boundary in BOUNDARIES:
        env=value['environment'][boundary]
        if (env['torch_threads']!=1 or env['interop_threads']!=1 or
            not env['deterministic_algorithms'] or env['matmul_tf32'] or env['cudnn_tf32'] or env['cudnn_benchmark'] or
            env['default_dtype']!='torch.float32' or env['cpu_subnormal_probe']!=2.**-149 or
            any(v!='1' for v in env['thread_environment'].values()) or
            any(pool['num_threads']!=1 for pool in env['numerical_library_thread_pools'])):
            raise ValueError('Producer precision/thread policy changed')
        expected_precision={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8',
            'CUDA_VISIBLE_DEVICES':'0' if spec['gpu'] else ''}
        if env['precision_environment']!=expected_precision:
            raise ValueError('Producer precision/device environment differs')
        hardware=env['hardware'];executable=spec['environment_executables']['nvidia_smi']
        if hardware['gpu']['query_executable']!=executable or executable not in spec['sources']:
            raise ValueError('Physical hardware witness lacks its declared query executable')
        checked(executable)
        properties=env['cuda_device_properties']
        if spec['gpu']:
            if (not properties or properties['uuid']!=hardware['gpu']['uuid'] or
                properties['name']!=hardware['gpu']['name'] or env['device']!=properties['name']):
                raise ValueError('Actual CUDA device and physical hardware differ')
        elif properties is not None or env['device']!='cpu':
            raise ValueError('Graph must retain its CPU producer policy')
        observed.append({k:env[k] for k in (*SOFTWARE,'hardware','cuda_device_properties')})
    if any(env!=observed[0] for env in observed[1:]):raise ValueError('Producer hardware/software changed between boundaries')
    if spec['gpu']!=(operation!='graph'):raise ValueError('Fresh R4 producer resource class differs')
    return value,receipt,spec,observed[0],witness


def tape(result,updates):
    """Recheck stored pack-digest prefixes/chains, without regenerating events."""
    path=checked(result['accepted_packs']);digest=hashlib.sha256();chain='0'*64;position=0
    if path.stat().st_size!=32*81920:raise ValueError('Complete accepted-event tape required')
    if [v['successful_updates'] for v in result['fit']['history']]!=updates:
        raise ValueError('Exact complete serialized boundary roster required')
    with path.open('rb') as stream:
        for update,item in zip(updates,result['fit']['history']):
            while position<update:
                block=stream.read(32)
                if len(block)!=32:raise ValueError('Truncated accepted-event tape')
                digest.update(block);chain=hashlib.sha256(bytes.fromhex(chain)+block).hexdigest();position+=1
            if item['accepted_tape_sha256']!=digest.hexdigest() or item['event_hash_chain']!=chain:
                raise ValueError('Serialized boundary does not join its actual accepted-event tape')
    if (digest.hexdigest()!=result['accepted_packs']['sha256'] or
        digest.hexdigest()!=result['fit']['accepted_tape_sha256'] or chain!=result['fit']['event_hash_chain']):
        raise ValueError('Terminal digest chain/tape differs from stored committed pack digests')


def authenticate_exports(stage_binding,result,registration,kind,cache_binding,cache,graph,role):
    arms={'learned2':2,'learned32':32} if kind=='code' else {'router2':2,'router32':32}
    updates=[0,40960,81920] if kind=='code' else list(range(0,81921,1024))
    expected={arm+'-u'+str(update)+'.pt' for arm in arms for update in updates}
    if set(result['models'])!=expected:raise ValueError('Full exact export roster required; no partial/fallback states')
    tape(result,updates)
    initial={};recorded_initial=set();final_records={};export_witnesses=[]
    initializers=None
    if kind=='router':
        initializers=read(checked(result['initializers']))
        if initializers!=result['identity']['initializers'] or set(initializers)!=set(arms):
            raise ValueError('Router initializer record differs from the producing fit identity')
    for update in updates:
        for arm,dimension in arms.items():
            feature='learned'+str(dimension)
            constructor=(dict(kind='p1_code',dimension=dimension,seed=1729) if kind=='code' else
                dict(kind='p1_affine_router',dimension=dimension,charts=16,feature=feature))
            binding=result['models'][arm+'-u'+str(update)+'.pt']
            model,record=models.stage_model(binding,stage_binding,registration=registration,
                constructor=constructor,arm=arm,update=update,device='cpu')
            saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            recorded_initial.add(saved['initial_model_sha256'])
            identity=record['identity']
            if (identity['source_graph']!=graph or identity['source_role']!=role or
                identity['families']!=read(checked(graph))['arrays']['families']):
                raise ValueError('Export graph/ordered fitting role/family identity differs')
            if kind=='router':
                stats=cache['features'][feature]
                if (identity['feature_cache']!=cache_binding or
                    not torch.equal(model.mean,torch.tensor(stats['mean_fp32'],dtype=torch.float32)) or
                    float(model.vector_rms)!=float(np.float32(stats['vector_rms_fp32']))):
                    raise ValueError('Router export normalization/cache differs from actual final features')
                if update==0:
                    initializer=initializers[arm]
                    if (initializer['cache']!=cache_binding or initializer['feature']!=feature or
                        initializer['feature_array']!=stats['array'] or initializer['initial_state_sha256']!=record['state_sha256']):
                        raise ValueError('Initial router export differs from the declared native initializer')
            elif update==0:
                expected_model=components.Code(dimension,seed=1729)
                if any(not torch.equal(value,expected_model.state_dict()[name]) for name,value in model.state_dict().items()):
                    raise ValueError('Initial code state differs from the registered coupled seed')
                del expected_model
            if update==0:initial[arm]=model
            if update==81920:final_records[arm]=record
            export_witnesses.append(dict(arm=arm,update=update,model=binding,state_sha256=record['state_sha256']))
            del model,saved
    if recorded_initial!={training.state_identity(initial)}:
        raise ValueError('Exports do not share the actual paired initial state identity')
    return final_records,export_witnesses


def compose_producers(inputs,resolution,registration):
    if set(inputs)!=LABELS or set(resolution['inputs'])!=LABELS:
        raise ValueError('Complete six-artifact fresh R4 producer join required')
    scientific=read(checked(registration))
    if (scientific.get('status')!='registered' or scientific.get('code_purpose')!='R4_fresh' or
        scientific['code_dimensions']!=[2,32]):raise ValueError('Only the registered fresh paired R4 path')
    recheck_inputs(resolution)
    stages={};receipts={};specs={};environments={};witnesses={}
    for name,operation in STAGES.items():
        stages[name],receipts[name],specs[name],environments[name],witnesses[name]=stage(
            name+'_stage',operation,inputs,resolution,registration)
    common={k:v for k,v in environments['code'].items() if k!='cuda_device_properties'}
    if any({k:v for k,v in env.items() if k!='cuda_device_properties'}!=common for env in environments.values()):
        raise ValueError('Fresh paired producers used different hardware/software policies')
    if any(environments[name]['cuda_device_properties']!=environments['code']['cuda_device_properties'] for name in ('cache','router')):
        raise ValueError('Fresh paired GPU producer hardware differs')
    nested={}
    for label,parent in (('graph','graph'),('cache','cache')):
        value,receipt,spec,witness=produced(label,inputs,resolution)
        if (witness['producer_receipt']!=witnesses[parent]['producer_receipt'] or
            value!=stages[parent]['result']):raise ValueError('Nested artifact is not its exact supervised producer result')
        nested[label]=value
    for name,expected in (('code',{'graph':inputs['graph']}),
                          ('cache',{'graph':inputs['graph'],'code_stage':inputs['code_stage']}),
                          ('router',{'graph':inputs['graph'],'cache_stage':inputs['cache']})):
        for key,binding in expected.items():
            if stages[name]['input_resolution']['inputs'][key]['artifact']!=binding:
                raise ValueError('Paired producer DAG consumes different source/model/cache artifacts')
    cache_binding,cache,graph,role=fits.completed_cache(inputs['cache'],inputs['graph'],registration,scientific)
    if graph!=nested['graph'] or cache['producer_bindings']['code_stage']!=inputs['code_stage']:
        raise ValueError('Final cache and source graph do not join this fresh code producer')
    code=stages['code']['result'];router=stages['router']['result']
    for result,spec,names in ((code,specs['code'],('p1_code_fit_stage_v3','p1_training_clock_v1','p1_clock_math_v1')),
                         (router,specs['router'],('p1_fit_stages_v2','p1_training_clock_v1','p1_clock_math_v1'))):
        if any(result['identity']['implementation'].get(name)!=bind(Path(__file__).with_name(name+'.py')) or
               bind(Path(__file__).with_name(name+'.py')) not in spec['sources'] for name in names):
            raise ValueError('Unclipped producer implementation identity differs')
    if (router['identity']['cache_stage']!=inputs['cache'] or router['identity']['feature_cache']!=cache_binding or
        nested['cache']['code_successful_updates']!=81920):raise ValueError('Router did not consume this final paired cache')
    code_final,code_exports=authenticate_exports(inputs['code_stage'],code,registration,'code',cache_binding,cache,inputs['graph'],role)
    for arm,record in code_final.items():
        if nested['cache']['models'][arm]!=record or cache['model_bindings'][arm]!=record['model']:
            raise ValueError('Training cache does not use the exact selected producer final export')
        checked(cache['features'][arm]['array'])
    _,router_exports=authenticate_exports(inputs['router_stage'],router,registration,'router',cache_binding,cache,inputs['graph'],role)
    supervisors={name:dict(wall_seconds=receipt['wall_seconds'],
        publication_wait_seconds=stages[name]['input_resolution']['publication_wait_seconds']) for name,receipt in receipts.items()}
    selected=clock.compose(code,nested['cache'],cache,router,supervisors)
    states={arm:None if value is None else dict(update=value['successful_updates'],
        model=router['models'][arm+'-u'+str(value['successful_updates'])+'.pt']) for arm,value in selected['selected'].items()}
    recheck_inputs(resolution)
    return copy.deepcopy(dict(schema='p1-equal-time-selection-v1',status='complete',selection_status=selected['status'],
        card_registration=registration,router_stage=inputs['router_stage'],states=states,
        selection_before_development_quality=True,selection=selected,producers=dict(inputs),
        producer_receipts={name:witness['producer_receipt'] for name,witness in witnesses.items()},
        export_witnesses=code_exports+router_exports,environment=common,
        producer_costs={name:{key:receipt[key] for key in ('wall_seconds','gpu_stage_seconds','charged_cpu_seconds')} for name,receipt in receipts.items()},
        cost_scope='Four producer subtotal only. These existing receipts are not charged again. This join and its publication have their own supervised charge; inherited dependencies, other card stages and whole program costs remain separate.',
        validity_scope='Exact completed producer/export/clock join and stored pack-digest prefix/chain consistency only; sampled event regeneration/law qualification is separate. A selected state still needs its registered hard-route and serving qualification. Missing/unavailable equal-time evidence does not invalidate a separately qualified final pair.'))
