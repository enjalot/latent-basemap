"""UNADMITTED P1 exact-clock production training stage integration.

Prospective supervised requests and complete measured card admission remain
mandatory. This CLI neither admits itself nor shortens any fit. A failed full
router produces an ineligible permission record, so only its dependent local
branch waits; unrelated routers/architectures do not depend on that permission.
Projection, complete scoring/serving, timing selection and card synthesis are
still separate stages, not established by these training receipts.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
import traceback

from .durable_common import MODULE,bind,checked,immutable,now,read,write
from .architecture_stage_context_v7 import authorize,check_sources,recheck_inputs
from .p1_pipeline_v1 import numerical_environment,clamp_known_import_effects
from .p1_environment_v1 import environment_witness,validate_declaration
from .p1_pipeline_v1 import validate_stage_request as original_validate


OPERATIONS={'graph':False,'roles':False,'pca':False,'code_fit':True,'training_cache':True,
    'router_fit':True,'root_initialization':True,'router_qualification':True,'local_assets':False,'local_fit':True}
ROOT_MODEL={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/model-u650874.pt',
    'sha256':'954727136aea0e689653f389b084ff332e6726b86ebd28984af6e07a208ad7c0'}
ROOT_FIT={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/fit.json',
    'sha256':'9b5537366c92ce0e03e6100d721d607341606f414a6d2b22b4ffcb3443298d2d'}
ROOT_REGISTRATION={'path':'/data2/latent-basemap-research/universality-capacity-20261028/registrations/U2-capacity-support-v1.json',
    'sha256':'78ec53ee7c9e25126e34bf4d02f6f9780d166fffeda81f5805e108f2a1f7ddb0'}
ROUTER_ARMS={'R1':{'R1':'root2','R2':'pca32','R3':'learned32'},'R4_fresh':{'router2':'learned2','router32':'learned32'}}


def validate_request(spec,request,root,destination):
    """Pure metadata before resolver hashes any large data/dependency."""
    validate_declaration(spec)
    if destination!=root/'stage.json' or any(Path(p)!=destination and Path(p).is_relative_to(destination) for p in spec['outputs']):
        raise ValueError('The fixed stage result cannot collide with declared outputs')
    operation=request['operation']
    if spec['gpu']!=OPERATIONS[operation]:raise ValueError('Operation resource class differs')
    if operation in ('graph','roles','pca','code_fit'):
        original_validate(spec,request,root,destination);return
    if request['kind']!='production':raise ValueError('Expanded adapters consume completed production producers only')
    scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity'];purpose=scientific['code_purpose']
    keys={'dataset','role_name','roles','source_manifest','family_closure','components','graph','edge_manifest','edge_archive'}
    if (scientific.get('status')!='registered' or purpose not in ROUTER_ARMS or set(identity)!=keys or
        identity['dataset']!='openalex' or identity['role_name']!='train_A_1000000' or
        request['data_inputs']!={key:identity[key] for key in keys-{'dataset','role_name'}}):
        raise ValueError('Exact registered OpenAlex1M scientific/source policy required')
    parameters=request['parameters'];expected=set();inherited={}
    if operation=='training_cache':
        if set(parameters)!={'purpose','code_update'} or type(parameters['code_update']) is not int:
            raise ValueError('Explicit cache purpose and exact code state required')
        if purpose=='R1':
            if parameters!={'purpose':'p1_full','code_update':81920}:raise ValueError('P1 needs final code/PCA/root cache')
            expected={'graph','code_stage','pca'}
            inherited={'root_model':ROOT_MODEL,'root_fit':ROOT_FIT,'root_registration':ROOT_REGISTRATION}
        else:
            if parameters['purpose']!='r4_codes' or parameters['code_update'] not in (40960,81920):
                raise ValueError('Fresh R4 cache requires explicitly bound half/full paired codes')
            expected={'graph','code_stage'}
    elif operation=='router_fit':
        if parameters!={'purpose':purpose,'updates':81920}:raise ValueError('Exact full router arm roster required')
        expected={'graph','cache_stage'}
    elif operation=='root_initialization':
        if purpose!='R1' or parameters!={'updates_per_arm':1024}:raise ValueError('Both full P1 root initializers required')
        expected={'graph','cache_stage'}
    elif operation=='router_qualification':
        if set(parameters)!={'arm','state'} or parameters['arm'] not in ROUTER_ARMS[purpose] or parameters['state'] not in ('half','full','equal_time'):
            raise ValueError('Exact declared router arm/state required')
        expected={'graph','cache_stage','router_stage'}
        if parameters['state']=='equal_time':
            raise ValueError('Equal-time execution requires a separately reviewed complete timing composer and successor integration')
        if str(root/'local-permission.json') not in spec['outputs'] or str(root/'route/complete.json') not in spec['outputs']:
            raise ValueError('Router qualification and local-branch permission must be terminal-receipt outputs')
    elif operation=='local_assets':
        if purpose!='R1' or parameters!={}:raise ValueError('Fixed P1 local event construction only')
        expected={'graph','route','permission'}
        permission=request['inputs'].get('permission',{})
        if permission.get('producer_dependency',{}).get('status')!='qualified':
            raise ValueError('Frozen qualified permission dependency prevents invalid-branch execution')
    elif operation=='local_fit':
        if purpose!='R1' or set(parameters)!={'router','updates'} or parameters['router'] not in ('R2','R3') or parameters['updates']!=81920:
            raise ValueError('Exact independent R2 or R3 local pair required')
        expected={'graph','cache_stage','initialization_stage','local','route','router_stage'}
    if set(request['inputs'])!=expected|set(inherited):raise ValueError('Unregistered stage dependency roster')
    for name in expected:
        if request['inputs'][name].get('role')!='produced':raise ValueError('New artifact requires its completed exact producer: '+name)
    for name,binding in inherited.items():
        if request['inputs'][name]!={'role':'inherited','artifact':binding}:raise ValueError('Inherited parent binding differs')


def cache_stage(source,scientific,request,inputs,root,device):
    from . import p1_training_cache_stage_v2 as cache
    stage=read(checked(inputs['code_stage']));purpose=scientific['code_purpose'];update=request['parameters']['code_update']
    names=['learned32'] if purpose=='R1' else ['learned2','learned32']
    exports={name:stage['result']['models'][name+'-u'+str(update)+'.pt'] for name in names}
    kwargs={} if purpose!='R1' else dict(root_model=inputs['root_model'],root_fit=inputs['root_fit'],pca=inputs['pca'])
    return cache.prepare(source,scientific['p1_source_identity'],request['card_registration'],inputs['graph'],inputs['code_stage'],
        request['card_registration'],exports,purpose=request['parameters']['purpose'],update=update,device=device,output=root/'cache',**kwargs)


def route_stage(scientific,request,request_binding,inputs,root,device):
    from . import p1_fit_stages_v2 as fits,p1_model_assets_v2 as models,p1_routing_assets_v1 as routing
    arm=request['parameters']['arm'];selection=request['parameters']['state'];purpose=scientific['code_purpose']
    if selection=='equal_time':
        raise ValueError('Equal-time execution is disabled until its complete timing composer is independently reviewed')
    cache_binding,_,_,_=fits.completed_cache(inputs['cache_stage'],inputs['graph'],request['card_registration'],scientific)
    stage=read(checked(inputs['router_stage']));feature=ROUTER_ARMS[purpose][arm]
    if selection=='equal_time':
        selected=read(checked(inputs['selection']))
        if (selected.get('schema')!='p1-equal-time-selection-v1' or selected.get('status')!='complete' or
            selected['card_registration']!=request['card_registration'] or selected['router_stage']!=inputs['router_stage'] or
            selected['selection_before_development_quality'] is not True):
            raise ValueError('Exact completed prospectively specified R4 timing selection required')
        update=selected['states'][arm]['update'];model_binding=selected['states'][arm]['model']
    else:
        update={'half':40960,'full':81920}[selection]
        model_binding=stage['result']['models'][arm+'-u'+str(update)+'.pt']
    model,record=models.stage_model(model_binding,inputs['router_stage'],registration=request['card_registration'],
        constructor=dict(kind='p1_affine_router',dimension=2 if feature in ('root2','learned2') else 32,charts=16,feature=feature),
        arm=arm,update=update,device=device)
    if record['identity']['feature_cache']!=cache_binding:raise ValueError('Router producer feature identity differs')
    result=routing.qualify_router(model,model_binding,cache_binding,feature,inputs['graph'],root/'route')
    eligible=(purpose=='R1' and arm in ('R2','R3') and update==81920 and result['hard_route_qualified'] is True)
    permission=dict(schema='p1-local-branch-permission-v1',status='qualified' if eligible else 'ineligible',
        card_registration=request['card_registration'],request=request_binding,graph=inputs['graph'],
        router_stage=inputs['router_stage'],router=arm,successful_updates=update,
        route=bind(root/'route/complete.json'),feature_cache=cache_binding,
        hard_route_qualified=result['hard_route_qualified'],training_load_alarm_passed=result['training_load_alarm_passed'],
        constraint_qualified=result['constraint_qualified'],
        scope='Only this full R2/R3 local branch may consume a qualified permission. Ineligible state does not stop independent branches or constitute a family-level rejection.')
    immutable(root/'local-permission.json',permission)
    return dict(status='complete',qualification=result,permission=bind(root/'local-permission.json'),model=record,
        state_selection=selection,equal_time_selection=inputs.get('selection'))


def local_assets_stage(request,inputs,root):
    from . import p1_routing_assets_v1 as routing
    permission=read(checked(inputs['permission']))
    if (permission.get('schema')!='p1-local-branch-permission-v1' or permission.get('status')!='qualified' or
        permission['card_registration']!=request['card_registration'] or permission['graph']!=inputs['graph'] or
        permission['route']!=inputs['route'] or permission['router'] not in ('R2','R3') or
        permission['successful_updates']!=81920 or permission['hard_route_qualified'] is not True):
        raise ValueError('Exact qualified full-router local-branch permission required')
    return routing.prepare_local(inputs['graph'],inputs['route'],root/'local')


def run(request_path):
    authorization_started=time.monotonic()
    spec,request,binding,root,destination,inputs,resolution=authorize(request_path,
        entrypoint=MODULE+'.p1_pipeline_v4',operations=OPERATIONS,validate_request=validate_request)
    authorization_ended=time.monotonic()
    operation=request['operation'];scientific=read(checked(request['card_registration']));identity=scientific['p1_source_identity']
    began=time.monotonic();source=None;environment={};restored=[]
    timing=dict(authorization_seconds=authorization_ended-authorization_started,
        publication_wait_seconds=resolution['publication_wait_seconds'],
        authorization_scope='Complete authorization call: metadata/source checks, live producer/receipt and inherited-data authentication, before numerical imports. Publication wait is measured separately in input_resolution and included in this authorization interval; subtract it for availability-time comparisons. No queue wait is inside the child.',
        post_authorization_metadata_seconds=began-authorization_ended)
    root.mkdir(parents=True)
    try:
        write(destination,dict(schema='p1-supervised-stage-v1',status='running',request=binding,input_resolution=resolution,started_utc=now()))
        np,torch=numerical_environment(spec)
        from .sources import Source
        from . import p1_source_assets_v1 as graph,p1_roles_v1 as roles,p1_features_v2 as features
        from . import p1_code_fit_stage_v3 as code,p1_fit_stages_v2 as fits,p1_training_cache_stage_v2
        from . import p1_model_assets_v2,p1_routing_assets_v1,source_storage_v1,source_storage_stream_v1
        guard,changes=clamp_known_import_effects();restored.append(dict(stage='adapter_imports',restored=changes))
        environment['after_imports']=environment_witness(spec,np,torch);features.validate_environment()
        check_sources(spec,request);source=Source('openalex')
        source_guard,changes=clamp_known_import_effects();restored.append(dict(stage='source_constructor',restored=changes))
        environment['before_stage']=environment_witness(spec,np,torch);features.validate_environment()
        device='cuda:0' if spec['gpu'] else 'cpu'
        if spec['gpu']:torch.cuda.synchronize()
        call_started=time.monotonic();timing['wrapper_before_call_seconds']=call_started-began
        if operation=='graph':result=graph.prepare(source,identity,root/'graph')
        elif operation=='roles':result=roles.prepare(source,identity,request['card_registration'],root/'roles')
        elif operation=='pca':
            role,_,_=graph.authenticate(source,identity)
            result=features.fit_pca(role,source.roles['records']['train_A_1000000'],request['card_registration'],root/'pca')
        elif operation=='code_fit':result=code.code_fit(source,identity,request,binding,inputs,root,torch,np)
        elif operation=='training_cache':result=cache_stage(source,scientific,request,inputs,root,device)
        elif operation=='router_fit':result=fits.router_fit(request,binding,inputs['graph'],inputs['cache_stage'],root/'router',device=device)
        elif operation=='root_initialization':result=fits.root_initialization(request,binding,inputs['graph'],inputs['cache_stage'],root/'root-initialization',device=device)
        elif operation=='router_qualification':result=route_stage(scientific,request,binding,inputs,root,device)
        elif operation=='local_assets':result=local_assets_stage(request,inputs,root)
        elif operation=='local_fit':
            result=fits.local_fit(request,binding,inputs['graph'],inputs['cache_stage'],inputs['initialization_stage'],
                inputs['local'],inputs['route'],inputs['router_stage'],root/'local-fit',device=device)
        else:raise AssertionError('Unregistered operation')
        if spec['gpu']:torch.cuda.synchronize()
        call_ended=time.monotonic();timing['adapter_call_seconds']=call_ended-call_started
        source.close();source=None
        features.validate_environment();check_sources(spec,request);recheck_inputs(resolution)
        environment['after_stage']=environment_witness(spec,np,torch)
        timing['wrapper_after_call_before_receipt_seconds']=time.monotonic()-call_ended
        write(destination,dict(schema='p1-supervised-stage-v1',status='complete',operation=operation,request=binding,
            card_registration=request['card_registration'],mode=request['kind'],result=result,input_resolution=resolution,
            environment=environment,known_import_environment_restored=restored,timing=timing,
            elapsed_before_receipt_seconds=time.monotonic()-began,completed_utc=now(),
            scope='One completed stage; exact terminal supervisor outputs/costs, full scoring/serving and complete-card review remain separate.'))
    except BaseException as error:
        write(destination,dict(schema='p1-supervised-stage-v1',status='failed',operation=operation,request=binding,
            mode=request['kind'],input_resolution=resolution,environment=environment,known_import_environment_restored=restored,
            timing=timing,error_type=type(error).__name__,error=str(error)[:8000],traceback=traceback.format_exc()[-16000:],
            elapsed_before_receipt_seconds=time.monotonic()-began,failed_utc=now(),
            continuation='No automatic retry; preserve safe state and register an exact reviewed continuation.'))
        raise
    finally:
        if source is not None:source.close()


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python -B -m '+MODULE+'.p1_pipeline_v4 REQUEST.json')
    run(sys.argv[1])
