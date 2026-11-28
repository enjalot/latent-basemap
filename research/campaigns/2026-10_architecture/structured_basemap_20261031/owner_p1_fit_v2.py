"""P1 R1 complete registered fits, independent saved-artifact consumers.

The R4 code/R3 reuse is explicit and requires exact accepted-event replay.
Local branches are independent; their completed full-router validity governs
only their own source-local objectives.
"""
from pathlib import Path
import gc
import json
import os
import sys
import time
import traceback
from .durable_common import bind, checked, read, write, immutable


def inputs(spec):
    scientific=read(checked(spec['scientific']))
    reuse=read(checked(spec['reuse_registration']))
    cached=read(spec['cache_result'])['result']
    if cached['reuse_registration']!=spec['reuse_registration']:
        raise ValueError('Different exact shared producer')
    record=read(checked(cached['features']))
    if record['scientific_registration']!=spec['scientific']:
        raise ValueError('Different R1 feature registration')
    return scientific,reuse,cached,record


def raw_features(record,names,np,torch):
    values={}
    for name in names:
        array=np.load(checked(record['features'][name]['array']),mmap_mode='r',allow_pickle=False)
        values[name]=torch.as_tensor(np.array(array,copy=True),device='cuda:0')
        array._mmap.close()
    return values


def identity(spec,reuse,cached):
    return dict(scientific_registration=spec['scientific'],stage_registration=bind(spec['_path']),
        source_role=read(checked(cached['features']))['training_role'],
        source_graph=reuse['graph'],families=read(checked(reuse['graph']))['arrays']['families'],
        feature_cache=cached['features'],reuse_registration=spec['reuse_registration'],
        implementation=spec['sources'],precision='FP32 no AMP/TF32; unchanged registered event/optimizer/loss law.')


def retain_head_coordinates(out,models,features,torch,np,updates):
    from .p1_training import atomic_torch_save
    from .owner_r4_assets_v1 import save_array
    result={}
    for arm,model in models.items():
        folder=out/'retained'/arm;folder.mkdir(exist_ok=True)
        model.eval()
        with torch.no_grad():
            sample=features[arm][:32]
            value=model(sample) if hasattr(model,'affine') else model(sample,torch.zeros(32,dtype=torch.int64,device=sample.device))
        result[arm]=save_array(folder/f'training32-u{updates}.npy',value.cpu().numpy())
        model.train()
    return result


def router(spec,out,np,torch):
    from . import p1_components as components,p1_assets as assets,owner_p1_routing_v1 as routing
    from .owner_r4_worker_v2 import fit_class
    scientific,reuse,cached,record=inputs(spec)
    class ProjectedRouter(components.AffineRouter):
        @torch.no_grad()
        def project_constraints(self):
            weights=self.affine.weight.double();norm=torch.linalg.vector_norm(weights,dim=1,keepdim=True)
            self.affine.weight.copy_((weights*torch.clamp(8/norm.clamp_min(1e-30),max=1)).float())
            self.affine.bias.clamp_(-8,8)
    raw=raw_features(record,('root2','pca32'),np,torch)
    models={};initialization={}
    for arm,name in (('R1','root2'),('R2','pca32')):
        feature=record['features'][name]
        seeds=assets.kmeanspp_no_lloyd(raw[name].cpu().numpy(),np.asarray(feature['mean_fp32'],np.float32),
            feature['vector_rms_fp32'],charts=16,seed=8675309)
        model=ProjectedRouter(2 if name=='root2' else 32,16).to('cuda:0')
        model.set_normalization(torch.as_tensor(feature['mean_fp32'],device='cuda:0'),feature['vector_rms_fp32'])
        model.set_centers(torch.as_tensor(seeds['centers'],device='cuda:0'))
        models[arm]=model;initialization[arm]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in seeds.items()}
    immutable(out/'retained/initialization.json',initialization)
    stream=routing.global_stream(reuse['graph'],'cuda:0','router')
    tape=checked(spec['replay_tape'])
    if bind(tape)['sha256']!=reuse['router3']['accepted_tape_sha256']:
        raise ValueError('Full frozen R3 event tape differs')
    mapped={'R1':raw['root2'],'R2':raw['pca32']}
    constructors={arm:dict(kind='p1_affine_router',dimension=2 if arm=='R1' else 32,charts=16,
        feature='root2' if arm=='R1' else 'pca32') for arm in models}
    trainer=fit_class(torch)(models,mapped,stream,'router',identity(spec,reuse,cached),constructors,
        out/'retained/fit',replay_digest_path=tape)
    result=trainer.run(81920)
    immutable(out/'retained/training-complete.json',result)
    if result['status']!='complete':raise InterruptedError('Router safely checkpointed before full horizon')
    if result['accepted_tape_sha256']!=reuse['router3']['accepted_tape_sha256'] or result['event_hash_chain']!=reuse['router3']['event_hash_chain']:
        raise ValueError('Fresh router event replay differs; retain completed R1/R2 fits, repair comparison')
    coordinates=retain_head_coordinates(out,models,mapped,torch,np,81920)
    for arm in models:os.link(out/f'retained/fit/{arm}-u81920.pt',out/f'retained/{arm}/model.pt')
    return dict(fit=result,exports={p.name:bind(p) for p in (out/'retained/fit').glob('R*-u*.pt')},
        training_coordinates=coordinates,R3_exact_replay_qualified=True,R3=reuse['router3'],
        next='Full-support router qualification and independent local branches.')


def initialization(spec,out,np,torch):
    from . import p1_root_initialization_v1 as initial,p1_components as components
    scientific,reuse,cached,record=inputs(spec)
    raw=raw_features(record,('root2','pca32','learned32'),np,torch)
    root=record['features']['root2']
    normalization=dict(mean=torch.tensor(root['mean_fp32'],device='cuda:0',dtype=torch.float32),
        vector_rms=torch.tensor(root['vector_rms_fp32'],device='cuda:0',dtype=torch.float32))
    graph=read(checked(reuse['graph']))
    ident=dict(training_role=record['training_role'],families=graph['arrays']['families'],parent=scientific['root'],
        pca_features=record['features']['pca32']['array'],learned_features=record['features']['learned32']['array'],
        root_features=root['array'],normalization={k:components.tensor_digest(v) for k,v in normalization.items()},implementation=spec['sources'])
    models,result=initial.initialize({k:raw[k] for k in ('pca32','learned32')},raw['root2'],normalization,ident,out/'retained/initialization')
    coordinates=retain_head_coordinates(out,models,raw,torch,np,1024)
    return dict(initialization=result,identity=ident,coordinates=coordinates,
        checkpoints={str(u):bind(out/'retained/initialization'/f'initialization-u{u}.pt') for u in (0,512,1024)},
        accepted_rows=bind(out/'retained/initialization/accepted-row-batches.sha256'))


def routes(spec,out,np,torch):
    from . import p1_components as components,owner_p1_routing_v1 as routing
    scientific,reuse,cached,record=inputs(spec)
    completed=read(spec['router_result'])['result']
    if not completed['R3_exact_replay_qualified']:raise ValueError('R3 full event replay missing')
    records={}
    for arm,name in (('R1','root2'),('R2','pca32')):
        for u in (40960,81920):
            binding=completed['exports'][f'{arm}-u{u}.pt']
            saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            model=components.AffineRouter(2 if name=='root2' else 32,16).to('cuda:0')
            model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
            directory=out/'retained'/f'{arm}-u{u}'
            value=routing.qualify_router(model,binding,cached['features'],name,reuse['graph'],directory)
            records[f'{arm}-u{u}']=dict(qualification=bind(directory/'complete.json'),
                hard_route_qualified=value['hard_route_qualified'],counts=value['counts'])
            del model,saved;gc.collect()
    inherited=read(checked(spec['R3_routes']))['result']
    for u,label in ((40960,'half'),(81920,'full')):
        binding=inherited['router_qualification']['router32-'+label]
        value=read(checked(binding))
        if value['model']!=reuse['router3']['exports'][str(u)] or value['graph']!=reuse['graph']:
            raise ValueError('Reused R3 route state differs')
        old=read(checked(value['feature_cache']))['features']['learned32']
        if old!=record['features']['learned32']:raise ValueError('Reused raw learned feature/normalization differs')
        records[f'R3-u{u}']=dict(qualification=binding,hard_route_qualified=value['hard_route_qualified'],counts=value['counts'],reuse=True)
    return dict(routes=records,scope='Only full-checkpoint validity gates its own local branch; half checkpoints are diagnostics.')


def local_assets(spec,out,np,torch):
    from .owner_p1_routing_v1 import prepare_local
    scientific,reuse,cached,record=inputs(spec)
    arm=spec['router_arm']
    if spec.get('original_R3_routes'):
        if arm!='R3':raise ValueError('Only the fixed original R3 route can be prepared early')
        original=read(checked(spec['original_R3_routes']))['result']
        binding=original['router_qualification']['router32-full'];qualified=read(checked(binding))
        if qualified['model']!=reuse['router3']['exports']['81920'] or qualified['graph']!=reuse['graph']:
            raise ValueError('Different original R3 state')
        route=dict(qualification=binding,hard_route_qualified=qualified['hard_route_qualified'])
    else:
        routes=read(spec['routes_result'])['result']['routes']
        route=routes[arm+'-u81920']
    if not route['hard_route_qualified']:
        return dict(status='ineligible_full_router',router=arm,qualification=route['qualification'],scientific_scope='Only this local branch cannot define the registered valid view; independent branches remain open.')
    result=prepare_local(reuse['graph'],route['qualification'],out/'retained/local')
    return dict(status='complete',router=arm,local=bind(out/'retained/local/complete.json'),preparation=result,
        head_fit_condition='Fresh R1/R2 full replay and matched R3 route must qualify before using this early CPU preparation in a head fit.')


def local_fit(spec,out,np,torch):
    from . import p1_root_initialization_v1 as initial,p1_components as components,owner_p1_routing_v1 as routing
    from .owner_r4_worker_v2 import fit_class
    scientific,reuse,cached,record=inputs(spec)
    assets=read(spec['local_result'])['result']
    if assets['status']!='complete':
        return dict(status='ineligible_full_router',router=spec['router_arm'],scientific_rejection=False)
    route=read(spec['routes_result'])['result']['routes'][spec['router_arm']+'-u81920']
    local=read(checked(assets['local']))
    if not route['hard_route_qualified'] or local['router']!=route['qualification']:
        raise ValueError('Local event law is not the exact qualified full router after replay')
    init=read(spec['initialization_result'])['result'];saved=torch.load(checked(init['checkpoints']['1024']),map_location='cpu',weights_only=False)
    if saved['successful_updates']!=1024 or saved['identity']!=init['identity']:raise ValueError('Incomplete/wrong paired root initializer')
    constants={name:components.LocalDecoder(False).to('cuda:0') for name in ('pca32','learned32')}
    for name,model in constants.items():model.load_state_dict(saved['models'][name])
    all_heads=initial.clone_four_heads(constants)
    mapping={'H1':'pca32','H2':'learned32'} if spec['router_arm']=='R2' else {'H3':'learned32','H4':'learned32'}
    models={arm:all_heads[arm] for arm in mapping};raw=raw_features(record,set(mapping.values()),np,torch)
    mapped={arm:raw[name] for arm,name in mapping.items()}
    stream=routing.local_stream(reuse['graph'],assets['local'],'cuda:0')
    ident=dict(identity(spec,reuse,cached),initialization=bind(spec['initialization_result']),local_assets=assets['local'],arm_features=mapping)
    constructors={arm:dict(kind='p1_local_decoder',conditioned=arm!='H4',charts=16) for arm in models}
    trainer=fit_class(torch)(models,mapped,stream,'local',ident,constructors,out/'retained/fit')
    result=trainer.run(81920);immutable(out/'retained/training-complete.json',result)
    if result['status']!='complete':raise InterruptedError('Local fit safely checkpointed before full horizon')
    coordinates=retain_head_coordinates(out,models,mapped,torch,np,81920)
    for arm in models:os.link(out/f'retained/fit/{arm}-u81920.pt',out/f'retained/{arm}/model.pt')
    positive=stream.graph.positive_rows
    exposure=dict(positive_degree_incidences=len(positive),visited_positive_anchors=int((stream.anchor_counts[positive]>0).sum()),
        source_positive_rows=int((stream.source_positive_counts>0).sum()),distinct_directed_edges=int((stream.edge_counts>0).sum()),
        positive_endpoint_incidences=int((stream.positive_endpoint_incidence_counts>0).sum()),
        chart_positive_counts=stream.chart_positive_counts.tolist(),chart_negative_counts=stream.chart_negative_counts.tolist(),
        chart_empty_negative_counts=stream.chart_empty_negative_counts.tolist(),empty_negative_events=stream.empty_negative_events,
        negative_attempts=stream.negative_attempts)
    return dict(fit=result,exposure=exposure,exports={p.name:bind(p) for p in (out/'retained/fit').glob('H*-u*.pt')},
        coordinates=coordinates,next='Canonical fixed local maps, complete profiles and own-code diagnostic; no shared-learned-scale claim.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);spec['_path']=path;out=Path(spec['output'])
    (out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
