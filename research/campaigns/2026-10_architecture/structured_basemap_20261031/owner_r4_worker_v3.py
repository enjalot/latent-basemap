"""Run the frozen R4 fits; saved outputs decouple later scoring from training."""
from pathlib import Path
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

from .durable_common import bind, checked, read, write, immutable


def environment(gpu):
    from .p1_pipeline_v1 import numerical_environment, clamp_known_import_effects
    np, torch = numerical_environment(dict(gpu=gpu, device_gib=4))
    guard, _ = clamp_known_import_effects()
    return np, torch, guard


def inputs(spec):
    scientific = read(checked(spec['scientific']))
    from .sources import Source
    source = Source(scientific['p1_source_identity']['dataset'])
    from .p1_pipeline_v1 import clamp_known_import_effects
    guard, _ = clamp_known_import_effects()
    return scientific, source, guard


def graph(spec, out, np, torch):
    from . import owner_r4_assets_v1 as assets
    scientific, source, guard = inputs(spec)
    try:
        result = assets.prepare(source, scientific['p1_source_identity'], out/'scratch/graph')
        return dict(graph=bind(out/'scratch/graph/complete.json'), preparation=result['timing'])
    finally:
        source.close()


def fit_class(torch):
    from .owner_p1_training_v1 import PairedFit

    class PersistentFit(PairedFit):
        def checkpoint(self, label='latest'):
            super().checkpoint(label)
            write(self.output/'progress.json', dict(successful_updates=self.stream.successful_updates,
                required_updates=81920, stage=self.stage, elapsed_seconds=self.attributable_seconds,
                last_loss={k:v['last_loss'] for k,v in self.statistics.items()}, pid=os.getpid()))
            print(json.dumps(read(self.output/'progress.json')), flush=True)
    return PersistentFit


def identity(spec, scientific, graph_binding, producer):
    return dict(scientific_registration=spec['scientific'], stage_registration=bind(spec['_path']),
        source_role=read(checked(scientific['p1_source_identity']['roles']))['records']['train_A_1000000'],
        source_graph=graph_binding, families=producer['arrays']['families'],
        implementation=spec['sources'], precision='FP32, no autocast/TF32; unchanged paired event and optimizer law.')


def code(spec, out, np, torch):
    from . import owner_r4_assets_v1 as assets, p1_components as components
    from . import p1_routing_assets_v1 as routing, source_storage_v1 as storage
    from .owner_p1_training_v1 import atomic_torch_save
    scientific, source, guard = inputs(spec)
    graph_binding = read(spec['graph_result'])['result']['graph']
    producer, arrays = assets.load(graph_binding)
    del arrays
    begun = time.monotonic()
    try:
        role, _, _ = assets.authenticate(source, scientific['p1_source_identity'])
        resident, storage_record = storage.materialize_exact(role, 'cuda:0',
            identity=scientific['p1_source_identity'],
            expected_canonical_sha256=producer['canonical_input_sha256'],
            chunk_rows=20000 if source.ds=='monet' else 4096)
        immutable(out/'retained/source-storage.json', storage_record)
        stream = routing.global_stream(graph_binding, 'cuda:0', 'code')
        models={};construction={}
        for d in (2,32):
            torch.cuda.synchronize();t=time.monotonic();models[f'learned{d}']=components.Code(d,1729).to('cuda:0');torch.cuda.synchronize();construction[f'learned{d}']=time.monotonic()-t
        atomic_torch_save(out/'retained/coupled-initializers.pt', {k:v.initializer() for k,v in models.items()})
        constructors = {k:dict(kind='p1_code', dimension=v.dimension, seed=1729) for k,v in models.items()}
        fit = fit_class(torch)(models, {k:resident for k in models}, stream, 'code',
            identity(spec,scientific,graph_binding,producer), constructors, out/'retained/fit')
        preparation = time.monotonic()-begun
        result = fit.run(81920)
        if result['status']!='complete':
            raise InterruptedError('Fit checkpointed before full horizon; resume from retained state.')
        for name in models:
            folder = out/'retained'/name
            folder.mkdir()
            os.link(out/f'retained/fit/{name}-u81920.pt',folder/'model.pt')
        positive = stream.graph.positive_rows
        exposure = dict(positive_degree_rows=len(positive),
            visited_positive_anchors=int((stream.anchor_counts[positive]>0).sum()),
            source_rows_with_positive_endpoint=int((stream.source_positive_counts>0).sum()),
            distinct_directed_edges_visited=int((stream.edge_counts>0).sum()),
            directed_edges=len(stream.edge_counts),negative_attempts=stream.negative_attempts,
            empty_negative_events=stream.empty_negative_events)
        return dict(fit=result,preparation_seconds=preparation,model_construction_seconds=construction,exposure=exposure,
            exports={p.name:bind(p) for p in (out/'retained/fit').glob('learned*-u*.pt')},
            latest=bind(out/'retained/fit/latest.pt'),graph=graph_binding,
            scientific_comparison_complete=False, next='Persist coordinate caches and train the two frozen-code routers.')
    finally:
        source.close()


def cache(spec, out, np, torch):
    from . import p1_components as components, p1_features_v2 as features, p1_assets
    scientific, source, guard = inputs(spec)
    completed = read(spec['code_result'])['result']
    if completed['fit']['successful_updates']!=81920:
        raise ValueError('Frozen full code horizon required')
    models = {}
    model_load_seconds={}
    reused=read(spec['reuse_cache_result'])['result'] if spec.get('reuse_cache_result') else None
    for u in (() if reused else (40960,81920)):
        for d in (2,32):
            name=f'learned{d}-u{u}'
            loading=time.monotonic()
            saved=torch.load(checked(completed['exports'][name+'.pt']),map_location='cpu',weights_only=False)
            model=components.Code(d,1729).to('cuda:0')
            model.load_state_dict(saved['model']);model.eval();models[name]=model
            model_load_seconds[name]=time.monotonic()-loading
    # The fixed2D parent is used only for the registered displayed map and R0 cohorts.
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    from .p1_pipeline_v1 import clamp_known_import_effects
    root_saved=torch.load(checked(scientific['root']),map_location='cpu',weights_only=False)
    if root_saved['input_dim']!=768 or root_saved['hidden_dim']!=1024 or root_saved['n_components']!=2:
        raise ValueError('Exact registered small2D parent required')
    parent=ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75).to('cuda:0')
    parent.load_state_dict(root_saved['model_state_dict']);parent.eval();parent.dimension=2
    models['root2']=parent
    extra_guard,_=clamp_known_import_effects()
    result={}; training_hash=None;canonical={};role_records={};projection_seconds={}
    components=np.load(checked(scientific['p1_source_identity']['components']),mmap_mode='r',allow_pickle=False)
    begun=time.monotonic()
    try:
        for role_name, count in [('train_A_1000000',1000000),('reference_clean',1000000),('dev',2048),('fitted_A',512)]:
            role=source.role(role_name,count); directory=out/'retained'/role_name;directory.mkdir()
            maps={name:np.lib.format.open_memmap(directory/(name+'.npy'),mode='w+',dtype=np.float32,
                shape=(count,model.dimension)) for name,model in models.items()}
            raw_path=out/'scratch'/(role_name+'-canonical.npy')
            canonical_array=np.lib.format.open_memmap(raw_path,mode='w+',dtype=np.float32,shape=(count,768))
            projection_seconds[role_name]={name:0. for name in models}
            from .owner_r4_assets_v1 import save_array
            role_records[role_name]=dict(parent=source.roles['records'][role_name],rows=count,
                ids=save_array(directory/'ids.npy',np.asarray(role.ids,np.int64)),
                families=save_array(directory/'families.npy',np.asarray(components[role.rows],np.int64)))
            digest=hashlib.sha256(); chunk=20000 if source.ds=='monet' else 4096
            order=np.argsort(role.rows,kind='stable') if source.ds=='monet' else np.arange(count)
            for lower in range(0,count,chunk):
                upper=min(lower+chunk,count);positions=order[lower:upper];values=np.ascontiguousarray(role[positions])
                canonical_array[positions]=values
                for first in range(0,len(values),4096):
                    last=min(first+4096,len(values))
                    for name,model in models.items():
                        t=time.monotonic()
                        maps[name][positions[first:last]]=features.model_block(model,values[first:last],model.dimension)
                        projection_seconds[role_name][name]+=time.monotonic()-t
            canonical_array.flush()
            for first in range(0,count,4096):
                digest.update(memoryview(np.ascontiguousarray(canonical_array[first:first+4096])).cast('B'))
            canonical_array._mmap.close()
            canonical[role_name]=dict(**bind(raw_path),canonical_bytes_sha256=digest.hexdigest(),shape=[count,768],dtype='float32')
            result[role_name]=dict(reused['coordinates'][role_name]) if reused else {}
            for name,array in maps.items():
                array.flush(); path=directory/(name+'.npy')
                result[role_name][name]=dict(**bind(path),shape=list(array.shape),dtype='float32',logical_bytes=array.nbytes)
                array._mmap.close()
            if role_name=='train_A_1000000':training_hash=digest.hexdigest()
            print('Coordinates saved:',role_name,flush=True)
            write(out/'cache-progress.json',dict(last_complete_role=role_name,elapsed_seconds=time.monotonic()-begun,source_read_seconds=source.read_seconds,source_pca_seconds=source.pca_seconds,construction_order='stable physical source rows; scatter to original registered role order'))
        producer=read(checked(completed['graph']))
        if training_hash!=producer['canonical_input_sha256']:
            raise ValueError('Training projection source differs from original source graph')
        if reused:
            return dict(features=reused['features'],coordinates=result,
                reused_cache=bind(spec['reuse_cache_result']),code_result=bind(spec['code_result']),canonical=canonical,roles=role_records,
                preparation=dict(model_load_seconds=model_load_seconds,projection_seconds=projection_seconds),elapsed_seconds=time.monotonic()-begun,
                qualification='Canonical source and fixed parent supplement; learned maps reused byte-identically from prior cache.')
        records={}
        for d in (2,32):
            name=f'learned{d}'; b=result['train_A_1000000'][name+'-u81920']
            values=np.load(checked(b),mmap_mode='r',allow_pickle=False)
            normalizing=time.monotonic();norm=p1_assets.vector_normalization(values); values._mmap.close()
            records[name]=dict(array=b,mean_fp64=norm['mean_fp64'].tolist(),vector_rms_fp64=norm['vector_rms_fp64'],
                mean_fp32=norm['mean_fp32'].tolist(),vector_rms_fp32=float(norm['vector_rms_fp32']),normalization_seconds=time.monotonic()-normalizing)
        feature_record=dict(schema='p1-training-features-v1',status='complete',policy=features.POLICY,
            scientific_registration=spec['scientific'],purpose='r4_codes',features=records,
            training_role=source.roles['records']['train_A_1000000'],source_roles=bind(source.role_path),
            canonical_source_sha256=training_hash, model_bindings=completed['exports'])
        immutable(out/'retained/features.json',feature_record)
        return dict(features=bind(out/'retained/features.json'),coordinates=result,
            code_result=bind(spec['code_result']),canonical=canonical,roles=role_records,
            preparation=dict(model_load_seconds=model_load_seconds,projection_seconds=projection_seconds),elapsed_seconds=time.monotonic()-begun,
            qualification='Canonical output shape/finite/source checks; placement invariance and scoring remain separate.')
    finally:
        source.close()


def router(spec, out, np, torch):
    from . import p1_components as components, p1_assets as assets, owner_r4_assets_v1 as graph_assets
    from . import owner_p1_routing_v1 as routing
    scientific=read(checked(spec['scientific'])); cached=read(spec['cache_result'])['result']
    graph_binding=read(spec['code_result'])['result']['graph']; producer,_=graph_assets.load(graph_binding)
    cache_binding=cached['features']; feature_record=read(checked(cache_binding))

    class ProjectedRouter(components.AffineRouter):
        @torch.no_grad()
        def project_constraints(self):
            weight=self.affine.weight.double()
            norm=torch.linalg.vector_norm(weight,dim=1,keepdim=True)
            self.affine.weight.copy_((weight*torch.clamp(8/norm.clamp_min(1e-30),max=1)).float())
            self.affine.bias.clamp_(-8,8)

    models={};features={};initialization={};arm_preparation={};begun=time.monotonic()
    for d in (2,32):
        torch.cuda.synchronize();arm_started=time.monotonic()
        name=f'router{d}';record=feature_record['features'][f'learned{d}']
        values=np.load(checked(record['array']),mmap_mode='r',allow_pickle=False)
        seeds=assets.kmeanspp_no_lloyd(values,np.asarray(record['mean_fp32'],np.float32),
            record['vector_rms_fp32'],charts=16,seed=8675309)
        model=ProjectedRouter(d,16).to('cuda:0')
        model.set_normalization(torch.as_tensor(record['mean_fp32'],device='cuda:0'),record['vector_rms_fp32'])
        model.set_centers(torch.as_tensor(seeds['centers'],device='cuda:0'))
        features[name]=torch.as_tensor(np.array(values,copy=True),device='cuda:0');values._mmap.close()
        models[name]=model
        initialization[name]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in seeds.items()}
        torch.cuda.synchronize();arm_preparation[name]=time.monotonic()-arm_started
    immutable(out/'retained/initialization.json',initialization)
    stream=routing.global_stream(graph_binding,'cuda:0','router')
    ident=identity(spec,scientific,graph_binding,producer);ident['feature_cache']=cache_binding
    constructors={f'router{d}':dict(kind='p1_affine_router',dimension=d,charts=16,feature=f'learned{d}') for d in (2,32)}
    fit=fit_class(torch)(models,features,stream,'router',ident,constructors,out/'retained/fit')
    preparation=time.monotonic()-begun; result=fit.run(81920)
    if result['status']!='complete':raise InterruptedError('Router checkpointed; full horizon remains incomplete')
    # Persist the fit result before any consumer check. A check can be repaired
    # without discarding or repeating these completed optimization steps.
    immutable(out/'retained/training-complete.json',dict(fit=result,preparation_seconds=preparation))
    for name in models:
        folder=out/'retained'/name;folder.mkdir();os.link(out/f'retained/fit/{name}-u81920.pt',folder/'model.pt')
    return dict(fit=result,preparation_seconds=preparation,arm_preparation_seconds=arm_preparation,
        exports={p.name:bind(p) for p in (out/'retained/fit').glob('router*-u*.pt')},
        cache=cache_binding,graph=graph_binding,scientific_comparison_complete=False,
        next='Evaluate half/full router loads, select the quality-blind equal-time grid, and score saved maps.')


def main(path):
    spec=read(path);spec['_path']=path;out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    (out/'retained').mkdir(exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    began=time.monotonic()
    try:
        np,torch,guard=environment(spec['gpu'])
        result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',task=spec['id'],result=result,
            elapsed_seconds=time.monotonic()-began,scientific_registration=spec['scientific']))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',task=spec['id'],error_type=type(exc).__name__,error=str(exc),
            traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-began,
            disposition='Implementation incident pending diagnosis; no family rejection. Preserve completed fits.'))
        raise


if __name__=='__main__':
    main(sys.argv[1])
