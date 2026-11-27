"""M2 canonical singleton parent placement and a bounded complete-path probe.

Graph batching repeats independent singleton calls. It does not replace their
matrix-vector arithmetic with a larger GEMM. All saved features are qualified
against ordinary eager singleton inference before production use.
"""
from pathlib import Path
import gc
import sys
import time
import traceback

from .durable_common import bind, checked, read, write


def parents(science, torch):
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    from .p1_pipeline_v1 import clamp_known_import_effects
    result={}
    for name, dimension in [('f0_2',2), ('g16',16)]:
        binding=science['parents'][name]['reported_final_model']
        saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
        if saved['input_dim']!=768 or saved['hidden_dim']!=1024 or saved['n_components']!=dimension:
            raise ValueError('Registered M2 parent constructor differs')
        model=ResidualBottleneckMLP(768,1024,dimension,num_layers=3,neck_fraction=.75)
        model.load_state_dict(saved['model_state_dict'])
        result[name]=model.to('cuda:0').eval().requires_grad_(False)
    guard,_=clamp_known_import_effects()
    return result


class SingletonGraph:
    def __init__(self, models, torch, batch=64):
        self.torch=torch;self.batch=batch
        self.x=torch.zeros((batch,768),dtype=torch.float32,device='cuda:0')
        self.y={name:torch.empty((batch,dimension),dtype=torch.float32,device='cuda:0') for name,dimension in [('f0_2',2),('g16',16)]}
        def body():
            for row in range(batch):
                for name,model in models.items():
                    self.y[name][row:row+1].copy_(model(self.x[row:row+1]))
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),torch.no_grad():
            for _ in range(3):body()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.graph):body()
        torch.cuda.synchronize()

    def __call__(self, values, np):
        if len(values)>self.batch or values.shape[1:]!=(768,) or values.dtype!=np.float32:
            raise ValueError('M2 canonical source block required')
        self.x.zero_();self.x[:len(values)].copy_(self.torch.as_tensor(np.ascontiguousarray(values),device='cuda:0'))
        self.graph.replay()
        result={name:value[:len(values)].cpu().numpy().copy() for name,value in self.y.items()}
        if any(not np.isfinite(v).all() for v in result.values()):raise FloatingPointError('Nonfinite parent output')
        return result


def role_input(role, np):
    raw=np.load(checked(role['canonical_parent']),mmap_mode='r',allow_pickle=False)
    positions=np.load(checked(role['positions']),allow_pickle=False) if role.get('positions') else None
    return raw,positions


def run(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    science=read(checked(spec['scientific']));data=read(spec['source_result'])['result']
    begun=time.monotonic();models=parents(science,torch);load_seconds=time.monotonic()-begun
    raw,order=role_input(data['roles']['train'],np);cal,_=role_input(data['roles']['calibration'],np)
    panel=np.concatenate((np.asarray(raw[order[:128]]),np.asarray(cal[:128])))
    eager={name:[] for name in models}
    started=time.monotonic()
    with torch.no_grad():
        for row in panel:
            x=torch.as_tensor(row[None,:].copy(),device='cuda:0')
            for name,model in models.items():eager[name].append(model(x).cpu().numpy())
    eager={name:np.concatenate(value) for name,value in eager.items()};eager_seconds=time.monotonic()-started
    started=time.monotonic();canonical=SingletonGraph(models,torch);capture_seconds=time.monotonic()-started
    projected={name:[] for name in models}
    for first in range(0,len(panel),64):
        result=canonical(panel[first:first+64],np)
        for name in models:projected[name].append(result[name])
    projected={name:np.concatenate(value) for name,value in projected.items()}
    parity={name:dict(graph=np.array_equal(projected[name].view(np.uint32),eager[name].view(np.uint32))) for name in models}
    for name in models:
        parity[name]['singleton']=np.array_equal(canonical(panel[:1],np)[name],eager[name][:1])
        parity[name]['reverse']=np.array_equal(canonical(panel[:64][::-1].copy(),np)[name][::-1],eager[name][:64])
        index=np.array([0,7,0,63,128,255,129,255])
        parity[name]['mixed_duplicate']=np.array_equal(canonical(panel[index],np)[name],eager[name][index])
    # A failed arithmetic shortcut does not define a new release.
    if not all(all(v.values()) for v in parity.values()):
        raise ValueError('Independent singleton CUDA graph must reproduce ordinary singleton parent bits')
    raw._mmap.close();cal._mmap.close()
    saved={name:save_array(out/'retained'/f'panel-{name}.npy',value) for name,value in eager.items()}
    measured={};features={}
    if spec.get('operation')=='parents-full':
        selected=list(data['roles'])
    else:selected=['train','reference','query','calibration']
    for role_name in selected:
        role=data['roles'][role_name];values,positions=role_input(role,np)
        count=role['rows'] if spec.get('operation')=='parents-full' else min(role['rows'],4096)
        arrays={name:np.lib.format.open_memmap(out/'retained'/f'{role_name}-{name}.npy',mode='w+',dtype=np.float32,shape=(count,dimension)) for name,dimension in [('f0_2',2),('g16',16)]}
        started=time.monotonic()
        for first in range(0,count,64):
            last=min(first+64,count)
            rows=positions[first:last] if positions is not None else slice(first,last)
            result=canonical(np.ascontiguousarray(values[rows]),np)
            for name in arrays:arrays[name][first:last]=result[name]
        torch.cuda.synchronize();seconds=time.monotonic()-started
        measured[role_name]=dict(rows=count,seconds=seconds,seconds_per_row=seconds/count,full_rows=role['rows'])
        features[role_name]={}
        for name,value in arrays.items():
            value.flush();value._mmap.close();features[role_name][name]=bind(out/'retained'/f'{role_name}-{name}.npy')
        values._mmap.close();write(out/'progress.json',dict(completed=list(features),measured=measured))
    full_forecast=load_seconds+capture_seconds+1.25*sum(v['seconds_per_row']*v['full_rows'] for v in measured.values())
    return dict(scientific=spec['scientific'],source=bind(spec['source_result']),parents={name:science['parents'][name]['reported_final_model'] for name in models},
        policy='FP32 eager singleton kernels repeated independently inside CUDA graph64; no larger GEMM arithmetic. TF32/AMP disabled.',
        parity=parity,panel_coordinates=saved,features=features,measured=measured,full_parent_projection_forecast_seconds=full_forecast,
        load_seconds=load_seconds,eager_panel_seconds=eager_seconds,capture_seconds=capture_seconds,
        scope='Parent features only; no codebooks/head fitting or development quality. Cost probe outputs persist; no pilot trained state transferred.',
        complete_production_features=spec.get('operation')=='parents-full')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
