"""Freeze M4 input-only selection on saved production utility regressors."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_m4_projection_v1 import canonical_selector
    from .owner_r4_assets_v1 import save_array
    source=read(checked(spec['source_result']))['result'];h=read(spec['h_result'])['result'];fit=read(spec['selector_result'])['result'];projection=read(spec['projection_result'])['result'];utility=read(spec['utility_result'])['result']
    if any(v!=4096 for v in fit['successful_updates'].values()) or len(fit['models'])!=4:raise ValueError('All4full selectors required')
    def array(b):return np.load(checked(b),allow_pickle=False)
    policies={};timing={};parity={}
    for name,binding in fit['models'].items():
        bank,kind=name.split('_');definition=utility['fixed'][bank];defaults=torch.as_tensor(definition['selected'],dtype=torch.int64,device='cuda:0');counts=torch.as_tensor(definition['counts'],dtype=torch.int64,device='cuda:0')
        model=components.UtilitySelector(kind).to('cuda:0');model.load_state_dict(torch.load(checked(binding),map_location='cpu',weights_only=False)['model']);model.eval().requires_grad_(False)
        policies[name]={};parity[name]={};started=time.monotonic()
        for role in ('S','query'):
            features=array(h['features'][role]);owners=array(projection['owners'][role]);predicted=canonical_selector(model,features,owners,np,torch)
            check=dict(singleton=np.array_equal(canonical_selector(model,features[:1],owners[:1],np,torch),predicted[:1]),reverse=np.array_equal(canonical_selector(model,features[:16][::-1].copy(),owners[:16][::-1].copy(),np,torch)[::-1],predicted[:16]))
            if not all(check.values()):raise ValueError('Input-only selector varies by placement')
            selected,detail=components.select_view(torch.as_tensor(predicted,device='cuda:0'),torch.as_tensor(owners,dtype=torch.int64,device='cuda:0'),defaults,counts)
            arrays=dict(predicted=predicted,selected=selected.cpu().numpy(),**{k:v.cpu().numpy() for k,v in detail.items()})
            policies[name][role]={k:save_array(out/'retained'/f'{name}-{role}-{k}.npy',value) for k,value in arrays.items()};parity[name][role]=check
        timing[name]=time.monotonic()-started;del model
    return dict(policies=policies,parity=parity,timing=timing,selectors=bind(spec['selector_result']),projection=bind(spec['projection_result']),utility=bind(spec['utility_result']),scientific=spec['scientific'],scope='Input-only one-view choices; no development utility, neighbor search or reference selector enters decision. The same view applies to every budget and every reference in the displayed scene.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
