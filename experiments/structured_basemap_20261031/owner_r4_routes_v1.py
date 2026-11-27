"""Post-fit R4 point parity, half/full loads and frozen memberships."""
from pathlib import Path
import gc
import json
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        from .owner_r4_worker_v2 import environment
        np,torch,guard=environment(True)
        from . import p1_components as components,p1_features_v2 as features,owner_p1_routing_v1 as routing
        from .owner_r4_assets_v1 import save_array
        scientific=read(checked(spec['scientific']));cached=read(spec['source_cache_result'])['result']
        code=read(spec['code_result'])['result'];routers=read(spec['router_result'])['result']
        if code['fit']['successful_updates']!=81920 or routers['fit']['successful_updates']!=81920:raise ValueError('Complete encoder/router pair required')
        source=np.load(checked(cached['canonical']['dev']),mmap_mode='r',allow_pickle=False)
        raw=np.array(source[:32],copy=True);source._mmap.close();parity={}
        from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
        from .p1_pipeline_v1 import clamp_known_import_effects
        guard2,_=clamp_known_import_effects()
        for name in ['root2']+[f'learned{d}-u{u}' for d in (2,32) for u in (40960,81920)]:
            if name=='root2':
                binding=scientific['root'];saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
                model=ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75).to('cuda:0');model.load_state_dict(saved['model_state_dict']);dimension=2
            else:
                dimension=int(name.split('-')[0][7:]);binding=code['exports'][name+'.pt'];saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
                model=components.Code(dimension,1729).to('cuda:0');model.load_state_dict(saved['model'])
            model.eval().requires_grad_(False)
            existing=np.load(checked(cached['coordinates']['dev'][name]),mmap_mode='r',allow_pickle=False)
            expected=np.array(existing[:32],copy=True);existing._mmap.close()
            batch=features.model_block(model,raw,dimension)
            singleton=np.concatenate([features.model_block(model,raw[i:i+1],dimension) for i in range(32)])
            perm=np.arange(31,-1,-1);reordered=features.model_block(model,raw[perm],dimension)[perm]
            duplicate=features.model_block(model,raw[[0,7,0,31]],dimension)
            if not all(np.array_equal(value.view(np.uint32),expected.view(np.uint32)) for value in (batch,singleton,reordered)) or not np.array_equal(duplicate.view(np.uint32),expected[[0,7,0,31]].view(np.uint32)):
                raise ValueError('Canonical coordinate placement/reload parity differs: '+name)
            parity[name]=dict(passed=True,rows=32,model=binding,tests=['saved-cache/reloaded-model','singleton','reverse-reorder','mixed-duplicate'],bitwise=True)
            del model,saved;gc.collect()
        records={};memberships={};validity={}
        for d in (2,32):
            for update,state in ((40960,'half'),(81920,'full')):
                name=f'router{d}-{state}';binding=routers['exports'][f'router{d}-u{update}.pt']
                saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
                model=components.AffineRouter(d,16).to('cuda:0');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
                qualified=routing.qualify_router(model,binding,cached['features'],f'learned{d}',code['graph'],out/'retained'/name)
                records[name]=bind(out/'retained'/name/'complete.json');memberships[name]={'train_A_1000000':qualified['memberships']}
                validity[name]=dict(hard_route_qualified=qualified['hard_route_qualified'],constraint_qualified=qualified['constraint_qualified'],training_load_alarm_passed=qualified['training_load_alarm_passed'],counts=qualified['counts'])
                for role in ('reference_clean','dev','fitted_A'):
                    values=np.load(checked(cached['coordinates'][role][f'learned{d}-u81920']),mmap_mode='r',allow_pickle=False)
                    labels=np.empty(len(values),np.int32)
                    with torch.no_grad():
                        for start in range(0,len(values),4096):
                            block=torch.as_tensor(np.array(values[start:start+4096],copy=True),device='cuda:0')
                            logits=components.canonical_projection(model,block,batch_size=4096)
                            labels[start:start+len(block)]=logits.argmax(-1).cpu().numpy()
                        sample=torch.as_tensor(np.array(values[:32],copy=True),device='cuda:0')
                        together=components.canonical_projection(model,sample,batch_size=4096)
                        singles=torch.cat([components.canonical_projection(model,sample[i:i+1],batch_size=4096) for i in range(32)])
                        if not torch.equal(together,singles):raise ValueError('Pointwise router logits differ by arrival batch')
                        if not np.array_equal(labels[:32],together.argmax(-1).cpu().numpy()):raise ValueError('Membership cache differs')
                    members=out/'retained'/name/(role+'.npy');memberships[name][role]=save_array(members,labels);values._mmap.close()
                del model,saved;gc.collect()
                write(out/'progress.json',dict(completed=list(records),required=4,elapsed_seconds=time.monotonic()-begun))
        # Raw fitting clocks remain usable. Missing private preparation intervals
        # prevent the registered end-to-end equal-time endpoint from being chosen.
        equal=dict(status='unresolved',reason='Per-arm complete preparation/cache-finalization timing is not present in these owner-run producers; no interpolation, imputation or quality-based state selection.',preserved='All1024-grid router models and signed raw fit clocks retained.',allocation='Fixed equal-time multiplicity remains reserved, never transferred.')
        write(out/'result.json',dict(status='complete',result=dict(parity=parity,router_qualification=records,memberships=memberships,validity=validity,equal_time=equal,
            primary_final_pair_implementation_valid=all(validity[f'router{d}-full']['hard_route_qualified'] for d in (2,32)),
            scientific_comparison_complete=False,elapsed_seconds=time.monotonic()-begun)))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
