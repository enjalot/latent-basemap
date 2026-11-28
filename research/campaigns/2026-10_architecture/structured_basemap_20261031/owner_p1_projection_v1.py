"""Canonical P1 R1 maps and memberships from completed saved fits.

One fixed H4 coordinate array is shared by every eligibility filter. Local
charts do not receive any fitted coordinate alignment or output transform.
"""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def project(spec,out,np,torch):
    from . import p1_components as components
    from .owner_p1_fit_v2 import inputs
    from .owner_r4_assets_v1 import save_array
    from .p1_root_regions_v1 import load_registered_tree
    scientific,reuse,cached,features=inputs(spec)
    scoring=read(checked(spec['scoring']))
    fitted=read(spec['router_result'])['result']
    if not fitted['R3_exact_replay_qualified'] or fitted['fit']['successful_updates']!=81920:
        raise ValueError('Complete fresh router replay required')
    routes=read(spec['routes_result'])['result']['routes']
    inherited=read(checked(spec['R3_routes']))['result']
    roles=('train_A_1000000','reference_clean','dev','fitted_A')
    coordinates={role:{'root2':cached['coordinates'][role]['root2']} for role in roles}
    memberships={};validity={};parity={};costs={};unresolved={}
    tree=load_registered_tree({k:scoring['region_tree'][k] for k in ('path','sha256')},scoring)
    r0='retained-root-balanced-tree-K16';memberships[r0]={}
    for role in roles:
        values=np.load(checked(coordinates[role]['root2']),mmap_mode='r',allow_pickle=False)
        memberships[r0][role]=save_array(out/'retained'/f'R0-{role}.npy',tree.route(values))
        values._mmap.close()
    validity[r0]=dict(hard_route_qualified=True,scope='Exact retained tree; no learned-router load gate is imposed on this inherited control.')
    for arm,feature in (('R1','root2'),('R2','pca32'),('R3','learned32-u81920')):
        for update,label in ((40960,'half'),(81920,'full')):
            name=f'{arm}-u{update}';route=routes[name]
            validity[name]=dict(hard_route_qualified=route['hard_route_qualified'],qualification=route['qualification'])
            if arm=='R3':
                if route['qualification']!=inherited['router_qualification']['router32-'+label]:
                    raise ValueError('R3 qualified route producer differs after exact replay')
                memberships[name]=inherited['memberships']['router32-'+label]
                continue
            binding=fitted['exports'][name+'.pt'];saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            model=components.AffineRouter(2 if arm=='R1' else 32,16).to('cuda:0')
            model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
            qualified=read(checked(route['qualification']));memberships[name]={'train_A_1000000':qualified['memberships']}
            started=time.monotonic()
            for role in ('reference_clean','dev','fitted_A'):
                values=np.load(checked(cached['coordinates'][role][feature]),mmap_mode='r',allow_pickle=False)
                labels=np.empty(len(values),np.int32)
                with torch.no_grad():
                    for first in range(0,len(values),4096):
                        x=torch.as_tensor(np.array(values[first:first+4096],copy=True),device='cuda:0')
                        labels[first:first+len(x)]=components.canonical_projection(model,x,batch_size=4096).argmax(-1).cpu().numpy()
                    sample=torch.as_tensor(np.array(values[:32],copy=True),device='cuda:0')
                    expected=components.canonical_projection(model,sample,batch_size=4096)
                    single=torch.cat([components.canonical_projection(model,sample[i:i+1],batch_size=4096) for i in range(32)])
                    reverse=components.canonical_projection(model,sample.flip(0),batch_size=4096).flip(0)
                    duplicate=components.canonical_projection(model,sample[[0,7,0,31]],batch_size=4096)
                    if not torch.equal(expected,single) or not torch.equal(expected,reverse) or not torch.equal(expected[[0,7,0,31]],duplicate):
                        raise ValueError('Fixed router logits depend on request placement')
                    if not np.array_equal(expected.argmax(-1).cpu().numpy(),labels[:32]):raise ValueError('Router cache differs')
                memberships[name][role]=save_array(out/'retained'/f'{name}-{role}.npy',labels)
                values._mmap.close()
            parity[name]=dict(passed=True,rows=32,tests=['saved-state','singleton','reverse','duplicate'])
            costs[name]=time.monotonic()-started;del model,saved;gc.collect()
    heads={}
    for router,path in spec['head_results'].items():
        result=read(path)['result']
        if result.get('status')=='ineligible_full_router':
            unresolved[router]=result;continue
        if result['fit']['successful_updates']!=81920:raise ValueError('Full registered local fit missing')
        heads.update(result['exports'])
    for arm,feature,router in (('H1','pca32','R2'),('H2','learned32-u81920','R2'),('H3','learned32-u81920','R3'),('H4','learned32-u81920','R3')):
        for update in (40960,81920):
            name=f'{arm}-u{update}'
            if name+'.pt' not in heads:
                unresolved[name]=dict(reason='Registered full-router branch is ineligible or this head export is missing',router=router);continue
            binding=heads[name+'.pt'];saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            if saved['successful_updates']!=update or saved['arm']!=arm or saved['stage']!='local':
                raise ValueError('Wrong saved local state')
            model=components.LocalDecoder(arm!='H4',16).to('cuda:0');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
            started=time.monotonic();checks={}
            for role in roles:
                values=np.load(checked(cached['coordinates'][role][feature]),mmap_mode='r',allow_pickle=False)
                charts=np.load(checked(memberships[router+'-u81920'][role]),allow_pickle=False)
                output=np.empty((len(values),2),np.float32)
                def emit(x,labels):
                    a=torch.as_tensor(np.array(x,copy=True),device='cuda:0');c=torch.as_tensor(np.array(labels,copy=True),dtype=torch.int64,device='cuda:0')
                    return components.canonical_projection(model,a,c,batch_size=4096).cpu().numpy()
                with torch.no_grad():
                    for first in range(0,len(values),4096):
                        last=min(first+4096,len(values));output[first:last]=emit(values[first:last],charts[first:last])
                    x=np.array(values[:32],copy=True);c=charts[:32];expected=output[:32]
                    single=np.concatenate([emit(x[i:i+1],c[i:i+1]) for i in range(32)])
                    reverse=emit(x[::-1].copy(),c[::-1].copy())[::-1]
                    duplicate=emit(x[[0,7,0,31]],c[[0,7,0,31]])
                    check=dict(singleton=np.array_equal(expected.view(np.uint32),single.view(np.uint32)),
                        reverse=np.array_equal(expected.view(np.uint32),reverse.view(np.uint32)),
                        duplicate=np.array_equal(expected[[0,7,0,31]].view(np.uint32),duplicate.view(np.uint32)))
                    if arm=='H4':
                        other=np.load(checked(memberships['R2-u81920'][role]),allow_pickle=False)[:32]
                        check['identical_under_R2_R3_all_filters']=all(np.array_equal(expected.view(np.uint32),emit(x,labels).view(np.uint32)) for labels in (other,np.zeros(32,np.int32)))
                    checks[role]=check
                    if not all(check.values()):raise ValueError('Canonical local map placement/constant-control check differs')
                if not np.isfinite(output).all():raise FloatingPointError('Nonfinite complete local coordinates')
                coordinates[role][name]=save_array(out/'retained'/f'{name}-{role}.npy',output)
                values._mmap.close()
            parity[name]=dict(passed=True,model=binding,rows_per_role=32,checks=checks)
            costs[name]=time.monotonic()-started;del model,saved;gc.collect()
            write(out/'progress.json',dict(completed=list(parity),unresolved=unresolved))
    parity['root2']=dict(passed=True,reuse=spec['R3_routes'],scope='Exact same inherited root arrays and already-qualified canonical root point map.')
    return dict(coordinates=coordinates,memberships=memberships,validity=validity,parity=parity,unresolved=unresolved,
        costs=costs,scientific=spec['scientific'],scoring=spec['scoring'],cache=bind(spec['cache_result']),
        scope='Fixed canonical2D maps. H4 coordinate bindings are identical under every filter. No local chart alignment or reference-neighbor lookup.',
        next='Full profiles, own-code diagnostic and uncertainty; independent fresh serving checks remain.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=project(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
