"""Canonical persistent M4 view coordinates, with fixed-batch head arithmetic."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def canonical_bank(model,features,owners,np,torch):
    result=np.empty((len(features),model.views,3),np.float32)
    with torch.no_grad():
        for owner in range(16):
            rows=np.flatnonzero(owners==owner)
            for first in range(0,len(rows),4096):
                selected=rows[first:first+4096];x=torch.zeros((4096,64),dtype=torch.float32,device='cuda:0')
                x[:len(selected)]=torch.as_tensor(features[selected],device='cuda:0')
                for view in range(model.views):result[selected,view]=model.owners[owner][view](x)[:len(selected)].cpu().numpy()
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite canonical view coordinates')
    return result


def canonical_selector(model,features,owners,np,torch):
    result=np.empty((len(features),3),np.float32)
    with torch.no_grad():
        for first in range(0,len(features),4096):
            last=min(first+4096,len(features));n=last-first
            x=torch.zeros((4096,64),dtype=torch.float32,device='cuda:0');o=torch.zeros(4096,dtype=torch.int64,device='cuda:0')
            x[:n]=torch.as_tensor(features[first:last],device='cuda:0');o[:n]=torch.as_tensor(owners[first:last],dtype=torch.int64,device='cuda:0')
            result[first:last]=model(x,o)[:n].cpu().numpy()
    return result


def project(spec,out,np,torch):
    from . import m4_components_v1 as components
    from .owner_m4_source_v2 import route_tree
    from .owner_r4_assets_v1 import save_array
    from .p1_features_v2 import model_block
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    scientific=read(checked(spec['scientific']));data=read(checked(spec['source_result']))['result'];h=read(spec['h_result'])['result'];geometry=read(spec['geometry_result'])['result'];tree=read(checked(data['tree']))
    def array(binding):return np.load(checked(binding),allow_pickle=False)
    if h['successful_updates']!=32768 or geometry['successful_updates']!={'W0':32768,'common':8192,'I':32768,'D':32768}:raise ValueError('All complete production fits required')
    roles=data['roles'];owners={name:role['owners'] for name,role in roles.items() if 'owners' in role};margins={name:role['margins'] for name,role in roles.items() if 'margins' in role}
    root={name:role.get('root2',role.get('root2_parent')) for name,role in roles.items() if 'root2' in role or 'root2_parent' in role};costs={};parity={}
    started=time.monotonic();parent=ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75)
    saved=torch.load(checked(scientific['parent']),map_location='cpu',weights_only=False);parent.load_state_dict(saved['model_state_dict']);parent=parent.to('cuda:0').eval().requires_grad_(False)
    query=array(roles['query']['canonical']);values=model_block(parent,query,2);root['query']=save_array(out/'retained/query-root2.npy',values)
    own,margin=route_tree(tree,values,np);owners['query']=save_array(out/'retained/query-owners.npy',own);margins['query']=save_array(out/'retained/query-margins.npy',margin)
    parity['root-query']=dict(singleton=np.array_equal(model_block(parent,query[:1],2),values[:1]),reverse=np.array_equal(model_block(parent,query[:16][::-1].copy(),2)[::-1],values[:16]))
    if not all(parity['root-query'].values()):raise ValueError('Canonical root query placement differs')
    costs['query-root']=time.monotonic()-started;del parent,saved
    exports={name:geometry['exports'][name] for name in ('W0','I','D')}
    if spec.get('wide_result'):
        wide=read(spec['wide_result'])['result']
        if wide['successful_updates']!=4096:raise ValueError('W+ full horizon required')
        exports['W+']=wide['model']
    maps={}
    for name,binding in exports.items():
        saved=torch.load(checked(binding),map_location='cpu',weights_only=False);model=components.CoordinateBank('wide' if name in ('W0','W+') else 'bank').to('cuda:0');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
        maps[name]={};parity[name]={};started=time.monotonic()
        for role in ('G','S','R_s','query','reference'):
            x=array(h['features'][role]);o=array(owners[role]);y=canonical_bank(model,x,o,np,torch)
            sample=x[:16];labels=o[:16];expected=y[:16]
            checks=dict(singleton=np.array_equal(canonical_bank(model,sample[:1],labels[:1],np,torch),expected[:1]),reverse=np.array_equal(canonical_bank(model,sample[::-1].copy(),labels[::-1].copy(),np,torch)[::-1],expected),duplicate=np.array_equal(canonical_bank(model,sample[[0,7,0,15]],labels[[0,7,0,15]],np,torch),expected[[0,7,0,15]]))
            if not all(checks.values()):raise ValueError('Canonical bank depends on placement '+name+'/'+role)
            maps[name][role]=save_array(out/'retained'/f'{name}-{role}.npy',y);parity[name][role]=checks
        costs[name]=time.monotonic()-started;del model,saved
        write(out/'progress.json',dict(completed=list(maps)))
    return dict(maps=maps,owners=owners,margins=margins,root=root,parity=parity,costs=costs,models=exports,scientific=spec['scientific'],source=spec['source_result'],h=bind(spec['h_result']),geometry=bind(spec['geometry_result']),tree=data['tree'],scope='One immutable coordinate function per owner and named view. Reference coordinates are chosen by the query whole-view state, never by each reference selector. Fixed4096 arithmetic per owner/head; no runtime neighbor lookup.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=project(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
