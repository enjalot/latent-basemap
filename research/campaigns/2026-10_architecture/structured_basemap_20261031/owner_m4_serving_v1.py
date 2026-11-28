"""Fresh-process M4 complete overview and input-only selected-view serving."""
from pathlib import Path
import subprocess
import sys
import time
from .durable_common import bind,checked,read,write,PYTHON,MODULE


def child(spec_path,name,destination):
    started=time.monotonic();spec=read(spec_path);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    from .owner_p4_worker_v1 import environment
    np,torch,guard=environment(spec)
    from . import m4_components_v1 as components
    from .owner_m4_source_v2 import route_tree
    from .owner_m4_projection_v1 import canonical_selector
    from .p1_features_v2 import model_block
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    science=read(checked(spec['scientific']));data=read(checked(spec['source_result']))['result']
    h=read(spec['h_result'])['result'];projection=read(spec['projection_result'])['result'];utility=read(spec['utility_result'])['result'];policy=read(spec['policy_result'])['result'];selector=read(spec['selector_result'])['result']
    def array(b):return np.load(checked(b),allow_pickle=False)
    tree=read(checked(data['tree']));bindings=dict(parent=science['parent'],h=h['exports']['h64'],tree=data['tree'])
    loading=time.monotonic()
    def load(model,binding,key='model'):
        model.load_state_dict(torch.load(checked(binding),map_location='cpu',weights_only=False)[key]);return model.to('cuda:0').eval().requires_grad_(False)
    parent=load(ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75),bindings['parent'],'model_state_dict')
    feature=load(components.feature_body(),bindings['h'])
    banks={};selector_model=None
    if name in ('W0','W+','W-released'):
        needed=('W0','W+') if name=='W-released' else (name,)
        for bank in needed:
            bindings[bank]=projection['models'][bank];banks[bank]=load(components.CoordinateBank('wide'),bindings[bank])
    else:
        bank=name[0];bindings['bank']=projection['models'][bank];banks[bank]=load(components.CoordinateBank('bank'),bindings['bank'])
        if '_' in name:
            kind=name.split('_')[1];bindings['selector']=selector['models'][name];selector_model=load(components.UtilitySelector(kind),bindings['selector'])
    torch.cuda.synchronize();load_seconds=time.monotonic()-loading
    source=Source('openalex');guard2,_=clamp_known_import_effects()
    try:
        role=source.role('dev',4096);root_expected=array(projection['root']['query']);owners_expected=array(projection['owners']['query']);h_expected=array(h['features']['query'])
        views={bank:array(projection['maps'][bank]['query']) for bank in banks}
        def selections(owners,features):
            if name in ('W0','W+'):return np.zeros(len(owners),np.int64),np.full(len(owners),name,dtype='U2')
            if name=='W-released':
                choices=np.asarray(utility['wide_release']['selected'],np.int64)[owners]
                return np.zeros(len(owners),np.int64),np.where(choices==0,'W0','W+')
            bank=name[0];definition=utility['fixed'][bank]
            defaults=np.asarray(definition['selected'],np.int64)
            if name.endswith('-fixed'):chosen=defaults[owners]
            else:
                predicted=canonical_selector(selector_model,features,owners,np,torch)
                chosen,_=components.select_view(torch.as_tensor(predicted,device='cuda:0'),torch.as_tensor(owners,dtype=torch.int64,device='cuda:0'),torch.as_tensor(defaults,device='cuda:0'),torch.as_tensor(definition['counts'],dtype=torch.int64,device='cuda:0'))
                chosen=chosen.cpu().numpy()
            return chosen,np.full(len(owners),bank,dtype='U2')
        def project(raw):
            root=model_block(parent,raw,2);owners,_=route_tree(tree,root,np)
            with torch.no_grad():
                x=torch.zeros((4096,768),dtype=torch.float32,device='cuda:0');x[:len(raw)]=torch.as_tensor(raw,device='cuda:0');features=feature(x)[:len(raw)].cpu().numpy()
                selected,bank_names=selections(owners,features);coordinates=np.empty((len(raw),3),np.float32)
                for bank,model in banks.items():
                    for owner in np.unique(owners[bank_names==bank]):
                        for view in np.unique(selected[(owners==owner)&(bank_names==bank)]):
                            rows=np.flatnonzero((owners==owner)&(bank_names==bank)&(selected==view));padded=torch.zeros((4096,64),dtype=torch.float32,device='cuda:0');padded[:len(rows)]=torch.as_tensor(features[rows],device='cuda:0')
                            coordinates[rows]=model.owners[int(owner)][int(view)](padded)[:len(rows)].cpu().numpy()
            return dict(root=root,owners=owners,h=features,selected=selected,bank_names=bank_names,coordinates=coordinates)
        def verify(result,indices):
            if not np.array_equal(result['root'],root_expected[indices]) or not np.array_equal(result['owners'],owners_expected[indices]) or not np.array_equal(result['h'],h_expected[indices]):raise ValueError('Complete M4 parent/feature/owner path differs')
            if '_' in name:
                expected=array(policy['policies'][name]['query']['selected'])[indices]
                if not np.array_equal(result['selected'],expected):raise ValueError('Fresh input-only M4 selection differs')
            expected=np.empty_like(result['coordinates'])
            for bank in banks:
                take=result['bank_names']==bank;expected[take]=views[bank][indices[take],result['selected'][take]]
            if not np.array_equal(result['coordinates'],expected):raise ValueError('Selected whole-view M4 coordinates differ')
        first=time.monotonic();raw=np.ascontiguousarray(role[:32]);result=project(raw);torch.cuda.synchronize();verify(result,np.arange(32));first_seconds=time.monotonic()-first;first_output=time.monotonic()
        warm={}
        for count in (1,32,256,1024):
            records=[]
            for repeat in range(5):
                begin=time.monotonic();raw=np.ascontiguousarray(role[:count]);source_seconds=time.monotonic()-begin;begin=time.monotonic();result=project(raw);torch.cuda.synchronize();placement_seconds=time.monotonic()-begin;verify(result,np.arange(count));records.append(dict(source_seconds=source_seconds,placement_seconds=placement_seconds,total_seconds=source_seconds+placement_seconds))
            warm[str(count)]=dict(repeats=records,median_seconds=float(np.median([v['total_seconds'] for v in records])))
        raw=np.ascontiguousarray(role[:32]);reverse=project(raw[::-1].copy());verify(reverse,np.arange(32)[::-1]);duplicate=np.array([0,7,0,31]);verify(project(raw[duplicate]),duplicate)
        write(dest/'result.json',dict(status='complete',name=name,bindings=bindings,load_seconds=load_seconds,first32_seconds=first_seconds,first_output_monotonic=first_output,warm=warm,exact_overview_feature_owner_selector_and_selected_view_parity=True,reverse_duplicate_parity=True,model_artifact_bytes={key:Path(b['path']).stat().st_size for key,b in bindings.items()},elapsed_seconds=time.monotonic()-started,scope='New source point -> canonical overview -> frozen owner/h -> input-only selector or fixed choice -> one persistent3D view. No neighbor lookup or per-reference frame mixture. Fresh interpreter; OS page cache uncontrolled. Fixed4096 arithmetic; five warm trials, no deployment tails. Chosen view alone decoded, retained overview included.'))
    finally:source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();records={}
    for name in ('W0','W+','W-released','I-fixed','D-fixed','I_linear','D_linear','I_mlp','D_mlp'):
        folder=out/'retained'/name;begun=time.monotonic()
        with (out/'retained'/(name+'.log')).open('w') as log:subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_m4_serving_v1',path,name,str(folder)],stdout=log,stderr=subprocess.STDOUT,check=True)
        value=read(folder/'result.json');value['launch_to_first_output_seconds']=value.pop('first_output_monotonic')-begun;write(folder/'result.json',value);records[name]=bind(folder/'result.json');write(out/'progress.json',dict(completed=list(records)))
    write(out/'result.json',dict(status='complete',result=dict(maps=records,elapsed_seconds=time.monotonic()-started,scientific=spec['scientific'],scope='Nine released/fixed/input-only complete serving paths; reference indexes and navigation diagnostics accounted separately. No retraining.')))


if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:child(*sys.argv[1:])
