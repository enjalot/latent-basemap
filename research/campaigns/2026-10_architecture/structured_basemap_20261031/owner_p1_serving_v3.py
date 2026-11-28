"""Fresh-interpreter P1 complete overview-plus-detail serving and measured costs.

Each released map has its own process. H4 uses one fixed coordinate function
under all filters. No reference records or query-time neighbors enter placement.
"""
from pathlib import Path
import resource
import subprocess
import sys
import time
from .durable_common import bind, checked, read, write, PYTHON, MODULE


def child(spec_path, map_id, destination, launch_monotonic):
    started=time.monotonic();spec=read(spec_path);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    from .owner_r4_worker_v2 import environment
    np,torch,guard=environment(True)
    torch.cuda.reset_peak_memory_stats()
    from . import p1_components as components,p1_features_v2 as features
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .p1_root_regions_v1 import load_registered_tree
    from .sources import Source
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    guard2,_=clamp_known_import_effects()
    scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
    definition=next(v for v in scoring['maps'] if v['id']==map_id)
    cached=read(spec['cache_result'])['result'];projection=read(spec['projection_result'])['result']
    reuse=read(checked(spec['reuse_registration']));routers=read(spec['router_result'])['result']
    inherited=read(checked(reuse['router3']['result']))['result']
    source=Source('openalex');guard3,_=clamp_known_import_effects()
    try:
        if bind(source.role_path)!=scientific['p1_source_identity']['roles']:raise ValueError('Source role identity changed')
        role=source.role('dev',2048);membership=definition['membership'];key=definition['coordinate']
        key='root2' if key=='retained-small-A4M-root2' else key
        arm=None if key=='root2' else key.split('-')[0]
        route=None if membership is None or membership.startswith('retained-') else membership.split('-')[0]
        need_root=True  # Every displayed detail request retains the overview path.
        need_code=route=='R3' or arm in ('H2','H3','H4');need_pca=route=='R2' or arm=='H1'
        parent=code=router=head=tree=pca=None;bindings={};loading=time.monotonic()
        def load_model(model,binding,state_key='model'):
            saved=torch.load(checked(binding),map_location='cpu',weights_only=False)
            model.load_state_dict(saved[state_key]);return model.to('cuda:0').eval().requires_grad_(False)
        if need_root:
            bindings['parent']=scientific['root'];parent=load_model(ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75),bindings['parent'],'model_state_dict')
        if need_code:
            bindings['code']=reuse['code_exports']['81920'];code=load_model(components.Code(32,1729),bindings['code'])
        if need_pca:
            bindings['pca']=cached['pca'];record=read(checked(bindings['pca']))
            pca={name:np.load(checked(value),allow_pickle=False) for name,value in record['arrays'].items()}
        if route:
            update=definition['membership'].split('-u')[-1]
            binding=inherited['exports'][f'router32-u{update}.pt'] if route=='R3' else routers['exports'][f'{route}-u{update}.pt']
            bindings['router']=binding;router=load_model(components.AffineRouter(2 if route=='R1' else 32,16),binding)
        elif membership is not None:
            bindings['tree']={k:scoring['region_tree'][k] for k in ('path','sha256')};tree=load_registered_tree(bindings['tree'],scoring)
        if arm:
            group='R2' if arm in ('H1','H2') else 'R3';fitted=read(spec['head_results'][group])['result']
            bindings['head']=fitted['exports'][key+'.pt'];head=load_model(components.LocalDecoder(arm!='H4',16),bindings['head'])
        torch.cuda.synchronize();load_seconds=time.monotonic()-loading
        def project(raw):
            values={}
            if parent is not None:values['R1']=features.model_block(parent,raw,2)
            if code is not None:values['R3']=features.model_block(code,raw,32)
            if pca is not None:values['R2']=features.pca_block(raw,pca['mean'],pca['components'])
            labels=None
            with torch.no_grad():
                if router is not None:labels=components.canonical_projection(router,torch.as_tensor(values[route],device='cuda:0'),batch_size=4096).argmax(-1).cpu().numpy().astype(np.int32)
                elif tree is not None:labels=tree.route(values['R1'])
                if head is None:coordinates=values['R1']
                else:
                    x=values['R2' if arm=='H1' else 'R3'];charts=np.zeros(len(x),np.int64) if labels is None else labels
                    coordinates=components.canonical_projection(head,torch.as_tensor(x,device='cuda:0'),torch.as_tensor(charts,dtype=torch.int64,device='cuda:0'),batch_size=4096).cpu().numpy()
            return coordinates,labels,values['R1']
        expected=np.load(checked(projection['coordinates']['dev'][key]),allow_pickle=False)
        expected_root=np.load(checked(projection['coordinates']['dev']['root2']),allow_pickle=False)
        expected_labels=None if membership is None else np.load(checked(projection['memberships'][membership]['dev']),allow_pickle=False)
        def verify(values,labels,overview,count):
            if not np.array_equal(overview.view(np.uint32),expected_root[:count].view(np.uint32)):raise ValueError('Retained overview differs')
            if not np.array_equal(values.view(np.uint32),expected[:count].view(np.uint32)):raise ValueError('Fresh placement differs: '+map_id)
            if expected_labels is not None and not np.array_equal(labels,expected_labels[:count]):raise ValueError('Fresh membership differs: '+map_id)
        first=time.monotonic();raw=np.ascontiguousarray(role[:32]);canonical=np.load(checked(cached['canonical']['dev']),mmap_mode='r',allow_pickle=False)
        if not np.array_equal(raw.view(np.uint32),np.asarray(canonical[:32]).view(np.uint32)):raise ValueError('Fresh canonical input differs')
        canonical._mmap.close();values,labels,overview=project(raw);torch.cuda.synchronize();verify(values,labels,overview,32);first_seconds=time.monotonic()-first
        first_checked=time.monotonic();cold_launch_seconds=first_checked-float(launch_monotonic)
        warm={}
        for count in (1,32,256,1024):
            repeats=[]
            for repeat in range(5):
                begin=time.monotonic();raw=np.ascontiguousarray(role[:count]);source_seconds=time.monotonic()-begin;begin=time.monotonic()
                values,labels,overview=project(raw);torch.cuda.synchronize();model_seconds=time.monotonic()-begin;verify(values,labels,overview,count)
                repeats.append(dict(source_seconds=source_seconds,model_seconds=model_seconds,total_seconds=source_seconds+model_seconds))
            warm[str(count)]=dict(repeats=repeats,median_seconds=float(np.median([v['total_seconds'] for v in repeats])))
        write(dest/'result.json',dict(status='complete',map=definition,bindings=bindings,load_seconds=load_seconds,
            cold_process_launch_to_first_checked_output_seconds=cold_launch_seconds,
            launch_monotonic=float(launch_monotonic),child_entry_monotonic=started,first_checked_monotonic=first_checked,
            numerical_child_host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            first32_source_and_projection_seconds=first_seconds,fresh_process_to_first_checked_output_seconds=first-started+first_seconds,
            warm=warm,source_rows=1024,exact_saved_coordinate_and_membership_parity=True,exact_retained_overview_parity=True,
            scope='Parent before subprocess creation through first32 checked outputs includes interpreter/import/source/model/CUDA setup. Numerical-child host RSS highwater and CUDA allocator peaks cover this observed serving run, not historical fits or CPU reference index. Fresh interpreter per complete overview-plus-detail map, uncontrolled OS page cache. Five warm repeats per batch; complete source/overview/PCA/code/router/head plus fixed4096 placement. No reference access or dynamic neighbor lookup. H4 coordinate function unchanged across eligibility filters.',elapsed_seconds=time.monotonic()-started))
    finally:source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    scoring=read(checked(spec['scoring']));projection=read(spec['projection_result'])['result'];records={};unresolved={};started=time.monotonic()
    for definition in scoring['maps']:
        name=definition['id'];membership=definition['membership'];key=definition['coordinate'];key='root2' if key=='retained-small-A4M-root2' else key
        if key not in projection['coordinates']['dev'] or (membership is not None and not projection['validity'][membership]['hard_route_qualified']):
            unresolved[name]='Missing completed head or ineligible registered half/full route; no replacement.';continue
        directory=out/'retained'/name
        with (out/'retained'/(name+'.log')).open('w') as log:
            launch=time.monotonic()
            subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_p1_serving_v3',path,name,str(directory),repr(launch)],stdout=log,stderr=subprocess.STDOUT,check=True)
        records[name]=bind(directory/'result.json');write(out/'progress.json',dict(completed=list(records),unresolved=unresolved))
    write(out/'result.json',dict(status='complete',result=dict(maps=records,unresolved=unresolved,elapsed_seconds=time.monotonic()-started,
        scientific_comparison_complete=False,scope='Serving validity and cost; full scientific interpretation requires profiles, diagnostics and independent review.')))


if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:child(*sys.argv[1:])
