"""Measured R4 fresh-process and warm source-to-map paths, matched inputs."""
from pathlib import Path
import subprocess
import sys
import time
from .durable_common import bind,checked,read,write,PYTHON,MODULE


def child(spec_path,map_id,destination):
    started=time.monotonic();spec=read(spec_path);dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    from .owner_r4_worker_v2 import environment
    np,torch,guard=environment(True)
    from . import p1_components as components,p1_features_v2 as features
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .sources import Source
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    guard2,_=clamp_known_import_effects();scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
    definition=next(v for v in scoring['maps'] if v['id']==map_id);cached=read(spec['source_cache_result'])['result']
    codes=read(spec['code_result'])['result'];routers=read(spec['router_result'])['result'];routes=read(spec['routes_result'])['result']
    source=Source(scientific['p1_source_identity']['dataset']);guard3,_=clamp_known_import_effects()
    try:
        if bind(source.role_path)!=scientific['p1_source_identity']['roles']:raise ValueError('Exact source role set required')
        role=source.role('dev',2048);bindings={};model=None;parent=None;router=None;dimension=None
        loading=time.monotonic();membership=definition['membership'];key='root2' if definition['coordinate']=='retained-small-A4M-root2' else definition['coordinate'].replace('code','learned',1)
        if key=='root2':
            bindings['parent']=scientific['root'];saved=torch.load(checked(bindings['parent']),map_location='cpu',weights_only=False)
            parent=ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75).to('cuda:0');parent.load_state_dict(saved['model_state_dict']);parent.eval().requires_grad_(False)
        if membership is not None or key!='root2':
            code_name=(f"learned{membership.split('-')[0][6:]}-u81920" if membership is not None else key)
            dimension=int(code_name.split('-')[0][7:]);bindings['code']=codes['exports'][code_name+'.pt']
            saved=torch.load(checked(bindings['code']),map_location='cpu',weights_only=False);model=components.Code(dimension,1729).to('cuda:0');model.load_state_dict(saved['model']);model.eval().requires_grad_(False)
        if membership is not None:
            update=40960 if membership.endswith('-half') else 81920;bindings['router']=routers['exports'][f'router{dimension}-u{update}.pt']
            saved=torch.load(checked(bindings['router']),map_location='cpu',weights_only=False);router=components.AffineRouter(dimension,16).to('cuda:0');router.load_state_dict(saved['model']);router.eval().requires_grad_(False)
        torch.cuda.synchronize();load_seconds=time.monotonic()-loading

        def project(raw):
            z=None if model is None else features.model_block(model,raw,dimension)
            coordinate=features.model_block(parent,raw,2) if parent is not None else z
            chart=None
            if router is not None:
                with torch.no_grad():chart=components.canonical_projection(router,torch.as_tensor(z,device='cuda:0'),batch_size=4096).argmax(-1).cpu().numpy().astype(np.int32)
            return coordinate,chart

        initial=time.monotonic();raw=np.ascontiguousarray(role[:32]);canonical=np.load(checked(cached['canonical']['dev']),mmap_mode='r',allow_pickle=False)
        if not np.array_equal(raw.view(np.uint32),np.asarray(canonical[:32]).view(np.uint32)):raise ValueError('Fresh canonical source differs')
        canonical._mmap.close();first,first_charts=project(raw);torch.cuda.synchronize();first_seconds=time.monotonic()-initial
        expected=np.load(checked(cached['coordinates']['dev'][key]),allow_pickle=False)
        if not np.array_equal(first.view(np.uint32),expected[:32].view(np.uint32)):raise ValueError('Fresh process coordinate differs')
        expected_charts=None if membership is None else np.load(checked(routes['memberships'][membership]['dev']),allow_pickle=False)
        if expected_charts is not None and not np.array_equal(first_charts,expected_charts[:32]):raise ValueError('Fresh process membership differs')
        warm={}
        for count in (1,32,256,1024):
            records=[]
            for repeat in range(5):
                begun=time.monotonic();raw=np.ascontiguousarray(role[:count]);source_seconds=time.monotonic()-begun;t=time.monotonic()
                values,labels=project(raw);torch.cuda.synchronize();model_seconds=time.monotonic()-t
                if not np.array_equal(values.view(np.uint32),expected[:count].view(np.uint32)) or (labels is not None and not np.array_equal(labels,expected_charts[:count])):
                    raise ValueError('Warm requested-batch output differs')
                records.append(dict(source_seconds=source_seconds,model_seconds=model_seconds,total_seconds=source_seconds+model_seconds))
            warm[str(count)]=dict(repeats=records,median_seconds=float(np.median([v['total_seconds'] for v in records])),minimum_seconds=min(v['total_seconds'] for v in records))
        write(dest/'result.json',dict(status='complete',map=definition,bindings=bindings,load_seconds=load_seconds,
            first32_source_and_projection_seconds=first_seconds,fresh_process_to_first_checked_output_seconds=initial-started+first_seconds,
            warm=warm,source_rows=1024,exact_saved_coordinate_and_membership_parity=True,
            scope='Fresh interpreter per map; OS page cache uncontrolled. Source/PCA/normalization plus canonical fixed4096 FP32 model path; five warm repeats per requested batch. Same dev prefix and native root baseline for all maps. No reference/search index or dynamic neighboring-point lookup.',
            elapsed_seconds=time.monotonic()-started))
    finally:source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    scoring=read(checked(spec['scoring']));records={};unresolved={};started=time.monotonic()
    for definition in scoring['maps']:
        name=definition['id']
        if 'equal-time' in name:
            unresolved[name]='No registered equal-time state selected because complete per-arm construction clocks are missing.';continue
        directory=out/'retained'/name
        with (out/'retained'/(name+'.log')).open('w') as log:
            subprocess.run([PYTHON,'-B','-m',MODULE+'.owner_r4_serving_v1',path,name,str(directory)],stdout=log,stderr=subprocess.STDOUT,check=True)
        records[name]=bind(directory/'result.json');write(out/'progress.json',dict(completed=list(records),unresolved=unresolved))
    write(out/'result.json',dict(status='complete',result=dict(maps=records,unresolved=unresolved,elapsed_seconds=time.monotonic()-started,
        scientific_comparison_complete=False,scope='Measured serving validity/cost only; interpret alongside full quality/tail/density profiles.')))

if __name__=='__main__':
    if len(sys.argv)==2:main(sys.argv[1])
    else:child(*sys.argv[1:])
