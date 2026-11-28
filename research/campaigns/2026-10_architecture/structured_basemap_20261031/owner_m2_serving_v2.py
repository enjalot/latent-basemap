"""Saved M2 heads: complete128+128 panel and canonical-input pipeline costs."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def run(spec,out,np,torch):
    from . import m2_components_v1 as components
    from .owner_m2_parents_v1 import parents,SingletonGraph,role_input
    from .owner_m2_projection_v3 import HeadGraph
    from .owner_m2_books_v1 import route
    from .owner_r4_assets_v1 import save_array
    write(out/'progress.json',dict(stage='loading'));begun=time.monotonic();science=read(checked(spec['scientific']));source=read(spec['source_result'])['result'];books=read(spec['books_result'])['result'];fit=read(spec['fit_result'])['result'];projection=read(spec['projection_result'])['result']
    def array(b):return np.load(checked(b),allow_pickle=False)
    active=array(books['registries']['RQ']['active']);sigma=books['statistics']['sigma'];bh=array(books['books']['RQ']);mh=array(books['statistics']['mean_h']);denom=array(books['statistics']['denom_h']);my=array(books['statistics']['mean_y'])
    models=parents(science,torch);parent=SingletonGraph(models,torch);parent_load_capture=time.monotonic()-begun
    # One256row qualification panel, exactly128ascending training and128calibration.
    panels={}
    for role in ('train','calibration'):
        raw,positions=role_input(source['roles'][role],np);selected=positions[:128] if positions is not None else slice(0,128);panels[role]=np.array(raw[selected],copy=True,order="C");raw._mmap.close()
    raw,_=role_input(source['roles']['calibration'],np);timing_input=np.array(raw[:1024],copy=True,order="C");raw._mmap.close()
    def place_parent(x):
        pieces={k:[] for k in models}
        for start in range(0,len(x),64):
            batch=parent(x[start:start+64],np)
            for k in pieces:pieces[k].append(batch[k])
        y=np.concatenate(pieces['f0_2']);h=((np.concatenate(pieces['g16']).astype(np.float64)-mh)/denom).astype(np.float32);yhat=((y.astype(np.float64)-my)/sigma).astype(np.float32)
        codes,paths,_,_=route(h,bh,'shared');return h,yhat,y,codes.astype(np.int64),paths
    write(out/'progress.json',dict(stage='owned_panels_ready',elapsed_seconds=time.monotonic()-begun));cached={role:place_parent(x) for role,x in panels.items()}
    for role,(h,yhat,root,codes,paths) in cached.items():
        for key,value in [('h',h),('yhat',yhat),('root',root)]:
            if not np.array_equal(value,array(books['normalized'][role][key])[:128]):raise AssertionError('Complete pipeline parent/normalization differs '+role+'/'+key)
        if not np.array_equal(codes,array(books['routes']['RQ'][role]['codes'])[:128]):raise AssertionError('Fresh residual route differs')
    # Compile the frozen CPU router before warm timing, report this startup separately.
    start=time.monotonic();place_parent(timing_input[:1]);router_first_call=time.monotonic()-start
    records={};storage={}
    for u in (16384,65536):
        for arm in ('C','A','U'):
            name=f'{arm}-u{u}';start=time.monotonic();model=components.ChartHead(2,torch.as_tensor(active),kind=arm);model.load_state_dict(torch.load(checked(fit['exports'][name]),map_location='cpu',weights_only=False)['model']);model=model.to('cuda:0').eval().requires_grad_(False);head=HeadGraph(model,sigma,torch);load=time.monotonic()-start;checks=[]
            storage[name]=dict(parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),persistent_buffer_bytes=sum(v.numel()*v.element_size() for v in model.buffers()),state_tensor_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values()),serialized_head_bytes=Path(checked(fit['exports'][name])).stat().st_size,scope='Incrementalheadtensorstate; commonparent/books/source/postings and serializationoverhead separate.')
            for role,values in cached.items():
                h,yhat,root,codes,paths=values;expected=array(projection['coordinates'][name][role])[:128]
                for level in (1,2,3):
                    depth=np.where(active[paths[:,level-1]],level,0).astype(np.int64);ordinary=[]
                    with torch.no_grad():
                        for row in range(128):
                            value=root[row:row+1] if depth[row]==0 else model(*(torch.as_tensor(v[row:row+1],device='cuda:0') for v in (h,yhat,root)),torch.as_tensor(codes[row:row+1],device='cuda:0'),torch.tensor([level],device='cuda:0'),torch.tensor(sigma,dtype=torch.float32,device='cuda:0')).cpu().numpy()
                            ordinary.append(value)
                    ordinary=np.concatenate(ordinary)
                    if not np.array_equal(ordinary,expected[:,level-1]):raise AssertionError('128row ordinarysingleton savedcoordinate mismatch '+name+'/'+role)
                    def head_call(index):
                        result=[]
                        for first in range(0,len(index),64):
                            i=index[first:first+64];result.append(head(h[i],yhat[i],root[i],codes[i],depth[i],np))
                        return np.concatenate(result)
                    for count in (1,2,17,63,64,65,127,128,257):
                        index=(np.arange(count)*17)%128;index=index[::-1].copy();got=head_call(index)
                        if not np.array_equal(got,ordinary[index]):raise AssertionError('Crossblock duplicate/reorder serving differs')
                    checks.append(dict(role=role,rows=128,actual_depth=level,eager_singleton_saved_bits=True,sizes=[1,2,17,63,64,65,127,128,257],mixed_duplicate_crossblock_bits=True))
            def pipeline(x,requested):
                h,yhat,root,codes,paths=place_parent(x);depth=np.zeros(len(x),np.int64)
                for level in range(requested):depth=np.where(active[paths[:,level]],level+1,depth)
                chunks=[]
                for start in range(0,len(x),64):
                    last=start+64;chunks.append(head(h[start:last],yhat[start:last],root[start:last],codes[start:last],depth[start:last],np))
                return np.concatenate(chunks),depth
            timings={}
            if u==65536:
                for requested in (1,2,3):
                    timings[str(requested)]={}
                    expected=array(projection['coordinates'][name]['calibration'])
                    for count in (1,32,256,1024):
                        values=[]
                        for repeat in range(5):
                            t=time.monotonic();placed,depth=pipeline(timing_input[:count],requested);torch.cuda.synchronize();values.append(time.monotonic()-t)
                        root=array(books['normalized']['calibration']['root'])[:count];wanted=root.copy()
                        for level in (1,2,3):wanted[depth==level]=expected[:count][depth==level,level-1]
                        if not np.array_equal(placed,wanted):raise AssertionError('Full canonical-input pipeline differs from scoredselectedview')
                        timings[str(requested)][str(count)]=dict(seconds=values,median_seconds=float(np.median(values)),p95_seconds=float(np.quantile(values,.95,method='linear')),rows=count,exact_saved_selectedview_bits=True)
            records[name]=dict(load_capture_seconds=load,qualification=checks,canonical_input_pipeline_warm=timings,source=fit['exports'][name])
            write(out/'progress.json',dict(completed=list(records),elapsed_seconds=time.monotonic()-begun));del head,model;torch.cuda.empty_cache()
    c=storage['C-u65536']['state_tensor_bytes'];a=storage['A-u65536']['state_tensor_bytes']
    return dict(scientific=spec['scientific'],models=records,head_storage=storage,C_vs_A_incremental_tensor_reduction=(a-c)/a,parent_load_capture_seconds=parent_load_capture,router_first_call_after_panel_seconds=router_first_call,qualification_population='128ascendingtraining+128calibration,all6heads,all3actualdepths; no developmentselection',timing_scope='Freshworkerloadsimmutableparents/heads/books. Warmendtoendfromcanonical768FP32 throughbothparentmodels,FP64normalization,CPUresidualrouting,fallbackandhead. 5trialsper1/32/256/1024 for9finalrequestedviews. IncludesCPU/GPUcopies; excludesrawembeddingcanonicalization,index/search/load/displaytransfer/importtime. OSfilescacheuncontrolled; no diskcoldclaim.',projection=bind(spec['projection_result']),storage_scope='State tensor bytes include actualpackedA andregistrybuffers; wholedeploymentdependencyunion/serializedstate is separate, no whole-service20%claim.')

def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
