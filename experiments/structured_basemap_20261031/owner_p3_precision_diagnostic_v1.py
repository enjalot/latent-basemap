"""Frozen update0 pack decomposition; no optimizer, no changed tolerance."""
from pathlib import Path
import sys,time,traceback
from .durable_common import read,checked,bind,write

def diagnose(spec,out,np,torch):
    from . import p3_components_v1 as old,p3_algebraic_v2 as fast
    from .philox_events_v1 import P3Events
    from .owner_r4_assets_v1 import save_array
    source=read(checked(spec['source_result']))['result'];device=torch.device('cuda:0')
    def array(b):return np.load(checked(b),allow_pickle=False)
    proto=torch.from_numpy(array(source['source']['prototypes']));temps=torch.from_numpy(array(source['source']['temperatures']))
    L,S=old.initial_pair(proto,temps);L.to(device);S.to(device)
    edge={k:torch.from_numpy(array(b)).to(device) for k,b in source['graph_arrays'].items()}
    events=P3Events(edge['left'],edge['right'],edge['weight'],rows=1000000,dataset_id={'openalex':0,'monet':1}[source['dataset']],identity=source['source_identity']);pack=events.events(0)
    unique=torch.unique(torch.cat((pack.left,pack.right)),sorted=True);positions=unique.cpu().numpy()
    canonical=np.load(checked(source['canonical_input']),mmap_mode='r',allow_pickle=False);x=torch.as_tensor(np.array(canonical[positions],copy=True),device=device);canonical._mmap.close()
    frozen=np.load(checked(spec['source_cache']),mmap_mode='r',allow_pickle=False);d=torch.as_tensor(np.array(frozen[positions],copy=True),device=device);frozen._mmap.close()
    arrays={};results={};warm={};started=time.monotonic()
    def stats(a,b):
        error=(a-b).abs();allowed=2e-6+1e-4*b.abs();ratio=error/allowed;flat=int(ratio.argmax());row,dim=divmod(flat,a.shape[1]);return dict(passed=bool((ratio<=1).all()),maximum_absolute=float(error.max()),maximum_tolerance_ratio=float(ratio.max()),failed_elements=int((ratio>1).sum()),worst=dict(row=row,source_training_position=int(positions[row]),component=dim,actual=float(a[row,dim]),reference=float(b[row,dim]),allowed=float(allowed[row,dim])),hidden_maximum_absolute=float(error[:,:32].max()),display_maximum_absolute=float(error[:,32:].max()))
    with torch.no_grad():
        loc,beta,steps=L.effective();delta,weights=old.source_features(d,beta,L.common.temperatures)
        fd,fw=fast.source_features(d,beta,L.common.temperatures)
        arrays['source_features']=dict(delta_maximum_absolute=float((fd-delta).abs().max()),weights_maximum_absolute=[float((a-b).abs().max()) for a,b in zip(fw,weights)])
        for tile in (512,256,len(x)):
            raw=torch.cat([L.common.trunk(x[i:i+tile]) for i in range(0,len(x),tile)]);warm[tile]=old.radial_conversion(raw,8.)
            arrays['raw-trunk-'+str(tile)]=save_array(out/'retained'/('raw-trunk-'+str(tile)+'.npy'),raw.cpu().numpy())
        baseline,path,_=old.field_path(warm[512],loc,delta,weights,steps)
        # Literal tiled reference path certifies that the rowwise decomposition
        # has not silently introduced a different baseline arithmetic.
        literal=torch.cat([old.field_path(warm[512][i:i+512],loc,delta[i:i+512],[w[i:i+512] for w in weights],steps)[0] for i in range(0,len(x),512)])
        if not torch.equal(literal,baseline):raise AssertionError('Full-row old field differs from literal512-row reference')
        baseline_states=[];state=warm[512]
        for step in range(6):state=old.field_step(state,warm[512],loc,delta,weights[step//2],steps[step]);baseline_states.append(state)
        for tile in (512,256,len(x)):
            for field_name,field in [('old',old.field_step),('algebraic',fast.field_step)]:
                for feature_name,ds,ws in [('old',delta,weights),('plain',fd,fw)]:
                    name=f'warm{tile}-{field_name}-{feature_name}';state=warm[tile];steps_report=[]
                    with fast.batch_checks():
                        for step in range(6):state=field(state,warm[tile],loc,ds,ws[step//2],steps[step]);steps_report.append(stats(state,baseline_states[step]))
                    results[name]=dict(warm=stats(warm[tile],warm[512]),steps=steps_report,final=stats(state,baseline),coordinates=save_array(out/'retained'/(name+'.npy'),state.cpu().numpy()))
        for tile in (512,256,len(x)):
            for feature_name,ds,ws in [('old',delta,weights),('plain',fd,fw)]:
                feature=torch.cat((warm[tile],ds,*ws),dim=1)
                raw=warm[tile]+S.output(torch.nn.functional.silu(S.first(feature)))
                result=old.ball8(raw)
                ref_feature=torch.cat((warm[512],delta,*weights),dim=1)
                reference=old.ball8(warm[512]+torch.cat([S.output(torch.nn.functional.silu(S.first(ref_feature[i:i+512]))) for i in range(0,len(x),512)]))
                results[f'S-warm{tile}-{feature_name}']=stats(result,reference)
    return dict(dataset=source['dataset'],successful_updates=0,unique_rows=len(x),update=0,frozen_event_sha256=pack.digest(torch.from_numpy(array(source['roles']['ids'])).to(device)),arrays=arrays,variants=results,literal512_field_parity=True,scope='One frozen initialization/update0 training pack; causal numerical decomposition only. No quality, convergence or family claim. Exact original gate retained.',seconds=time.monotonic()-started)

def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=diagnose(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
