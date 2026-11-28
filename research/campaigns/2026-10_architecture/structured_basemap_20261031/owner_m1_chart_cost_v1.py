"""Training-only full-million chart preparation for complete M1 admission."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def projection(spec,out,np,torch):
    from . import m1_components_v1 as components,m1_geometry_batched_v1 as geometry
    from .owner_r4_assets_v1 import save_array
    components.geometry=geometry
    source=read(spec['source_result'])['result'];cost=read(checked(spec['root_cost_result']))['result']
    def array(b):return np.load(checked(b),allow_pickle=False)
    proto_pos=array(source['prototypes']['positions']);proto_ids=array(source['prototypes']['ids'])
    order=np.argsort(proto_ids,kind='stable');device=torch.device('cuda:0');n=1000000
    raw=np.load(checked(source['canonical_input']),allow_pickle=False,mmap_mode='r')
    models={};timings={};cache={};scalar={};exports={};started=time.monotonic()
    for model in components.encoder_roster():
        name=model.arm;model.load_state_dict(torch.load(checked(cost['exports'][name]['model']),map_location='cpu',weights_only=False)['model'])
        model=model.to(device).eval().requires_grad_(False);models[name]=model
        root=np.empty((n,3),np.float32);e=np.empty((n,16),np.float32);v=np.empty((n,16),np.float64)
        before=time.monotonic()
        with torch.no_grad():
            for first in range(0,n,4096):
                amount=min(4096,n-first);block=np.zeros((4096,768),np.float32);block[:amount]=raw[first:first+amount]
                x=torch.as_tensor(block,device=device)
                with geometry.batch_checks():y,ev,vv,s,unused=model(x,body_amp=False)
                root[first:first+amount]=y[:amount].cpu().numpy();e[first:first+amount]=ev[:amount].float().cpu().numpy();v[first:first+amount]=vv[:amount].cpu().numpy()
        torch.cuda.synchronize();timings[name+'-full1M-root-and-hidden']=time.monotonic()-before
        scalar[name]=float(s);cache[name]=(e,v,root)
        folder=out/'retained'/name;folder.mkdir()
        exports[name]=dict(root=save_array(folder/'root.npy',root),e=save_array(folder/'e.npy',e),v=save_array(folder/'v.npy',v),scalar=float(s),pilot_model=cost['exports'][name]['model'])
        write(out/'progress.json',dict(stage='projection',complete=list(exports),elapsed_seconds=time.monotonic()-started))
    raw._mmap.close()
    before=time.monotonic();e,v,root=cache['E32-scale'];pe=torch.as_tensor(e[proto_pos][order],device=device).double();pv=torch.as_tensor(v[proto_pos][order],device=device)
    membership=np.empty(n,np.int32);s=torch.tensor(scalar['E32-scale'],device=device,dtype=torch.float64)
    with torch.no_grad():
        for first in range(0,n,4096):
            ev=torch.as_tensor(e[first:first+4096],device=device).double();vv=torch.as_tensor(v[first:first+4096],device=device)
            # Ordered sixteen-dimensional sums preserve the registered metric.
            de=ev[:,None,:]-pe[None,:,:];dv=vv[:,None,:]-pv[None,:,:]
            distance=geometry.dot(de,de)+s*s*geometry.dot(dv,dv)
            membership[first:first+len(ev)]=order[torch.argmin(distance,dim=1).cpu().numpy()]
    torch.cuda.synchronize();timings['full1M-common-E-route']=time.monotonic()-before
    features={}
    for head,arm,tangent in [('E_scale','E32-scale',False),('E_radial','E32-radial',False),('H_log','E16xH16',False),('H_tangent','E16xH16',True)]:
        before=time.monotonic();e,v,_=cache[arm];pe=torch.as_tensor(e[proto_pos],device=device).double();pv=torch.as_tensor(v[proto_pos],device=device);s=torch.tensor(scalar[arm],device=device,dtype=torch.float64);values=np.empty((n,32),np.float32)
        with torch.no_grad():
            for first in range(0,n,4096):
                ev=torch.as_tensor(e[first:first+4096],device=device).double();vv=torch.as_tensor(v[first:first+4096],device=device);chart=torch.as_tensor(membership[first:first+4096],device=device,dtype=torch.long)
                with geometry.batch_checks():f=geometry.chart_feature(ev,vv,pe[chart],pv[chart],s,arm,tangent_control=tangent)
                values[first:first+len(ev)]=f.float().cpu().numpy()
        torch.cuda.synchronize();timings[head+'-full1M-features']=time.monotonic()-before;features[head]=save_array(out/'retained'/(head+'-features.npy'),values)
    return dict(projection=exports,features=features,charts=save_array(out/'retained/common-E-charts.npy',membership),chart_counts=np.bincount(membership,minlength=16).tolist(),timings=timings,source=bind(spec['source_result']),root_cost=spec['root_cost_result'],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scope='Cost-only original training1M, saved64update pilot roots. No quality outcome. These caches never initialize or substitute for fullproduction. Local graph/event construction, fourhead pilot, frame/observer/scorer measurements remain separate.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
