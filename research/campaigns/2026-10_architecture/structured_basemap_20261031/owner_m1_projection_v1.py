"""Frozen full M1 roots/features, with common E windows and original roles."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def project(spec,out,np,torch):
    from . import m1_components_v1 as components,m1_geometry_batched_v1 as geometry
    from .owner_r4_assets_v1 import save_array
    components.geometry=geometry;device=torch.device('cuda:0');source=read(spec['source_result'])['result'];fit=read(spec['root_result'])
    if fit['status']!='complete' or fit['result']['successful_updates_each']!=161551 or fit['result']['pilot']:raise ValueError('Complete original three roots required')
    fit=fit['result'];timings={};models={};proto_pos=np.load(checked(source['prototypes']['positions']),allow_pickle=False);proto_ids=np.load(checked(source['prototypes']['ids']),allow_pickle=False);proto_order=np.argsort(proto_ids,kind='stable')
    def array(b):return np.load(checked(b),allow_pickle=False)
    for update in (161551,80776) if spec['mode']=='evaluation' else (161551,):
        for m in components.encoder_roster():
            b=fit['exports'][str(update)][m.arm]['model'];payload=torch.load(checked(b),map_location='cpu',weights_only=False)
            if payload['successful_updates']!=update:raise ValueError('Wrong M1 checkpoint')
            m.load_state_dict(payload['model']);models[(update,m.arm)]=m.to(device).eval().requires_grad_(False)
    def roots(role_name,canonical,update,keep_hidden):
        start=time.monotonic();raw=np.load(checked(canonical),allow_pickle=False,mmap_mode='r');n=len(raw);folder=out/'scratch'/role_name/f'u{update}';folder.mkdir(parents=True,exist_ok=True);exports={};cache={}
        for name in ('E32-scale','E32-radial','E16xH16'):
            m=models[(update,name)];y=np.empty((n,3),np.float32)
            if keep_hidden:e=np.empty((n,16),np.float32);v=np.empty((n,16),np.float64);uncapped=np.empty((n,32),np.float32)
            with torch.no_grad():
                for first in range(0,n,4096):
                    count=min(4096,n-first);padded=np.zeros((4096,768),np.float32);padded[:count]=raw[first:first+count]
                    with geometry.batch_checks():yy,ee,vv,scalar,rr=m(torch.as_tensor(padded,device=device),body_amp=False)
                    y[first:first+count]=yy[:count].cpu().numpy()
                    if keep_hidden:e[first:first+count]=ee[:count].float().cpu().numpy();v[first:first+count]=vv[:count].cpu().numpy();uncapped[first:first+count]=rr[:count].cpu().numpy()
            f=folder/name;f.mkdir();record=dict(root=save_array(f/'root.npy',y),scalar=float(scalar),model=fit['exports'][str(update)][name]['model'])
            if keep_hidden:
                record.update(e=save_array(f/'e.npy',e),v=save_array(f/'v.npy',v),raw=save_array(f/'raw.npy',uncapped));cache[name]=(e,v,y);del uncapped
            exports[name]=record
        raw._mmap.close();torch.cuda.synchronize();timings[f'{role_name}-u{update}-roots']=time.monotonic()-start
        return exports,cache
    def common_features(role_name,exports,cache,prototypes):
        start=time.monotonic();e,v,_=cache['E32-scale'];n=len(e);folder=out/'scratch'/role_name/'features';folder.mkdir(parents=True,exist_ok=True);protos=prototypes['E32-scale'];pe=torch.as_tensor(array(protos['e'])[proto_order],device=device).double();pv=torch.as_tensor(array(protos['v'])[proto_order],device=device);scalar=torch.tensor(exports['E32-scale']['scalar'],device=device,dtype=torch.float64);membership=np.empty(n,np.int32);gaps=np.empty((n,2),np.float64)
        with torch.no_grad():
            for first in range(0,n,4096):
                ee=torch.as_tensor(e[first:first+4096],device=device).double();vv=torch.as_tensor(v[first:first+4096],device=device);de=ee[:,None,:]-pe[None,:,:];dv=vv[:,None,:]-pv[None,:,:]
                distance=geometry.dot(de,de)+scalar*scalar*geometry.dot(dv,dv);order=torch.argsort(distance,dim=1,stable=True);membership[first:first+len(ee)]=proto_order[order[:,0].cpu().numpy()];gaps[first:first+len(ee)]=torch.sqrt(torch.gather(distance,1,order[:,:2])).cpu().numpy()
        features={};wide={}
        for head,arm,tangent in [('E_scale','E32-scale',False),('E_radial','E32-radial',False),('H_log','E16xH16',False),('H_tangent','E16xH16',True)]:
            e,v,_=cache[arm];pe=torch.as_tensor(array(prototypes[arm]['e']),device=device).double();pv=torch.as_tensor(array(prototypes[arm]['v']),device=device);scalar=torch.tensor(exports[arm]['scalar'],device=device,dtype=torch.float64);values=np.empty((n,32),np.float64)
            with torch.no_grad():
                for first in range(0,n,4096):
                    ee=torch.as_tensor(e[first:first+4096],device=device).double();vv=torch.as_tensor(v[first:first+4096],device=device);chart=torch.as_tensor(membership[first:first+4096],device=device,dtype=torch.long)
                    with geometry.batch_checks():value=geometry.chart_feature(ee,vv,pe[chart],pv[chart],scalar,arm,tangent_control=tangent)
                    values[first:first+len(ee)]=value.cpu().numpy()
            wide[head]=save_array(folder/(head+'-FP64.npy'),values);features[head]=save_array(folder/(head+'-FP32.npy'),values.astype(np.float32))
        charts=save_array(folder/'common-E-charts.npy',membership);gap=save_array(folder/'common-E-nearest-two-distances.npy',gaps);torch.cuda.synchronize();timings[role_name+'-common-route-features']=time.monotonic()-start
        return dict(projection=exports,features=features,features_FP64=wide,charts=charts,common_E_nearest_two_distances=gap,chart_counts=np.bincount(membership,minlength=16).tolist())
    if spec['mode']=='training':
        exports,cache=roots('train',source['canonical_input'],161551,True);prototypes={}
        for arm,(e,v,y) in cache.items():
            folder=out/'retained'/arm;folder.mkdir();prototypes[arm]=dict(e=save_array(folder/'prototype-e.npy',e[proto_pos]),v=save_array(folder/'prototype-v.npy',v[proto_pos]),root=save_array(folder/'prototype-root.npy',y[proto_pos]))
        result=common_features('train',exports,cache,prototypes);result['prototypes']=prototypes
    elif spec['mode']=='evaluation':
        training=read(spec['training_projection_result'])['result'];prototypes=training['prototypes'];role_source=read(checked(spec['evaluation_source']))['result'];roles={}
        for name in ('reference_clean','dev','fitted_A'):
            canonical=role_source['roles'][name]['canonical_parent'];exports,cache=roots(name,canonical,161551,True);roles[name]=common_features(name,exports,cache,prototypes);roles[name]['half_projection']=roots(name,canonical,80776,False)[0];roles[name]['source_role']=role_source['roles'][name];del cache
        half_training=roots('train',source['canonical_input'],80776,False)[0];result=dict(roles=roles,half_training_projection=half_training,training_projection=bind(spec['training_projection_result']),prototypes=prototypes,evaluation_source=spec['evaluation_source'])
    else:raise ValueError('Unknown full M1 projection scope')
    result.update(timings=timings,source=bind(spec['source_result']),root_result=bind(spec['root_result']),scientific=spec['scientific'],pilot=False,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scope='Full original final/half canonicalFP32 body, nativeFP64 geometry, saved actual3D root coordinates. Final commonE top1 with stableprototypeID ties; FP64 features andactualFP32headinputs bothpersisted. No candidate scoring orbestcheckpoint selection.')
    return result


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=project(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
