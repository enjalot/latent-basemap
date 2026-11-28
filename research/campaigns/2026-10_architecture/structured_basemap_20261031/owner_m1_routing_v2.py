"""Frozen native M1 routers/gamma/tree; no quality-based choice or new fitting."""
from pathlib import Path
import sys,time,traceback,math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_assets_v1 import save_array
from .owner_m1_cohorts_v1 import array


def fit_tree(values,ids):
    nodes=[]
    def recurse(pos,depth,leaf):
        index=len(nodes);nodes.append(None)
        if depth==4:nodes[index]=dict(leaf=leaf,count=len(pos));return index
        x=values[pos].astype(np.float64)
        if len(pos):
            mean=np.array([math.fsum(x[:,j])/len(x) for j in range(3)]);variance=[math.fsum((x[:,j]-mean[j])**2)/len(x) for j in range(3)];axis=int(np.argmax(variance));order=np.lexsort((ids[pos],x[:,axis]));v=x[order,axis];n=len(v);threshold=float(v[n//2]) if n%2 else float(.5*v[n//2-1]+.5*v[n//2]);mask=x[:,axis]<threshold;ties=int((x[:,axis]==threshold).sum())
        else:axis=0;threshold=0.;mask=np.zeros(0,bool);ties=0;variance=[0.,0.,0.]
        left=recurse(pos[mask],depth+1,leaf*2);right=recurse(pos[~mask],depth+1,leaf*2+1);nodes[index]=dict(axis=axis,threshold=threshold,left=left,right=right,count=len(pos),ties_at_cut=ties,variance=variance)
        return index
    recurse(np.arange(len(values)),0,0);return nodes

def tree_route(values,nodes):
    result=np.empty(len(values),np.int32)
    def recurse(index,pos):
        node=nodes[index]
        if 'leaf' in node:result[pos]=node['leaf'];return
        mask=values[pos,node['axis']]<node['threshold'];recurse(node['left'],pos[mask]);recurse(node['right'],pos[~mask])
    recurse(0,np.arange(len(values)));return result

def main(path):
    import torch
    from . import m1_geometry_batched_v1 as g
    from .owner_m1_events_v1 import integer53
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();guard=threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    try:
        source=read(spec['source_result'])['result'];train=read(spec['training_projection_result'])['result'];evaluation=read(spec['evaluation_projection_result'])['result'];cohorts=read(spec['cohorts_result'])['result'];evalsource=read(spec['evaluation_source_result'])['result'];proto_order=np.argsort(array(source['prototypes']['ids']),kind='stable');protos=train['prototypes']
        key=source['stage_keys']['calibration-pairs'];pairs=np.empty((32768,2),np.int64)
        for slot in range(32768):
            left,_=integer53(0,slot,0,0,1000000,*key);right,_=integer53(0,slot,0,1,999999,*key);pairs[slot]=left,right+int(right>=left)
        h=train['projection']['E16xH16'];v=array(h['v']);scalar=torch.tensor(h['scalar'],dtype=torch.float64);vp=torch.from_numpy(v[pairs[:,0]]);vq=torch.from_numpy(v[pairs[:,1]])
        with torch.no_grad(),g.batch_checks():hh,_=g.stable_geometry(vp,vq,scalar);dv=vp-vq;dd=g.dot(dv,dv)
        def median(x):x=np.sort(x);n=len(x);return float(x[n//2]) if n%2 else float(.5*x[n//2-1]+.5*x[n//2])
        numerator=median(hh.numpy());denominator=median(dd.numpy());degenerate=denominator==0;raw=1. if degenerate else math.sqrt(numerator/denominator);gamma=float(np.clip(raw,.25,4));gamma_record=dict(gamma=gamma,unclipped=raw,numerator=numerator,denominator=denominator,degenerate=degenerate,pairs=save_array(out/'retained/gamma-pairs.npy',pairs));del v,vp,vq
        cal=array(source['preparation_orders']['calibration-rows']);trainroot=array(train['projection']['E32-scale']['root']);nodes=fit_tree(trainroot[cal],array(source['roles']['ids'])[cal]);write(out/'retained/E-root-tree.json',dict(nodes=nodes,calibration_positions=source['preparation_orders']['calibration-rows'],scope='Training-only depth4 exactmedian tree; equality goesright, empty leaves retained.'))
        routes={};roles={'train':train,**evaluation['roles']}
        metrics=[('E-native','E32-scale',None),('radial-native','E32-radial',None),('H-native','E16xH16',None),('H-flat','E16xH16',1.),('H-scaled','E16xH16',gamma)]
        for role,data in roles.items():
            folder=out/'retained'/role;folder.mkdir();scratch=out/'scratch'/role;scratch.mkdir();routes[role]={}
            for metric,arm,override in metrics:
                values=data['projection'][arm];e=array(values['e']).astype(np.float64);v=array(values['v']);pe=array(protos[arm]['e'])[proto_order].astype(np.float64);pv=array(protos[arm]['v'])[proto_order];scalar=torch.tensor(values['scalar'] if override is None else override,dtype=torch.float64);n=len(e);distance=np.empty((n,16),np.float64)
                with torch.no_grad():
                    for first in range(0,n,4096):
                        count=min(4096,n-first);ee=torch.from_numpy(e[first:first+count]);vv=torch.from_numpy(v[first:first+count])
                        for j in range(16):
                            with g.batch_checks():dist,_=g.hidden_squared(ee,vv,torch.from_numpy(pe[j]).expand(count,16),torch.from_numpy(pv[j]).expand(count,16),scalar,arm if override is None else 'E32-scale')
                            distance[first:first+count,j]=dist.numpy()
                order=np.argsort(distance,axis=1,kind='stable');near=proto_order[order[:,:3]].astype(np.int32);nearest=np.sqrt(np.take_along_axis(distance,order[:,:3],axis=1));ties=np.count_nonzero(distance==np.take_along_axis(distance,order[:,:1],axis=1),axis=1).astype(np.int32)
                if metric=='E-native' and not np.array_equal(near[:,0],array(data['charts'])):raise AssertionError('CPU native E top1 differs from canonical export')
                routes[role][metric]=dict(top3=save_array(folder/(metric+'-top3.npy'),near),nearest3=save_array(folder/(metric+'-nearest3.npy'),nearest),top1_ties=save_array(folder/(metric+'-top1-ties.npy'),ties),prototype_distances_squared=save_array(scratch/(metric+'-all16-squared.npy'),distance),column_prototype_indices=proto_order.tolist(),top1_counts=np.bincount(near[:,0],minlength=16).tolist(),certificate_grid=[0,.001,.01,.1,1],certificate_top1=[float(np.mean(2*d<nearest[:,1]-nearest[:,0])) for d in [0,.001,.01,.1,1]],certificate_top2=[float(np.mean(2*d<nearest[:,2]-nearest[:,1])) for d in [0,.001,.01,.1,1]])
                del e,v,distance
                write(out/'progress.json',dict(role=role,metric=metric,elapsed_seconds=time.monotonic()-start))
            root=array(data['projection']['E32-scale']['root']);leaves=tree_route(root,nodes);routes[role]['E-root-tree']=dict(top3=save_array(folder/'tree-leaf.npy',leaves[:,None]),top1_counts=np.bincount(leaves,minlength=16).tolist())
        panels={}
        for panel,qrole,n in [('clean','dev',4096),('fitted','fitted_A',512),('unseen_fitted','dev',512)]:
            c=cohorts['panels'][panel];ids=array(c['ids']);near=array(routes[qrole]['E-native']['nearest3'])[:n];charts=array(routes[qrole]['E-native']['top3'])[:n,0];margin=(near[:,1]-near[:,0])/np.maximum(near[:,1],1e-12);order=np.lexsort((ids,margin));boundary=np.zeros(n,bool);boundary[order[:n//4]]=True;masks={'all':np.ones(n,bool),'common-E-boundary-quartile':boundary,'common-E-interior-remainder':~boundary}
            for key in ('source_density','support_distance'):
                bins=array(c[key+'_quartile']);masks.update({f'{key}_quartile{i+1}':bins==i for i in range(4)})
            masks.update({f'common-E-chart{j}':charts==j for j in range(16)});f=out/'retained'/('cohorts-'+panel);f.mkdir();panels[panel]=dict(masks={k:save_array(f/(k+'.npy'),v) for k,v in masks.items()},margin=save_array(f/'margin.npy',margin),source_only=c)
            if len(masks)!=27:raise AssertionError('All27 cohorts required')
        write(out/'result.json',dict(status='complete',result=dict(routes=routes,gamma=gamma_record,tree=bind(out/'retained/E-root-tree.json'),panels=panels,scientific=spec['scientific'],source=bind(spec['source_result']),training_projection=bind(spec['training_projection_result']),evaluation_projection=bind(spec['evaluation_projection_result']),scope='Five native/unit routers plus Eroot tree, fulltraining/reference/query roles. Intrinsic unsquared metric gaps/certificates only. Common E cohort masks fixed before candidate quality, no top2 heads or coordinate pooling.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
