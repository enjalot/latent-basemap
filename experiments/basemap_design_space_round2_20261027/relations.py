"""Fixed source-neighborhood context selection shared by two independent questions."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,normalized
import numpy as np
import sys,time
REG=ROOT/'registrations/source-contexts-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-source-contexts-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        selection='512 evenly spaced training anchors and128 evenly spaced exposed dev anchors. For each choose256 nearest training-support rows by full FP32 cosine GEMM and stable sourceID ties. Training anchor retained as a fitted reference; dev anchor never inserted into the teacher fit. All65,536 training rows eligible. No new embedding or learned graph.',
        targets='Fixed sampled pairs:524288 training pairs and65536 dev pairs, half source-neighbor pairs and half uniform nonself. Training source-neighbor choices use nearest15 among sharedtraining support. Validation pairs are dev-to-dev, with local source-neighbor15 and uniform. Used for learning/constant-calibration diagnostics; source graph signatures retain2M full support.',
        numerical='Context selection is declared FP32 cosine arithmetic, TF32off. Four scalar source witnesses, maximum distance discrepancy<2e-6; context selection is a recipe, not certifiedFP64 or source retrieval truth. Exact source truth separately qualified.',
        forecast=dict(gpu_wall_each=600,threads=4,memory_gib=12,new_disk_gib=.1),stopping='One fixed roster, no context selection on teacher outcomes.'))
    for ds in DATASETS:
        j=spec('03-relations-'+ds,MODULE+'.relations',['run',ds],threads=4,memory=12,seconds=600,disk=.035,gpu=True,outputs=[ROOT/'data'/ds/'relations.json'],card='shared',experiment='BDS-R2-source-contexts-v1',registration=REG,sources=[__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')])
        j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(ROOT/'data'/ds/'audit.json'),status='complete')])

def nearest(x,r,ids,query_ids,k,batch=128):
    import torch
    rt=torch.as_tensor(r,device='cuda');order=np.argsort(ids,kind='stable');order_gpu=torch.as_tensor(order,device='cuda');out=[]
    for start in range(0,len(x),batch):
        d=1-torch.as_tensor(x[start:start+batch],device='cuda')@rt.T
        d[:,order_gpu]=d[:,order_gpu] # no-op preserves declared full population
        if query_ids is not None:
            mask=torch.as_tensor(query_ids[start:start+batch,None]==ids[None,:],device='cuda');d.masked_fill_(mask,float('inf'))
        ranked=torch.argsort(d[:,order_gpu],dim=1,stable=True)[:,:k];out.append(order_gpu[ranked].cpu().numpy())
    return np.concatenate(out)

def run(ds):
    from experiments.benchmark_20261019.truth import source_distances
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json')
    x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));q=normalized(np.load(checked(a['artifacts']['dev_queries']['raw'])))
    ids=np.load(checked(a['artifacts']['train_2m']['roles']))['ids'];qi=np.load(checked(a['artifacts']['dev_queries']['roles']))['ids'];rng=np.random.default_rng(2026102793)
    near=nearest(x,x,ids,ids,15);qnear=nearest(q,x,ids,None,15);qqnear=nearest(q,q,qi,qi,15)
    fitanchor=np.linspace(0,len(x)-1,512,dtype=int);devanchor=np.linspace(0,len(q)-1,128,dtype=int)
    contexts=nearest(np.concatenate((x[fitanchor],q[devanchor])),x,ids,None,256)
    errors=[]
    for i in np.linspace(0,len(q)-1,4,dtype=int):
        d=source_distances(q[i],x,'cosine');gemm=1-q[i]@x.T;errors.append(float(np.max(np.abs(d-gemm))))
    assert max(errors)<2e-6
    pairs={}
    for name,n,table,count in [('fit',len(x),near,524288),('validation',len(q),qqnear,65536)]:
        ii=rng.integers(n,size=count,dtype=np.int32);jj=rng.integers(n-1,size=count,dtype=np.int32);jj+=jj>=ii
        mask=np.arange(count)%2==0;jj[mask]=table[ii[mask],rng.integers(15,size=mask.sum())]
        pairs[name]=np.column_stack((ii,jj));assert np.all(ii!=jj)
    path=folder/'relations.npz';np.savez(path,fit_contexts=contexts[:512],dev_contexts=contexts[512:],fit_anchors=fitanchor,dev_anchors=devanchor,fit_nearest=near,dev_nearest=qnear,**{k+'_pairs':v for k,v in pairs.items()})
    immutable(folder/'relations.json',dict(status='complete',experiment_id='BDS-R2-source-contexts-v1',registration=bind(REG),arrays=bind(path),scalar_distance_error=errors,training_unique_rows=int(np.unique(pairs['fit']).size),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
