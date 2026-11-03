"""Exhaustive cosine source anchors on actual 4M support, independent of map truth."""
from .common import *
from .public_source import Source
import numpy as np
import time
import sys


class ExactAnchors:
    batch = 256
    def __init__(self,dataset):
        from experiments.tile_zoom_20261022.teacher import setup
        from experiments.benchmark_20261019.parametric_fit import NormalizedRole
        self.torch=setup();torch=self.torch;self.source=Source(dataset);self.dataset=dataset
        g=bind(BENCH/'matrix-templates-v9/openalex-denseon-rowwise-v2/4m/materialized/gather_receipt.json')
        assert bind(g['path'])==g
        self.gather=g;xp=read(g['path'])['output']['path']
        self.xview=NormalizedRole({},dict(vectors=xp,rows=4000000))
        probes=np.linspace(0,3999999,256,dtype=np.int64)
        np.testing.assert_array_equal(self.xview[probes],self.source.vectors('train_4m',probes,normalize=True))
        ids=self.source.arrays('train_4m')[1];assert len(ids)==4000000
        self.order=np.argsort(ids,kind='stable');self.tx=torch.empty((4000000,768),device='cuda')
        t=time.monotonic()
        for first in range(0,4000000,8192):
            self.tx[first:first+8192]=torch.from_numpy(self.xview[self.order[first:first+8192]]).cuda()
        for first in range(0,len(self.tx),8192):
            assert torch.isfinite(self.tx[first:first+8192]).all()
        torch.cuda.synchronize()
        self.preparation_seconds=time.monotonic()-t;self.tie_fallback_rows=0

    def choose(self,similarity):
        torch=self.torch
        _,indices=torch.topk(similarity,16,dim=1,sorted=False)
        indices=indices.sort(dim=1,stable=True).values
        values=similarity.gather(1,indices)
        order=values.sort(dim=1,descending=True,stable=True).indices
        indices=indices.gather(1,order);values=values.gather(1,order)
        ties=values[:,14]==values[:,15]
        for row in torch.nonzero(ties,as_tuple=False).flatten().tolist():
            full=similarity[row].sort(descending=True,stable=True)
            values[row],indices[row]=full.values[:16],full.indices[:16]
        self.tie_fallback_rows+=int(ties.sum())
        return indices[:,:15],values[:,:15]

    def search(self,x):
        torch=self.torch;count=len(x);assert 0<count<=self.batch
        x=x[np.minimum(np.arange(self.batch),count-1)]
        with torch.inference_mode():
            sim=torch.from_numpy(x).cuda()@self.tx.T
            chosen,values=self.choose(sim)
            chosen=chosen[:count].cpu().numpy();values=values[:count].cpu().numpy()
        return self.order[chosen].astype(np.int32),values

    def witness(self,role,row,chosen,values):
        q=self.source.vectors(role,[row],normalize=True)[0].astype(np.float64)
        better=0;selected=np.empty(15,np.float64)
        for first in range(0,4000000,16384):
            x=self.xview[first:first+16384].astype(np.float64)
            sim=x@q;better+=int((sim>float(values[-1])+2e-6).sum())
            mask=(chosen>=first)&(chosen<first+len(x));selected[mask]=sim[chosen[mask]-first]
        assert better<15;assert len(np.unique(chosen))==15
        np.testing.assert_allclose(selected,values,rtol=0,atol=2e-6)
        return dict(role=role,row=int(row),strictly_better_beyond_2e_6=better,selected_value_fp64_max_abs=float(np.abs(selected-values).max()))


def canary(dataset):
    start=time.monotonic();a=ExactAnchors(dataset);torch=a.torch
    # Selection/tie correctness against exhaustive stable sort, including duplicates.
    synthetic=torch.arange(257,device='cuda').float()[None,:].repeat(4,1)
    synthetic[0,:]=1;synthetic[1,100:200]=300;synthetic[2,:50]=400
    chosen,values=a.choose(synthetic)
    full=synthetic.sort(dim=1,descending=True,stable=True)
    assert torch.equal(chosen,full.indices[:,:15]) and torch.equal(values,full.values[:,:15])
    role='proj_8m';count=16384;rows=a.source.arrays(role)[0][:count];order=np.argsort(rows,kind='stable')
    ix=np.empty((count,15),np.int32);vs=np.empty((count,15),np.float32);t=time.monotonic()
    for first in range(0,count,a.batch):
        selected=order[first:first+a.batch];x=a.source.vectors(role,selected,normalize=True)
        ix[selected],vs[selected]=a.search(x)
    torch.cuda.synchronize();seconds=time.monotonic()-t
    witnesses=[a.witness(role,int(r),ix[r],vs[r]) for r in (0,4095,8191,16383)]
    x=a.source.vectors(role,[0,17,4095,8191],normalize=True);ci,cv=a.search(x)
    perm=np.array([3,0,2,1]);pi,pv=a.search(x[perm])
    np.testing.assert_array_equal(ci[perm],pi);np.testing.assert_array_equal(cv[perm],pv)
    with torch.inference_mode():
        padded=x[np.minimum(np.arange(a.batch),len(x)-1)]
        sim=torch.from_numpy(padded).cuda()@a.tx.T
        full=sim[:4].sort(dim=1,descending=True,stable=True)
        np.testing.assert_array_equal(a.order[full.indices[:,:15].cpu().numpy()],ci)
        np.testing.assert_array_equal(full.values[:,:15].cpu().numpy(),cv)
    p=ROOT/'reports'/f'anchors-4m-canary-{dataset}-v1.json'
    write(p,dict(status='passed',dataset=dataset,actual_training_rows=4000000,query_rows=count,
        search_seconds=seconds,preparation_seconds=a.preparation_seconds,rows_per_second=count/seconds,
        estimated_9004096_search_seconds=9004096/count*seconds,stable_tie_fallback_rows=a.tie_fallback_rows,
        scalar_witnesses=witnesses,full_stable_sort_matches=True,permutation_bitwise=True,
        training_gather=a.gather,source=bind(Path(__file__)),registration=bind(ROOT/'registrations/exact-source-anchors4m-v2.json'),
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    a.source.close();print('4M anchor canary',dataset,seconds,9004096/count*seconds,flush=True)


def role(dataset,role_name):
    start=time.monotonic();qual=ROOT/'reports'/f'anchors-4m-canary-{dataset}-v1.json'
    assert read(qual)['status']=='passed' and read(qual)['source']==bind(Path(__file__));assert role_name in ('dev_queries','ref_heldout','proj_8m')
    a=ExactAnchors(dataset);count={'dev_queries':4096,'ref_heldout':1000000,'proj_8m':8000000}[role_name]
    out=ROOT/'anchors-4m'/dataset;out.mkdir(parents=True,exist_ok=True);p=out/f'{role_name}.indices.npy'
    assert not p.exists();value=np.lib.format.open_memmap(p,mode='w+',dtype='<i4',shape=(count,15))
    rows,ids,_,idp=a.source.arrays(role_name);assert not np.isin(ids[:count],a.source.arrays('train_4m')[1]).any()
    order=np.argsort(rows[:count],kind='stable');t=time.monotonic();witness_data={}
    for first in range(0,count,a.batch):
        selected=order[first:first+a.batch];x=a.source.vectors(role_name,selected,normalize=True)
        result,similarities=a.search(x);value[selected]=result
        for row in (0,count-1):
            hit=np.flatnonzero(selected==row)
            if len(hit):witness_data[row]=(result[hit[0]].copy(),similarities[hit[0]].copy())
        if first%(256*1024)==0:print('anchors',dataset,role_name,first,count,flush=True)
    a.torch.cuda.synchronize();search_seconds=time.monotonic()-t;value.flush()
    witnesses=[a.witness(role_name,row,*witness_data[row]) for row in sorted(witness_data)]
    np.testing.assert_array_equal(np.load(p,mmap_mode='r'),value)
    write(out/f'{role_name}.json',dict(status='complete',dataset=dataset,role=role_name,rows=count,
        neighbors=bind(p),stable_ids_prefix_of=bind(idp),source_anchor_training_rows=4000000,
        qualification=bind(qual),training_gather=a.gather,source=bind(Path(__file__)),scalar_witnesses=witnesses,
        preparation_seconds=a.preparation_seconds,search_seconds=search_seconds,tie_fallback_rows=a.tie_fallback_rows,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    a.source.close();print('anchors complete',dataset,role_name,search_seconds,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='canary':canary(sys.argv[2])
    else:role(*sys.argv[2:])
