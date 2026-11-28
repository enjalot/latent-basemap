"""Original CUDA FP32 cosine source severity with every fractional map boundary."""
from pathlib import Path
import gc,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def compute(spec,out,np,torch):
    from experiments.benchmark_20261019.truth_gpu import _cuda_distance
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_assets_v1 import save_array
    from .architecture_tail_profiles_v1 import distribution
    boundary=read(spec['boundary_result'])['result'];data=read(checked(spec['evaluation_source']))['result'];device='cuda:0';start=time.monotonic()
    def load(b):return np.load(checked(b),allow_pickle=False)
    ri=load(data['roles']['reference']['ids']);rf=load(data['roles']['reference']['families']);reference=np.load(checked(data['roles']['reference']['canonical_parent']),mmap_mode='r',allow_pickle=False);rx=torch.empty((len(ri),768),device=device,dtype=torch.float32)
    for first in range(0,len(ri),4096):rx[first:first+4096]=torch.from_numpy(np.array(reference[first:first+4096],copy=True)).to(device)
    reference._mmap.close();rn=torch.linalg.vector_norm(rx,ord=2,dim=1)
    if not bool(torch.isfinite(rn).all() and (rn>0).all()):raise ValueError('Original cosine reference norms invalid')
    all_records={};source_checks={};timings={}
    for role in ('dev','calibration'):
        role_start=time.monotonic();truth=unbundle(data['panels'][role]['truth']);qi=load(data['roles'][role]['ids']);qf=load(data['roles'][role]['families']);qx=torch.from_numpy(load(data['roles'][role]['canonical_parent'])).to(device);n=len(qi)
        if n%32 or np.intersect1d(qi,ri).size or np.intersect1d(qf,rf).size:raise ValueError('Original aligned32querytile and clean family exclusions differ')
        ordered=np.argsort(ri,kind='stable');target_pos=ordered[np.searchsorted(ri[ordered],truth['ids'])];target_q=np.repeat(np.arange(n),np.diff(truth['offsets']));target_distance=np.full(len(target_pos),np.nan,np.float32);source_strict=np.zeros(n,np.int64);source_ties=np.zeros(n,np.int64);prepared={}
        for name,d in boundary['profiles'].items():
            if d['profile']['query_role']!=role:continue
            arr={k:load(b) for k,b in d['arrays'].items()};arr['rows']=np.repeat(np.arange(n),np.diff(arr['offsets']));arr['parts']=np.zeros((4,n),np.float64);arr['strict_parts']=np.zeros((4,n),np.float64);arr['tie_parts']=np.zeros((4,n),np.float64);arr['strict_dense']=np.zeros(n,np.int64);arr['ties_dense']=np.zeros(n,np.int64)
            if arr['dense_fullscan_required'].any():
                a,b=d['profile']['columns'];mm=np.load(checked(d['profile']['reference_state']),mmap_mode='r');rm=torch.from_numpy(np.array(mm[:,a:b],dtype=np.float64,copy=True)).to(device);mm._mmap.close();mm=np.load(checked(d['profile']['query_state']),mmap_mode='r');qm=torch.from_numpy(np.array(mm[:,a:b],dtype=np.float64,copy=True)).to(device);mm._mmap.close();arr['gpu_map_reference']=rm;arr['gpu_map_query']=qm
            prepared[name]=(d,arr)
        with torch.no_grad():
            for qb in range(0,n,32):
                qe=qb+32;query=qx[qb:qe];qn=torch.sqrt((query*query).sum(dim=1,dtype=torch.float32));source_cut=torch.from_numpy(truth['cutoff'][qb:qe]).to(device)
                if not bool(torch.isfinite(qn).all() and (qn>0).all()):raise ValueError('Original cosine query norm invalid')
                for chunk,rb in enumerate(range(0,len(ri),262144)):
                    re=min(rb+262144,len(ri));distance=_cuda_distance(torch,query,rx[rb:re],'cosine',qn,rn[rb:re])
                    if not bool(torch.isfinite(distance).all()):raise FloatingPointError('Nonfinite original source distances')
                    source_strict[qb:qe]+=(distance<source_cut[:,None]).sum(1).cpu().numpy();source_ties[qb:qe]+=(distance==source_cut[:,None]).sum(1).cpu().numpy()
                    match=(target_q>=qb)&(target_q<qe)&(target_pos>=rb)&(target_pos<re)
                    target_distance[match]=distance[torch.from_numpy(target_q[match]-qb).to(device),torch.from_numpy(target_pos[match]-rb).to(device)].cpu().numpy()
                    for name,(d,a) in prepared.items():
                        take=(a['rows']>=qb)&(a['rows']<qe)&(a['positions']>=rb)&(a['positions']<re)
                        rows=a['rows'][take];positions=a['positions'][take]
                        if len(rows):
                            values=distance[torch.from_numpy(rows-qb).to(device),torch.from_numpy(positions.astype(np.int64)-rb).to(device)].cpu().numpy().astype(np.float64);excess=np.maximum(values-truth['cutoff'][rows].astype(np.float64),0)*a['probabilities'][take]
                            for row in np.unique(rows):a['parts'][chunk,row]=math.fsum(float(v) for v in excess[rows==row])
                        dense=np.flatnonzero(a['dense_fullscan_required'][qb:qe])+qb
                        if len(dense):
                            qq=a['gpu_map_query'][torch.from_numpy(dense).to(device)];rr=a['gpu_map_reference'][rb:re];map_distance=torch.zeros((len(dense),re-rb),device=device,dtype=torch.float64)
                            for col in range(rr.shape[1]):
                                delta=qq[:,col,None]-rr[None,:,col];map_distance+=delta*delta
                            cutoff=torch.from_numpy(a['map_cutoffs'][dense]).to(device);inside=map_distance<cutoff[:,None];ties=map_distance==cutoff[:,None];excess=(distance[torch.from_numpy(dense-qb).to(device)].double()-torch.from_numpy(truth['cutoff'][dense].astype(np.float64)).to(device)[:,None]).clamp_min(0)
                            a['strict_dense'][dense]+=inside.sum(1).cpu().numpy();a['ties_dense'][dense]+=ties.sum(1).cpu().numpy();a['strict_parts'][chunk,dense]=(excess*inside).sum(1).cpu().numpy();a['tie_parts'][chunk,dense]=(excess*ties).sum(1).cpu().numpy()
                if qb%256==0:write(out/'progress.json',dict(role=role,complete_queries=qe,role_queries=n,elapsed_seconds=time.monotonic()-start))
        # Original truth is an independent identity witness for the exact source
        # arithmetic used here, including full cutoff-tie counts and masses.
        for row in range(n):
            lo,hi=truth['offsets'][row:row+2];s=int(source_strict[row]);t=int(source_ties[row]);v=target_distance[lo:hi]
            if not s<15<=s+t or s+t!=hi-lo or not np.isfinite(v).all() or np.any(v>truth['cutoff'][row]):raise ValueError('Originalsource fullcutoff/tie identity did not reproduce')
            weights=np.where(v<truth['cutoff'][row],1.,(15-s)/t)
            if not np.array_equal(weights,truth['weights'][lo:hi]):raise ValueError('Originalsource fractional masses did not reproduce')
        source_checks[role]=dict(fullquery_cutoff_tie_ID_mass_exact=True,queries=n,arithmetic=truth['distance_arithmetic'],backend=truth['backend'],original_truth=data['panels'][role]['truth'],query_tile=32,reference_tile=262144,reference_norm='torch.linalg.vector_norm fullresident1M',query_norm='sqrt(FP32sum(q*q)) onactual32tile')
        for name,(d,a) in prepared.items():
            sums=np.asarray([math.fsum(float(v) for v in a['parts'][:,row]) for row in range(n)]);dense=np.flatnonzero(a['dense_fullscan_required']);strict=a['strict_counts'].copy();ties=a['tie_counts'].copy()
            for row in dense:
                s=int(a['strict_dense'][row]);t=int(a['ties_dense'][row]);k=min(15,int(a['eligible_counts'][row]))
                if not s<k<=s+t:raise ValueError('Dense complete map cutoff partition invalid')
                strict[row]=s;ties[row]=t;sums[row]=math.fsum(a['strict_parts'][:,row])+(k-s)/t*math.fsum(a['tie_parts'][:,row])
            denom=np.minimum(15,a['eligible_counts']);severity=np.divide(sums,denom,out=np.full(n,np.nan),where=denom>0);folder=out/'retained'/name;folder.mkdir();arrays={k:save_array(folder/(k+'.npy'),v) for k,v in dict(severity=severity,map_strict_count=strict,map_tie_count=ties,boundary_probability=np.divide(denom-strict,ties,out=np.full(n,np.nan),where=ties>0),query_ids=qi,query_families=qf).items()}
            all_records[name]=dict(arrays=arrays,summary=distribution(severity),definition=d['profile']['definition'],full_fractional_boundary=True,dense_queries=len(dense),source_truth=data['panels'][role]['truth'],map_support=d,aggregation='Sparse:FP64math.fsum inascendingreference chunks/rows. Dense:orderedFP64mapcoordinate arithmetic; FP64CUDA strict/tie partialreductions ineachoriginalreferencechunk thenmath.fsum acrosschunks. ActualFP32cosines promotedFP64 beforeexcess, no source reranking or stableIDtie truncation.')
        timings[role]=time.monotonic()-role_start;del prepared,qx;gc.collect()
    if len(all_records)!=16:raise ValueError('Complete16 original profile severity results required')
    return dict(dataset=boundary['dataset'],profiles=all_records,source_checks=source_checks,timings=timings,boundary=bind(spec['boundary_result']),evaluation_source=spec['evaluation_source'],formula='sum_i P15(i)*max(originalFP32cosine_distance_i-source15_cutoff,0)/min(15,Neligible); completeboundaryties,zerocutoffvalid,emptyeligibleundefined.',scope='Full originalfractionalseverity. Pairedfamilyintervals andharmflags remainseparateconsumer; no threshold/outcome selection.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=compute(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
