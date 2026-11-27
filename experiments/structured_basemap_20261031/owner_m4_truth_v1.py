"""M4 complete boundary truth with two exact, bounded source passes."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .architecture_truth_v1 import ordered_distances,complete_truth_identity
from .architecture_rank_v1 import validate_architecture_truth,truth_identity
from experiments.benchmark_20261019.truth import array_sha256
from .owner_r4_truth_v1 import bundle


class Rows:
    def __init__(self,role,positions=None):
        self.data=np.load(checked(role.get('canonical',role.get('canonical_parent'))),mmap_mode='r',allow_pickle=False)
        self.positions=np.load(checked(role['positions']),allow_pickle=False) if 'positions' in role else np.arange(role.get('prefix_rows',len(self.data)))
        if positions is not None:self.positions=self.positions[positions]
        self.shape=(len(self.positions),self.data.shape[1])
    def __len__(self):return len(self.positions)
    def __getitem__(self,key):return np.asarray(self.data[self.positions[key]],np.float32)
    def close(self):self.data._mmap.close()


def build(q,r,qi,ri,qf,rf,provenance,maximum_entries=32000000):
    begun=time.monotonic();n=len(qi);offset=[0];out_ids=[];out_d=[];out_w=[]
    eligible=np.zeros(n,np.int64);cut=np.empty(n,np.float64);strict=np.empty(n,np.int64);tied=np.empty(n,np.int64);mean=np.empty(n,np.float64);distance_seconds=0.;reader_seconds=0.;peak=0
    for qb in range(0,n,32):
        qe=min(qb+32,n);t=time.monotonic();x=np.array(q[np.arange(qb,qe)],copy=True);reader_seconds+=time.monotonic()-t
        best=np.full((qe-qb,15),np.inf,np.float64)
        for rb in range(0,len(ri),8192):
            re=min(rb+8192,len(ri));t=time.monotonic();y=np.array(r[np.arange(rb,re)],copy=True);reader_seconds+=time.monotonic()-t
            t=time.monotonic();d=ordered_distances(x,y);distance_seconds+=time.monotonic()-t
            for local,row in enumerate(range(qb,qe)):
                legal=(ri[rb:re]!=qi[row])&(rf[rb:re]!=qf[row]);eligible[row]+=int(legal.sum())
                joined=np.concatenate((best[local],d[local,legal]));best[local]=np.partition(joined,14)[:15]
        if np.any(eligible[qb:qe]<15):raise ValueError('Insufficient full eligible source population')
        cut[qb:qe]=best.max(axis=1);ids=[[] for _ in range(qe-qb)];dist=[[] for _ in range(qe-qb)]
        for rb in range(0,len(ri),8192):
            re=min(rb+8192,len(ri));t=time.monotonic();y=np.array(r[np.arange(rb,re)],copy=True);reader_seconds+=time.monotonic()-t
            t=time.monotonic();d=ordered_distances(x,y);distance_seconds+=time.monotonic()-t
            for local,row in enumerate(range(qb,qe)):
                legal=(ri[rb:re]!=qi[row])&(rf[rb:re]!=qf[row]);keep=legal&(d[local]<=cut[row]);ids[local].append(ri[rb:re][keep]);dist[local].append(d[local,keep])
            count=offset[-1]+sum(sum(len(v) for v in a) for a in ids);peak=max(peak,count)
            if count>maximum_entries:raise RuntimeError('Complete boundary entry cap exceeded; no truncation')
        for local,row in enumerate(range(qb,qe)):
            ii=np.concatenate(ids[local]);dd=np.concatenate(dist[local]);inside=dd<cut[row];ns=int(inside.sum());nt=int((dd==cut[row]).sum())
            if not(0<=ns<15 and nt>=15-ns):raise ValueError('Invalid complete source boundary')
            order=np.lexsort((ii,~inside));ii=ii[order];dd=dd[order];ww=np.where(dd<cut[row],1.,(15-ns)/nt).astype(np.float64)
            out_ids.append(ii);out_d.append(dd);out_w.append(ww);offset.append(offset[-1]+len(ii));strict[row]=ns;tied[row]=nt;mean[row]=np.sum(dd*ww,dtype=np.float64)/15
    result=dict(offsets=np.asarray(offset,np.int64),ids=np.concatenate(out_ids),weights=np.concatenate(out_w),source_distances_squared=np.concatenate(out_d),eligible_counts=eligible,cutoff=cut,strict_source_count=strict,boundary_source_count=tied,source_top15_mean_squared_distance=mean,
        k=15,metric='squared_l2_on_guarded_canonical_fp32',backend='m4-two-pass-numba-cpu-ordered-fp64-v1',
        distance_arithmetic='FP32 inputs promoted componentwise toFP64; first squared difference then ascending-coordinate additions, fastmath=False,parallel=False. Two complete passes.',
        source_mean_arithmetic='NumPyFP64 weighted sum in strict-first/boundary-second stableID order, divided by15.',
        tie_policy='ExactFP64 equality, complete boundary support, strictmass1,boundarymass(15-s)/t; denominator15.',scope='current_reference',
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),query_families_sha256=array_sha256(qf),reference_families_sha256=array_sha256(rf),
        provenance=provenance,query_batch_rows=32,reference_chunk_rows=8192,maximum_tied_entries=maximum_entries,peak_intermediate_tied_entries=peak,
        timing=dict(reader_seconds=reader_seconds,ordered_distance_seconds=distance_seconds,elapsed_seconds=time.monotonic()-begun),distance_pairs=2*n*len(ri))
    validate_architecture_truth(result,qi,ri,15);result['rank_truth_identity']=truth_identity(result);result['complete_truth_identity']=complete_truth_identity(result)
    return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1)
    q=r=None
    try:
        source=read(checked(spec['source_result']))['result'];roles=source['roles'];qr=roles['S'];rr=roles['R_s']
        positions=np.load(checked(qr['fit_positions']),allow_pickle=False)[:128] if spec['mode']=='training-pilot' else np.arange(16384)
        qi=np.load(checked(qr['ids']),allow_pickle=False)[positions];qf=np.load(checked(qr['families']),allow_pickle=False)[positions];ri=np.load(checked(rr['ids']),allow_pickle=False);rf=np.load(checked(rr['families']),allow_pickle=False)
        q=Rows(qr,positions);r=Rows(rr);truth=build(q,r,qi,ri,qf,rf,dict(scientific=spec['scientific'],source=spec['source_result'],mode=spec['mode'],query_role='S-fit-first128' if spec['mode']=='training-pilot' else 'S-all16384',reference_role='R_s65536'))
        dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        from .owner_r4_assets_v1 import save_array
        arrays={k:save_array(out/'retained'/f'{k}.npy',v) for k,v in dict(query_ids=qi,query_families=qf,reference_ids=ri,reference_families=rf,query_positions_in_S=positions).items()}
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),roles=arrays,source=spec['source_result'],scientific=spec['scientific'],queries=len(qi),references=len(ri),timing=truth['timing'],complete_entries=len(truth['ids']),scope='Training-only source labels; no candidate quality. Pilotlabels never become production selector labels.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if q is not None:q.close()
        if r is not None:r.close()


if __name__=='__main__':main(sys.argv[1])
